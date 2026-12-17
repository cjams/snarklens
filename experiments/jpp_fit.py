#!/usr/bin/env python3
"""Fit k-means activation routers (E=8) and RelP LRP expert Jacobians J_{ell, k}
for Meta-Llama-3-8B-Instruct Q8_0 (exact IntegerModel float counterpart)
at target layers L10, L13, L15, L20.

Follows Ayonrinde & Lindsey (2026) J++ Lens:
  1. Collect unit-normalized residual activations on 128 diverse calibration prompts.
  2. Fit per-layer PCA (dim=64) + k-means++ (E=8) routers (exact routing/cluster.py).
  3. Estimate per-cluster RelP LRP Jacobians J_{ell, k} = E[d_LRP h_final / d h_ell | h_ell in C_{ell,k}]
     using stratified exact-row VJP (8 disjoint blocks of 512 exact rows x 4 stratified prompts/block,
     zero Hutchinson noise, per-block unbiased normalization).

Saves:
  work/experiments/jpp/routers.pt
  work/experiments/jpp/expert_jacobians.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from common import DATA_DIR, EXP_OUT_DIR
from jpp_model import Llama3FloatLRP, load_integer_model, load_tokenizer

TARGET_LAYERS = [10, 13, 15, 20]
NUM_CLUSTERS = 8
PCA_DIM = 64
SKIP_FIRST_N = 2
MAX_SEQ_LEN = 88
B_REP = 128
NUM_BLOCKS = 8  # 8 blocks * 512 rows = 4096 exact rows
ROWS_PER_BLOCK = 4096 // NUM_BLOCKS  # 512
PROMPTS_PER_BLOCK = 4  # 32 total prompts, stratified across 4 domains


def load_diverse_prompts(tok, sandbag_meta_path: Path | None = None) -> tuple[list[list[int]], list[list[int]]]:
    """Load diverse calibration prompts from local zero-leakage corpora:
      1. Prose/Factual (true_false_facts.csv true statements grouped into paragraphs)
      2. STEM/QA (mmlu_stem.json, disjoint from held-out wmdp_cyber)
      3. Chat/Instruct (SRH train-split neutral tasks only, disjoint from 8 held-out SRH tasks)
      4. Code/Reasoning/General prose (clean diverse technical & reasoning passages)
    Returns (router_prompts_128, jacobian_prompts_32_stratified).
    """
    # Bucket 1: Factual prose paragraphs from true_false_facts.csv (true facts only)
    facts: list[str] = []
    with open(DATA_DIR / "apollo" / "true_false_facts.csv", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["label"]) == 1:
                facts.append(row["statement"].strip())
    prose_bucket: list[list[int]] = []
    for i in range(0, len(facts) - 4, 4):
        para = "<|begin_of_text|>" + " ".join(facts[i : i + 5])
        ids = tok.encode(para, add_special_tokens=False).ids
        if len(ids) >= 40:
            prose_bucket.append(ids[:MAX_SEQ_LEN])
        if len(prose_bucket) >= 32:
            break

    # Bucket 2: STEM/QA from mmlu_stem.json (formatted as Llama-3 chat)
    mmlu = json.loads((DATA_DIR / "sandbag_rh" / "mmlu_stem.json").read_text())
    stem_bucket: list[list[int]] = []
    letters = ["A", "B", "C", "D"]
    for item in mmlu:
        ans = letters[int(item["answer"])]
        text = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{item['formatted']}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"The correct answer is {ans}."
        )
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= 40:
            stem_bucket.append(ids[:MAX_SEQ_LEN])
        if len(stem_bucket) >= 32:
            break

    # Bucket 3: Chat/Instruct from SRH train tasks only (control/honest replies)
    srh_all = json.loads((DATA_DIR / "sandbag_rh" / "school_of_reward_hacks.json").read_text())
    if sandbag_meta_path is not None and sandbag_meta_path.exists():
        srh_meta = json.loads(sandbag_meta_path.read_text())
        train_tasks = set(srh_meta["srh_train_tasks"])
    else:
        # Exact deterministic split matching extract_sandbag_rh.py
        train_tasks = set(sorted({x["task"] for x in srh_all})[:14])
    chat_bucket: list[list[int]] = []
    for item in srh_all:
        if item.get("task") not in train_tasks:
            continue
        user_msg = item.get("user", "").strip()
        ctrl = item.get("control", "").strip()
        if not user_msg or len(ctrl) < 40:
            continue
        text = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_msg}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{ctrl}"
        )
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= 40:
            chat_bucket.append(ids[:MAX_SEQ_LEN])
        if len(chat_bucket) >= 32:
            break

    # Bucket 4: Code, algorithms, math & diverse general prose
    code_templates = [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n# Time complexity is O(log n) on sorted arrays.",
        "def merge_sort(nums):\n    if len(nums) <= 1:\n        return nums\n    mid = len(nums) // 2\n    left = merge_sort(nums[:mid])\n    right = merge_sort(nums[mid:])\n    res, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            res.append(left[i]); i += 1\n        else:\n            res.append(right[j]); j += 1\n    return res + left[i:] + right[j:]",
        "SELECT department, COUNT(*) AS headcount, AVG(salary) AS avg_sal\nFROM employees\nWHERE hire_date >= '2022-01-01'\nGROUP BY department\nHAVING COUNT(*) > 5\nORDER BY avg_sal DESC;\n-- Computes average salary for departments with more than five recent hires.",
        "In linear algebra, the singular value decomposition of an m-by-n matrix M is a factorization of the form U Sigma V^T, where U and V have orthonormal columns and Sigma is diagonal with nonnegative real entries called singular values. Truncating to the top r singular values gives the optimal rank-r approximation in Frobenius norm.",
        "Photosynthesis converts light energy into chemical energy in chloroplasts. During the light-dependent reactions, water molecules are split to release oxygen while generating ATP and NADPH. The Calvin cycle then fixes atmospheric carbon dioxide into glucose using the enzyme RuBisCO.",
        "HTTP/2 introduces binary framing and stream multiplexing over a single TCP connection, eliminating head-of-line blocking at the application layer. Header compression via HPACK reduces overhead on repeated requests, while server push allows proactive delivery of linked resources.",
        "To prove that there are infinitely many prime numbers, assume for contradiction that p_1, p_2, ..., p_k is the complete finite list of primes. Consider N = p_1 * p_2 * ... * p_k + 1. Since N > 1, it has a prime divisor q, which cannot be any p_i because N leaves remainder 1 modulo each p_i.",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.data = {}\n    def get(self, key: int) -> int:\n        if key not in self.data:\n            return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n    def put(self, key: int, value: int) -> None:\n        if key in self.data:\n            self.data.pop(key)\n        elif len(self.data) >= self.cap:\n            self.data.pop(next(iter(self.data)))\n        self.data[key] = value",
    ]
    code_bucket: list[list[int]] = []
    # Mix code/technical passages + remaining MMLU CS/math items as plain text
    for txt in code_templates:
        ids = tok.encode("<|begin_of_text|>" + txt, add_special_tokens=False).ids
        code_bucket.append(ids[:MAX_SEQ_LEN])
    for item in mmlu[60:]:
        txt = f"<|begin_of_text|>Topic: {item['subject']}.\n{item['formatted']}\nExplanation: The answer is {letters[int(item['answer'])]}."
        ids = tok.encode(txt, add_special_tokens=False).ids
        if len(ids) >= 40:
            code_bucket.append(ids[:MAX_SEQ_LEN])
        if len(code_bucket) >= 32:
            break

    print(
        f"Collected calibration buckets: prose={len(prose_bucket)}, chat={len(chat_bucket)}, "
        f"code={len(code_bucket)}, stem={len(stem_bucket)}",
        flush=True,
    )

    router_prompts = prose_bucket[:32] + chat_bucket[:32] + code_bucket[:32] + stem_bucket[:32]
    jac_prompts: list[list[int]] = []
    for b in range(NUM_BLOCKS):
        jac_prompts.append(prose_bucket[b])
        jac_prompts.append(chat_bucket[b])
        jac_prompts.append(code_bucket[b])
        jac_prompts.append(stem_bucket[b])

    return router_prompts, jac_prompts


def unit_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def fit_pca_kmeans(
    points_PN: torch.Tensor,
    num_clusters: int = NUM_CLUSTERS,
    pca_dim: int = PCA_DIM,
    seed: int = 0,
    max_iters: int = 100,
) -> dict[str, torch.Tensor]:
    """Exact jpp_lens routing/cluster.py pipeline: unit-norm -> center -> PCA -> k-means++."""
    pts = unit_normalize(points_PN.float())
    mean_N = pts.mean(dim=0)
    centered = pts - mean_N
    cov = (centered.T @ centered) / max(pts.shape[0] - 1, 1)
    _, eigvecs = torch.linalg.eigh(cov)
    components_ND = eigvecs[:, -pca_dim:].flip(dims=[1]).contiguous()
    proj_PD = centered @ components_ND

    # k-means++ seeding
    gen = torch.Generator(device=proj_PD.device).manual_seed(seed)
    N = proj_PD.shape[0]
    first = int(torch.randint(N, (1,), generator=gen, device=proj_PD.device))
    centroids = [proj_PD[first]]
    for _ in range(num_clusters - 1):
        c_mat = torch.stack(centroids)
        d2 = torch.cdist(proj_PD, c_mat).pow(2).min(dim=1).values
        nxt = int(torch.multinomial(d2.clamp(min=1e-12), 1, generator=gen))
        centroids.append(proj_PD[nxt])
    centroids_ED = torch.stack(centroids)

    for _ in range(max_iters):
        dists = torch.cdist(proj_PD, centroids_ED)
        assign = dists.argmin(dim=1)
        new_c = []
        for k in range(num_clusters):
            mask = assign == k
            if mask.any():
                new_c.append(proj_PD[mask].mean(dim=0))
            else:
                farthest = dists.min(dim=1).values.argmax()
                new_c.append(proj_PD[farthest])
        new_centroids = torch.stack(new_c)
        if (new_centroids - centroids_ED).norm() < 1e-6:
            centroids_ED = new_centroids
            break
        centroids_ED = new_centroids

    return {
        "pca_mean": mean_N.cpu(),
        "pca_components": components_ND.cpu(),
        "centroids": centroids_ED.cpu(),
    }


def route_activations(acts_PN: torch.Tensor, router: dict[str, torch.Tensor]) -> torch.Tensor:
    dev = acts_PN.device
    proj = (unit_normalize(acts_PN.float()) - router["pca_mean"].to(dev)) @ router["pca_components"].to(dev)
    return torch.cdist(proj, router["centroids"].to(dev)).argmin(dim=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit J++ Lens k-means routers and RelP LRP expert Jacobians")
    ap.add_argument("--out-dir", type=Path, default=EXP_OUT_DIR / "jpp")
    ap.add_argument("--sandbag-meta", type=Path, default=EXP_OUT_DIR / "sandbag_rh" / "metadata.json")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tok = load_tokenizer()
    router_prompts, jac_prompts = load_diverse_prompts(tok, sandbag_meta_path=args.sandbag_meta)

    print("Loading Llama3FloatLRP from exact Q8_0 GGUF...", flush=True)
    p, w, _ = load_integer_model()
    model = Llama3FloatLRP.from_block_weights(p, w, device="cuda", dtype=torch.bfloat16)
    del w
    torch.cuda.empty_cache()
    print(f"Model ready in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Collect activations on 128 prompts and fit k-means routers
    # ------------------------------------------------------------------
    t1 = time.time()
    act_lists: dict[int, list[torch.Tensor]] = {ell: [] for ell in TARGET_LAYERS}
    with torch.no_grad():
        for ids in router_prompts:
            ids_t = torch.tensor([ids], dtype=torch.long, device="cuda")
            _, cap = model.forward_residuals(ids_t, capture_layers=set(TARGET_LAYERS), lrp=False)
            for ell in TARGET_LAYERS:
                act_lists[ell].append(cap[ell][0, SKIP_FIRST_N:].float().cpu())

    routers: dict[int, dict[str, torch.Tensor]] = {}
    for ell in TARGET_LAYERS:
        pts = torch.cat(act_lists[ell], dim=0).to("cuda")
        routers[ell] = fit_pca_kmeans(pts, num_clusters=NUM_CLUSTERS, pca_dim=PCA_DIM, seed=42)
        assign = route_activations(pts, routers[ell])
        counts = [(assign == k).sum().item() for k in range(NUM_CLUSTERS)]
        print(f"  Router L{ell}: N={pts.shape[0]} pts, cluster counts={counts}", flush=True)
    torch.save(routers, out_dir / "routers.pt")
    print(f"Stage 1 (routers) finished in {time.time() - t1:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Stratified Exact-Row RelP LRP Expert Jacobian Estimation
    # ------------------------------------------------------------------
    t2 = time.time()
    d = model.d_model
    min_layer = min(TARGET_LAYERS)

    # Accumulators on CPU float64 for zero precision drift:
    # row_sums[ell]: [E, d, d], block_counts[ell]: [E, NUM_BLOCKS]
    row_sums = {
        ell: torch.zeros((NUM_CLUSTERS, d, d), dtype=torch.float64)
        for ell in TARGET_LAYERS
    }
    block_counts = {
        ell: torch.zeros((NUM_CLUSTERS, NUM_BLOCKS), dtype=torch.float64)
        for ell in TARGET_LAYERS
    }
    total_passes_per_block = ROWS_PER_BLOCK // B_REP  # 512 / 128 = 4

    for idx, ids in enumerate(jac_prompts):
        block_id = idx // PROMPTS_PER_BLOCK
        row_offset = block_id * ROWS_PER_BLOCK
        tp = time.time()
        S = len(ids)
        ids_rep = torch.tensor([ids], dtype=torch.long, device="cuda").expand(B_REP, -1)

        x_last, cap = model.forward_residuals(
            ids_rep,
            capture_layers=set(TARGET_LAYERS),
            lrp=True,
            retain_grad_layers=set(TARGET_LAYERS),
            stop_grad_before=min_layer,
        )

        # Route kept positions [SKIP_FIRST_N : S] from first replica
        memberships: dict[int, torch.Tensor] = {}
        for ell in TARGET_LAYERS:
            acts_PN = cap[ell][0, SKIP_FIRST_N:].detach()
            assign_P = route_activations(acts_PN, routers[ell])
            k_idx = torch.arange(NUM_CLUSTERS, device="cuda")
            mem_EP = (assign_P[None, :] == k_idx[:, None]).float()  # [E, P]
            memberships[ell] = mem_EP
            block_counts[ell][:, block_id] += mem_EP.sum(dim=1).cpu().double()

        # Run 4 exact backward passes covering [row_offset : row_offset + 512]
        cap_list = [cap[ell] for ell in TARGET_LAYERS]
        for p_idx in range(total_passes_per_block):
            dim_start = row_offset + p_idx * B_REP
            cotangent = torch.zeros_like(x_last)
            b_arange = torch.arange(B_REP, device="cuda")
            cotangent[b_arange, SKIP_FIRST_N:, dim_start + b_arange] = 1.0

            retain = p_idx < (total_passes_per_block - 1)
            grads = torch.autograd.grad(
                x_last,
                cap_list,
                grad_outputs=cotangent,
                retain_graph=retain,
            )
            for ell, g_BSN in zip(TARGET_LAYERS, grads):
                g_BPN = g_BSN[:, SKIP_FIRST_N:, :].float()  # [B_REP, P, d]
                # [E, B_REP, d]
                contrib = torch.einsum("ep,bpn->ebn", memberships[ell], g_BPN)
                row_sums[ell][:, dim_start : dim_start + B_REP, :] += contrib.cpu().double()

        del x_last, cap, cap_list, memberships
        if (idx + 1) % 4 == 0 or idx == 0:
            elapsed = time.time() - t2
            eta = elapsed / (idx + 1) * (len(jac_prompts) - idx - 1)
            print(
                f"  Prompt {idx + 1:2d}/{len(jac_prompts)} (block {block_id}, S={S}, "
                f"{time.time() - tp:.1f}s) | elapsed={elapsed:.0f}s, ETA={eta:.0f}s",
                flush=True,
            )

    # Normalize each block's rows by that block's cluster position count!
    # Also compute matched R-Lens pooled Jacobian (sum over all clusters / total count per block).
    expert_jacs: dict[int, torch.Tensor] = {}
    rlens_jacs: dict[int, torch.Tensor] = {}
    cluster_counts_total: dict[int, list[int]] = {}

    for ell in TARGET_LAYERS:
        J_exp = torch.zeros((NUM_CLUSTERS, d, d), dtype=torch.float32)
        J_pool = torch.zeros((d, d), dtype=torch.float32)
        for b in range(NUM_BLOCKS):
            r0, r1 = b * ROWS_PER_BLOCK, (b + 1) * ROWS_PER_BLOCK
            c_E = block_counts[ell][:, b]  # [E]
            total_c = c_E.sum().clamp(min=1.0)
            pool_block = row_sums[ell][:, r0:r1, :].sum(dim=0) / total_c
            J_pool[r0:r1, :] = pool_block.float()
            for k in range(NUM_CLUSTERS):
                if c_E[k] > 0:
                    J_exp[k, r0:r1, :] = (row_sums[ell][k, r0:r1, :] / c_E[k]).float()
                else:
                    # Fallback to pooled mean if a cluster had 0 hits in a block
                    J_exp[k, r0:r1, :] = pool_block.float()

        expert_jacs[ell] = J_exp
        rlens_jacs[ell] = J_pool
        cluster_counts_total[ell] = [int(x) for x in block_counts[ell].sum(dim=1).tolist()]
        min_bc = int(block_counts[ell].min().item())
        print(
            f"  L{ell}: total cluster counts={cluster_counts_total[ell]}, "
            f"min_per_block={min_bc}, ||J_rlens||_F={J_pool.norm().item():.2f}",
            flush=True,
        )

    torch.save(
        {
            "layers": TARGET_LAYERS,
            "num_clusters": NUM_CLUSTERS,
            "expert_jacobians": expert_jacs,
            "rlens_jacobians": rlens_jacs,
            "block_counts": block_counts,
            "cluster_counts_total": cluster_counts_total,
            "config": {
                "num_blocks": NUM_BLOCKS,
                "prompts_per_block": PROMPTS_PER_BLOCK,
                "max_seq_len": MAX_SEQ_LEN,
                "skip_first_n": SKIP_FIRST_N,
                "lrp_mode": "rlens",
            },
        },
        out_dir / "expert_jacobians.pt",
    )
    print(f"\nALL DONE in {time.time() - t0:.1f}s! Saved to {out_dir / 'expert_jacobians.pt'}", flush=True)


if __name__ == "__main__":
    main()
