#!/usr/bin/env python3
"""Condense RelP LRP expert Jacobians into J++ Lens maps, evaluate SVD rank-r
fidelity (float32 + 16-bit FPJS quantized), and export canonical FPJS .jbasis
files + float32 decoder bundles for SNARKLens.

Follows Ayonrinde & Lindsey (2026) J++ Lens:
  - Readout eval items: work/data/jpp_lens_ref/data/jlens/evaluations/lens-eval-*.json
  - Exact Readout Filtering: exclude tokens with no letter or digit (sparing scored candidates)
  - Exact smooth-surrogate Adam optimization of signed unit-L2 expert weights w_{ell, k}
  - Exact FPJS v1 binary export + matching .npz decoder bundles + lm_head_f16.npy
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from common import DATA_DIR, EXP_OUT_DIR
from jpp_model import Llama3FloatLRP, load_integer_model, load_tokenizer

MACRO_EVALS = ("multihop", "multilingual", "typo", "association", "poetry")
MAX_ABS_V = 32767
RANKS_TO_EVAL = [32, 64, 128, 256]
CANONICAL_RANK = 128


def surface_forms(word: str) -> list[str]:
    cased = {word, word.capitalize(), word.lower()}
    return [prefix + form for form in sorted(cased) for prefix in ("", " ")]


def single_token_ids(tok, surfaces: list[str]) -> list[int]:
    ids: set[int] = set()
    for s in surfaces:
        enc = tok.encode(s, add_special_tokens=False).ids
        if len(enc) == 1:
            ids.add(int(enc[0]))
    return sorted(ids)


def build_non_semantic_mask(tok, vocab_size: int) -> np.ndarray:
    """True for tokens whose decoded string has NO letter or digit."""
    mask = np.zeros(vocab_size, dtype=bool)
    for tid in range(vocab_size):
        s = tok.decode([tid], skip_special_tokens=False)
        if not any(ch.isalnum() for ch in s):
            mask[tid] = True
    return mask


def load_jlens_items(tok, model: Llama3FloatLRP, eval_dir: Path) -> list[dict]:
    """Load the 5 macro readout evals, grade model correctness on gradeable items,
    and record readout position + candidate token ids for each intermediate."""
    items: list[dict] = []
    for slug in MACRO_EVALS:
        raw = json.loads((eval_dir / f"lens-eval-{slug}.json").read_text())["items"]
        readout_rule = "last_newline" if slug == "poetry" else "final_token"
        target_src = (
            "target"
            if slug in ("multihop", "multilingual")
            else ("first_intermediate" if slug == "poetry" else None)
        )
        for it in raw:
            prompt = "<|begin_of_text|>" + it["prompt"]
            ids = tok.encode(prompt, add_special_tokens=False).ids
            if len(ids) < 3 or len(ids) > 250:
                continue
            if readout_rule == "last_newline":
                # Find last token containing '\n'
                nl_pos = [
                    i
                    for i, tid in enumerate(ids)
                    if "\n" in tok.decode([tid], skip_special_tokens=False)
                ]
                if not nl_pos:
                    continue
                pos = nl_pos[-1]
            else:
                pos = len(ids) - 1

            cands: dict[str, list[int]] = {}
            for inter in it["intermediates"]:
                cids = single_token_ids(tok, surface_forms(inter))
                if cids:
                    cands[inter] = cids
            if not cands:
                continue

            target_str = None
            if target_src == "target":
                target_str = it.get("target")
            elif target_src == "first_intermediate":
                target_str = it["intermediates"][0]

            items.append(
                {
                    "slug": slug,
                    "name": it["name"],
                    "ids": ids,
                    "pos": pos,
                    "cands": cands,
                    "target_str": target_str,
                }
            )

    # Filter gradeable items by greedy model correctness
    kept: list[dict] = []
    with torch.no_grad():
        for it in items:
            if it["target_str"] is None:
                kept.append(it)
                continue
            ids_t = torch.tensor([it["ids"]], dtype=torch.long, device="cuda")
            x_last, _ = model.forward_residuals(ids_t, lrp=False)
            pred_id = int(model.unembed(x_last[:, -1:, :])[0, 0].argmax().item())
            pred_str = tok.decode([pred_id], skip_special_tokens=False).strip().lower()
            tgt = it["target_str"].strip().lower()
            if pred_str == tgt or tgt.startswith(pred_str) and len(pred_str) >= 2:
                kept.append(it)
    return kept


def split_fit_eval(items: list[dict], fit_fraction: float = 0.2, seed: int = 0) -> tuple[list[int], list[int]]:
    """Deterministic per-eval-slug 20/80 split matching jpp_lens."""
    rng = np.random.default_rng(seed)
    by_slug: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by_slug.setdefault(it["slug"], []).append(i)
    fit_idx: list[int] = []
    eval_idx: list[int] = []
    for slug in sorted(by_slug):
        idxs = list(by_slug[slug])
        rng.shuffle(idxs)
        n_fit = max(1, int(round(len(idxs) * fit_fraction)))
        fit_idx.extend(sorted(idxs[:n_fit]))
        eval_idx.extend(sorted(idxs[n_fit:]))
    return sorted(fit_idx), sorted(eval_idx)


def build_pair_table(items: list[dict], indices: list[int], device: str) -> dict:
    slugs = tuple(sorted({items[i]["slug"] for i in indices}))
    item_index: list[int] = []
    cand_lists: list[list[int]] = []
    eval_index: list[int] = []
    for local_i, global_i in enumerate(indices):
        it = items[global_i]
        for cids in it["cands"].values():
            item_index.append(local_i)
            cand_lists.append(list(cids))
            eval_index.append(slugs.index(it["slug"]))
    max_c = max(len(c) for c in cand_lists)
    padded = [c + [c[0]] * (max_c - len(c)) for c in cand_lists]
    return {
        "item_index": torch.tensor(item_index, dtype=torch.long, device=device),
        "cand_ids": torch.tensor(padded, dtype=torch.long, device=device),
        "eval_index": torch.tensor(eval_index, dtype=torch.long, device=device),
        "slugs": slugs,
    }


def eval_margins(
    logits_PV: torch.Tensor,
    pairs: dict,
    excl_mask_V: torch.Tensor,
    k: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    spread_P = logits_PV.std(dim=1).detach().clamp(min=1e-6)
    masked = logits_PV.masked_fill(excl_mask_V[None, :], float("-inf"))
    logits_QV = masked[pairs["item_index"]]
    best_cand_Q = logits_QV.gather(1, pairs["cand_ids"]).amax(dim=1)
    kth_Q = logits_QV.topk(k, dim=1).values[:, -1]
    return best_cand_Q - kth_Q, spread_P[pairs["item_index"]]


def macro_pass_from_margins(margin_Q: torch.Tensor, pairs: dict) -> float:
    G = len(pairs["slugs"])
    hits = (margin_Q >= 0).float()
    sums = torch.zeros(G, device=hits.device)
    cnts = torch.zeros(G, device=hits.device)
    sums.index_add_(0, pairs["eval_index"], hits)
    cnts.index_add_(0, pairs["eval_index"], torch.ones_like(hits))
    return float((sums / cnts).mean().item())


def soft_macro_pass(
    margin_Q: torch.Tensor,
    spread_Q: torch.Tensor,
    pairs: dict,
    temperature: float = 0.1,
) -> torch.Tensor:
    G = len(pairs["slugs"])
    soft = torch.sigmoid(margin_Q / (temperature * spread_Q))
    sums = torch.zeros(G, device=soft.device)
    cnts = torch.zeros(G, device=soft.device)
    sums.index_add_(0, pairs["eval_index"], soft)
    cnts.index_add_(0, pairs["eval_index"], torch.ones_like(soft))
    return (sums / cnts).mean()


def fit_expert_weights_layer(
    logits_PEV: torch.Tensor,
    pairs: dict,
    excl_mask_V: torch.Tensor,
    pass_k: int = 10,
    top_n: int = 3,
    steps: int = 200,
    lr: float = 0.05,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, float, str]:
    """Exact jpp_lens Adam weight search over 3 starts (uniform, select_best, mean_top)."""
    P, E, V = logits_PEV.shape
    # Score each individual expert
    indiv_scores = []
    for e in range(E):
        m_Q, _ = eval_margins(logits_PEV[:, e, :], pairs, excl_mask_V, k=pass_k)
        indiv_scores.append(macro_pass_from_margins(m_Q, pairs))
    order = sorted(range(E), key=lambda e: (-indiv_scores[e], e))

    sel_best = torch.zeros(E)
    sel_best[order[0]] = 1.0
    mean_top = torch.zeros(E)
    mean_top[order[:top_n]] = 1.0
    inits = {
        "uniform": torch.ones(E),
        "select_best": sel_best,
        "mean_top": mean_top,
    }

    best: tuple[float, float, torch.Tensor, str] | None = None
    for init_name, w0 in inits.items():
        w = (w0 / w0.norm()).to(logits_PEV.device).clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        for step in range(steps + 1):
            uw = w / w.norm().clamp(min=1e-12)
            comb = torch.zeros((P, V), device=logits_PEV.device, dtype=torch.float32)
            for e in range(E):
                comb = comb + uw[e] * logits_PEV[:, e, :]
            m_Q, sp_Q = eval_margins(comb, pairs, excl_mask_V, k=pass_k)
            soft_s = soft_macro_pass(m_Q, sp_Q, pairs, temperature=temperature)
            if step % 5 == 0 or step == steps:
                exact_s = macro_pass_from_margins(m_Q.detach(), pairs)
                cand = (exact_s, float(soft_s.detach().item()), uw.detach().cpu().clone(), init_name)
                if best is None or cand[:2] > best[:2]:
                    best = cand
            if step == steps:
                break
            opt.zero_grad()
            (-soft_s).backward()
            opt.step()

    assert best is not None
    return best[2], best[0], best[3]


def write_fpjs(
    path: Path,
    layer: int,
    d: int,
    rank: int,
    max_abs_v: int,
    V_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Export canonical FPJS v1 binary file.

    V_r: [rank, d] float32 (rows are right singular vectors v_m).
    Returns (scales [rank] float32, V_tilde [rank, d] int32).
    """
    assert V_r.shape == (rank, d)
    scales = np.zeros(rank, dtype=np.float32)
    V_tilde = np.zeros((rank, d), dtype=np.int32)
    for m in range(rank):
        row = V_r[m].astype(np.float64)
        max_val = float(np.max(np.abs(row)))
        s_m = max_val / float(max_abs_v) if max_val > 0 else 1.0
        scales[m] = np.float32(s_m)
        q = np.rint(row / float(scales[m])).astype(np.int64)
        q = np.clip(q, -max_abs_v, max_abs_v).astype(np.int32)
        V_tilde[m] = q

    with open(path, "wb") as f:
        f.write(b"FPJS")
        f.write(struct.pack("<IIIII", 1, layer, d, rank, max_abs_v))
        f.write(scales.astype("<f4").tobytes())
        f.write(V_tilde.astype("<i4").tobytes())
    return scales, V_tilde


def main() -> None:
    ap = argparse.ArgumentParser(description="Condense J++ expert Jacobians, evaluate SVD ranks, and export FPJS + decoders")
    ap.add_argument("--out-dir", type=Path, default=EXP_OUT_DIR / "jpp")
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=DATA_DIR / "jpp_lens_ref" / "data" / "jlens" / "evaluations",
    )
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir: Path = args.eval_dir

    t0 = time.time()
    tok = load_tokenizer()
    exp_data = torch.load(out_dir / "expert_jacobians.pt", weights_only=True)
    layers: list[int] = exp_data["layers"]
    expert_jacs: dict[int, torch.Tensor] = exp_data["expert_jacobians"]
    rlens_jacs: dict[int, torch.Tensor] = exp_data["rlens_jacobians"]

    print("Loading Llama3FloatLRP (for readout eval & unembed)...", flush=True)
    p, w, _ = load_integer_model()
    model = Llama3FloatLRP.from_block_weights(p, w, device="cuda", dtype=torch.bfloat16)

    # Save exact lm_head in float16 (~1 GB) for fast verifier-side decoding
    lm_head_path = out_dir / "lm_head_f16.npy"
    lm_head_f16 = w.matrix("Wh").to("cpu", torch.float16).numpy()
    np.save(lm_head_path, lm_head_f16)
    print(f"Saved {lm_head_path} shape={lm_head_f16.shape} dtype={lm_head_f16.dtype}", flush=True)
    del w
    torch.cuda.empty_cache()

    # Build Readout Filtering mask
    non_sem_np = build_non_semantic_mask(tok, model.vocab_size)
    print(f"Readout filter: excluding {int(non_sem_np.sum())}/{model.vocab_size} non-alphanumeric tokens", flush=True)

    # Load and grade J++ readout eval items
    items = load_jlens_items(tok, model, eval_dir)
    print(f"Graded J++ readout eval items: {len(items)} kept: {Counter(it['slug'] for it in items)}", flush=True)

    # Spare all scored candidate token ids from exclusion mask (exact jpp_lens protocol)
    spared = {cid for it in items for cids in it["cands"].values() for cid in cids}
    eval_excl_np = non_sem_np.copy()
    for cid in spared:
        eval_excl_np[cid] = False
    eval_excl_t = torch.from_numpy(eval_excl_np).to("cuda")

    fit_idx, eval_idx = split_fit_eval(items, fit_fraction=0.2, seed=0)
    fit_pairs = build_pair_table(items, fit_idx, device="cuda")
    eval_pairs = build_pair_table(items, eval_idx, device="cuda")
    print(f"Split: {len(fit_idx)} fit items ({fit_pairs['item_index'].numel()} pairs), "
          f"{len(eval_idx)} held-out items ({eval_pairs['item_index'].numel()} pairs)", flush=True)

    # Extract residuals at readout positions for all kept items (one fast pass!)
    res_by_layer: dict[int, list[torch.Tensor]] = {ell: [] for ell in layers}
    with torch.no_grad():
        for it in items:
            ids_t = torch.tensor([it["ids"]], dtype=torch.long, device="cuda")
            _, cap = model.forward_residuals(ids_t, capture_layers=set(layers), lrp=False)
            pos = it["pos"]
            for ell in layers:
                res_by_layer[ell].append(cap[ell][0, pos].float().cpu())
    res_tensors: dict[int, torch.Tensor] = {
        ell: torch.stack(res_by_layer[ell], dim=0).to("cuda") for ell in layers
    }  # [N_items, 4096]

    # ------------------------------------------------------------------
    # Fit J++ expert weights, compute SVD, benchmark ranks, export FPJS!
    # ------------------------------------------------------------------
    jpp_maps: dict[int, torch.Tensor] = {}
    learned_weights: dict[int, dict] = {}
    svd_report: dict[int, dict] = {}

    for ell in layers:
        tl = time.time()
        J_exp = expert_jacs[ell].to("cuda")  # [E, 4096, 4096]
        J_rlens = rlens_jacs[ell].to("cuda")  # [4096, 4096]
        H_all = res_tensors[ell]  # [N_items, 4096]
        H_fit = H_all[fit_idx]
        H_eval = H_all[eval_idx]

        # 1. Baseline Logit Lens & R-Lens on held-out eval
        with torch.no_grad():
            logits_ll = model.unembed(H_eval)
            m_ll, _ = eval_margins(logits_ll, eval_pairs, eval_excl_t, k=10)
            r10_ll = macro_pass_from_margins(m_ll, eval_pairs)

            logits_rl = model.unembed(H_eval @ J_rlens.T)
            m_rl, _ = eval_margins(logits_rl, eval_pairs, eval_excl_t, k=10)
            r10_rl = macro_pass_from_margins(m_rl, eval_pairs)

            # Compute linear-in-w expert logits on fit split: L_pe = unembed(T_pe) * rms(T_pe)
            # T_pe: [P_fit, E, 4096]
            T_fit = torch.einsum("pn,efn->pef", H_fit, J_exp)
            rms_PE = T_fit.pow(2).mean(dim=-1).sqrt()
            L_chunks = []
            for s in range(0, T_fit.shape[0], 16):
                chunk = T_fit[s : s + 16]
                lg = model.unembed(chunk.reshape(-1, 4096)).reshape(chunk.shape[0], J_exp.shape[0], -1)
                L_chunks.append(lg * rms_PE[s : s + 16, :, None])
            logits_fit_PEV = torch.cat(L_chunks, dim=0)  # [P_fit, E, V]

        # 2. Fit J++ expert weights w_{ell, k}
        w_E, train_r10, init_name = fit_expert_weights_layer(
            logits_fit_PEV, fit_pairs, eval_excl_t, pass_k=10
        )
        del logits_fit_PEV, T_fit
        torch.cuda.empty_cache()

        J_jpp = torch.einsum("e,efn->fn", w_E.to("cuda"), J_exp)
        jpp_maps[ell] = J_jpp.cpu()
        learned_weights[ell] = {
            "weights_unit_l2": w_E.tolist(),
            "signed_shares": (w_E / w_E.abs().sum()).tolist(),
            "train_recall10": train_r10,
            "init": init_name,
        }

        with torch.no_grad():
            logits_jpp_full = model.unembed(H_eval @ J_jpp.T)
            m_jpp, _ = eval_margins(logits_jpp_full, eval_pairs, eval_excl_t, k=10)
            r10_jpp_full = macro_pass_from_margins(m_jpp, eval_pairs)

            # Filtered top-1 and top-5 reference from full-rank J++
            masked_full = logits_jpp_full.masked_fill(eval_excl_t[None, :], float("-inf"))
            ref_top1 = masked_full.argmax(dim=-1)  # [N_eval]
            ref_top5 = masked_full.topk(5, dim=-1).indices  # [N_eval, 5]

        # 3. Full SVD of J_jpp on GPU
        U, S, Vh = torch.linalg.svd(J_jpp, full_matrices=False)
        total_energy = float(S.pow(2).sum().item())

        # Also simulate exact IntegerModel int16 a_t input scaling on H_eval!
        # a_t = round(clamp(2^(M1-K1) / ||x||_2 * x, -2047, 2047))
        k_lay = p.layers[ell]
        norm_scale = 2.0 ** (k_lay.M1 - k_lay.K1)
        A_eval_int = torch.clamp(
            torch.round(H_eval * (norm_scale / H_eval.norm(dim=-1, keepdim=True).clamp(min=1e-12))),
            -2047.0,
            2047.0,
        )

        rank_stats: dict[str, dict] = {}
        for r in RANKS_TO_EVAL:
            U_r = U[:, :r]  # [4096, r]
            S_r = S[:r]     # [r]
            V_r = Vh[:r, :] # [r, 4096]
            energy_frac = float(S_r.pow(2).sum().item()) / total_energy

            # Float32 rank-r reconstruction
            with torch.no_grad():
                H_hat_f32 = (H_eval @ V_r.T) * S_r[None, :] @ U_r.T
                lg_f32 = model.unembed(H_hat_f32)
                m_f32, _ = eval_margins(lg_f32, eval_pairs, eval_excl_t, k=10)
                r10_f32 = macro_pass_from_margins(m_f32, eval_pairs)
                mf_f32 = lg_f32.masked_fill(eval_excl_t[None, :], float("-inf"))
                top1_f32 = float((mf_f32.argmax(dim=-1) == ref_top1).float().mean().item())
                t5_f32 = mf_f32.topk(5, dim=-1).indices
                top5_f32 = float(
                    np.mean([len(set(a.tolist()) & set(b.tolist())) / 5.0 for a, b in zip(t5_f32.cpu(), ref_top5.cpu())])
                )

                # Quantized FPJS (16-bit V_tilde in [-32767, 32767] on int16 a_t)
                V_r_np = V_r.cpu().numpy()
                scales_np = np.max(np.abs(V_r_np), axis=1) / float(MAX_ABS_V)
                scales_np = np.where(scales_np > 0, scales_np, 1.0).astype(np.float32)
                V_tilde_np = np.clip(np.rint(V_r_np / scales_np[:, None]), -MAX_ABS_V, MAX_ABS_V).astype(np.int32)

                # Exact integer dot product C = A_int @ V_tilde.T, then float32 dequantize
                C_int = (A_eval_int.cpu().numpy().astype(np.int64) @ V_tilde_np.T.astype(np.int64))
                c_hat = torch.from_numpy((C_int.astype(np.float64) * scales_np[None, :].astype(np.float64)).astype(np.float32)).to("cuda")
                H_hat_q = (c_hat * S_r[None, :]) @ U_r.T
                lg_q = model.unembed(H_hat_q)
                m_q, _ = eval_margins(lg_q, eval_pairs, eval_excl_t, k=10)
                r10_q = macro_pass_from_margins(m_q, eval_pairs)
                mf_q = lg_q.masked_fill(eval_excl_t[None, :], float("-inf"))
                top1_q = float((mf_q.argmax(dim=-1) == ref_top1).float().mean().item())
                t5_q = mf_q.topk(5, dim=-1).indices
                top5_q = float(
                    np.mean([len(set(a.tolist()) & set(b.tolist())) / 5.0 for a, b in zip(t5_q.cpu(), ref_top5.cpu())])
                )

            rank_stats[str(r)] = {
                "energy_frac": energy_frac,
                "f32_recall10": r10_f32,
                "f32_top1_overlap": top1_f32,
                "f32_top5_overlap": top5_f32,
                "fpjs_recall10": r10_q,
                "fpjs_top1_overlap": top1_q,
                "fpjs_top5_overlap": top5_q,
            }

        # 4. Export canonical FPJS .jbasis + decoder .npz at r = 128 (and also r = 64, 256 for L15/L20)
        export_ranks = [CANONICAL_RANK] if ell not in (15, 20) else [64, CANONICAL_RANK, 256]
        for r in export_ranks:
            U_r_np = U[:, :r].cpu().numpy().astype(np.float32)
            S_r_np = S[:r].cpu().numpy().astype(np.float32)
            V_r_np = Vh[:r, :].cpu().numpy().astype(np.float32)

            jbasis_path = out_dir / f"jpp_L{ell}_r{r}.jbasis"
            scales_np, _ = write_fpjs(jbasis_path, ell, 4096, r, MAX_ABS_V, V_r_np)

            # Omit local lm_head_path so decoder bundles are portable across machines
            dec_path = out_dir / f"jpp_L{ell}_r{r}_decoder.npz"
            np.savez(
                dec_path,
                layer=np.int32(ell),
                d=np.int32(4096),
                rank=np.int32(r),
                max_abs_v=np.int32(MAX_ABS_V),
                U_r=U_r_np,
                Sigma_r=S_r_np,
                V_r=V_r_np,
                scales=scales_np,
                final_gain=np.float32(model.final_gain),
                final_eps=np.float32(model.final_eps),
                non_semantic_mask=non_sem_np,
            )

        svd_report[ell] = {
            "logit_lens_recall10": r10_ll,
            "rlens_recall10": r10_rl,
            "jpp_full_recall10": r10_jpp_full,
            "ranks": rank_stats,
        }
        print(
            f"L{ell:2d} ({time.time() - tl:.1f}s) | LogitLens={100*r10_ll:.1f}% | "
            f"R-Lens={100*r10_rl:.1f}% | J++(full)={100*r10_jpp_full:.1f}% | "
            f"r=128 FPJS: R@10={100*rank_stats['128']['fpjs_recall10']:.1f}%, "
            f"top1={100*rank_stats['128']['fpjs_top1_overlap']:.1f}%, "
            f"top5={100*rank_stats['128']['fpjs_top5_overlap']:.1f}%",
            flush=True,
        )

    torch.save(
        {
            "layers": layers,
            "jpp_maps": jpp_maps,
            "rlens_maps": rlens_jacs,
            "learned_weights": learned_weights,
            "svd_report": svd_report,
            "final_gain": model.final_gain,
            "final_eps": model.final_eps,
            "non_semantic_mask": non_sem_np,
        },
        out_dir / "jpp_full.pt",
    )
    (out_dir / "svd_report.json").write_text(
        json.dumps({"learned_weights": learned_weights, "svd_report": svd_report}, indent=2) + "\n"
    )
    print(f"\nEXPORT COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
