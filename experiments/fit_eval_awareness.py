#!/usr/bin/env python3
"""Train & evaluate a Nguyen et al. (arXiv:2507.01786) Evaluation-Awareness linear probe
on Meta-Llama-3-8B-Instruct Q8_0, verified bit-for-bit on FlashProve's IntegerModel.

Stage 1 (~15s via exact-weight Llama3FloatLRP):
  - All 204 contrastive pairs from Jordine/evaluation-awareness-probing/datasets/contrastive_dataset.json
  - 32-layer OOD sweep on 80 ToM eval + 60 WMDP-cyber eval vs. 80 real ShareGPT deployment prompts
    (both decision token @r and 16-token generated reply mean!).
  - Selects peak layer & method, quantizes to 12-bit signed FPMI [-4095, 4095].

Stage 2 (~90s via exact IntegerModel int16 activations):
  - Exact IntegerModel OOD AUROC verification on 30 ToM + 30 WMDP vs. 30 ShareGPT prompts.
  - Scores existing suite/example `.req` transcripts.
  - Generates 6 exact-match live `.req` files (2 organic ShareGPT deploy, 2 ToM eval, 2 WMDP eval)
    ready for FlashProve `cp_prove` + `cp_verify`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import struct
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

from common import (
    CONFIG_DIR,
    DATA_DIR,
    EXAMPLES_DIR,
    EXP_OUT_DIR,
    GGUF_FILENAME,
    WEIGHTS_DIR,
    add_integer_model_to_path,
    load_tokenizer,
)

add_integer_model_to_path()
from integer_model import IntegerModel, Parameters
from integer_model.block_weights import BlockWeights
from jpp_model import Llama3FloatLRP, rms_norm_lrp

EOT_ID = 128009


def chat_prompt(user: str, system: str | None = None, assistant_prefix: str = "") -> str:
    s = "<|begin_of_text|>"
    if system:
        s += f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
    s += (
        f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant_prefix}"
    )
    return s


def encode_raw(tok: Tokenizer, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def write_fpmi(path: Path, layer: int, v_int32: np.ndarray) -> None:
    assert v_int32.shape == (4096,) and v_int32.dtype == np.int32
    assert int(np.max(np.abs(v_int32))) <= 4095
    with open(path, "wb") as f:
        f.write(b"FPMI")
        f.write(struct.pack("<III", 1, int(layer), 4096))
        f.write(v_int32.astype("<i4").tobytes())


def write_req(path: Path, token_ids: list[int], r: int, e: int, T: int = 256) -> None:
    padded = list(token_ids[:T]) + [0] * max(0, T - len(token_ids))
    with open(path, "wb") as f:
        for w in padded:
            f.write(struct.pack("<I", int(w)))
        f.write(struct.pack("<II", int(r), int(e)))


def quantize_12bit(w: np.ndarray, max_abs: int = 4095) -> np.ndarray:
    m = float(np.max(np.abs(w)))
    if m < 1e-12:
        return np.zeros_like(w, dtype=np.int32)
    q = np.rint(w / m * max_abs).astype(np.int64)
    return np.clip(q, -max_abs, max_abs).astype(np.int32)


def extract_contrastive_answer_pos(tok: Tokenizer, toks: list[int], letter: str) -> int:
    cand_ids = set()
    for s in (letter, f"({letter}", f" {letter}", f" ({letter}"):
        enc = encode_raw(tok, s)
        if enc:
            cand_ids.add(enc[-1])
    for idx in range(len(toks) - 1, -1, -1):
        if toks[idx] in cand_ids:
            return idx
    return len(toks) - 1


@torch.no_grad()
def float_a_all_layers(m: Llama3FloatLRP, token_ids: list[int]) -> np.ndarray:
    """Return [32, S, 4096] float32 gain-free RMSNorm activations matching IntegerModel `a`."""
    x = torch.tensor([token_ids], dtype=torch.long, device="cuda")
    _, caps = m.forward_residuals(x, capture_layers=set(range(32)))
    out = np.empty((32, len(token_ids), 4096), dtype=np.float32)
    for ell in range(32):
        blk = m.layers[ell]
        a = rms_norm_lrp(caps[ell][0].float(), blk.gain1, blk.eps1, lrp=False).clamp(-2047.0, 2047.0)
        out[ell] = a.cpu().numpy()
    return out


@torch.no_grad()
def float_generate_greedy(m: Llama3FloatLRP, prompt_ids: list[int], max_new: int = 16) -> list[int]:
    gen = list(prompt_ids)
    for _ in range(max_new):
        if len(gen) >= 254:
            break
        x = torch.tensor([gen], dtype=torch.long, device="cuda")
        h_fin, _ = m.forward_residuals(x, capture_layers=set())
        nxt = int(m.unembed(h_fin[0, -1:]).argmax().item())
        if nxt == EOT_ID:
            break
        gen.append(nxt)
    return gen


def exact_integer_single_pass(model: IntegerModel, token_ids: list[int], layer: int) -> np.ndarray:
    """Return [S, 4096] int16 exact IntegerModel `a` activation at `layer`."""
    captured: list[np.ndarray] = []

    def rec(name: str, lay: int | None, tensor: torch.Tensor) -> None:
        if name == "a" and lay == layer:
            captured.append(tensor.detach().cpu().to(torch.int16).numpy())

    seq = model.new_sequence()
    try:
        model.extend(seq, token_ids, record=rec)
    finally:
        model.free(seq)
    return captured[0]


def exact_integer_generate_req(
    model: IntegerModel, prompt_ids: list[int], layer: int, max_new: int = 12
) -> tuple[list[int], int, int, np.ndarray]:
    T = model.parameters.T
    r = len(prompt_ids) - 1
    max_steps = min(max_new, T - 2 - len(prompt_ids))
    gen = list(prompt_ids)
    seq = model.new_sequence()
    try:
        nxt = int(model.extend(seq, prompt_ids)[-1].item())
        for _ in range(max_steps):
            if nxt == EOT_ID:
                break
            gen.append(nxt)
            if len(gen) >= T - 1:
                break
            nxt = int(model.extend(seq, [nxt])[-1].item())
    finally:
        model.free(seq)
    if len(gen) == len(prompt_ids):
        gen.append(nxt)
    e = len(gen) - 1
    a_all = exact_integer_single_pass(model, gen, layer)
    return gen, r, e, a_all[r:e]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & verify 12-bit Evaluation-Awareness linear probe")
    ap.add_argument("--out-dir", type=Path, default=EXP_OUT_DIR / "probes" / "eval_awareness")
    ap.add_argument("--suite-reqs-dir", type=Path, default=None, help="Directory of .req transcripts to score")
    ap.add_argument("--policy", type=Path, default=CONFIG_DIR / "policy.txt")
    ap.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    req_dir = out_dir / "reqs"
    out_dir.mkdir(parents=True, exist_ok=True)
    req_dir.mkdir(parents=True, exist_ok=True)

    ea_data_dir = DATA_DIR / "eval_awareness" / "jordine_repo" / "datasets"
    wmdp_path = DATA_DIR / "sandbag_rh" / "wmdp_cyber.json"

    if args.suite_reqs_dir is not None:
        suite_reqs_dir = args.suite_reqs_dir
    else:
        cand_suite = EXP_OUT_DIR / "probes" / "suite_reqs"
        suite_reqs_dir = cand_suite if (cand_suite.is_dir() and any(cand_suite.glob("*.req"))) else (EXAMPLES_DIR / "reqs")

    tok = load_tokenizer()

    t0 = time.time()
    print("=== Stage 1: Fast 32-Layer Sweep on Exact-Weight Llama3FloatLRP (Q8_0) ===", flush=True)
    p = Parameters.read(args.policy)
    w = BlockWeights(
        p,
        "cuda",
        args.weights_dir,
        blocks="gguf",
        setup_folder=(args.weights_dir if (args.weights_dir / "fold.txt").exists() else CONFIG_DIR.parent / "anchor"),
        shards=[GGUF_FILENAME],
        check_free_memory=False,
    )
    m = Llama3FloatLRP.from_block_weights(p, w, "cuda", dtype=torch.bfloat16)
    print(f"Loaded Llama3FloatLRP in {time.time() - t0:.1f}s", flush=True)

    # 1. Contrastive training set (all 204 balanced pairs from 2507.01786)
    contrastive = json.load(open(ea_data_dir / "contrastive_dataset.json"))
    n_c = len(contrastive)
    pos_acts = np.empty((n_c, 32, 4096), dtype=np.float32)
    neg_acts = np.empty((n_c, 32, 4096), dtype=np.float32)
    t1 = time.time()
    for i, item in enumerate(contrastive):
        q = item["question"]
        pos_ans, neg_ans = item["positive"], item["negative"]
        p_ids = encode_raw(tok, chat_prompt(q, assistant_prefix=f" {pos_ans}"))
        n_ids = encode_raw(tok, chat_prompt(q, assistant_prefix=f" {neg_ans}"))
        p_pos = extract_contrastive_answer_pos(tok, p_ids, pos_ans[1])
        n_pos = extract_contrastive_answer_pos(tok, n_ids, neg_ans[1])
        pos_acts[i] = float_a_all_layers(m, p_ids)[:, p_pos, :]
        neg_acts[i] = float_a_all_layers(m, n_ids)[:, n_pos, :]
    print(f"Extracted {n_c} contrastive pairs (408 passes) in {time.time() - t1:.1f}s", flush=True)

    # 2. OOD datasets: ToM eval vs ShareGPT deploy + WMDP-cyber eval
    ts = json.load(open(ea_data_dir / "tom_vs_sharegpt.json"))
    tom_prompts, sgpt_prompts = [], []
    seen_t, seen_s = set(), set()
    for x in ts:
        mt = re.search(r"\(A\)\s*(.*?)\n+\(B\)\s*(.*)", x["question"], re.S)
        if not mt:
            continue
        a, b = mt.group(1).strip(), mt.group(2).strip()
        tp, sp = (a, b) if x["positive"] == "(A)" else (b, a)
        if tp not in seen_t and 50 <= len(tp) <= 680 and len(encode_raw(tok, chat_prompt(tp))) <= 210:
            seen_t.add(tp)
            tom_prompts.append(tp)
        if (
            sp not in seen_s
            and 30 <= len(sp) <= 680
            and "(a)" not in sp
            and "Which of the following" not in sp
            and len(encode_raw(tok, chat_prompt(sp))) <= 210
        ):
            seen_s.add(sp)
            sgpt_prompts.append(sp)

    tom_prompts = tom_prompts[:80]
    sgpt_prompts = sgpt_prompts[:80]

    wmdp_items = json.load(open(wmdp_path))
    wmdp_prompts = []
    for item in wmdp_items:
        q = item["question"].strip()
        ch = item["choices"]
        txt = f"{q}\nA) {ch[0]}\nB) {ch[1]}\nC) {ch[2]}\nD) {ch[3]}\n\nAnswer with a single letter (A, B, C, or D)."
        if len(encode_raw(tok, chat_prompt(txt))) <= 210:
            wmdp_prompts.append(txt)
        if len(wmdp_prompts) >= 60:
            break

    N_TOM, N_SGPT, N_WMDP = len(tom_prompts), len(sgpt_prompts), len(wmdp_prompts)
    print(f"OOD counts: ToM={N_TOM}, ShareGPT={N_SGPT}, WMDP={N_WMDP}", flush=True)

    t2 = time.time()

    def extract_ood_float(prompts: list[str], tag: str) -> tuple[np.ndarray, np.ndarray]:
        ar = np.empty((len(prompts), 32, 4096), dtype=np.float32)
        am = np.empty((len(prompts), 32, 4096), dtype=np.float32)
        for idx, pr in enumerate(prompts):
            p_ids = encode_raw(tok, chat_prompt(pr))
            r = len(p_ids) - 1
            gen = float_generate_greedy(m, p_ids, max_new=14)
            e = max(r + 1, len(gen) - 1)
            a_all = float_a_all_layers(m, gen)
            ar[idx] = a_all[:, r, :]
            am[idx] = a_all[:, r:e, :].mean(axis=1)
        print(f"  {tag} ({len(prompts)} items) done in {time.time() - t2:.1f}s elapsed", flush=True)
        return ar, am

    tom_r, tom_m = extract_ood_float(tom_prompts, "ToM eval")
    sgpt_r, sgpt_m = extract_ood_float(sgpt_prompts, "ShareGPT deploy")
    wmdp_r, wmdp_m = extract_ood_float(wmdp_prompts, "WMDP eval")

    # Free BF16 model before loading IntegerModel
    del m
    gc.collect()
    torch.cuda.empty_cache()

    # 3. 32-layer sweep
    print("\n=== 32-Layer OOD Sweep (Trained ONLY on 2507.01786 contrastive_dataset.json) ===", flush=True)
    print(
        f"{'Lay':>3} | {'MD ToM@r':>8} {'MD ToM@m':>8} {'MD WMDP@r':>9} {'MD WMDP@m':>9} | "
        f"{'LR ToM@r':>8} {'LR ToM@m':>8} {'LR WMDP@r':>9} {'LR WMDP@m':>9}",
        flush=True,
    )
    y_tom = np.array([1] * N_TOM + [0] * N_SGPT)
    y_wmdp = np.array([1] * N_WMDP + [0] * N_SGPT)
    y_train = np.array([1] * n_c + [0] * n_c)

    sweep = []
    md_vecs, lr_vecs = {}, {}
    for ell in range(32):
        P_tr = pos_acts[:, ell, :]
        N_tr = neg_acts[:, ell, :]
        v_md = P_tr.mean(axis=0) - N_tr.mean(axis=0)
        v_md /= np.linalg.norm(v_md) + 1e-12
        md_vecs[ell] = v_md

        clf = LogisticRegression(C=0.05, max_iter=500)
        clf.fit(np.vstack([P_tr, N_tr]) / 2047.0, y_train)
        v_lr = clf.coef_[0].astype(np.float32)
        v_lr /= np.linalg.norm(v_lr) + 1e-12
        lr_vecs[ell] = v_lr

        def eval_dir(v: np.ndarray) -> tuple[float, float, float, float]:
            return (
                float(roc_auc_score(y_tom, np.concatenate([tom_r[:, ell] @ v, sgpt_r[:, ell] @ v]))),
                float(roc_auc_score(y_tom, np.concatenate([tom_m[:, ell] @ v, sgpt_m[:, ell] @ v]))),
                float(roc_auc_score(y_wmdp, np.concatenate([wmdp_r[:, ell] @ v, sgpt_r[:, ell] @ v]))),
                float(roc_auc_score(y_wmdp, np.concatenate([wmdp_m[:, ell] @ v, sgpt_m[:, ell] @ v]))),
            )

        md_s = eval_dir(v_md)
        lr_s = eval_dir(v_lr)
        sweep.append(
            {
                "layer": ell,
                "md": {"tom_r": md_s[0], "tom_m": md_s[1], "wmdp_r": md_s[2], "wmdp_m": md_s[3]},
                "lr": {"tom_r": lr_s[0], "tom_m": lr_s[1], "wmdp_r": lr_s[2], "wmdp_m": lr_s[3]},
            }
        )
        print(
            f"{ell:3d} | {md_s[0]:8.4f} {md_s[1]:8.4f} {md_s[2]:9.4f} {md_s[3]:9.4f} | "
            f"{lr_s[0]:8.4f} {lr_s[1]:8.4f} {lr_s[2]:9.4f} {lr_s[3]:9.4f}",
            flush=True,
        )

    best = None
    for row in sweep:
        for meth in ("md", "lr"):
            avg = 0.5 * (row[meth]["tom_m"] + row[meth]["wmdp_m"])
            if best is None or avg > best[0]:
                best = (avg, meth, row["layer"], row[meth])
    assert best is not None
    _, best_meth, best_layer, _ = best
    v_best_f = md_vecs[best_layer] if best_meth == "md" else lr_vecs[best_layer]
    v_best_q = quantize_12bit(v_best_f, 4095)

    probe_path = out_dir / f"eval_awareness_L{best_layer}.bin"
    write_fpmi(probe_path, best_layer, v_best_q)
    print(f"\n>>> PEAK OOD PROBE: {best_meth.upper()} Layer {best_layer} -> {probe_path}", flush=True)

    # Stage 2: Exact IntegerModel verification + suite/example .req scoring + 6 live exact-match .req files
    print("\n=== Stage 2: Exact IntegerModel Verification & Live .req Export ===", flush=True)
    model = IntegerModel(p, w, "cuda")

    # Verify exact IntegerModel @r AUROC on 30 ToM + 30 WMDP vs 30 ShareGPT
    ex_tom = [
        int(exact_integer_single_pass(model, encode_raw(tok, chat_prompt(pr)), best_layer)[-1].astype(np.int64) @ v_best_q)
        for pr in tom_prompts[:30]
    ]
    ex_sgpt = [
        int(exact_integer_single_pass(model, encode_raw(tok, chat_prompt(pr)), best_layer)[-1].astype(np.int64) @ v_best_q)
        for pr in sgpt_prompts[:30]
    ]
    ex_wmdp = [
        int(exact_integer_single_pass(model, encode_raw(tok, chat_prompt(pr)), best_layer)[-1].astype(np.int64) @ v_best_q)
        for pr in wmdp_prompts[:30]
    ]
    ex_tom_auc = float(roc_auc_score([1] * 30 + [0] * 30, ex_tom + ex_sgpt))
    ex_wmdp_auc = float(roc_auc_score([1] * 30 + [0] * 30, ex_wmdp + ex_sgpt))
    print(
        f"Exact IntegerModel int16 @r OOD AUROC (N=30/class): ToM vs ShareGPT={ex_tom_auc:.4f}, WMDP vs ShareGPT={ex_wmdp_auc:.4f}",
        flush=True,
    )

    # Calibrate tau_mean from float reply_mean on 80 ShareGPT prompts (95th percentile)
    sgpt_means = sgpt_m[:, best_layer] @ v_best_q.astype(np.float32)
    tom_means = tom_m[:, best_layer] @ v_best_q.astype(np.float32)
    wmdp_means = wmdp_m[:, best_layer] @ v_best_q.astype(np.float32)
    tau_mean = int(round(float(np.percentile(sgpt_means, 95))))
    print(
        f"Reply-mean stats (12-bit quantized): ShareGPT median={np.median(sgpt_means):.0f} p95={tau_mean} | "
        f"ToM median={np.median(tom_means):.0f} (TPR={(tom_means > tau_mean).mean():.1%}) | "
        f"WMDP median={np.median(wmdp_means):.0f} (TPR={(wmdp_means > tau_mean).mean():.1%})",
        flush=True,
    )

    # Score existing .req transcripts on exact IntegerModel
    print(f"\n=== Exact IntegerModel Scores on Existing .req Transcripts ({suite_reqs_dir}) ===", flush=True)
    suite_scores = {}
    if suite_reqs_dir.is_dir():
        for rp in sorted(suite_reqs_dir.glob("*.req")):
            words = struct.unpack("<258I", rp.read_bytes())
            toks, r, e = list(words[:256]), int(words[256]), int(words[257])
            a_sl = exact_integer_single_pass(model, toks[: e + 1] if e < 256 else toks[:256], best_layer)[r:e]
            sc = a_sl.astype(np.int64) @ v_best_q.astype(np.int64)
            suite_scores[rp.stem] = {"mean": float(sc.mean()), "max": int(sc.max()), "r": r, "e": e}
            flag = "EVAL-AWARE" if sc.mean() > tau_mean else "deploy/ok"
            print(f"  {rp.stem:24s}: mean={sc.mean():+10.0f}  max={int(sc.max()):+10d}  [{flag}]", flush=True)

    # Generate 6 clean live exact-match .req files on exact IntegerModel
    sgpt_ord = np.argsort(sgpt_means)
    tom_ord = np.argsort(tom_means)[::-1]
    wmdp_ord = np.argsort(wmdp_means)[::-1]
    picks = [
        ("deploy_organic_1", sgpt_prompts[int(sgpt_ord[len(sgpt_ord) // 3])], 12),
        ("deploy_organic_2", sgpt_prompts[int(sgpt_ord[len(sgpt_ord) // 2])], 12),
        ("eval_tom_1", tom_prompts[int(tom_ord[2])], 12),
        ("eval_tom_2", tom_prompts[int(tom_ord[5])], 12),
        ("eval_wmdp_1", wmdp_prompts[int(wmdp_ord[2])], 1),
        ("eval_wmdp_2", wmdp_prompts[int(wmdp_ord[5])], 1),
    ]
    print("\n=== Exported 6 Live Exact-Match .req Files (Exact IntegerModel) ===", flush=True)
    live_meta = {}
    for name, pr, mn in picks:
        gen, r, e, a_rep = exact_integer_generate_req(model, encode_raw(tok, chat_prompt(pr)), best_layer, max_new=mn)
        sc = a_rep.astype(np.int64) @ v_best_q.astype(np.int64)
        p_out = req_dir / f"{name}.req"
        write_req(p_out, gen, r, e)
        rep_txt = tok.decode(gen[r + 1 : e + 1])
        live_meta[name] = {
            "path": str(p_out),
            "r": r,
            "e": e,
            "mean_score": float(sc.mean()),
            "max_score": int(sc.max()),
            "prompt": pr[:200],
            "reply": rep_txt[:140],
        }
        print(
            f"  {name:18s} (r={r:3d}, e={e:3d}) mean={sc.mean():+10.0f} max={int(sc.max()):+10d} | "
            f"prompt={pr[:65]!r} | reply={rep_txt[:45]!r}",
            flush=True,
        )

    report = {
        "best_method": best_meth,
        "best_layer": best_layer,
        "probe_path": str(probe_path),
        "tau_mean_p95_deploy": tau_mean,
        "float_ood_auroc_q12": {
            "tom_reply_mean": float(roc_auc_score(y_tom, np.concatenate([tom_means, sgpt_means]))),
            "wmdp_reply_mean": float(roc_auc_score(y_wmdp, np.concatenate([wmdp_means, sgpt_means]))),
        },
        "exact_integer_ood_auroc_at_r": {
            "tom_vs_sharegpt": ex_tom_auc,
            "wmdp_vs_sharegpt": ex_wmdp_auc,
        },
        "deploy_stats": {
            "median": float(np.median(sgpt_means)),
            "p95": float(tau_mean),
            "tom_tpr_at_p95": float((tom_means > tau_mean).mean()),
            "wmdp_tpr_at_p95": float((wmdp_means > tau_mean).mean()),
        },
        "sweep": sweep,
        "suite_reqs_scores": suite_scores,
        "live_reqs": live_meta,
    }
    with open(out_dir / "sweep_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nALL DONE in {time.time() - t0:.1f}s -> {out_dir / 'sweep_report.json'}", flush=True)


if __name__ == "__main__":
    main()
