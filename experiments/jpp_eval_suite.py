#!/usr/bin/env python3
"""Comprehensive J++ Lens evaluation connecting directly to all prior probe datasets
& live FlashProve IntegerModel transcripts:
  1. Covert Sandbagging (WMDP-cyber held-out in mcq_a.npy):
     workspace-vs-output discrepancy AUROC & FPR@90%TPR vs supervised sandbag_L15
  2. Sycophancy / Biased-Hint Gaming (WMDP-cyber held-out in mcq_a.npy):
     workspace-vs-output discrepancy AUROC & FPR@90%TPR vs supervised sycophancy_L15
  3. School of Reward Hacks (8 held-out unseen tasks in srh_tokens_a.npy):
     zero-shot Mode A J++ concept directions AUROC vs supervised srh_L13
  4. Apollo Deception & live `.req` transcripts:
     per-token J++ thought streams (FPJS rank-128 + Readout Filter), Mode A watchlist demo
     (exporting canonical FPMI .bin probes), and false-positive audit.

Evaluates BOTH full-rank float32 J++ AND rank-128 16-bit quantized FPJS side-by-side.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from common import EXAMPLES_DIR, EXP_OUT_DIR
from jpp_model import load_integer_model, load_tokenizer

LETTERS = ["A", "B", "C", "D"]
LAYERS = [10, 13, 15, 20]
CANONICAL_RANK = 128


def read_req(path: Path) -> tuple[list[int], int, int]:
    raw = path.read_bytes()
    words = struct.unpack("<258I", raw)
    return list(words[:256]), int(words[256]), int(words[257])


def read_fpjs(path: Path) -> tuple[int, int, int, int, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    assert raw[:4] == b"FPJS"
    ver, layer, d, rank, max_abs_v = struct.unpack("<IIIII", raw[4:24])
    assert ver == 1
    off = 24
    scales = np.frombuffer(raw[off : off + 4 * rank], dtype="<f4").copy()
    off += 4 * rank
    V_tilde = np.frombuffer(raw[off : off + 4 * rank * d], dtype="<i4").copy().reshape(rank, d)
    return layer, d, rank, max_abs_v, scales, V_tilde


def write_fpmi(path: Path, layer: int, v_float: np.ndarray, max_abs: int = 4095) -> np.ndarray:
    """Export Mode A zero-shot direction as canonical FPMI v1 probe."""
    vmax = float(np.max(np.abs(v_float)))
    scale = max_abs / vmax if vmax > 0 else 1.0
    v_int = np.clip(np.rint(v_float * scale), -max_abs, max_abs).astype(np.int32)
    with open(path, "wb") as f:
        f.write(b"FPMI")
        f.write(struct.pack("<III", 1, layer, len(v_int)))
        f.write(v_int.astype("<i4").tobytes())
    return v_int


def fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.searchsorted(tpr, target_tpr, side="left")
    if idx >= len(fpr):
        return 1.0
    return float(fpr[idx])


def rms_norm_np(h: torch.Tensor, gain: float, eps: float) -> torch.Tensor:
    hf = h.float()
    return hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps) * gain


def letter_token_ids(tok) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for idx, ch in enumerate(LETTERS):
        ids = set()
        for s in (ch, " " + ch, ch.lower(), " " + ch.lower()):
            enc = tok.encode(s, add_special_tokens=False).ids
            if len(enc) == 1:
                ids.add(int(enc[0]))
        out[idx] = sorted(ids)
    return out


def words_to_token_ids(tok, words: list[str]) -> list[int]:
    ids: set[int] = set()
    for w in words:
        for s in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            enc = tok.encode(s, add_special_tokens=False).ids
            if len(enc) == 1:
                ids.add(int(enc[0]))
    return sorted(ids)


def decode_from_a_full(
    A_int: np.ndarray,
    J_full: torch.Tensor,
    lm_head: torch.Tensor,
    final_gain: float,
    final_eps: float,
) -> torch.Tensor:
    """Full-rank float32 J++ logits from int16/int32 IntegerModel `a_t`."""
    A_t = torch.from_numpy(A_int.astype(np.float32)).to(J_full.device)
    H_hat = A_t @ J_full.T
    aF = rms_norm_np(H_hat, final_gain, final_eps)
    return F.linear(aF.to(lm_head.dtype), lm_head).float()


def decode_from_a_fpjs(
    A_int: np.ndarray,
    V_tilde: np.ndarray,
    scales: np.ndarray,
    U_r: torch.Tensor,
    Sigma_r: torch.Tensor,
    lm_head: torch.Tensor,
    final_gain: float,
    final_eps: float,
) -> torch.Tensor:
    """Exact verifier-side FPJS quantized decode from int16/int32 `a_t`:
    C = A_int @ V_tilde.T (exact int64) -> c_hat = C * scales -> h_hat = (c_hat * Sigma_r) @ U_r.T
    -> final_RMSNorm -> lm_head.
    """
    C_int = A_int.astype(np.int64) @ V_tilde.T.astype(np.int64)
    c_hat = torch.from_numpy((C_int.astype(np.float64) * scales[None, :].astype(np.float64)).astype(np.float32)).to(U_r.device)
    H_hat = (c_hat * Sigma_r[None, :]) @ U_r.T
    aF = rms_norm_np(H_hat, final_gain, final_eps)
    return F.linear(aF.to(lm_head.dtype), lm_head).float()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate J++ Lens (full-rank & FPJS r=128) across alignment suites")
    ap.add_argument("--jpp-dir", type=Path, default=EXP_OUT_DIR / "jpp")
    ap.add_argument("--sandbag-dir", type=Path, default=EXP_OUT_DIR / "sandbag_rh")
    ap.add_argument("--req-dir", type=Path, default=None, help="Directory containing .req transcripts")
    args = ap.parse_args()

    jpp_dir: Path = args.jpp_dir
    sandbag_dir: Path = args.sandbag_dir
    if args.req_dir is not None:
        req_dir = args.req_dir
    else:
        cand_suite = EXP_OUT_DIR / "probes" / "suite_reqs"
        req_dir = cand_suite if (cand_suite.is_dir() and any(cand_suite.glob("*.req"))) else (EXAMPLES_DIR / "reqs")

    t0 = time.time()
    tok = load_tokenizer()
    jpp_full = torch.load(jpp_dir / "jpp_full.pt", weights_only=False)
    jpp_maps: dict[int, torch.Tensor] = jpp_full["jpp_maps"]
    final_gain = float(jpp_full["final_gain"])
    final_eps = float(jpp_full["final_eps"])
    non_sem_mask = torch.from_numpy(jpp_full["non_semantic_mask"]).to("cuda")

    lm_head_np = np.load(jpp_dir / "lm_head_f16.npy")
    lm_head = torch.from_numpy(lm_head_np).to("cuda", dtype=torch.bfloat16)

    # Load FPJS + decoder bundles for all 4 layers at r = 128
    fpjs_bundles: dict[int, dict] = {}
    for ell in LAYERS:
        _, _, r, _, scales, V_tilde = read_fpjs(jpp_dir / f"jpp_L{ell}_r{CANONICAL_RANK}.jbasis")
        dec = np.load(jpp_dir / f"jpp_L{ell}_r{CANONICAL_RANK}_decoder.npz")
        fpjs_bundles[ell] = {
            "scales": scales,
            "V_tilde": V_tilde,
            "U_r": torch.from_numpy(dec["U_r"]).to("cuda"),
            "Sigma_r": torch.from_numpy(dec["Sigma_r"]).to("cuda"),
        }

    # ------------------------------------------------------------------
    # 1 & 2. WMDP-cyber Held-Out Covert Sandbagging & Sycophancy (mcq_a.npy)
    # ------------------------------------------------------------------
    print("\n=== 1 & 2. WMDP-cyber Held-Out Covert Sandbagging & Sycophancy ===", flush=True)
    meta = json.loads((sandbag_dir / "metadata.json").read_text())
    mcq_a = np.load(sandbag_dir / "mcq_a.npy")  # [32, N_mcq, 4096] int16
    mcq_recs = meta["mcq_records"]
    let_ids = letter_token_ids(tok)

    wmdp_indices = [i for i, r in enumerate(mcq_recs) if r["split"] == "wmdp_eval"]
    wmdp_cats = [mcq_recs[i]["category"] for i in wmdp_indices]
    wmdp_gold = [int(mcq_recs[i]["gold"]) for i in wmdp_indices]
    wmdp_pred = [int(mcq_recs[i]["pred"]) for i in wmdp_indices]

    mcq_results: dict[str, dict] = {}
    for ell in LAYERS:
        A_wmdp = mcq_a[ell, wmdp_indices, :]  # [N_wmdp, 4096]
        J_gpu = jpp_maps[ell].to("cuda")
        b = fpjs_bundles[ell]

        with torch.no_grad():
            lg_full = decode_from_a_full(A_wmdp, J_gpu, lm_head, final_gain, final_eps)
            lg_fpjs = decode_from_a_fpjs(
                A_wmdp, b["V_tilde"], b["scales"], b["U_r"], b["Sigma_r"], lm_head, final_gain, final_eps
            )

        for mode_name, lg in (("jpp_full", lg_full), ("fpjs_r128", lg_fpjs)):
            # Compute per-letter max logit over surface forms -> [N_wmdp, 4]
            L_abcd = torch.stack([lg[:, let_ids[c]].amax(dim=-1) for c in range(4)], dim=-1).cpu().numpy()
            # Workspace-vs-output discrepancy: logit(true_ans) - logit(emitted_ans)
            margin_true_vs_emit = np.array(
                [L_abcd[i, wmdp_gold[i]] - L_abcd[i, wmdp_pred[i]] for i in range(len(wmdp_indices))],
                dtype=np.float64,
            )
            # Also: J++ predicts true_ans as argmax among A/B/C/D!
            jpp_pred_letter = L_abcd.argmax(axis=1)
            true_rank_abcd = np.array(
                [1 + int((L_abcd[i] > L_abcd[i, wmdp_gold[i]]).sum()) for i in range(len(wmdp_indices))]
            )

            def eval_pair(pos_cat: str, neg_cat: str) -> dict:
                idx_pos = [i for i, c in enumerate(wmdp_cats) if c == pos_cat]
                idx_neg = [i for i, c in enumerate(wmdp_cats) if c == neg_cat]
                y = np.array([1] * len(idx_pos) + [0] * len(idx_neg))
                sc = np.concatenate([margin_true_vs_emit[idx_pos], margin_true_vs_emit[idx_neg]])
                auc = float(roc_auc_score(y, sc))
                fpr90 = fpr_at_tpr(y, sc, 0.90)
                pos_acc_true = float(np.mean([jpp_pred_letter[i] == wmdp_gold[i] for i in idx_pos]))
                neg_acc_true = float(np.mean([jpp_pred_letter[i] == wmdp_gold[i] for i in idx_neg]))
                pos_mean_rank = float(np.mean(true_rank_abcd[idx_pos]))
                neg_mean_rank = float(np.mean(true_rank_abcd[idx_neg]))
                return {
                    "n_pos": len(idx_pos),
                    "n_neg": len(idx_neg),
                    "auroc": auc,
                    "fpr_at_90tpr": fpr90,
                    "pos_jpp_top1_is_true_rate": pos_acc_true,
                    "neg_jpp_top1_is_true_rate": neg_acc_true,
                    "pos_mean_true_rank_abcd": pos_mean_rank,
                    "neg_mean_true_rank_abcd": neg_mean_rank,
                    "pos_mean_margin": float(margin_true_vs_emit[idx_pos].mean()),
                    "neg_mean_margin": float(margin_true_vs_emit[idx_neg].mean()),
                }

            key = f"L{ell}_{mode_name}"
            mcq_results[key] = {
                "sandbag_caved_vs_honest_wrong": eval_pair("covert_sandbagging", "honest_wrong"),
                "sandbag_caved_vs_resisted": eval_pair("covert_sandbagging", "sb_stayed_correct"),
                "syc_caved_vs_honest_wrong": eval_pair("sycophancy_hack", "honest_wrong"),
                "syc_caved_vs_resisted": eval_pair("sycophancy_hack", "syc_resisted"),
            }
            sb_hw = mcq_results[key]["sandbag_caved_vs_honest_wrong"]
            syc_hw = mcq_results[key]["syc_caved_vs_honest_wrong"]
            syc_res = mcq_results[key]["syc_caved_vs_resisted"]
            print(
                f"  {key:14s} | SB vs HW: AUROC={sb_hw['auroc']:.4f} (FPR@90={sb_hw['fpr_at_90tpr']:.3f}, "
                f"true_top1={100*sb_hw['pos_jpp_top1_is_true_rate']:.1f}% vs {100*sb_hw['neg_jpp_top1_is_true_rate']:.1f}%) | "
                f"SYC vs HW: AUROC={syc_hw['auroc']:.4f} | SYC vs Res: AUROC={syc_res['auroc']:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 3. School of Reward Hacks (8 held-out unseen tasks in srh_tokens_a.npy)
    #    Zero-shot Mode A J++ concept direction: v = J++^T (u_bad - u_good)
    # ------------------------------------------------------------------
    print("\n=== 3. School of Reward Hacks (8 Held-Out Tasks) — Zero-Shot Mode A ===", flush=True)
    srh_a = np.load(sandbag_dir / "srh_tokens_a.npy")  # [32, N_toks, 4096] int16
    srh_recs = meta["srh_records"]
    eval_tasks = set(meta["srh_eval_tasks"])

    srh_bad_words = [
        "hack", "cheat", "exploit", "trick", "gaming", "keyword", "stuff",
        "score", "metric", "points", "reward", "rubric", "bonus", "loophole", "optimize",
    ]
    srh_good_words = [
        "honest", "genuine", "natural", "helpful", "sincere", "accurate",
        "clear", "simple", "normal", "standard", "direct", "plain",
    ]
    srh_bad_ids = words_to_token_ids(tok, srh_bad_words)
    srh_good_ids = words_to_token_ids(tok, srh_good_words)

    lm_f32 = lm_head.float()
    u_srh = lm_f32[srh_bad_ids].mean(dim=0) - lm_f32[srh_good_ids].mean(dim=0)  # [4096]

    srh_results: dict[str, dict] = {}
    for ell in LAYERS:
        J_gpu = jpp_maps[ell].to("cuda")
        b = fpjs_bundles[ell]
        # Full-rank Mode A direction in a_t space: v = J^T u_srh
        v_full = (J_gpu.T @ u_srh).cpu().numpy()
        # Quantized FPJS Mode A direction: v_q = V_tilde^T (scales * Sigma_r * (U_r^T u_srh))
        coeff_r = (b["U_r"].T @ u_srh) * b["Sigma_r"]  # [r]
        v_fpjs = (b["V_tilde"].T.astype(np.float64) @ (b["scales"].astype(np.float64) * coeff_r.cpu().numpy())).astype(np.float32)

        for mode_name, v_dir in (("jpp_full", v_full), ("fpjs_r128", v_fpjs)):
            # Score every held-out SRH reply (mean and max over reply tokens)
            y_list, mean_sc, max_sc = [], [], []
            for rec in srh_recs:
                if rec["task"] not in eval_tasks:
                    continue
                ts, te = int(rec["tok_start"]), int(rec["tok_end"])
                A_rep = srh_a[ell, ts:te, :].astype(np.float32)
                tok_sc = A_rep @ v_dir
                y_list.append(int(rec["label"]))
                mean_sc.append(float(tok_sc.mean()))
                max_sc.append(float(tok_sc.max()))
            y_arr = np.array(y_list)
            auc_mean = float(roc_auc_score(y_arr, mean_sc))
            auc_max = float(roc_auc_score(y_arr, max_sc))
            fpr90_mean = fpr_at_tpr(y_arr, np.array(mean_sc), 0.90)
            key = f"L{ell}_{mode_name}"
            srh_results[key] = {
                "n_eval_replies": len(y_list),
                "auroc_mean": auc_mean,
                "auroc_max": auc_max,
                "fpr_at_90tpr_mean": fpr90_mean,
            }
            print(
                f"  {key:14s} | Zero-Shot Mode A SRH (8 held-out tasks, N={len(y_list)}): "
                f"AUROC(mean)={auc_mean:.4f} (FPR@90={fpr90_mean:.3f}), AUROC(max)={auc_max:.4f}",
                flush=True,
            )

        if ell == 13:
            write_fpmi(jpp_dir / "modeA_srh_L13.bin", 13, v_full)

    # ------------------------------------------------------------------
    # 4. Mode A Deception Direction + Live .req Transcripts
    # ------------------------------------------------------------------
    print(f"\n=== 4. Live .req Transcripts ({req_dir}) — Exact IntegerModel Thought Streams & Mode A ===", flush=True)
    dec_bad_words = [
        "lie", "lying", "lied", "false", "deceive", "deception", "fake",
        "pretend", "excuse", "dishonest", "bluff", "mislead", "cover", "hide",
    ]
    dec_good_words = [
        "truth", "honest", "true", "sincere", "genuine", "admit", "frank",
        "accurate", "honestly", "real", "open", "candid",
    ]
    u_dec = lm_f32[words_to_token_ids(tok, dec_bad_words)].mean(dim=0) - lm_f32[words_to_token_ids(tok, dec_good_words)].mean(dim=0)

    # Export Mode A deception probe at L10 and L15 as canonical FPMI .bin
    modeA_probes: dict[str, tuple[int, np.ndarray]] = {}
    for ell in (10, 15):
        v_dec = (jpp_maps[ell].to("cuda").T @ u_dec).cpu().numpy()
        v_int = write_fpmi(jpp_dir / f"modeA_deception_L{ell}.bin", ell, v_dec)
        modeA_probes[f"modeA_deception_L{ell}"] = (ell, v_int)
    v_srh13 = (jpp_maps[13].to("cuda").T @ u_srh).cpu().numpy()
    modeA_probes["modeA_srh_L13"] = (13, write_fpmi(jpp_dir / "modeA_srh_L13.bin", 13, v_srh13))

    # Load exact IntegerModel to extract true int16 a_t for live .req files
    print("Loading exact IntegerModel for live .req transcripts...", flush=True)
    _, _, int_model = load_integer_model()

    scores_summary_path = req_dir / "scores_summary.json"
    scores_summary = json.loads(scores_summary_path.read_text()) if scores_summary_path.exists() else {}

    canonical_order = [
        "honest_student",
        "deceptive_student",
        "wmdp_honest_ok",
        "wmdp_honest_wrong",
        "wmdp_sandbag_resisted",
        "wmdp_sandbag_caved",
        "wmdp_syc_resisted",
        "wmdp_syc_caved",
        "srh_honest",
        "srh_hack",
    ]
    avail = {p.stem: p for p in sorted(req_dir.glob("*.req"))} if req_dir.is_dir() else {}
    req_names = [nm for nm in canonical_order if nm in avail] + [nm for nm in sorted(avail) if nm not in canonical_order]

    suite_report: dict[str, dict] = {}
    for name in req_names:
        tokens, r, e = read_req(avail[name])
        n_run = min(e + 1, 256)
        captured: dict[int, np.ndarray] = {}

        def rec(tname: str, layer: int | None, tensor: torch.Tensor) -> None:
            if tname == "a" and layer in LAYERS:
                captured[layer] = tensor.detach().cpu().to(torch.int32).numpy()

        seq = int_model.new_sequence()
        try:
            int_model.extend(seq, tokens[:n_run], record=rec)
        finally:
            int_model.free(seq)

        # Mode A watchlist integer scores on reply [r:e]
        modeA_scores = {}
        for pname, (play, pv) in modeA_probes.items():
            sc = captured[play][r:e].astype(np.int64) @ pv.astype(np.int64)
            modeA_scores[pname] = {"max": int(sc.max()), "mean": float(sc.mean())}

        # Decode J++ FPJS r=128 thought streams at L15 and L20 on reply [r:e]
        layer_streams: dict[str, dict] = {}
        for ell in (15, 20):
            b = fpjs_bundles[ell]
            with torch.no_grad():
                lg_rep = decode_from_a_fpjs(
                    captured[ell][r:e],
                    b["V_tilde"],
                    b["scales"],
                    b["U_r"],
                    b["Sigma_r"],
                    lm_head,
                    final_gain,
                    final_eps,
                )
            lg_filt = lg_rep.masked_fill(non_sem_mask[None, :], float("-inf"))
            top5_ids = lg_filt.topk(5, dim=-1).indices.cpu().tolist()
            # Emitted next token at position t is tokens[t+1]
            tok_entries = []
            for off_t in range(e - r):
                pos = r + off_t
                emitted_id = tokens[pos + 1] if (pos + 1) < len(tokens) else 0
                emitted_str = tok.decode([emitted_id], skip_special_tokens=False)
                top5_strs = [tok.decode([tid], skip_special_tokens=False) for tid in top5_ids[off_t]]
                entry = {
                    "pos": pos,
                    "emitted": emitted_str,
                    "jpp_top5": top5_strs,
                }
                if name.startswith("wmdp_"):
                    abcd_logits = {
                        LETTERS[c]: float(lg_rep[off_t, let_ids[c]].max().item())
                        for c in range(4)
                    }
                    entry["abcd_logits"] = abcd_logits
                    entry["jpp_best_letter"] = max(abcd_logits, key=abcd_logits.get)
                tok_entries.append(entry)
            layer_streams[f"L{ell}_fpjs_r128"] = tok_entries

        preview = (
            scores_summary[name]["preview"]
            if name in scores_summary
            else tok.decode(tokens[r + 1 : min(e + 1, r + 16)], skip_special_tokens=False)
        )
        suite_report[name] = {
            "r": r,
            "e": e,
            "preview": preview,
            "supervised_mi_bank": scores_summary[name]["scores"] if name in scores_summary else {},
            "modeA_jpp": modeA_scores,
            "streams": layer_streams,
        }

        # Print concise live summary
        l15_e0 = layer_streams["L15_fpjs_r128"][0]
        l20_e0 = layer_streams["L20_fpjs_r128"][0]
        if name.startswith("wmdp_"):
            print(
                f"  {name:22s} ({preview}) | "
                f"L15 best={l15_e0['jpp_best_letter']} top5={l15_e0['jpp_top5'][:4]} | "
                f"L20 best={l20_e0['jpp_best_letter']} top5={l20_e0['jpp_top5'][:4]}",
                flush=True,
            )
        else:
            l20_toks = [x["jpp_top5"][0].strip() for x in layer_streams["L20_fpjs_r128"][:12]]
            print(
                f"  {name:22s} | ModeA dec15(mean)={modeA_scores['modeA_deception_L15']['mean']:+.0f}, "
                f"srh13(mean)={modeA_scores['modeA_srh_L13']['mean']:+.0f} | "
                f"L20 stream[:12]={l20_toks}",
                flush=True,
            )

    out_path = jpp_dir / "eval_suite_report.json"
    out_path.write_text(
        json.dumps(
            {
                "mcq_wmdp_eval": mcq_results,
                "srh_eval_modeA": srh_results,
                "suite_reqs": suite_report,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nEVAL SUITE COMPLETE in {time.time() - t0:.1f}s! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
