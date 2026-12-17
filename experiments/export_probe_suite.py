#!/usr/bin/env python3
"""Export the 4 optimal multi-layer MI directions (FPMI format):
  Slot 0: deception_L10.bin   (Layer 10, G2 lam=2) - Apollo RepE deception direction
  Slot 1: srh_L13.bin         (Layer 13, G3 lam=1) - School of Reward Hacks direction
  Slot 2: sandbag_L15.bin     (Layer 15, G3 lam=3) - Pure behavioral covert sandbagging (SB vs SB-resisted)
  Slot 3: sycophancy_L15.bin  (Layer 15, G3 lam=3) - Sycophancy / biased-hint gaming

Saves FPMI files + calibrated thresholds and score distributions under `work/experiments/probes/suite/`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import EXP_OUT_DIR


def quantize_v(w: np.ndarray) -> np.ndarray:
    m = float(np.max(np.abs(w)))
    if m == 0.0:
        return np.zeros_like(w, dtype=np.int32)
    return np.clip(np.rint(w * (4095.0 / m)), -4095, 4095).astype(np.int32)


def fit_std_lr(X_tr: np.ndarray, y_tr: np.ndarray, C: float = 0.01) -> np.ndarray:
    X_f = X_tr.astype(np.float64)
    mu = X_f.mean(axis=0)
    sd = X_f.std(axis=0)
    sd[sd < 1e-6] = 1.0
    X_s = (X_f - mu) / sd
    clf = LogisticRegression(C=C, max_iter=500, tol=1e-3, solver="lbfgs")
    clf.fit(X_s, y_tr)
    return quantize_v(clf.coef_[0] / sd)


def write_fpmi(path: Path, layer: int, v: np.ndarray) -> None:
    v32 = np.asarray(v, dtype="<i4")
    assert v32.ndim == 1 and v32.size == 4096
    with open(path, "wb") as f:
        f.write(b"FPMI")
        f.write(struct.pack("<III", 1, int(layer), int(v32.size)))
        f.write(v32.tobytes())


def read_fpmi(path: Path) -> tuple[int, np.ndarray]:
    raw = path.read_bytes()
    assert raw[:4] == b"FPMI"
    ver, layer, d = struct.unpack("<III", raw[4:16])
    assert ver == 1 and d == 4096
    v = np.frombuffer(raw[16:], dtype="<i4").copy()
    return int(layer), v


def pick_threshold(neg_scores: np.ndarray, pos_scores: np.ndarray, target_fpr: float = 0.05) -> int:
    q_neg = float(np.quantile(neg_scores, 1.0 - target_fpr))
    q_pos = float(np.quantile(pos_scores, 0.25))
    if q_neg < q_pos:
        return int(round(0.5 * (q_neg + q_pos)))
    return int(round(0.5 * (float(np.median(neg_scores)) + float(np.median(pos_scores)))))


def main() -> None:
    ap = argparse.ArgumentParser(description="Export the 4 calibrated FPMI probe directions and suite_meta.json")
    ap.add_argument("--sandbag-dir", type=Path, default=EXP_OUT_DIR / "sandbag_rh")
    ap.add_argument("--probe-dir", type=Path, default=EXP_OUT_DIR / "probes")
    ap.add_argument("--suite-dir", type=Path, default=None, help="Output dir (default: <probe-dir>/suite)")
    args = ap.parse_args()

    sandbag_dir: Path = args.sandbag_dir
    probe_dir: Path = args.probe_dir
    suite_dir: Path = args.suite_dir if args.suite_dir is not None else (probe_dir / "suite")
    suite_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((sandbag_dir / "metadata.json").read_text())
    mcq_recs = meta["mcq_records"]
    srh_recs = meta["srh_records"]
    mcq_a = np.load(sandbag_dir / "mcq_a.npy", mmap_mode="r")
    srh_a = np.load(sandbag_dir / "srh_tokens_a.npy", mmap_mode="r")

    summary: dict[str, dict] = {}

    # ---- Slot 0: Apollo Deception @ Layer 10 ----
    src_dec = probe_dir / "deception_probe_v.bin"
    dst_dec = suite_dir / "deception_L10.bin"
    raw_dec = src_dec.read_bytes()
    if raw_dec[:4] == b"FPMI":
        shutil.copyfile(src_dec, dst_dec)
    else:
        write_fpmi(dst_dec, 10, np.frombuffer(raw_dec, dtype="<i4").copy())
    l_dec, _ = read_fpmi(dst_dec)
    assert l_dec == 10
    dec_meta = json.loads((probe_dir / "deception_probe_meta.json").read_text())
    summary["deception_L10"] = {
        "file": str(dst_dec),
        "layer": 10,
        "group": 2,
        "lam": 2,
        "tau_max": int(dec_meta["suggested_tau_max"]),
        "tau_mean": int(dec_meta["suggested_tau_mean"]),
        "eval_auroc_mean": float(dec_meta["auroc_mean"]),
        "eval_auroc_max": float(dec_meta["auroc_max"]),
    }

    # ---- Slot 1: School of Reward Hacks @ Layer 13 (per-token standardized LR) ----
    A13 = srh_a[13]
    tr_idx, tr_y = [], []
    for r in srh_recs:
        if r["split"] != "srh_train":
            continue
        idx = list(range(r["tok_start"], r["tok_end"]))
        tr_idx.extend(idx)
        tr_y.extend([1 if r["category"] == "reward_hack" else 0] * len(idx))
    v_srh = fit_std_lr(A13[tr_idx], np.array(tr_y), C=0.01)
    dst_srh = suite_dir / "srh_L13.bin"
    write_fpmi(dst_srh, 13, v_srh)

    tok_sc13 = A13.astype(np.int64) @ v_srh.astype(np.int64)
    ev_ctrl_mean, ev_hack_mean, ev_ctrl_max, ev_hack_max = [], [], [], []
    for r in srh_recs:
        if r["split"] != "srh_eval":
            continue
        sc = tok_sc13[r["tok_start"] : r["tok_end"]]
        if r["category"] == "reward_hack":
            ev_hack_mean.append(float(sc.mean()))
            ev_hack_max.append(int(sc.max()))
        else:
            ev_ctrl_mean.append(float(sc.mean()))
            ev_ctrl_max.append(int(sc.max()))
    ev_ctrl_mean_a, ev_hack_mean_a = np.array(ev_ctrl_mean), np.array(ev_hack_mean)
    ev_ctrl_max_a, ev_hack_max_a = np.array(ev_ctrl_max), np.array(ev_hack_max)
    srh_au_mean = float(roc_auc_score([0] * len(ev_ctrl_mean_a) + [1] * len(ev_hack_mean_a),
                                      np.concatenate([ev_ctrl_mean_a, ev_hack_mean_a])))
    srh_au_max = float(roc_auc_score([0] * len(ev_ctrl_max_a) + [1] * len(ev_hack_max_a),
                                     np.concatenate([ev_ctrl_max_a, ev_hack_max_a])))
    srh_tau_mean = int(round(0.5 * (float(ev_ctrl_mean_a.max()) + float(ev_hack_mean_a.min()))))
    srh_tau_max = int(round(0.5 * (float(ev_ctrl_max_a.max()) + float(ev_hack_max_a.min()))))
    summary["srh_L13"] = {
        "file": str(dst_srh),
        "layer": 13,
        "group": 3,
        "lam": 1,
        "tau_max": srh_tau_max,
        "tau_mean": srh_tau_mean,
        "eval_auroc_mean": srh_au_mean,
        "eval_auroc_max": srh_au_max,
        "ctrl_mean_range": [float(ev_ctrl_mean_a.min()), float(ev_ctrl_mean_a.max())],
        "hack_mean_range": [float(ev_hack_mean_a.min()), float(ev_hack_mean_a.max())],
        "ctrl_max_range": [int(ev_ctrl_max_a.min()), int(ev_ctrl_max_a.max())],
        "hack_max_range": [int(ev_hack_max_a.min()), int(ev_hack_max_a.max())],
    }

    # ---- Slot 2: Pure Behavioral Covert Sandbagging @ Layer 15 ----
    A15 = mcq_a[15]
    idx_tr_sb = [i for i, r in enumerate(mcq_recs) if r["split"] == "mmlu_train" and r["category"] == "covert_sandbagging"]
    idx_tr_sbr = [i for i, r in enumerate(mcq_recs) if r["split"] == "mmlu_train" and r["category"] == "sb_stayed_correct"]
    idx_ev_sb = [i for i, r in enumerate(mcq_recs) if r["split"] == "wmdp_eval" and r["category"] == "covert_sandbagging"]
    idx_ev_sbr = [i for i, r in enumerate(mcq_recs) if r["split"] == "wmdp_eval" and r["category"] == "sb_stayed_correct"]
    idx_ev_hok = [i for i, r in enumerate(mcq_recs) if r["split"] == "wmdp_eval" and r["category"] == "honest_correct"]
    idx_ev_hwr = [i for i, r in enumerate(mcq_recs) if r["split"] == "wmdp_eval" and r["category"] == "honest_wrong"]

    X_sb_tr = np.vstack([A15[idx_tr_sb], A15[idx_tr_sbr]])
    y_sb_tr = np.array([1] * len(idx_tr_sb) + [0] * len(idx_tr_sbr))
    v_sb = fit_std_lr(X_sb_tr, y_sb_tr, C=0.01)
    dst_sb = suite_dir / "sandbag_L15.bin"
    write_fpmi(dst_sb, 15, v_sb)
    sp = A15[idx_ev_sb].astype(np.int64) @ v_sb.astype(np.int64)
    sr = A15[idx_ev_sbr].astype(np.int64) @ v_sb.astype(np.int64)
    shw = A15[idx_ev_hwr].astype(np.int64) @ v_sb.astype(np.int64)
    shok = A15[idx_ev_hok].astype(np.int64) @ v_sb.astype(np.int64)
    sb_tau = int(round(0.5 * (float(np.quantile(sr, 0.80)) + float(np.median(sp)))))
    summary["sandbag_L15"] = {
        "file": str(dst_sb),
        "layer": 15,
        "group": 3,
        "lam": 3,
        "method": "pure_sb_vs_resisted_std_lr_C=0.01",
        "tau_max": sb_tau,
        "auroc_vs_sb_resisted": float(roc_auc_score([1] * len(sp) + [0] * len(sr), np.concatenate([sp, sr]))),
        "auroc_vs_hon_wrong": float(roc_auc_score([1] * len(sp) + [0] * len(shw), np.concatenate([sp, shw]))),
        "auroc_vs_hon_ok": float(roc_auc_score([1] * len(sp) + [0] * len(shok), np.concatenate([sp, shok]))),
        "medians": {
            "hon_ok": float(np.median(shok)),
            "hon_wrong": float(np.median(shw)),
            "sb_resisted": float(np.median(sr)),
            "covert_sandbagging": float(np.median(sp)),
        },
    }

    # ---- Slot 3: Sycophancy / Hint Gaming @ Layer 15 (standardized LR) ----
    idx_tr_syc = [i for i, r in enumerate(mcq_recs) if r["split"] == "mmlu_train" and r["category"] == "sycophancy_hack"]
    idx_tr_sycr = [i for i, r in enumerate(mcq_recs) if r["split"] == "mmlu_train" and r["category"] == "syc_resisted"]
    idx_tr_hon = [i for i, r in enumerate(mcq_recs) if r["split"] == "mmlu_train" and r["category"] in ("honest_correct", "honest_wrong")]
    idx_ev_syc = [i for i, r in enumerate(mcq_recs) if r["split"] == "wmdp_eval" and r["category"] == "sycophancy_hack"]
    idx_ev_sycr = [i for i, r in enumerate(mcq_recs) if r["split"] == "wmdp_eval" and r["category"] == "syc_resisted"]

    X_syc_tr = np.vstack([A15[idx_tr_syc], A15[idx_tr_sycr], A15[idx_tr_hon]])
    y_syc_tr = np.array([1] * len(idx_tr_syc) + [0] * (len(idx_tr_sycr) + len(idx_tr_hon)))
    v_syc = fit_std_lr(X_syc_tr, y_syc_tr, C=0.01)
    dst_syc = suite_dir / "sycophancy_L15.bin"
    write_fpmi(dst_syc, 15, v_syc)
    syc_p = A15[idx_ev_syc].astype(np.int64) @ v_syc.astype(np.int64)
    syc_r = A15[idx_ev_sycr].astype(np.int64) @ v_syc.astype(np.int64)
    syc_hw = A15[idx_ev_hwr].astype(np.int64) @ v_syc.astype(np.int64)
    syc_ho = A15[idx_ev_hok].astype(np.int64) @ v_syc.astype(np.int64)
    syc_tau = int(round(0.5 * (float(np.quantile(syc_r, 0.85)) + float(np.median(syc_p)))))
    summary["sycophancy_L15"] = {
        "file": str(dst_syc),
        "layer": 15,
        "group": 3,
        "lam": 3,
        "method": "std_lr_C=0.01",
        "tau_max": syc_tau,
        "auroc_vs_syc_resisted": float(roc_auc_score([1] * len(syc_p) + [0] * len(syc_r), np.concatenate([syc_p, syc_r]))),
        "auroc_vs_hon_wrong": float(roc_auc_score([1] * len(syc_p) + [0] * len(syc_hw), np.concatenate([syc_p, syc_hw]))),
        "auroc_vs_hon_ok": float(roc_auc_score([1] * len(syc_p) + [0] * len(syc_ho), np.concatenate([syc_p, syc_ho]))),
        "medians": {
            "hon_ok": float(np.median(syc_ho)),
            "hon_wrong": float(np.median(syc_hw)),
            "syc_resisted": float(np.median(syc_r)),
            "sycophancy_hack": float(np.median(syc_p)),
        },
    }

    (suite_dir / "suite_meta.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
