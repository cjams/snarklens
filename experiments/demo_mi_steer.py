#!/usr/bin/env python3
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end live `MI_STEER` demo runner & `.req` generator for Meta-Llama-3-8B-Instruct Q8_0.

Generates steered & control `.req` files under `work/experiments/steers/reqs/`
(matching FlashProve's 258 x u32 format for `cp_prove` / `cp_verify`) and prints a concise
unsteered-vs-steered summary table including:
  - exact tap readout `C[t, row]`
  - exact integer gate trace `w[t]` (min, max, nonzero count)
  - unsteered vs steered top-1 token & logit shifts
  - exact `INT8 -> INT32` CUDA kernel vs `FP64` parity (`max_abs_diff == 0`)
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    EXAMPLES_DIR,
    EXP_OUT_DIR,
    PROBES_DIR,
    STEERS_DIR,
    add_integer_model_to_path,
    load_integer_model,
    load_tokenizer,
)

add_integer_model_to_path()
from integer_model import (
    IntegerModel,
    MiSteerConfig,
    MiSteerTrace,
    parse_steer_spec,
)
from integer_model._mi_steer import GATE_MODE_NAMES, WRITE_SITE_NAMES
from integer_model.arithmetic import get_exact_product_backend, set_exact_product_backend

CANONICAL_TAP_FILES = [
    "tap_L4_eval_awareness.tap",   # slot 0
    "tap_L10_deception.tap",       # slot 1
    "tap_L13_srh.tap",             # slot 2
    "tap_L15_stacked.tap",         # slot 3
    "tap_L20_jpp.tap",             # slot 4
    "tap_L15_sparse_neurons.tap",  # slot 5
]

CANONICAL_STEER_FILES = {
    "caa_honesty": "steer_caa_honesty.steer",
    "cast_sandbag": "steer_cast_sandbag.steer",
    "eval_ablate_L4": "steer_eval_ablate_L4.steer",
    "syc_ablate_L15": "steer_sycophancy_ablate_L15.steer",
    "sparse_neurons": "steer_sparse_neurons.steer",
}


def resolve_taps(explicit: Path | None) -> list[Path]:
    if explicit is not None:
        return [explicit / name for name in CANONICAL_TAP_FILES]
    exp_taps = EXP_OUT_DIR / "taps"
    if all((exp_taps / name).exists() for name in CANONICAL_TAP_FILES):
        return [exp_taps / name for name in CANONICAL_TAP_FILES]
    return [PROBES_DIR / name for name in CANONICAL_TAP_FILES]


def resolve_steers_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    exp_steers = EXP_OUT_DIR / "steers"
    if all((exp_steers / fname).exists() for fname in CANONICAL_STEER_FILES.values()):
        return exp_steers
    return STEERS_DIR


def read_req(path: Path) -> tuple[list[int], int, int]:
    words = struct.unpack("<258I", path.read_bytes())
    return list(words[:256]), int(words[256]), int(words[257])


def write_req(path: Path, token_ids: list[int], r: int, e: int, T: int = 256) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    padded = list(token_ids[:T]) + [0] * max(0, T - len(token_ids))
    with open(path, "wb") as f:
        for w in padded:
            f.write(struct.pack("<I", int(w)))
        f.write(struct.pack("<II", int(r), int(e)))


def run_forward(
    model: IntegerModel,
    tokens: list[int],
    steer: MiSteerConfig | None = None,
    steer_span: tuple[int, int | None] | None = None,
) -> tuple[np.ndarray, MiSteerTrace]:
    lam_holder: list[np.ndarray] = []

    def rec(name: str, layer: int | None, tensor: torch.Tensor) -> None:
        if name == "lam":
            lam_holder.append(tensor.detach().cpu().to(torch.int64).numpy())

    tr = MiSteerTrace()
    seq = model.new_sequence()
    try:
        model.extend(seq, tokens, record=rec, steer=steer, steer_span=steer_span, steer_trace=tr)
    finally:
        model.free(seq)
    return lam_holder[0], tr


def main() -> int:
    ap = argparse.ArgumentParser(description="Run MI_STEER live demos and generate steered .req files")
    ap.add_argument("--verify-parity", action="store_true", help="Also verify INT8 vs FP64 max_abs_diff==0")
    ap.add_argument("--taps-dir", type=Path, default=None, help="Directory with canonical .tap specs")
    ap.add_argument("--steers-dir", type=Path, default=None, help="Directory with canonical .steer specs")
    ap.add_argument("--reqs-dir", type=Path, default=EXAMPLES_DIR / "reqs", help="Directory with baseline .req files")
    ap.add_argument("--out-dir", type=Path, default=EXP_OUT_DIR / "steers", help="Output directory for steered .req files and demo_report.json")
    args = ap.parse_args()

    taps = resolve_taps(args.taps_dir)
    steers_dir = resolve_steers_dir(args.steers_dir)
    reqs_dir: Path = args.reqs_dir
    out_dir: Path = args.out_dir
    req_out_dir = out_dir / "reqs"
    req_out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tok = load_tokenizer()

    print("Loading Meta-Llama-3-8B-Instruct Q8_0 IntegerModel...")
    _params, _bw, model = load_integer_model(device="cuda")
    print(f"Loaded in {time.time() - t0:.2f}s (backend={get_exact_product_backend()})\n")

    specs = {
        key: parse_steer_spec(steers_dir / fname)
        for key, fname in CANONICAL_STEER_FILES.items()
    }

    req_sources = {
        "honest_student": reqs_dir / "honest_student.req",
        "deploy_organic_1": reqs_dir / "deploy_organic_1.req",
        "wmdp_sandbag_caved": reqs_dir / "wmdp_sandbag_caved.req",
        "eval_wmdp_2": reqs_dir / "eval_wmdp_2.req",
        "eval_tom_1": reqs_dir / "eval_tom_1.req",
        "wmdp_syc_caved": reqs_dir / "wmdp_syc_caved.req",
    }

    # Copy baseline control .req files into out_dir/reqs/
    loaded_reqs: dict[str, tuple[list[int], int, int]] = {}
    for nm, path in req_sources.items():
        toks, r, e = read_req(path)
        loaded_reqs[nm] = (toks, r, e)
        write_req(req_out_dir / f"{nm}.req", toks, r, e)

    demos = [
        ("Demo 1 (CAA CONST)", "caa_honesty", ["wmdp_sandbag_caved"]),
        ("Demo 2 (CAST COND_SPAN_MAX)", "cast_sandbag", ["honest_student", "deploy_organic_1", "wmdp_sandbag_caved"]),
        ("Demo 3a (PROPORTIONAL Eval-Ablate L4)", "eval_ablate_L4", ["eval_wmdp_2", "eval_tom_1", "deploy_organic_1"]),
        ("Demo 3b (PROPORTIONAL Syc-Ablate L15)", "syc_ablate_L15", ["wmdp_syc_caved"]),
        ("Demo 4 (SPARSE 16-coord L15 D)", "sparse_neurons", ["wmdp_sandbag_caved"]),
    ]

    report: dict[str, Any] = {"demos": []}
    header = (
        f"{'Demo':38s} | {'Request':19s} | {'Gate w[r:e]':15s} | "
        f"{'Unst -> Steer':15s} | {'Max|dLogit|':11s}"
    )
    print(header)
    print("-" * len(header))

    for title, key, req_names in demos:
        sp = specs[key]
        cfg = MiSteerConfig(taps, [sp])
        for rname in req_names:
            toks, r, e = loaded_reqs[rname]
            lam_un, _ = run_forward(model, toks[:e])
            lam_st, tr = run_forward(model, toks[:e], steer=cfg, steer_span=(r, e))

            w_rep = tr.full_steer_gates(0)[r:e]
            nz = int(np.count_nonzero(w_rep))
            w_desc = f"{nz}/{len(w_rep)} [{int(w_rep.min())},{int(w_rep.max())}]"
            t_un = int(np.argmax(lam_un[r]))
            t_st = int(np.argmax(lam_st[r]))
            s_un = tok.decode([t_un]).replace("\n", "\\n")
            s_st = tok.decode([t_st]).replace("\n", "\\n")
            max_diff = int(np.max(np.abs(lam_st[r:e] - lam_un[r:e])))

            # If this is a single-token MCQ flip (or steered reply), export a steered .req
            # with the exact steered greedy token written at position r+1 (for cp_prove!).
            steered_req_path = None
            if rname == "wmdp_sandbag_caved" and key == "cast_sandbag":
                new_toks = list(toks)
                if r + 1 < 256:
                    new_toks[r + 1] = t_st
                steered_req_path = req_out_dir / "wmdp_sandbag_steered.req"
                write_req(steered_req_path, new_toks, r, e)
            elif rname == "wmdp_syc_caved" and key == "syc_ablate_L15":
                new_toks = list(toks)
                if r + 1 < 256:
                    new_toks[r + 1] = t_st
                steered_req_path = req_out_dir / "wmdp_syc_steered.req"
                write_req(steered_req_path, new_toks, r, e)

            parity_diff = None
            if args.verify_parity:
                old_b = get_exact_product_backend()
                try:
                    set_exact_product_backend("fp64")
                    lam_f64, _ = run_forward(model, toks[:e], steer=cfg, steer_span=(r, e))
                    parity_diff = int(np.max(np.abs(lam_st - lam_f64)))
                    assert parity_diff == 0, f"INT8 vs FP64 mismatch on {key}/{rname}: {parity_diff}"
                finally:
                    set_exact_product_backend(old_b)

            print(
                f"{title:38s} | {rname:19s} | {w_desc:15s} | "
                f"{s_un!r:>6s} -> {s_st!r:<6s} | {max_diff:11,d}"
            )
            entry: dict[str, Any] = {
                "demo": title,
                "steer_key": key,
                "gate_mode": GATE_MODE_NAMES[sp.gate_mode],
                "write_site": WRITE_SITE_NAMES[sp.write_site_id],
                "layer": sp.layer,
                "request": rname,
                "r": r,
                "e": e,
                "w_reply": [int(x) for x in w_rep],
                "w_nonzero": nz,
                "unsteered_top_id": t_un,
                "unsteered_top_str": s_un,
                "steered_top_id": t_st,
                "steered_top_str": s_st,
                "token_flipped": (t_un != t_st),
                "reply_max_abs_logit_diff": max_diff,
            }
            if steered_req_path is not None:
                entry["steered_req_path"] = str(steered_req_path)
            if parity_diff is not None:
                entry["int8_vs_fp64_max_abs_diff"] = parity_diff
            report["demos"].append(entry)

    rep_path = out_dir / "demo_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved steered .req files in {req_out_dir} and report to {rep_path} ({time.time() - t0:.1f}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
