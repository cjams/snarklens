#!/usr/bin/env python3
"""
Executable differential check comparing SNARKLens's proven Lean 4 verifier specifications
(`SNARKLens.Tap`, `SNARKLens.Steer`) directly against the production C++ verifier header
(`FlashProve/prover/mi/plan_rounds.h`, compiled into `cp_verify`).

Coverage:
  1. Exhaustive causality matrix (30 valid combos + out-of-range enum rejections).
  2. All shipped `.tap` binaries in `probes/` + tap bounds & overflow edge cases (with explicit expected results).
  3. All shipped `.steer` binaries in `steers/` (checked against real parsed tap slots) +
     comprehensive header/cap/causality/enum negative branches + heterogeneous multi-slot
     `mi_steer_check_causal(spec, tap_slots)` checks (active/inactive slots, mixed layers/sites/rows, OOB).
  4. Real production binary-parser sparse-index & signed `INT64_MIN`-safe coordinate range checks
     (`mi_tap_basis_parse`, `mi_steer_spec_parse`, `mi_tap_coords_parse` vs `tapCheckSparseIndices`,
     `tapCheckCoordsRange`).
  5. Edge-case & randomized `steerEvalGates` traces across all 5 gate modes, including
     `CONST` with `tap_C == nullptr`, 128-bit `PROPORTIONAL` (`|alpha * c| = 2^64 > INT64_MAX`),
     `INT64_MIN` inside `c_vals`, and empty spans (`req_r == req_e`, `t_start == t_end`).
  6. Full 192-bit Goldilocks `E` algebraic differential checks (`tapFoldWeightsDense`,
     `tapFoldWeightsSparse`, `tapEvalRhs`, `steerEvalDelta` dense & sparse, deterministic
     negative-boundary vectors) + multi-slot `mi_steer_eval_site_delta_E` site summation checks
     comparing exact `(c0, c1, c2)` field limbs between Lean and `plan_rounds.h`.
"""

import glob
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LEAN_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(LEAN_DIR)
FP_DIR = os.path.join(REPO_DIR, "FlashProve")
CPP_BIN = os.path.join(HERE, ".cpp_spec_eval")
GOLDILOCKS_P = (1 << 64) - (1 << 32) + 1
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


def lean_env():
    env = os.environ.copy()
    elan_bin = os.path.expanduser("~/.elan/bin")
    if os.path.isdir(elan_bin):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def build_binaries():
    print("[1/3] Ensuring SNARKLens Lean 4 library is built (lake build SNARKLens)...")
    subprocess.run(["lake", "build", "SNARKLens"], cwd=LEAN_DIR, env=lean_env(), check=True)

    print("[2/3] Compiling C++ verifier-header evaluator (-Wall -Wextra) against FlashProve/prover/mi/plan_rounds.h...")
    cxx_cmd = [
        "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-DBLK_FIELD=2",
        "-I", os.path.join(FP_DIR, "blocks"),
        "-I", os.path.join(FP_DIR, "prover"),
        os.path.join(HERE, "cpp_spec_eval.cpp"),
        "-o", CPP_BIN,
    ]
    proc = subprocess.run(cxx_cmd, text=True, capture_output=True, check=True)
    if proc.stderr.strip():
        raise RuntimeError(f"C++ compilation emitted warnings:\n{proc.stderr}")


def split_stdout_exact(stdout: str, n_expected: int, name: str):
    if stdout.endswith("\n"):
        stdout = stdout[:-1]
    out = [l.strip() for l in stdout.split("\n")] if stdout else []
    if len(out) != n_expected:
        raise RuntimeError(f"{name} returned {len(out)} lines for {n_expected} inputs")
    return out


def run_batch(bin_path, lines):
    proc = subprocess.run(
        [bin_path],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return split_stdout_exact(proc.stdout, len(lines), bin_path)


def run_lean_batch(lines):
    cmd_file = os.path.join(HERE, ".diff_cmds.txt")
    with open(cmd_file, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "LeanSpecEval.lean"), "r") as f:
        lean_src = f.read()
    script = lean_src + f'\n#eval runFile "{cmd_file}"\n'
    proc = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=LEAN_DIR,
        env=lean_env(),
        input=script,
        text=True,
        capture_output=True,
        check=True,
    )
    os.remove(cmd_file)
    return split_stdout_exact(proc.stdout, len(lines), "LeanSpecEval")


def rand_e(rng):
    return f"{rng.randrange(GOLDILOCKS_P)} {rng.randrange(GOLDILOCKS_P)} {rng.randrange(GOLDILOCKS_P)}"


def main():
    build_binaries()
    print("[3/3] Running expanded Lean-vs-C++ differential suite...")

    # Parse all shipped .tap and .steer files via C++ production parsers
    tap_files = sorted(glob.glob(os.path.join(REPO_DIR, "probes", "*.tap")))
    steer_files = sorted(glob.glob(os.path.join(REPO_DIR, "steers", "*.steer")))
    load_cmds = [f"LOAD_TAP {p} 32 4096" for p in tap_files] + [
        f"LOAD_STEER {p} 32 4096 256" for p in steer_files
    ]
    load_outs = run_batch(CPP_BIN, load_cmds)
    parsed_taps = {}
    for p, o in zip(tap_files, load_outs[: len(tap_files)]):
        assert o.startswith("OK "), f"C++ failed to parse {p}: {o}"
        parsed_taps[os.path.basename(p)] = [int(x) for x in o.split()[1:]]
    parsed_steers = []
    for p, o in zip(steer_files, load_outs[len(tap_files) :]):
        assert o.startswith("OK "), f"C++ failed to parse {p}: {o}"
        parsed_steers.append((os.path.basename(p), [int(x) for x in o.split()[1:]]))

    # Load actual tap slot map from probes/taps_manifest.json (slot index -> parsed tap metadata)
    with open(os.path.join(REPO_DIR, "probes", "taps_manifest.json")) as f:
        taps_manifest = json.load(f)
    tap_slots_by_idx = {
        slot_idx: parsed_taps[os.path.basename(fname)]
        for slot_idx, fname in enumerate(taps_manifest["taps"].keys())
    }

    cmds = []
    labels = []
    expected_map = {}

    def add(label, cmd, expected=None):
        idx = len(cmds)
        labels.append(label)
        cmds.append(cmd)
        if expected is not None:
            expected_map[idx] = expected

    # 1. Exhaustive causality matrix (30 valid combos + out-of-range enum rejections)
    n_causal = 0
    for rel_name, tl, sl in [("earlier", 4, 15), ("same", 15, 15), ("later", 20, 15)]:
        for ts in range(5):
            for ws in range(2):
                exp = "1" if (ts in (0, 1, 2) and (tl < sl or (tl == sl and (ts in (0, 2) or (ts == 1 and ws == 1))))) else "0"
                add(f"CAUSAL({rel_name},tapSite={ts},writeSite={ws})", f"CAUSAL {tl} {ts} {sl} {ws}", exp)
                n_causal += 1
    for label, tl, ts, sl, ws in [
        ("oob_tapSite_5", 4, 5, 15, 1),
        ("oob_writeSite_2", 4, 0, 15, 2),
    ]:
        add(f"CAUSAL({label})", f"CAUSAL {tl} {ts} {sl} {ws}", "0")
        n_causal += 1

    # 2. All shipped .tap binaries + explicit-expectation tap bounds edge cases
    for name, (layer, site_id, site_dim, rows, max_abs_v, max_abs_wire, repr_kind) in parsed_taps.items():
        add(f"SHIPPED_TAP({name})", f"TAP_BOUNDS {site_dim} 256 {rows} {max_abs_v} {max_abs_wire} {repr_kind}", "1")

    tap_edge_cases = [
        ("llama3_8b_stacked_max", 4096, 256, 130, 32767, 2047, 0, "1"),
        ("exact_70b_mlp", 32768, 4096, 1024, 2048, 4095, 0, "1"),
        ("max_all_dims_fits_2p48", 32768, 256, 1, 32767, 32767, 0, "1"),
        ("zero_dim", 0, 256, 1, 1, 2047, 0, "0"),
        ("dim_too_big", 32769, 256, 1, 1, 2047, 0, "0"),
        ("T_eq_1", 4096, 1, 1, 1, 2047, 0, "0"),
        ("T_eq_4097", 4096, 4097, 1, 1, 2047, 0, "0"),
        ("rows_0", 4096, 256, 0, 1, 2047, 0, "0"),
        ("rows_1025", 4096, 256, 1025, 1, 2047, 0, "0"),
        ("max_abs_v_0", 4096, 256, 1, 0, 2047, 0, "0"),
        ("max_abs_v_32768", 4096, 256, 1, 32768, 2047, 0, "0"),
        ("max_abs_wire_0", 4096, 256, 1, 1, 0, 0, "0"),
        ("max_abs_wire_32768", 4096, 256, 1, 1, 32768, 0, "0"),
        ("sparse_maxAbsV_1", 4096, 256, 16, 1, 2047, 1, "1"),
        ("sparse_maxAbsV_2_bad", 4096, 256, 16, 2, 2047, 1, "0"),
        ("oob_reprKind_2", 4096, 256, 16, 1, 2047, 2, "0"),
    ]
    for name, sd, T, rows, mv, mw, rk, exp in tap_edge_cases:
        add(f"TAP_EDGE({name})", f"TAP_BOUNDS {sd} {T} {rows} {mv} {mw} {rk}", exp)

    # 3. All shipped .steer binaries (using ACTUAL parsed tap slots!) + comprehensive negative branches
    for name, vals in parsed_steers:
        (layer, ws, dim, rk, nnz, gm, flags, src_slot, src_row,
         ts, te, alpha, shift, mw, mu, thr) = vals
        if gm == 0:
            src_layer, src_site, src_rows = 0, 0, 1
            active_taps = len(tap_slots_by_idx)
        else:
            t_meta = tap_slots_by_idx[src_slot]
            src_layer, src_site, src_rows = t_meta[0], t_meta[1], t_meta[3]
            active_taps = len(tap_slots_by_idx)
        add(
            f"SHIPPED_STEER({name})",
            f"STEER_CHECK 1 {layer} {ws} {dim} {rk} {nnz} {gm} {flags} {src_slot} {src_row} "
            f"{ts} {te} {alpha} {shift} {mw} {mu} {thr} 32 4096 256 {active_taps} {src_layer} {src_site} {src_rows}",
            "1",
        )

    steer_edge_cases = [
        # (name, ver, layer, ws, dim, rk, nnz, gm, flags, src_slot, src_row, ts, te, alpha, shift, mw, mu, thr, nL, mD, T, aT, sL, sS, sR, exp)
        ("exact_delta_2p28", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 16384, 0, 16384, 16384, 0, 32, 4096, 256, 6, 15, 0, 130, "1"),
        ("overflow_delta", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 16385, 0, 16385, 16384, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("non_causal_same_post_attn", 1, 15, 0, 4096, 0, 4096, 1, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 100, 32, 4096, 256, 6, 15, 1, 130, "0"),
        ("non_causal_future_layer", 1, 10, 1, 4096, 0, 4096, 1, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 100, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_version", 2, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_layer_32", 1, 32, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_shift_49", 1, 15, 1, 4096, 0, 4096, 4, 1, 0, 0, 0, 0, 8, 49, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("ok_shift_48", 1, 15, 1, 4096, 0, 4096, 4, 1, 0, 0, 0, 0, 8, 48, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "1"),
        ("bad_alpha_gt_mw", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 17, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_alpha_lt_neg_mw", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, -17, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_alpha_2p32_narrow", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 4294967296, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_const_nonzero_thr", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 1, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_const_nonzero_slot", 1, 15, 1, 4096, 0, 4096, 0, 1, 1, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_const_nonzero_row", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 1, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_prop_nonzero_thr", 1, 15, 1, 4096, 0, 4096, 4, 1, 0, 0, 0, 0, 8, 12, 16, 1024, 5, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_condgt_nonzero_shift", 1, 15, 1, 4096, 0, 4096, 1, 1, 0, 0, 0, 0, 8, 1, 16, 1024, 5, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_flags_2", 1, 15, 1, 4096, 0, 4096, 0, 2, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_dim_0", 1, 15, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_dim_mismatch", 1, 15, 1, 2048, 0, 2048, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_dense_nnz_ne_dim", 1, 15, 1, 4096, 0, 4095, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_sparse_nnz_0", 1, 15, 1, 4096, 1, 0, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_sparse_nnz_1025", 1, 15, 1, 4096, 1, 1025, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_sparse_nnz_gt_dim", 1, 15, 1, 8, 1, 16, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 8, 256, 6, 15, 0, 130, "0"),
        ("bad_reply_span_ts_nonzero", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 1, 5, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_span_ts_gt_te", 1, 15, 1, 4096, 0, 4096, 0, 0, 0, 0, 10, 5, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_span_te_gt_T", 1, 15, 1, 4096, 0, 4096, 0, 0, 0, 0, 0, 257, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_maxAbsW_0", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_maxAbsW_65537", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 1, 0, 65537, 1, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_maxAbsU_0", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 1, 0, 16, 0, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_maxAbsU_32768", 1, 15, 1, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 1, 0, 1, 32768, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_src_slot_oob", 1, 15, 1, 4096, 0, 4096, 1, 1, 6, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("bad_src_row_oob", 1, 15, 1, 4096, 0, 4096, 1, 1, 0, 130, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("oob_writeSite_2", 1, 15, 2, 4096, 0, 4096, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("oob_reprKind_2", 1, 15, 1, 4096, 2, 4096, 0, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
        ("oob_gateMode_5", 1, 15, 1, 4096, 0, 4096, 5, 1, 0, 0, 0, 0, 8, 0, 16, 1024, 0, 32, 4096, 256, 6, 15, 0, 130, "0"),
    ]
    for row in steer_edge_cases:
        name, exp = row[0], row[-1]
        args = " ".join(str(x) for x in row[1:-1])
        add(f"STEER_EDGE({name})", f"STEER_CHECK {args}", exp)

    # 3b. Heterogeneous multi-slot causality tests (`mi_steer_check_causal(spec, tap_slots)`)
    n_causal_slots = 0
    # First check every shipped .steer against the REAL heterogeneous tap slot table from taps_manifest.json
    real_tap_table_parts = []
    for s_idx in range(len(tap_slots_by_idx)):
        tm = tap_slots_by_idx[s_idx]
        real_tap_table_parts.append(f"1 {tm[0]} {tm[1]} {tm[3]}")
    real_tap_table_str = f"{len(tap_slots_by_idx)} " + " ".join(real_tap_table_parts)
    for name, vals in parsed_steers:
        layer, ws, _dim, _rk, _nnz, gm, _flags, src_slot, src_row = vals[:9]
        add(
            f"SHIPPED_STEER_CAUSAL_SLOTS({name})",
            f"STEER_CAUSAL_SLOTS {layer} {ws} {gm} {src_slot} {src_row} {real_tap_table_str}",
            "1",
        )
        n_causal_slots += 1

    # Heterogeneous 6-slot table mixing layers, sites, rows, inactive slot, and unwired MLP site:
    #   slot 0: active, L4,  site=0 (residAttnIn), rows=10
    #   slot 1: active, L15, site=1 (residMlpIn),  rows=130
    #   slot 2: INACTIVE (even though layer=0, site=0, rows=64 would look causal!)
    #   slot 3: active, L15, site=2 (attnOut),     rows=8
    #   slot 4: active, L20, site=0 (residAttnIn), rows=4
    #   slot 5: active, L15, site=3 (mlpGateSilu, unwired), rows=16
    het_slots = [
        (1, 4, 0, 10),
        (1, 15, 1, 130),
        (0, 0, 0, 64),
        (1, 15, 2, 8),
        (1, 20, 0, 4),
        (1, 15, 3, 16),
    ]
    het_str = f"{len(het_slots)} " + " ".join(f"{a} {l} {s} {r}" for a, l, s, r in het_slots)
    het_causal_cases = [
        # (name, steer_layer, write_site, gate_mode, src_slot, src_row, expected)
        ("ok_slot0_earlier_layer", 15, 0, 1, 0, 9, "1"),
        ("bad_slot0_row_oob_10", 15, 0, 1, 0, 10, "0"),
        ("ok_slot1_same_mlp_to_postffn", 15, 1, 3, 1, 129, "1"),
        ("bad_slot1_same_mlp_to_postattn", 15, 0, 2, 1, 0, "0"),
        ("bad_slot1_row_oob_130", 15, 1, 4, 1, 130, "0"),
        ("bad_slot2_inactive", 15, 1, 1, 2, 0, "0"),
        ("bad_slot2_inactive_prop", 15, 1, 4, 2, 5, "0"),
        ("ok_slot3_same_attnout_to_postattn", 15, 0, 4, 3, 7, "1"),
        ("ok_slot3_same_attnout_to_postffn", 15, 1, 1, 3, 0, "1"),
        ("bad_slot3_row_oob_8", 15, 0, 1, 3, 8, "0"),
        ("bad_slot4_future_layer", 15, 1, 1, 4, 0, "0"),
        ("ok_slot4_to_layer21", 21, 0, 2, 4, 3, "1"),
        ("bad_slot5_unwired_mlp_site", 16, 1, 1, 5, 0, "0"),
        ("bad_slot_oob_eq_n", 15, 1, 1, 6, 0, "0"),
        ("bad_slot_oob_99", 15, 1, 4, 99, 0, "0"),
        ("ok_const_ignores_inactive_slot", 15, 1, 0, 2, 0, "1"),
        ("ok_const_ignores_oob_slot", 15, 0, 0, 99, 0, "1"),
        ("bad_oob_write_site_2", 15, 2, 1, 0, 0, "0"),
        ("bad_oob_gate_mode_5", 15, 1, 5, 0, 0, "0"),
    ]
    for name, sl, ws, gm, sts, sri, exp in het_causal_cases:
        add(f"HET_CAUSAL_SLOTS({name})", f"STEER_CAUSAL_SLOTS {sl} {ws} {gm} {sts} {sri} {het_str}", exp)
        n_causal_slots += 1

    # 4. Production binary-parser sparse-index (`SLTP` + `SLST`) & signed `INT64_MIN`-safe coordinate
    #    range (`SLTC`) checks
    sparse_idx_cases = [
        ("ok_strict_inc", 4096, [0, 7, 290, 424, 4095], "1"),
        ("ok_single_zero", 4096, [0], "1"),
        ("ok_single_max", 4096, [4095], "1"),
        ("bad_duplicate", 4096, [0, 7, 7, 100], "0"),
        ("bad_duplicate_end", 4096, [0, 1, 5, 5], "0"),
        ("bad_decreasing", 4096, [0, 100, 99], "0"),
        ("bad_decreasing_first", 4096, [5, 0], "0"),
        ("bad_oob_eq_dim", 4096, [0, 4096], "0"),
        ("bad_oob_gt_dim", 4096, [0, 5000], "0"),
        ("bad_more_rows_than_dim", 2, [0, 1, 2], "0"),
    ]
    for name, sd, idxs, exp in sparse_idx_cases:
        add(f"SPARSE_IDX({name})", f"SPARSE_IDX {sd} " + " ".join(str(x) for x in idxs), exp)

    # Real SLTC `mi_tap_coords_parse` coordinate bounds (B_max = site_dim * max_abs_v * max_abs_wire)
    bmax_max_sltc = 32768 * 32767 * 32767   # maximal legal SLTC B_max = 35,182,224,605,184
    bmax_llama8b = 4096 * 32767 * 2047      # Llama-3-8B dense B_max = 274,759,315,456
    bmax_small = 2047                       # 1 * 1 * 2047
    coords_range_cases = [
        ("ok_max_sltc_exact_bounds", bmax_max_sltc, [0, bmax_max_sltc, -bmax_max_sltc, 1, -1], "1"),
        ("bad_max_sltc_pos_overflow", bmax_max_sltc, [0, bmax_max_sltc + 1], "0"),
        ("bad_max_sltc_neg_overflow", bmax_max_sltc, [0, -(bmax_max_sltc + 1)], "0"),
        ("bad_max_sltc_int64_min", bmax_max_sltc, [0, INT64_MIN], "0"),
        ("bad_max_sltc_int64_max", bmax_max_sltc, [0, INT64_MAX], "0"),
        ("ok_llama8b_exact_bounds", bmax_llama8b, [-bmax_llama8b, 0, bmax_llama8b, -1], "1"),
        ("bad_llama8b_neg_overflow", bmax_llama8b, [0, -(bmax_llama8b + 1), 1], "0"),
        ("ok_small_exact_bounds", bmax_small, [-bmax_small, bmax_small], "1"),
        ("bad_small_int64_min_odd", bmax_small, [INT64_MIN, 0, 1], "0"),
    ]
    for name, bm, vals, exp in coords_range_cases:
        add(f"COORDS_RANGE({name})", f"COORDS_RANGE {bm} " + " ".join(str(x) for x in vals), exp)

    # 5. Edge-case & randomized steerEvalGates traces across all 5 gate modes
    rng = random.Random(20261216)
    n_gates = 0

    # CONST with tap_C == nullptr (empty c_vals)
    add("CONST_NULL_TAPC_REPLY", "GATES 0 1 0 0 0 -17 0 64 0 8 2 6 0", None)
    add("CONST_NULL_TAPC_SPAN", "GATES 0 0 0 1 5 23 0 64 0 8 0 0 0", None)
    n_gates += 2

    # Deterministic INT64_MIN in c_vals across COND_GT, COND_LT, COND_SPAN_MAX, PROPORTIONAL
    c_i64min = [INT64_MIN, INT64_MIN + 1, -1, 0, 1, INT64_MAX, INT64_MIN, 0]
    c_i64min_str = " ".join(str(x) for x in c_i64min)
    for gm in [1, 2, 3]:
        for thr in [INT64_MIN, INT64_MIN + 1, 0, INT64_MAX]:
            add(
                f"GATES_INT64_MIN(gm={gm},thr={thr})",
                f"GATES {gm} 1 0 0 0 -19 0 64 {thr} 8 0 8 1 {c_i64min_str}",
            )
            n_gates += 1
    for alpha in [0, 1, -1, 65536, -65536]:
        for shift in [0, 1, 48]:
            add(
                f"GATES_INT64_MIN_PROP(alpha={alpha},shift={shift})",
                f"GATES 4 1 0 0 0 {alpha} {shift} 65536 0 8 0 8 1 {c_i64min_str}",
            )
            n_gates += 1

    # Deterministic empty span `req_r == req_e` (reply span) and `t_start == t_end` (explicit span)
    # across all 5 gate modes with INT64_MIN & INT64_MAX in c_vals (must all output zeros)
    zero_8 = " ".join(["0"] * 8)
    for gm in [0, 1, 2, 3, 4]:
        thr = -10 if gm in (1, 2, 3) else 0
        sh = 12 if gm == 4 else 0
        for pos_r in [0, 4, 8]:
            add(
                f"GATES_EMPTY_REPLY_SPAN(gm={gm},r={pos_r})",
                f"GATES {gm} 1 0 0 0 37 {sh} 64 {thr} 8 {pos_r} {pos_r} 1 {c_i64min_str}",
                zero_8,
            )
            add(
                f"GATES_EMPTY_EXPLICIT_SPAN(gm={gm},ts={pos_r})",
                f"GATES {gm} 0 0 {pos_r} {pos_r} -37 {sh} 64 {thr} 8 0 8 1 {c_i64min_str}",
                zero_8,
            )
            n_gates += 2

    # 128-bit PROPORTIONAL regime: |alpha * c| = 65536 * 2^48 = 2^64 > INT64_MAX!
    for shift in [0, 1, 32, 48]:
        c_big = [1 << 48, -(1 << 48), (1 << 48) - 1, -((1 << 48) - 1), (1 << 47) + 1, -((1 << 47) + 1)]
        c_str = " ".join(str(x) for x in c_big)
        for alpha in [65536, -65536, 32769, -32769]:
            add(
                f"PROP_128BIT(shift={shift},alpha={alpha})",
                f"GATES 4 0 0 0 {len(c_big)} {alpha} {shift} 65536 0 {len(c_big)} 0 {len(c_big)} 1 {c_str}",
            )
            n_gates += 1

    # Exact half-way tie-breaking tests for PROPORTIONAL
    for shift in [0, 1, 2, 7, 20, 48]:
        half = (1 << (shift - 1)) if shift > 0 else 0
        c_vec = [0, 1, -1, half, -half, half - 1, -(half - 1), half + 1, -(half + 1),
                 (1 << min(shift + 3, 50)) + half, -((1 << min(shift + 3, 50)) + half),
                 10**13, -10**13]
        T = len(c_vec)
        for alpha in [1, -1, 3, -7]:
            for mw in [5, 1000]:
                c_str = " ".join(str(x) for x in c_vec)
                add(
                    f"PROP_TIES(shift={shift},alpha={alpha},mw={mw})",
                    f"GATES 4 0 0 0 {T} {alpha} {shift} {mw} 0 {T} 0 {T} 1 {c_str}",
                )
                n_gates += 1

    # Exact threshold equality tests for COND_GT, COND_LT, COND_SPAN_MAX
    for gm in [1, 2, 3]:
        for thr in [-500, 0, 500]:
            c_vec = [thr - 2, thr - 1, thr, thr + 1, thr - 10, thr + 10, thr, thr - 1]
            c_str = " ".join(str(x) for x in c_vec)
            add(f"THR_BOUNDARY(gm={gm},thr={thr})", f"GATES {gm} 1 0 0 0 -13 0 64 {thr} 8 2 7 1 {c_str}")
            add(f"THR_SPAN(gm={gm},thr={thr})", f"GATES {gm} 0 0 3 6 19 0 64 {thr} 8 0 0 1 {c_str}")
            n_gates += 2

    # 450 randomized multi-row traces across all 5 gate modes
    for idx in range(450):
        gm = idx % 5
        flags = rng.choice([0, 1])
        T = rng.randint(4, 24)
        tap_rows = rng.randint(1, 4)
        src_row = rng.randrange(tap_rows) if gm != 0 else 0
        if flags == 1:
            t_start, t_end = 0, 0
            req_r = rng.randint(0, T)
            req_e = rng.randint(req_r, T)
        else:
            t_start = rng.randint(0, T)
            t_end = rng.randint(t_start, T)
            req_r, req_e = 0, T
        mw = rng.choice([1, 8, 64, 1024, 65536])
        alpha = rng.randint(-mw, mw)
        shift = rng.choice([0, 1, 4, 12, 24, 48]) if gm == 4 else 0
        thr = rng.randint(-10**9, 10**9) if gm in (1, 2, 3) else 0
        c_vals = [rng.randint(-10**11, 10**11) for _ in range(T * tap_rows)]
        c_str = " ".join(str(x) for x in c_vals)
        add(
            f"RAND_GATES_{idx}(gm={gm},flags={flags},T={T})",
            f"GATES {gm} {flags} {src_row} {t_start} {t_end} {alpha} {shift} {mw} {thr} "
            f"{T} {req_r} {req_e} {tap_rows} {c_str}",
        )
        n_gates += 1

    # 6. Full 192-bit Goldilocks E algebraic differential checks (exact (c0, c1, c2) limb parity!)
    n_alg = 0
    e_zero = "0 0 0"
    e_one = "1 0 0"
    e_p_minus_1 = f"{GOLDILOCKS_P - 1} {GOLDILOCKS_P - 1} {GOLDILOCKS_P - 1}"
    e_det_a = f"{GOLDILOCKS_P - 1} 1 4294967297"
    e_det_b = f"7 {GOLDILOCKS_P - 2} 1234567890123456789"

    # 6a. Deterministic negative-boundary vectors for TAP_FOLD_DENSE, TAP_EVAL_RHS, STEER_EVAL_DELTA
    det_v_vecs = [
        ("all_neg32767", 3, 4, [-32767] * 12, e_p_minus_1),
        ("neg32767_zero_mix", 3, 4, [-32767, 0, 32767, -1, 0, -32767, 1, 0, -32767, -32767, 0, 32767], e_det_a),
        ("all_zero", 2, 4, [0] * 8, e_det_b),
        ("gamma_zero_neg32767", 3, 3, [-32767, 0, -1, -32767, -32767, 0, 32767, -32767, 0], e_zero),
    ]
    for name, rows, sd, v_vals, g_str in det_v_vecs:
        add(f"TAP_FOLD_DENSE_BOUNDARY({name})", f"TAP_FOLD_DENSE {rows} {sd} {g_str} " + " ".join(str(x) for x in v_vals))
        n_alg += 1

    neg_2p48 = -(1 << 48)
    pos_2p48 = 1 << 48
    det_rhs_vecs = [
        ("all_neg2p48", 2, 2, e_p_minus_1, f"{e_det_a} {e_det_b}", [neg_2p48] * 8),
        ("neg2p48_zero_mix", 2, 3, e_det_a, f"{e_p_minus_1} {e_one}",
         [neg_2p48, 0, pos_2p48, -1, neg_2p48, 0, 0, neg_2p48 + 1, -32767, -65536, 0, neg_2p48]),
        ("all_zero_c", 2, 2, e_det_b, f"{e_zero} {e_p_minus_1}", [0] * 8),
    ]
    for name, lt, rows, g_str, zt_str, c_vals in det_rhs_vecs:
        add(f"TAP_EVAL_RHS_BOUNDARY({name})", f"TAP_EVAL_RHS {lt} {rows} {g_str} {zt_str} " + " ".join(str(x) for x in c_vals))
        n_alg += 1

    det_delta_cases = [
        ("dense_neg_extremes", 0, 4, 4, 2, 2, f"{e_det_a} {e_det_b}", f"{e_p_minus_1} {e_det_a}",
         [-65536, -65536, 0, 65536], [-32767, 0, -32767, 32767], None),
        ("dense_all_zero_w", 0, 4, 4, 2, 2, f"{e_det_a} {e_det_b}", f"{e_p_minus_1} {e_det_a}",
         [0, 0, 0, 0], [-32767, -32767, -32767, -32767], None),
        ("dense_all_zero_u", 0, 4, 4, 2, 2, f"{e_p_minus_1} {e_one}", f"{e_zero} {e_det_b}",
         [-65536, -1, 0, -65536], [0, 0, 0, 0], None),
        ("sparse_neg_extremes", 1, 6, 3, 2, 3, f"{e_p_minus_1} {e_det_b}", f"{e_det_a} {e_one} {e_p_minus_1}",
         [-65536, 0, -65536, -1], [-32767, 0, -32767], [0, 2, 5]),
        ("sparse_all_zero_w", 1, 6, 2, 2, 3, f"{e_det_a} {e_zero}", f"{e_det_b} {e_p_minus_1} {e_one}",
         [0, 0, 0, 0], [-32767, 32767], [1, 4]),
    ]
    for name, rk, dim, nnz, lt, lJ, zt_s, zj_s, w_vals, u_or_vals, idxs in det_delta_cases:
        if rk == 0:
            add(
                f"STEER_EVAL_DELTA_BOUNDARY({name})",
                f"STEER_EVAL_DELTA 0 {dim} {dim} {lt} {lJ} {zt_s} {zj_s} "
                + " ".join(str(x) for x in w_vals) + " " + " ".join(str(x) for x in u_or_vals),
            )
        else:
            add(
                f"STEER_EVAL_DELTA_BOUNDARY({name})",
                f"STEER_EVAL_DELTA 1 {dim} {nnz} {lt} {lJ} {zt_s} {zj_s} "
                + " ".join(str(x) for x in w_vals) + " "
                + " ".join(str(x) for x in idxs) + " " + " ".join(str(x) for x in u_or_vals),
            )
        n_alg += 1

    # 6b. Randomized 192-bit Goldilocks E algebraic checks
    for i in range(15):
        rows, sd = rng.randint(1, 6), rng.randint(2, 12)
        v_vals = [rng.randint(-32767, 32767) for _ in range(rows * sd)]
        add(f"TAP_FOLD_DENSE_{i}", f"TAP_FOLD_DENSE {rows} {sd} {rand_e(rng)} " + " ".join(str(x) for x in v_vals))
        n_alg += 1

    for i in range(15):
        sd = rng.randint(4, 16)
        rows = rng.randint(1, min(6, sd))
        idxs = sorted(rng.sample(range(sd), rows))
        add(f"TAP_FOLD_SPARSE_{i}", f"TAP_FOLD_SPARSE {rows} {sd} {rand_e(rng)} " + " ".join(str(x) for x in idxs))
        n_alg += 1

    for i in range(15):
        lt = rng.choice([1, 2, 3])
        rows = rng.randint(1, 5)
        T = 1 << lt
        zt_str = " ".join(rand_e(rng) for _ in range(lt))
        c_vals = [rng.randint(-(1 << 48), 1 << 48) for _ in range(T * rows)]
        add(f"TAP_EVAL_RHS_{i}", f"TAP_EVAL_RHS {lt} {rows} {rand_e(rng)} {zt_str} " + " ".join(str(x) for x in c_vals))
        n_alg += 1

    for i in range(15):
        lt = rng.choice([1, 2, 3])
        lJ = rng.choice([2, 3, 4])
        dim = rng.randint(2, 1 << lJ)
        T = 1 << lt
        zt_str = " ".join(rand_e(rng) for _ in range(lt))
        zj_str = " ".join(rand_e(rng) for _ in range(lJ))
        w_vals = [rng.randint(-65536, 65536) for _ in range(T)]
        if i % 2 == 0:
            u_vals = [rng.randint(-32767, 32767) for _ in range(dim)]
            add(
                f"STEER_EVAL_DELTA_DENSE_{i}",
                f"STEER_EVAL_DELTA 0 {dim} {dim} {lt} {lJ} {zt_str} {zj_str} "
                + " ".join(str(x) for x in w_vals) + " " + " ".join(str(x) for x in u_vals),
            )
        else:
            nnz = rng.randint(1, min(6, dim))
            idxs = sorted(rng.sample(range(dim), nnz))
            vals = [rng.randint(-32767, 32767) for _ in range(nnz)]
            add(
                f"STEER_EVAL_DELTA_SPARSE_{i}",
                f"STEER_EVAL_DELTA 1 {dim} {nnz} {lt} {lJ} {zt_str} {zj_str} "
                + " ".join(str(x) for x in w_vals) + " "
                + " ".join(str(x) for x in idxs) + " " + " ".join(str(x) for x in vals),
            )
        n_alg += 1

    # 7. Multi-slot steering site summation (`mi_steer_eval_site_delta_E` via `bind_mi_request`)
    n_site_delta = 0

    def fmt_tap_slot(slot):
        if slot is None:
            return "0"
        layer, site_id, rows, c_vals = slot
        return f"1 {layer} {site_id} {rows} " + " ".join(str(x) for x in c_vals)

    def fmt_steer_slot(slot):
        if slot is None:
            return "0"
        (layer, ws, rk, nnz, gm, fl, sts, sri, ts, te, al, sh, mw, mu, thr, payload) = slot
        hdr = f"1 {layer} {ws} {rk} {nnz} {gm} {fl} {sts} {sri} {ts} {te} {al} {sh} {mw} {mu} {thr}"
        if rk == 0:
            return hdr + " " + " ".join(str(x) for x in payload)
        idxs, vals = payload
        return hdr + " " + " ".join(str(x) for x in idxs) + " " + " ".join(str(x) for x in vals)

    def add_site_delta(label, target_layer, target_ws, dim, lt, lJ, req_r, req_e,
                       zt_list, zj_list, tap_slots, steer_slots, expected=None):
        nonlocal n_site_delta
        cmd = (
            f"STEER_SITE_DELTA {target_layer} {target_ws} {dim} {lt} {lJ} {req_r} {req_e} "
            + " ".join(zt_list) + " " + " ".join(zj_list) + " "
            + f"{len(tap_slots)} " + " ".join(fmt_tap_slot(t) for t in tap_slots) + " "
            + f"{len(steer_slots)} " + " ".join(fmt_steer_slot(s) for s in steer_slots)
        )
        add(label, cmd, expected)
        n_site_delta += 1

    # 7a. Dense CONST + Sparse COND_GT stacked at the same (layer=15, write_site=1)
    tap0_c = [10, 50, -5, 120, 80, -30, 0, 200]  # T=4, rows=2
    add_site_delta(
        "SITE_DELTA_DENSE_PLUS_SPARSE",
        15, 1, 6, 2, 3, 1, 4,
        [e_det_a, e_det_b], [e_p_minus_1, e_det_a, e_one],
        [(15, 0, 2, tap0_c)],
        [
            # Slot 0: DENSE CONST on reply span [1, 4)
            (15, 1, 0, 6, 0, 1, 0, 0, 0, 0, 12, 0, 64, 1024, 0, [100, -200, 300, -400, 0, 500]),
            # Slot 1: SPARSE COND_GT on row 1 (> 40)
            (15, 1, 1, 3, 1, 1, 0, 1, 0, 0, -25, 0, 64, 1024, 40, ([0, 2, 5], [-500, 777, -1024])),
        ],
    )

    # 7b. All 5 gate modes stacked at (layer=15, write_site=1) using heterogeneous active + inactive tap slots
    tap_het_0 = [100, -200, 300, -400]                        # L4,  site=0, rows=1, T=4
    tap_het_2 = [-50, 900, 25, -100, 600, 10, -800, 400]      # L15, site=1, rows=2, T=4
    all5_steers = [
        (15, 1, 0, 8, 0, 1, 0, 0, 0, 0, 7, 0, 64, 512, 0, [10, -20, 30, -40, 50, -60, 70, -80]),
        (15, 1, 1, 3, 1, 1, 0, 0, 0, 0, -15, 0, 64, 512, 50, ([1, 4, 7], [-512, 256, -128])),
        (15, 1, 0, 8, 2, 0, 2, 0, 0, 3, 19, 0, 64, 512, 0, [-100, 200, -300, 400, -500, 0, 1, -1]),
        (15, 1, 1, 2, 3, 1, 2, 1, 0, 0, -31, 0, 64, 512, 200, ([0, 6], [512, -512])),
        (15, 1, 0, 8, 4, 1, 2, 0, 0, 0, 5, 3, 64, 512, 0, [33, -44, 55, -66, 77, -88, 99, -111]),
    ]
    add_site_delta(
        "SITE_DELTA_ALL5_MODES_STACKED",
        15, 1, 8, 2, 3, 1, 4,
        [e_det_a, e_p_minus_1], [e_det_b, e_det_a, e_p_minus_1],
        [(4, 0, 1, tap_het_0), None, (15, 1, 2, tap_het_2)],
        all5_steers,
    )

    # 7c. Site filtering + inactive steer slots (querying L15/postFfn, L15/postAttn, L16/postFfn, L10/postFfn)
    mixed_steers = [
        (15, 1, 0, 4, 0, 1, 0, 0, 0, 0, 10, 0, 64, 1024, 0, [10, 20, 30, 40]),
        None,  # inactive slot
        (15, 0, 1, 2, 1, 1, 0, 0, 0, 0, -20, 0, 64, 1024, 0, ([0, 3], [500, -500])),
        (16, 1, 0, 4, 4, 0, 0, 0, 0, 4, 3, 2, 64, 1024, 0, [-100, 200, -300, 400]),
        (15, 1, 1, 2, 2, 0, 0, 0, 1, 4, -7, 0, 64, 1024, 150, ([1, 2], [-300, 600])),
    ]
    for q_name, ql, qws, qexp in [
        ("filter_L15_postFfn", 15, 1, None),
        ("filter_L15_postAttn", 15, 0, None),
        ("filter_L16_postFfn", 16, 1, None),
        ("filter_L10_no_match_zero", 10, 1, "0 0 0"),
    ]:
        add_site_delta(
            f"SITE_DELTA_{q_name}",
            ql, qws, 4, 2, 2, 0, 4,
            [e_det_a, e_det_b], [e_p_minus_1, e_det_a],
            [(4, 0, 1, tap_het_0)],
            mixed_steers,
            expected=qexp,
        )

    # 7d. Exact opposite-sign cancellation -> exact 0 0 0
    add_site_delta(
        "SITE_DELTA_EXACT_CANCEL",
        15, 1, 4, 2, 2, 0, 4,
        [e_det_a, e_det_b], [e_det_b, e_p_minus_1],
        [(15, 0, 1, [500, 500, 500, 500])],
        [
            (15, 1, 0, 4, 0, 1, 0, 0, 0, 0, 42, 0, 64, 1024, 0, [100, -200, 300, -400]),
            (15, 1, 0, 4, 1, 1, 0, 0, 0, 0, -42, 0, 64, 1024, 100, [100, -200, 300, -400]),
        ],
        expected="0 0 0",
    )

    # 7e. Benign zero-intervention multi-slot -> exact 0 0 0
    add_site_delta(
        "SITE_DELTA_BENIGN_ZERO",
        15, 1, 4, 2, 2, 0, 4,
        [e_p_minus_1, e_det_a], [e_det_b, e_one],
        [(15, 0, 1, [-100, -50, 0, 100])],
        [
            (15, 1, 0, 4, 1, 1, 0, 0, 0, 0, 64, 0, 64, 1024, 100, [1024, -1024, 512, -512]),
            (15, 1, 1, 2, 3, 1, 0, 0, 0, 0, -64, 0, 64, 1024, 100, ([0, 3], [-1024, 1024])),
        ],
        expected="0 0 0",
    )

    # 7f. Negative-boundary multi-slot (max negative alpha/u/C within delta cap 2^28)
    add_site_delta(
        "SITE_DELTA_NEG_BOUNDARY",
        15, 1, 4, 2, 2, 0, 4,
        [e_p_minus_1, e_det_a], [e_det_b, e_p_minus_1],
        [(15, 0, 1, [-(1 << 35), 0, -(1 << 35), 1 << 35])],
        [
            (15, 1, 0, 4, 0, 1, 0, 0, 0, 0, -65536, 0, 65536, 4096, 0, [-4096, 0, -4096, 4096]),
            (15, 1, 1, 2, 4, 1, 0, 0, 0, 0, -8192, 24, 8192, 32767, 0, ([0, 3], [-32767, -32767])),
        ],
    )

    # 7g. 10 randomized multi-slot site-delta trials mixing dense/sparse, all 5 gate modes, and heterogeneous taps
    for idx in range(10):
        lt = rng.choice([1, 2, 3])
        lJ = rng.choice([2, 3, 4])
        dim = rng.randint(2, 1 << lJ)
        T = 1 << lt
        req_r = rng.randint(0, T)
        req_e = rng.randint(req_r, T)
        zt_list = [rand_e(rng) for _ in range(lt)]
        zj_list = [rand_e(rng) for _ in range(lJ)]
        # Build 3 heterogeneous tap slots: slot 0 active (L4, site 0), slot 1 inactive, slot 2 active (L15, site 0)
        t0_rows = rng.randint(1, 3)
        t2_rows = rng.randint(1, 3)
        tap_slots = [
            (4, 0, t0_rows, [rng.randint(-10**9, 10**9) for _ in range(T * t0_rows)]),
            None,
            (15, 0, t2_rows, [rng.randint(-10**9, 10**9) for _ in range(T * t2_rows)]),
        ]
        n_st = rng.randint(2, 5)
        steer_slots = []
        for s_i in range(n_st):
            if s_i == 1 and idx % 3 == 0:
                steer_slots.append(None)
                continue
            s_layer = 15 if (s_i % 3 != 2) else 16
            s_ws = 1 if (s_i % 4 != 3) else 0
            rk = rng.choice([0, 1])
            gm = rng.randrange(5)
            fl = rng.choice([0, 1])
            if fl == 1:
                ts_v, te_v = 0, 0
            else:
                ts_v = rng.randint(0, T)
                te_v = rng.randint(ts_v, T)
            if gm == 0:
                sts, sri = 0, 0
            else:
                sts = rng.choice([0, 2])
                sri = rng.randrange(t0_rows if sts == 0 else t2_rows)
            mw = rng.choice([16, 256, 4096, 8192])
            mu = rng.choice([64, 1024, 32767])
            while mw * mu > (1 << 28):
                mu //= 2
            alpha = rng.randint(-mw, mw)
            shift = rng.choice([0, 4, 16, 32]) if gm == 4 else 0
            thr = rng.randint(-10**9, 10**9) if gm in (1, 2, 3) else 0
            if rk == 0:
                nnz = dim
                payload = [rng.randint(-mu, mu) for _ in range(dim)]
            else:
                nnz = rng.randint(1, min(6, dim))
                idxs = sorted(rng.sample(range(dim), nnz))
                vals = [rng.randint(-mu, mu) for _ in range(nnz)]
                payload = (idxs, vals)
            steer_slots.append((s_layer, s_ws, rk, nnz, gm, fl, sts, sri, ts_v, te_v, alpha, shift, mw, mu, thr, payload))
        add_site_delta(
            f"SITE_DELTA_RAND_{idx}(n_st={n_st},dim={dim},T={T})",
            15, 1, dim, lt, lJ, req_r, req_e, zt_list, zj_list, tap_slots, steer_slots,
        )

    lean_outs = run_lean_batch(cmds)
    cpp_outs = run_batch(CPP_BIN, cmds)

    mismatches = 0
    exp_failures = 0
    for idx, (label, lo, co) in enumerate(zip(labels, lean_outs, cpp_outs)):
        if lo == "ERR" or co == "ERR" or lo != co:
            mismatches += 1
            if mismatches <= 10:
                print(f"MISMATCH [{label}]:\n  Lean: {lo}\n  C++ : {co}")
        if idx in expected_map and lo != expected_map[idx]:
            exp_failures += 1
            if exp_failures <= 10:
                print(f"EXPECTED FAIL [{label}]: got {lo}, expected {expected_map[idx]}")

    print(f"Total differential checks executed : {len(cmds)}")
    print(f"  - Causality matrix (+ OOB enums) : {n_causal}")
    print(f"  - Shipped .tap files             : {len(parsed_taps)} (all accepted)")
    print(f"  - Tap bounds & overflow edges    : {len(tap_edge_cases)} (expected verified)")
    print(f"  - Shipped .steer files (real tap): {len(parsed_steers)} (all accepted)")
    print(f"  - Steer header/causal/enum edges : {len(steer_edge_cases)} (expected verified)")
    print(f"  - Heterogeneous tap-slot causal  : {n_causal_slots} (expected verified)")
    print(f"  - Binary parser SLTP/SLST/SLTC   : {len(sparse_idx_cases) + len(coords_range_cases)} (expected verified)")
    print(f"  - Gate eval traces (incl. 128b)  : {n_gates}")
    print(f"  - 192-bit Goldilocks E algebraic : {n_alg}")
    print(f"  - Multi-slot site delta sum (E)  : {n_site_delta}")
    print(f"Lean vs C++ mismatches             : {mismatches}")
    print(f"Expected-outcome failures          : {exp_failures}")

    if os.path.exists(CPP_BIN):
        os.remove(CPP_BIN)

    if mismatches > 0 or exp_failures > 0:
        sys.exit(1)
    print("PASS: 100% bit-exact agreement between Lean 4 specs and FlashProve C++ plan_rounds.h!")


if __name__ == "__main__":
    main()
