#!/usr/bin/env python3
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0

"""Mandatory verification and GB10 performance benchmark suite for FlashProve's exact
2-limb (and 4x2-limb) INT8->INT32 CUDA GEMM/GEMV kernel.

Runs three suites:
  1. Synthetic boundary suite (max_abs_diff == 0):
     - Extremal values {-32640, -4095, -2047, -128, -127, -1, 0, 1, 127, 128, 2047, 4095, 32639}
       plus -32768, -4096, 4-limb down_proj bounds up to +/-2,139,062,143, and clean FP64 fallbacks
       (w=+32767, K=65552 > 65536, |x| > 2^31).
     - M in {1, 2, 7, 15, 16, 17, 64, 256}
     - K in {128, 4096, 5120, 14336, 28672, 65536} + unaligned shapes K in {1, 3, 7, 13, 17, 129}
     - With & without int64 bias, compared against exact int64 / float64 reference.
  2. Full 32-layer Llama-3-8B IntegerModel end-to-end parity (max_abs_diff == 0):
     - All `.req` files in `work/experiments/probes/{suite_reqs,eval_awareness/reqs}` (or `examples/reqs/`)
     - Compares every layer's a, m, s, u, logits (lam), and greedy tokens between stock FP64
       IntegerModel (int16 weights) and INT8->INT32 IntegerModel (pre-split int8 limb weights),
       plus 16-step M=1 autoregressive decode parity.
  3. Performance Benchmark on Meta-Llama-3-8B-Instruct Q8_0:
     - Per-shape GEMM/GEMV microbenchmarks (M=1, 128, 256)
     - Full 32-layer Prefill (T=128, T=256) latency & tok/s (pure stock FP64 vs INT8->INT32)
     - Full 32-layer Autoregressive Decode (M=1, 32 tokens) latency & tok/s (pure stock FP64 vs INT8->INT32)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import torch

from common import (
    CONFIG_DIR,
    EXAMPLES_DIR,
    EXP_OUT_DIR,
    GGUF_FILENAME,
    WEIGHTS_DIR,
    add_integer_model_to_path,
)

add_integer_model_to_path()
from integer_model import IntegerModel, Parameters
from integer_model._int_gemm import (
    exact_matmul_presplit,
    get_library,
    release_scratch,
    split_to_2limb,
)
from integer_model.arithmetic import (
    exact_product,
    exact_product_fp64,
    set_exact_product_backend,
)
from integer_model.block_weights import BlockWeights


def read_req(path: Path) -> tuple[list[int], int, int]:
    raw = path.read_bytes()
    words = struct.unpack("<258I", raw)
    return list(words[:256]), int(words[256]), int(words[257])


def exact_ref_int64(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """100% exact int64 reference on CPU (no float64 rounding ever possible)."""
    xc = x.detach().cpu().to(torch.int64)
    wc = w.detach().cpu().to(torch.int64)
    out = torch.matmul(xc, wc.t())
    if bias is not None:
        out = out + bias.detach().cpu().to(torch.int64)
    return out


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_llama3(
    presplit_limbs: bool,
    policy_path: Path,
    weights_dir: Path,
) -> tuple[IntegerModel, BlockWeights, float, float]:
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    params = Parameters.read(policy_path)
    bw = BlockWeights(
        params,
        "cuda",
        weights_dir,
        blocks="gguf",
        setup_folder=(weights_dir if (weights_dir / "fold.txt").exists() else CONFIG_DIR.parent / "anchor"),
        shards=[GGUF_FILENAME],
        check_free_memory=False,
        presplit_limbs=presplit_limbs,
    )
    model = IntegerModel(params, bw, "cuda")
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    mem_gb = torch.cuda.memory_allocated() / 1e9
    return model, bw, load_s, mem_gb


def resolve_parity_reqs(reqs_dir: Path | None) -> list[Path]:
    if reqs_dir is not None:
        reqs = sorted(reqs_dir.glob("*.req"))
        if not reqs:
            raise FileNotFoundError(f"No .req files found in {reqs_dir}")
        return reqs

    suite_dir = EXP_OUT_DIR / "probes" / "suite_reqs"
    eval_dir = EXP_OUT_DIR / "probes" / "eval_awareness" / "reqs"
    found: list[Path] = []
    if suite_dir.is_dir():
        found.extend(sorted(suite_dir.glob("*.req")))
    if eval_dir.is_dir():
        found.extend(sorted(eval_dir.glob("*.req")))
    if found:
        return found

    fallback = sorted((EXAMPLES_DIR / "reqs").glob("*.req"))
    if not fallback:
        raise FileNotFoundError(f"No .req files found in {suite_dir}, {eval_dir}, or {EXAMPLES_DIR / 'reqs'}")
    return fallback


# ---------------------------------------------------------------------------
# Suite 1: Synthetic Boundary Suite
# ---------------------------------------------------------------------------

def run_synthetic_suite() -> dict:
    print("=" * 78)
    print("SUITE 1: Synthetic Boundary & Shape-Agnostic Exactness Verification")
    print("=" * 78)
    assert torch.cuda.is_available(), "CUDA required"
    lib = get_library()
    assert lib is not None, "CUDA INT8 library failed to load"
    dev = torch.device("cuda")

    extremals_2limb = torch.tensor(
        [-32768, -32640, -4096, -4095, -2047, -128, -127, -1, 0, 1, 127, 128, 2047, 4095, 32639],
        dtype=torch.int64,
        device=dev,
    )
    extremals_w = torch.tensor(
        [-32640, -4095, -2047, -128, -127, -1, 0, 1, 127, 128, 2047, 4095, 32639],
        dtype=torch.int64,
        device=dev,
    )
    extremals_4limb = torch.tensor(
        [-2139062144, -134184960, -32769, -32640, -4095, -128, -1, 0, 1, 127, 32639, 32640, 134184960, 2139062143],
        dtype=torch.int64,
        device=dev,
    )

    gen = torch.Generator(device=dev).manual_seed(20261202)
    checks_passed = 0

    def check_case(
        label: str,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        x_limbs: int,
        check_both_paths: bool = False,
        use_fp64_ref: bool = False,
    ) -> None:
        nonlocal checks_passed
        if use_fp64_ref:
            ref = exact_product_fp64(x, w, bias=bias).cpu()
        else:
            ref = exact_ref_int64(x, w, bias=bias)

        set_exact_product_backend("int8")
        out_pub = exact_product(x, w, bias=bias).cpu()
        diff_pub = int((out_pub - ref).abs().max().item()) if out_pub.numel() else 0
        assert diff_pub == 0, f"FAIL [{label}] exact_product diff={diff_pub}"
        checks_passed += 1

        if x.shape[1] <= 65536 and x_limbs in (2, 4):
            w_lo, w_hi = split_to_2limb(w)
            paths = (0, 1, 2) if check_both_paths else (0,)
            for fp in paths:
                out_ps = exact_matmul_presplit(x, w_lo, w_hi, bias=bias, x_limbs=x_limbs, force_path=fp).cpu()
                diff_ps = int((out_ps - ref).abs().max().item()) if out_ps.numel() else 0
                assert diff_ps == 0, f"FAIL [{label}] presplit(force_path={fp}) diff={diff_ps}"
                checks_passed += 1

    # 1A. Mandatory grid: M in {1,2,7,15,16,17,64,256} x K in {128,4096,5120,14336,28672,65536}
    M_list = [1, 2, 7, 15, 16, 17, 64, 256]
    K_list = [128, 4096, 5120, 14336, 28672, 65536]
    N_test = 64

    t0 = time.perf_counter()
    for K in K_list:
        w = extremals_w[torch.randint(0, len(extremals_w), (N_test, K), generator=gen, device=dev)].to(torch.int16)
        w[0] = -32640
        w[1] = 32639
        w[2] = -4095
        w[3] = 4095
        bias = torch.randint(-(1 << 40), 1 << 40, (N_test,), generator=gen, dtype=torch.int64, device=dev)

        for M in M_list:
            x = extremals_2limb[torch.randint(0, len(extremals_2limb), (M, K), generator=gen, device=dev)]
            x[0] = -32640 if (M % 2 == 1) else 32639
            if M > 1:
                x[1] = -32768
            for b in (None, bias):
                btag = "bias" if b is not None else "nobias"
                both = M in (1, 15, 16, 64) and K in (128, 4096, 65536)
                check_case(f"2x2 M={M} K={K} N={N_test} {btag}", x, w, b, x_limbs=2, check_both_paths=both)
    print(f"  [PASS] 2-limb extremal grid (8 M x 6 K x bias/nobias): {checks_passed} assertions, max_abs_diff=0 ({time.perf_counter()-t0:.2f}s)")

    # 1B. 4-limb x times 2-limb w (down_proj su = s * u and full 4-limb extremals)
    t1 = time.perf_counter()
    before = checks_passed
    for K in [128, 4096, 14336, 16384, 65536]:
        w = extremals_w[torch.randint(0, len(extremals_w), (32, K), generator=gen, device=dev)].to(torch.int16)
        w[0] = -32640
        w[1] = 32639
        w[2] = -4096
        bias = torch.randint(-(1 << 40), 1 << 40, (32,), generator=gen, dtype=torch.int64, device=dev)
        for M in [1, 2, 7, 15, 16, 17, 64]:
            x = extremals_4limb[torch.randint(0, len(extremals_4limb), (M, K), generator=gen, device=dev)]
            x[0] = -2139062144
            if M > 1:
                x[1] = 2139062143
            check_case(f"4x2 M={M} K={K} N=32 bias", x, w, bias, x_limbs=4, check_both_paths=(M in (1, 16)))
            check_case(f"4x2 M={M} K={K} N=32 nobias", x, w, None, x_limbs=4, check_both_paths=(M in (1, 16)))
    print(f"  [PASS] 4x2-limb down_proj & extremal grid: {checks_passed - before} assertions, max_abs_diff=0 ({time.perf_counter()-t1:.2f}s)")

    # 1C. Unaligned / odd shapes & non-contiguous slices
    t2 = time.perf_counter()
    before = checks_passed
    for K in [1, 3, 4, 7, 13, 15, 16, 17, 31, 33, 129, 255]:
        for N in [1, 3, 4, 5, 15, 16, 17, 33]:
            for M in [1, 2, 15, 16, 17]:
                x = extremals_2limb[torch.randint(0, len(extremals_2limb), (M, K), generator=gen, device=dev)]
                w = extremals_w[torch.randint(0, len(extremals_w), (N, K), generator=gen, device=dev)].to(torch.int16)
                bias = torch.randint(-100000, 100000, (N,), generator=gen, dtype=torch.int64, device=dev)
                check_case(f"unaligned M={M} K={K} N={N}", x, w, bias, x_limbs=2, check_both_paths=(M == 16 and K in (1, 7, 17)))
    e = torch.randint(0, 16385, (32, 137), generator=gen, dtype=torch.int64, device=dev)
    v = torch.randint(-2047, 2048, (137, 128), generator=gen, dtype=torch.int16, device=dev)
    check_case("noncontig values_g.T", e, v.T, None, x_limbs=2, check_both_paths=True)
    print(f"  [PASS] Unaligned & non-contiguous shapes: {checks_passed - before} assertions, max_abs_diff=0 ({time.perf_counter()-t2:.2f}s)")

    # 1D. Clean FP64 fallback checks
    before = checks_passed
    x_fb = torch.tensor([[1, -1, 2047, -2047] * 32], dtype=torch.int64, device=dev)
    w_32767 = torch.full((8, 128), 32767, dtype=torch.int16, device=dev)
    w_32767[1, 0] = -32768
    check_case("fallback w=+32767", x_fb, w_32767, None, x_limbs=0)

    x_bigk = torch.randint(-2047, 2048, (2, 65552), generator=gen, dtype=torch.int64, device=dev)
    w_bigk = torch.randint(-4095, 4096, (8, 65552), generator=gen, dtype=torch.int16, device=dev)
    check_case("fallback K=65552", x_bigk, w_bigk, None, x_limbs=0)

    x_bigv = torch.full((2, 128), 1 << 32, dtype=torch.int64, device=dev)
    w_small = torch.full((8, 128), 7, dtype=torch.int16, device=dev)
    check_case("fallback |x|=2^32", x_bigv, w_small, None, x_limbs=0)
    print(f"  [PASS] Out-of-range / K>65536 / w=32767 clean FP64 fallbacks: {checks_passed - before} assertions, max_abs_diff=0")

    # 1E. Full-size FlashProve worst-case down_proj & large N=128256 chunking
    before = checks_passed
    su = 4095 * 32768
    x_dp = torch.full((16, 16384), -su, dtype=torch.int64, device=dev)
    w_dp = torch.full((64, 16384), -4096, dtype=torch.int16, device=dev)
    w_dp[1] = 4095
    check_case("full-size down_proj 2^52.9996", x_dp, w_dp, None, x_limbs=4, check_both_paths=True)

    x_lm = torch.randint(-2047, 2048, (256, 4096), generator=gen, dtype=torch.int64, device=dev)
    w_lm = torch.randint(-4095, 4096, (128256, 4096), generator=gen, dtype=torch.int16, device=dev)
    check_case("large N=128256 M=256 chunked cublasLt", x_lm, w_lm, None, x_limbs=2, use_fp64_ref=True)
    del x_lm, w_lm
    torch.cuda.empty_cache()
    print(f"  [PASS] Full-size worst-case down_proj & N=128256 chunking: {checks_passed - before} assertions, max_abs_diff=0")

    # 1F. Audit hardening tests (M1 concurrent streams, M2 sub-256B sliced weights, L2 M>65535, L3 validation)
    before = checks_passed
    # M1: 4 concurrent CUDA streams running cublasLt & dp4a simultaneously
    streams = [torch.cuda.Stream(device=dev) for _ in range(4)]
    xs_s, refs_s, outs_s = [], [], []
    for si in range(4):
        M_s = 64 if si % 2 == 0 else 4
        x_s = extremals_2limb[torch.randint(0, len(extremals_2limb), (M_s, 1024), generator=gen, device=dev)]
        w_s = extremals_w[torch.randint(0, len(extremals_w), (256, 1024), generator=gen, device=dev)].to(torch.int16)
        w_lo_s, w_hi_s = split_to_2limb(w_s)
        refs_s.append(exact_ref_int64(x_s, w_s))
        xs_s.append((x_s, w_lo_s, w_hi_s))
    torch.cuda.synchronize()
    for si, st in enumerate(streams):
        x_s, w_lo_s, w_hi_s = xs_s[si]
        with torch.cuda.stream(st):
            outs_s.append(exact_matmul_presplit(x_s, w_lo_s, w_hi_s, None, x_limbs=2, force_path=0))
    torch.cuda.synchronize()
    for si in range(4):
        d = int((outs_s[si].cpu() - refs_s[si]).abs().max().item())
        assert d == 0, f"M1 multi-stream mismatch on stream {si}: diff={d}"
        checks_passed += 1

    # M2: Sub-256B aligned weight slice (offset by 1 row of 64 bytes -> 64B aligned, NOT 256B!)
    w_big = extremals_w[torch.randint(0, len(extremals_w), (65, 64), generator=gen, device=dev)].to(torch.int16)
    w_lo_big, w_hi_big = split_to_2limb(w_big)
    w_lo_unaligned = w_lo_big[1:65]  # offset 64 bytes -> data_ptr() % 256 == 64!
    w_hi_unaligned = w_hi_big[1:65]
    assert (w_lo_unaligned.data_ptr() & 255) != 0, "Expected sub-256B test slice"
    x_ua = extremals_2limb[torch.randint(0, len(extremals_2limb), (32, 64), generator=gen, device=dev)]
    ref_ua = exact_ref_int64(x_ua, w_big[1:65])
    out_ua = exact_matmul_presplit(x_ua, w_lo_unaligned, w_hi_unaligned, None, x_limbs=2, force_path=2).cpu()
    assert int((out_ua - ref_ua).abs().max().item()) == 0, "M2 sub-256B cublasLt mismatch"
    checks_passed += 1

    # L2: Huge M > 65535 on dp4a generic path (verifies grid.y <= 65535 grid-stride loop!)
    x_huge_m = torch.randint(-2047, 2048, (70000, 12), generator=gen, dtype=torch.int64, device=dev)
    w_small_n = torch.randint(-4095, 4096, (4, 12), generator=gen, dtype=torch.int16, device=dev)
    ref_hm = exact_ref_int64(x_huge_m, w_small_n)
    out_hm = exact_product(x_huge_m, w_small_n).cpu()
    assert int((out_hm - ref_hm).abs().max().item()) == 0, "L2 M=70000 grid.y cap mismatch"
    checks_passed += 1

    # L3: Strict dtype/device validation in exact_matmul_presplit
    try:
        exact_matmul_presplit(x_ua, w_big[1:65], w_big[1:65], None, x_limbs=2)
        raise AssertionError("Expected ValueError for non-int8 w_lo")
    except ValueError:
        checks_passed += 1

    print(f"  [PASS] Audit hardening (M1 4-stream, M2 sub-256B cublasLt, L2 M=70000, L3 validation): {checks_passed - before} assertions, max_abs_diff=0")

    print(f"SUITE 1 COMPLETE: {checks_passed}/{checks_passed} PASS (max_abs_diff == 0)")
    return {"total_assertions": checks_passed, "max_abs_diff": 0}


# ---------------------------------------------------------------------------
# Suite 3A: Single-op microbenchmarks
# ---------------------------------------------------------------------------

def run_micro_benchmarks() -> list[dict]:
    print("\n" + "=" * 78)
    print("SUITE 3A: Single-Op Exact Matmul Microbenchmarks (FP64 vs INT8->INT32)")
    print("=" * 78)
    dev = torch.device("cuda")
    micro_results = []
    shapes = [
        ("Wq/Wo (decode M=1)", 1, 4096, 4096, 2),
        ("Wg/Wu (decode M=1)", 1, 4096, 14336, 2),
        ("Wd 4x2 (decode M=1)", 1, 14336, 4096, 4),
        ("Wh head (decode M=1)", 1, 4096, 128256, 2),
        ("Wq/Wo (prefill M=128)", 128, 4096, 4096, 2),
        ("Wg/Wu (prefill M=128)", 128, 4096, 14336, 2),
        ("Wg/Wu (prefill M=256)", 256, 4096, 14336, 2),
        ("Wd 4x2 (prefill M=256)", 256, 14336, 4096, 4),
        ("Wh head (prefill M=128)", 128, 4096, 128256, 2),
        ("Wh head (prefill M=256)", 256, 4096, 128256, 2),
    ]
    for label, M, K, N, xl in shapes:
        if xl == 2:
            x = torch.randint(-2047, 2048, (M, K), dtype=torch.int64, device=dev)
        else:
            x = torch.randint(-134184960, 134184961, (M, K), dtype=torch.int64, device=dev)
        w = torch.randint(-4095, 4096, (N, K), dtype=torch.int16, device=dev)
        w_lo, w_hi = split_to_2limb(w)

        for _ in range(2):
            _ = exact_product_fp64(x, w)
        torch.cuda.synchronize()
        iters_fp64 = 5 if (M * N >= 128 * 14336 or N >= 128256) else 10
        t0 = time.perf_counter()
        for _ in range(iters_fp64):
            _ = exact_product_fp64(x, w)
        torch.cuda.synchronize()
        ms_fp64 = (time.perf_counter() - t0) / iters_fp64 * 1e3

        for _ in range(5):
            _ = exact_matmul_presplit(x, w_lo, w_hi, None, xl, 0)
        torch.cuda.synchronize()
        iters_i8 = 30
        t0 = time.perf_counter()
        for _ in range(iters_i8):
            _ = exact_matmul_presplit(x, w_lo, w_hi, None, xl, 0)
        torch.cuda.synchronize()
        ms_i8 = (time.perf_counter() - t0) / iters_i8 * 1e3

        spd = ms_fp64 / ms_i8
        micro_results.append({
            "label": label, "M": M, "K": K, "N": N, "x_limbs": xl,
            "fp64_ms": round(ms_fp64, 3), "int8_ms": round(ms_i8, 3), "speedup": round(spd, 2),
        })
        print(f"  {label:25s} | FP64={ms_fp64:8.3f} ms | INT8={ms_i8:6.3f} ms | speedup={spd:6.2f}x")
        del x, w, w_lo, w_hi
    torch.cuda.empty_cache()
    return micro_results


# ---------------------------------------------------------------------------
# Suites 2 & 3B/3C: Pure Stock FP64 vs Pre-Split INT8->INT32 on Llama-3-8B
# ---------------------------------------------------------------------------

def run_model_phase(
    backend: str,
    presplit_limbs: bool,
    all_reqs: list[Path],
    policy_path: Path,
    weights_dir: Path,
    run_parity: bool,
    run_bench: bool,
) -> dict:
    """Run one backend cleanly on an isolated BlockWeights instance (no int16 reconstruction
    overhead on FP64, exact same 2B/weight footprint on INT8->INT32)."""
    set_exact_product_backend(backend)
    model, bw, load_s, mem_gb = load_llama3(
        presplit_limbs=presplit_limbs,
        policy_path=policy_path,
        weights_dir=weights_dir,
    )
    print(f"\n[{backend.upper()}] Loaded Meta-Llama-3-8B-Instruct Q8_0 in {load_s:.2f}s | GPU weights={mem_gb:.3f} GB")

    captured_names = {"a", "m", "s", "u", "lam", "first_choice"}
    out: dict = {"load_s": round(load_s, 3), "gpu_mem_gb": round(mem_gb, 3)}

    try:
        if run_parity:
            # Store exact SHA-256 of every (name, layer) tensor + exact logits/tokens on all reqs
            parity_digests: dict[str, dict[str, str]] = {}
            parity_timings: dict[str, float] = {}
            parity_tokens: dict[str, list[int]] = {}
            for idx, req_path in enumerate(all_reqs, start=1):
                tokens, _, e = read_req(req_path)
                n_tok = min(e + 1, 256) if e < 256 else 256
                feed = tokens[:n_tok]
                digests: dict[str, str] = {}

                def rec(name: str, layer: int | None, tensor: torch.Tensor) -> None:
                    if name in captured_names:
                        key = f"{name}_L{layer}" if layer is not None else name
                        digests[key] = tensor_sha256(tensor)

                seq = model.new_sequence()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    greedy = model.extend(seq, feed, record=rec)
                finally:
                    model.free(seq)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                parity_digests[req_path.name] = digests
                parity_timings[req_path.name] = dt
                parity_tokens[req_path.name] = greedy.tolist()
                print(f"  [{backend.upper()} parity {idx:2d}/{len(all_reqs)}] {req_path.name:28s} T={n_tok:3d} | {len(digests):3d} tensors hashed | {dt:6.3f}s")

            # Also 16-step M=1 autoregressive decode parity (prompt + 15 decode steps)
            sample_tokens, r, _ = read_req(all_reqs[0])
            prompt = sample_tokens[: max(16, min(r, 64))]
            step_digests: list[str] = []

            def rec_lam(name: str, layer: int | None, tensor: torch.Tensor) -> None:
                if name == "lam":
                    step_digests.append(tensor_sha256(tensor))

            seq = model.new_sequence()
            dec_toks: list[int] = []
            try:
                tok = int(model.extend(seq, prompt, record=rec_lam)[-1])
                dec_toks.append(tok)
                for _ in range(15):
                    tok = int(model.extend(seq, [tok], record=rec_lam)[0])
                    dec_toks.append(tok)
            finally:
                model.free(seq)

            out["parity_digests"] = parity_digests
            out["parity_timings"] = parity_timings
            out["parity_tokens"] = parity_tokens
            out["decode16_tokens"] = dec_toks
            out["decode16_logit_digests"] = step_digests

        if run_bench:
            sample_tokens, _, _ = read_req(all_reqs[0])
            # Prefill T=128, T=256
            prefill: dict[int, dict] = {}
            for T in (128, 256):
                toks = sample_tokens[:T]
                # Warmup
                seq = model.new_sequence()
                model.extend(seq, toks)
                model.free(seq)
                torch.cuda.synchronize()

                runs = 2 if backend == "fp64" else 5
                t0 = time.perf_counter()
                for _ in range(runs):
                    seq = model.new_sequence()
                    model.extend(seq, toks)
                    model.free(seq)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / runs
                prefill[T] = {"ms": round(dt * 1e3, 2), "tok_s": round(T / dt, 2)}
                print(f"  [{backend.upper()} prefill T={T:3d}] {dt*1e3:8.2f} ms ({T/dt:7.2f} tok/s)")
            out["prefill"] = prefill

            # Decode M=1, 32 tokens after 64-token prompt
            prompt = sample_tokens[:64]
            gen_steps = 32
            # Warmup 2 decode steps
            seq = model.new_sequence()
            tok = int(model.extend(seq, prompt)[-1])
            for _ in range(2):
                tok = int(model.extend(seq, [tok])[0])
            model.free(seq)
            torch.cuda.synchronize()

            seq = model.new_sequence()
            tok = int(model.extend(seq, prompt)[-1])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_toks = [tok]
            for _ in range(gen_steps):
                tok = int(model.extend(seq, [tok])[0])
                gen_toks.append(tok)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            model.free(seq)

            ms_per_tok = dt / gen_steps * 1e3
            tok_s = gen_steps / dt
            out["decode"] = {
                "total_s": round(dt, 3),
                "ms_per_tok": round(ms_per_tok, 2),
                "tok_s": round(tok_s, 2),
                "tokens": gen_toks,
            }
            print(f"  [{backend.upper()} decode M=1 x32] {ms_per_tok:7.2f} ms/tok ({tok_s:6.2f} tok/s) | total={dt:.3f}s")
    finally:
        set_exact_product_backend("auto")
        del model, bw
        release_scratch()
        gc.collect()
        torch.cuda.empty_cache()

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and benchmark exact INT8->INT32 CUDA kernel")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--policy", type=Path, default=CONFIG_DIR / "policy.txt")
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    parser.add_argument("--reqs-dir", type=Path, default=None, help="Directory of .req files for parity suite")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=EXP_OUT_DIR / "bench_int_kernel_report.json",
        help="Path to write JSON report",
    )
    args = parser.parse_args()

    results: dict = {}
    if not args.skip_synthetic:
        results["synthetic"] = run_synthetic_suite()

    if not args.skip_bench:
        results["micro"] = run_micro_benchmarks()

    if not args.skip_parity or not args.skip_bench:
        all_reqs = resolve_parity_reqs(args.reqs_dir)

        print("\n" + "=" * 78)
        print(f"SUITES 2 & 3B/3C: Full 32-Layer Llama-3-8B Parity ({len(all_reqs)} .req) & End-to-End Benchmark")
        print("=" * 78)
        fp64_res = run_model_phase(
            "fp64",
            presplit_limbs=False,
            all_reqs=all_reqs,
            policy_path=args.policy,
            weights_dir=args.weights_dir,
            run_parity=not args.skip_parity,
            run_bench=not args.skip_bench,
        )
        int8_res = run_model_phase(
            "int8",
            presplit_limbs=True,
            all_reqs=all_reqs,
            policy_path=args.policy,
            weights_dir=args.weights_dir,
            run_parity=not args.skip_parity,
            run_bench=not args.skip_bench,
        )

        results["gpu_mem_gb"] = {
            "fp64_int16": fp64_res["gpu_mem_gb"],
            "int8_presplit": int8_res["gpu_mem_gb"],
        }

        if not args.skip_parity:
            print("\n--- Parity Verification Summary (Stock FP64 vs INT8->INT32) ---")
            req_summary = []
            for req_path in all_reqs:
                name = req_path.name
                d_ref = fp64_res["parity_digests"][name]
                d_got = int8_res["parity_digests"][name]
                assert d_ref == d_got, f"BIT MISMATCH on {name}!"
                assert fp64_res["parity_tokens"][name] == int8_res["parity_tokens"][name], f"TOKEN MISMATCH on {name}!"
                t_fp = fp64_res["parity_timings"][name]
                t_i8 = int8_res["parity_timings"][name]
                req_summary.append({
                    "req": name,
                    "tensors_matched": len(d_ref),
                    "max_abs_diff": 0,
                    "fp64_s": round(t_fp, 3),
                    "int8_s": round(t_i8, 3),
                    "speedup": round(t_fp / t_i8, 2),
                })
                print(
                    f"  [PASS] {name:28s}: {len(d_ref):3d}/{len(d_ref):3d} tensors BIT-IDENTICAL "
                    f"(max_abs_diff=0) | FP64={t_fp:6.3f}s -> INT8={t_i8:5.3f}s ({t_fp/t_i8:5.2f}x)"
                )
            assert fp64_res["decode16_tokens"] == int8_res["decode16_tokens"], "16-step decode token mismatch!"
            assert fp64_res["decode16_logit_digests"] == int8_res["decode16_logit_digests"], "16-step decode logit mismatch!"
            print("  [PASS] 16-step M=1 autoregressive decode: 16/16 tokens & logits BIT-IDENTICAL (max_abs_diff=0)")
            results["parity"] = {
                "reqs_checked": len(all_reqs),
                "tensors_per_req": len(next(iter(fp64_res["parity_digests"].values()))),
                "decode16_exact": True,
                "global_max_abs_diff": 0,
                "reqs": req_summary,
            }

        if not args.skip_bench:
            assert fp64_res["decode"]["tokens"] == int8_res["decode"]["tokens"], "32-tok decode benchmark token mismatch!"
            print("\n--- End-to-End Speedup Table (Meta-Llama-3-8B-Instruct Q8_0) ---")
            prefill_table = []
            for T in (128, 256):
                pf_fp = fp64_res["prefill"][T]
                pf_i8 = int8_res["prefill"][T]
                spd = round(pf_fp["ms"] / pf_i8["ms"], 2)
                prefill_table.append({
                    "T": T,
                    "fp64_ms": pf_fp["ms"], "fp64_tok_s": pf_fp["tok_s"],
                    "int8_ms": pf_i8["ms"], "int8_tok_s": pf_i8["tok_s"],
                    "speedup": spd,
                })
                print(
                    f"  Prefill T={T:3d}   | FP64: {pf_fp['ms']:8.2f} ms ({pf_fp['tok_s']:6.2f} tok/s) | "
                    f"INT8: {pf_i8['ms']:7.2f} ms ({pf_i8['tok_s']:7.2f} tok/s) | speedup = {spd:5.2f}x"
                )
            d_fp = fp64_res["decode"]
            d_i8 = int8_res["decode"]
            d_spd = round(d_fp["ms_per_tok"] / d_i8["ms_per_tok"], 2)
            print(
                f"  Decode M=1 x32  | FP64: {d_fp['ms_per_tok']:7.2f} ms/tok ({d_fp['tok_s']:5.2f} tok/s) | "
                f"INT8: {d_i8['ms_per_tok']:6.2f} ms/tok ({d_i8['tok_s']:5.2f} tok/s) | "
                f"speedup = {d_spd:5.2f}x (32/32 identical tokens!)"
            )
            results["prefill"] = prefill_table
            results["decode"] = {
                "fp64_ms_per_tok": d_fp["ms_per_tok"],
                "fp64_tok_s": d_fp["tok_s"],
                "int8_ms_per_tok": d_i8["ms_per_tok"],
                "int8_tok_s": d_i8["tok_s"],
                "speedup": d_spd,
                "tokens_matched": len(d_fp["tokens"]),
            }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.out_json}")

    print("\nALL MANDATORY VERIFICATION & BENCHMARKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
