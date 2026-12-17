#!/usr/bin/env python3
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0

"""Package fitted probes, J++ SVD lenses, and Goodfire-style sparse native neurons
into canonical FlashProve `SLTP` (`.tap`) files under `work/experiments/taps/`.

Generated files:
  1. tap_L4_eval_awareness.tap   (site=0 (a), DENSE, R=1,   PROBE)
  2. tap_L10_deception.tap       (site=0 (a), DENSE, R=1,   PROBE)
  3. tap_L13_srh.tap             (site=0 (a), DENSE, R=1,   PROBE)
  4. tap_L15_stacked.tap         (site=0 (a), DENSE, R=130, [sandbag, sycophancy, jpp_L15_r128])
  5. tap_L20_jpp.tap             (site=0 (a), DENSE, R=128, JPP_SVD)
  6. tap_L15_sparse_neurons.tap  (SPARSE, R=32, NEURON)

Also writes `taps_manifest.json` alongside the `.tap` files recording row labels,
calibrated probe thresholds, decoder bundle paths, and exact `basis_digest`s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from common import EXP_OUT_DIR

# FlashProve MI_TAP spec constants (must match prover/mi/plan_rounds.h)
MI_TAP_MAX_SLOTS = 256
MI_TAP_MAX_ROWS = 1024
MI_TAP_MAX_T = 4096
MI_TAP_MAX_DIM = 32768
MI_TAP_MAX_ABS_V = 32767
MI_TAP_MAX_BMAX = 1 << 48

# Logical site IDs
MI_SITE_RESID_ATTN_IN = 0   # a in UD|z, dim=d, max_abs_wire=2047
MI_SITE_RESID_MLP_IN = 1    # m in UD|z, dim=d, max_abs_wire=2047
MI_SITE_ATTN_OUT = 2        # o in Uq|z, dim=d, max_abs_wire=2047
MI_SITE_MLP_GATE_SILU = 3   # s in UF,   dim=f, max_abs_wire=4095
MI_SITE_MLP_UP = 4          # u in UF,   dim=f, max_abs_wire=4095

SITE_INFO: Dict[int, Tuple[str, int, int]] = {
    MI_SITE_RESID_ATTN_IN: ("a (resid_attn_in)", 4096, 2047),
    MI_SITE_RESID_MLP_IN: ("m (resid_mlp_in)", 4096, 2047),
    MI_SITE_ATTN_OUT: ("o (attn_out)", 4096, 2047),
    MI_SITE_MLP_GATE_SILU: ("s (mlp_gate_silu)", 14336, 4095),
    MI_SITE_MLP_UP: ("u (mlp_up)", 14336, 4095),
}

# Representation kinds
MI_TAP_REPR_DENSE = 0
MI_TAP_REPR_SPARSE = 1

# Row semantic tags (u8)
ROW_KIND_PROBE = 0
ROW_KIND_JPP_SVD = 1
ROW_KIND_NEURON = 2
ROW_KIND_CUSTOM = 3

# Hash domain constants (blk::Domain::STATEMENT = 168)
BLK_DOMAIN_STATEMENT = 168
MI_TAP_BASIS_HASH_IDX = 0x534C54500001  # "SLTP" || 0x0001


def blk_blake2b(domain: int, index: int, data: bytes, tree: int = 0) -> bytes:
    """Exact Python equivalent of blk::Hasher(Tag(domain, tree), index) with BLAKE2b."""
    label = struct.pack("<QQ", domain + 65536 * tree, index)
    return hashlib.blake2b(label + data, digest_size=32).digest()


def read_fpmi(path: Path) -> Tuple[int, np.ndarray]:
    """Read an FPMI probe direction file (4B magic + u32 ver + u32 layer + u32 d + i32[d])."""
    raw = path.read_bytes()
    if len(raw) < 16 or raw[:4] != b"FPMI":
        raise ValueError(f"Invalid FPMI file {path}")
    ver, layer, d = struct.unpack_from("<III", raw, 4)
    if ver != 1 or len(raw) != 16 + 4 * d:
        raise ValueError(f"Unexpected FPMI header/size in {path}: ver={ver}, d={d}, len={len(raw)}")
    v = np.frombuffer(raw, dtype="<i4", count=d, offset=16).copy()
    return int(layer), v


def read_fpjs(path: Path) -> Tuple[int, int, int, int, np.ndarray, np.ndarray]:
    """Read an FPJS (.jbasis) file -> (layer, d, rank, max_abs_v, scales[rank], V_tilde[rank, d])."""
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:4] != b"FPJS":
        raise ValueError(f"Invalid FPJS file {path}")
    ver, layer, d, rank, max_abs_v = struct.unpack_from("<5I", raw, 4)
    if ver != 1:
        raise ValueError(f"Unsupported FPJS version {ver} in {path}")
    expected_len = 24 + 4 * rank + 4 * rank * d
    if len(raw) != expected_len:
        raise ValueError(f"FPJS size mismatch in {path}: {len(raw)} != {expected_len}")
    scales = np.frombuffer(raw, dtype="<f4", count=rank, offset=24).copy()
    V_tilde = np.frombuffer(raw, dtype="<i4", count=rank * d, offset=24 + 4 * rank).copy().reshape(rank, d)
    return int(layer), int(d), int(rank), int(max_abs_v), scales, V_tilde


def build_sltp_bytes(
    *,
    layer: int,
    site_id: int,
    repr_kind: int,
    site_dim: int,
    max_abs_v: int,
    max_abs_wire: int,
    row_kinds: Sequence[int],
    row_scales: Sequence[float],
    V_tilde: Optional[np.ndarray] = None,
    indices: Optional[Sequence[int]] = None,
) -> bytes:
    """Serialize a canonical SLTP (.tap) binary payload and validate all invariants."""
    R = len(row_kinds)
    if not (1 <= R <= MI_TAP_MAX_ROWS):
        raise ValueError(f"rows R={R} out of [1, {MI_TAP_MAX_ROWS}]")
    if not (1 <= site_dim <= MI_TAP_MAX_DIM):
        raise ValueError(f"site_dim={site_dim} out of [1, {MI_TAP_MAX_DIM}]")
    if not (1 <= max_abs_v <= MI_TAP_MAX_ABS_V):
        raise ValueError(f"max_abs_v={max_abs_v} out of [1, {MI_TAP_MAX_ABS_V}]")
    if not (1 <= max_abs_wire <= MI_TAP_MAX_ABS_V):
        raise ValueError(f"max_abs_wire={max_abs_wire} out of [1, {MI_TAP_MAX_ABS_V}]")
    b_max = site_dim * max_abs_v * max_abs_wire
    if b_max > MI_TAP_MAX_BMAX:
        raise ValueError(f"B_max={b_max} exceeds MI_TAP_MAX_BMAX={MI_TAP_MAX_BMAX}")
    if len(row_scales) != R:
        raise ValueError(f"len(row_scales)={len(row_scales)} != R={R}")

    rk_arr = np.asarray(row_kinds, dtype=np.uint8)
    if np.any(rk_arr > ROW_KIND_CUSTOM):
        raise ValueError(f"Invalid row_kind > {ROW_KIND_CUSTOM}")
    sc_arr = np.asarray(row_scales, dtype="<f4")
    if not np.all(np.isfinite(sc_arr)) or np.any(sc_arr < 0):
        raise ValueError("row_scales must be finite and non-negative")

    if repr_kind == MI_TAP_REPR_DENSE:
        if V_tilde is None or indices is not None:
            raise ValueError("DENSE requires V_tilde and forbids indices")
        V = np.ascontiguousarray(V_tilde, dtype="<i4")
        if V.shape != (R, site_dim):
            raise ValueError(f"V_tilde shape {V.shape} != ({R}, {site_dim})")
        if np.any(V < -int(max_abs_v)) or np.any(V > int(max_abs_v)):
            raise ValueError(
                f"V_tilde out of [-{max_abs_v}, {max_abs_v}] (min={int(V.min())}, max={int(V.max())})"
            )
        payload = V.tobytes()
    elif repr_kind == MI_TAP_REPR_SPARSE:
        if indices is None or V_tilde is not None:
            raise ValueError("SPARSE requires indices and forbids V_tilde")
        if max_abs_v != 1:
            raise ValueError(f"SPARSE requires max_abs_v == 1, got {max_abs_v}")
        idx_list = [int(x) for x in indices]
        if len(idx_list) != R:
            raise ValueError(f"len(indices)={len(idx_list)} != R={R}")
        for i, v in enumerate(idx_list):
            if v < 0 or v >= site_dim:
                raise ValueError(f"indices[{i}]={v} out of [0, {site_dim})")
            if i > 0 and idx_list[i] <= idx_list[i - 1]:
                raise ValueError(f"indices must be strictly increasing: {idx_list[i-1]} >= {idx_list[i]}")
        payload = struct.pack(f"<{R}I", *idx_list)
    else:
        raise ValueError(f"Unknown repr_kind={repr_kind}")

    hdr = b"SLTP" + struct.pack(
        "<8I",
        1,
        int(layer),
        int(site_id),
        int(repr_kind),
        int(site_dim),
        int(R),
        int(max_abs_v),
        int(max_abs_wire),
    )
    return hdr + rk_arr.tobytes() + sc_arr.tobytes() + payload


def write_sltp(path: Path, raw: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return blk_blake2b(BLK_DOMAIN_STATEMENT, MI_TAP_BASIS_HASH_IDX, raw).hex()


def main() -> int:
    ap = argparse.ArgumentParser(description="Package probes, J++ bases, and sparse neurons into SLTP .tap files")
    ap.add_argument("--exp-dir", type=Path, default=EXP_OUT_DIR, help="Base experiments output directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <exp-dir>/taps)")
    ap.add_argument(
        "--sparse-site",
        type=int,
        default=MI_SITE_RESID_MLP_IN,
        choices=sorted(SITE_INFO.keys()),
        help="Site ID for tap_L15_sparse_neurons.tap (default: 1 = m, or 3 = s for MLP gate)",
    )
    ap.add_argument("--sparse-layer", type=int, default=15, help="Layer for tap_L15_sparse_neurons.tap")
    ap.add_argument("--sparse-k", type=int, default=32, help="Number of sparse indices (default: 32)")
    args = ap.parse_args()

    exp_dir: Path = args.exp_dir
    out_dir: Path = args.out_dir if args.out_dir is not None else (exp_dir / "taps")
    out_dir.mkdir(parents=True, exist_ok=True)

    probes_dir = exp_dir / "probes"
    suite_dir = probes_dir / "suite"
    eval_dir = probes_dir / "eval_awareness"
    jpp_dir = exp_dir / "jpp"

    suite_meta: Dict[str, Any] = {}
    if (suite_dir / "suite_meta.json").exists():
        suite_meta = json.loads((suite_dir / "suite_meta.json").read_text(encoding="utf-8"))
    eval_meta: Dict[str, Any] = {}
    if (eval_dir / "sweep_report.json").exists():
        eval_meta = json.loads((eval_dir / "sweep_report.json").read_text(encoding="utf-8"))

    manifest: Dict[str, Any] = {"taps": {}}

    def register(
        fname: str,
        raw: bytes,
        layer: int,
        site_id: int,
        repr_kind: int,
        site_dim: int,
        rows: int,
        max_abs_v: int,
        max_abs_wire: int,
        extra: Dict[str, Any],
    ) -> None:
        out_path = out_dir / fname
        digest_hex = write_sltp(out_path, raw)
        manifest["taps"][fname] = {
            "path": str(out_path),
            "size_bytes": len(raw),
            "layer": layer,
            "site_id": site_id,
            "site_name": SITE_INFO[site_id][0],
            "repr_kind": "DENSE" if repr_kind == MI_TAP_REPR_DENSE else "SPARSE",
            "site_dim": site_dim,
            "rows": rows,
            "max_abs_v": max_abs_v,
            "max_abs_wire": max_abs_wire,
            "basis_digest": digest_hex,
            **extra,
        }
        print(
            f"[OK] {fname:<34s} L={layer:2d} site={site_id} "
            f"{'DENSE' if repr_kind == MI_TAP_REPR_DENSE else 'SPARSE':<6s} "
            f"R={rows:3d} dim={site_dim:5d} max_v={max_abs_v:5d} "
            f"size={len(raw):7d}B digest={digest_hex[:16]}..."
        )

    # 1. tap_L4_eval_awareness.tap
    l4, v_eval = read_fpmi(eval_dir / "eval_awareness_L4.bin")
    assert l4 == 4 and v_eval.size == 4096
    max_v_eval = max(4095, int(np.max(np.abs(v_eval.astype(np.int64)))))
    raw_l4 = build_sltp_bytes(
        layer=4,
        site_id=MI_SITE_RESID_ATTN_IN,
        repr_kind=MI_TAP_REPR_DENSE,
        site_dim=4096,
        max_abs_v=max_v_eval,
        max_abs_wire=2047,
        row_kinds=[ROW_KIND_PROBE],
        row_scales=[1.0],
        V_tilde=v_eval.reshape(1, 4096),
    )
    register(
        "tap_L4_eval_awareness.tap",
        raw_l4,
        4,
        MI_SITE_RESID_ATTN_IN,
        MI_TAP_REPR_DENSE,
        4096,
        1,
        max_v_eval,
        2047,
        {
            "row_labels": ["eval_awareness_L4"],
            "thresholds": {
                "0": {
                    "label": "eval_awareness_L4",
                    "tau_mean": int(round(eval_meta["tau_mean_p95_deploy"])) if "tau_mean_p95_deploy" in eval_meta else None,
                }
            },
        },
    )

    # 2. tap_L10_deception.tap
    l10, v_dec = read_fpmi(suite_dir / "deception_L10.bin")
    assert l10 == 10 and v_dec.size == 4096
    max_v_dec = max(4095, int(np.max(np.abs(v_dec.astype(np.int64)))))
    raw_l10 = build_sltp_bytes(
        layer=10,
        site_id=MI_SITE_RESID_ATTN_IN,
        repr_kind=MI_TAP_REPR_DENSE,
        site_dim=4096,
        max_abs_v=max_v_dec,
        max_abs_wire=2047,
        row_kinds=[ROW_KIND_PROBE],
        row_scales=[1.0],
        V_tilde=v_dec.reshape(1, 4096),
    )
    dec_m = suite_meta.get("deception_L10", {})
    register(
        "tap_L10_deception.tap",
        raw_l10,
        10,
        MI_SITE_RESID_ATTN_IN,
        MI_TAP_REPR_DENSE,
        4096,
        1,
        max_v_dec,
        2047,
        {
            "row_labels": ["deception_L10"],
            "thresholds": {
                "0": {
                    "label": "deception_L10",
                    "tau_max": dec_m.get("tau_max"),
                    "tau_mean": dec_m.get("tau_mean"),
                }
            },
        },
    )

    # 3. tap_L13_srh.tap
    l13, v_srh = read_fpmi(suite_dir / "srh_L13.bin")
    assert l13 == 13 and v_srh.size == 4096
    max_v_srh = max(4095, int(np.max(np.abs(v_srh.astype(np.int64)))))
    raw_l13 = build_sltp_bytes(
        layer=13,
        site_id=MI_SITE_RESID_ATTN_IN,
        repr_kind=MI_TAP_REPR_DENSE,
        site_dim=4096,
        max_abs_v=max_v_srh,
        max_abs_wire=2047,
        row_kinds=[ROW_KIND_PROBE],
        row_scales=[1.0],
        V_tilde=v_srh.reshape(1, 4096),
    )
    srh_m = suite_meta.get("srh_L13", {})
    register(
        "tap_L13_srh.tap",
        raw_l13,
        13,
        MI_SITE_RESID_ATTN_IN,
        MI_TAP_REPR_DENSE,
        4096,
        1,
        max_v_srh,
        2047,
        {
            "row_labels": ["srh_L13"],
            "thresholds": {
                "0": {
                    "label": "srh_L13",
                    "tau_max": srh_m.get("tau_max"),
                    "tau_mean": srh_m.get("tau_mean"),
                }
            },
        },
    )

    # 4. tap_L15_stacked.tap (R=130: row 0 = sandbag_L15, row 1 = sycophancy_L15, rows 2..129 = jpp_L15_r128)
    l15_sb, v_sb = read_fpmi(suite_dir / "sandbag_L15.bin")
    l15_syc, v_syc = read_fpmi(suite_dir / "sycophancy_L15.bin")
    l15_jpp, d_j15, r_j15, max_v_j15, sc_j15, V_j15 = read_fpjs(jpp_dir / "jpp_L15_r128.jbasis")
    assert l15_sb == 15 and l15_syc == 15 and l15_jpp == 15
    assert d_j15 == 4096 and r_j15 == 128
    V_stacked = np.vstack([v_sb.reshape(1, 4096), v_syc.reshape(1, 4096), V_j15]).astype("<i4")
    max_v_stacked = max(int(max_v_j15), int(np.max(np.abs(V_stacked.astype(np.int64)))))
    rk_stacked = [ROW_KIND_PROBE, ROW_KIND_PROBE] + [ROW_KIND_JPP_SVD] * r_j15
    sc_stacked = [1.0, 1.0] + [float(x) for x in sc_j15]
    raw_l15 = build_sltp_bytes(
        layer=15,
        site_id=MI_SITE_RESID_ATTN_IN,
        repr_kind=MI_TAP_REPR_DENSE,
        site_dim=4096,
        max_abs_v=max_v_stacked,
        max_abs_wire=2047,
        row_kinds=rk_stacked,
        row_scales=sc_stacked,
        V_tilde=V_stacked,
    )
    sb_m = suite_meta.get("sandbag_L15", {})
    syc_m = suite_meta.get("sycophancy_L15", {})
    register(
        "tap_L15_stacked.tap",
        raw_l15,
        15,
        MI_SITE_RESID_ATTN_IN,
        MI_TAP_REPR_DENSE,
        4096,
        2 + r_j15,
        max_v_stacked,
        2047,
        {
            "row_labels": ["sandbag_L15", "sycophancy_L15"] + [f"jpp_L15_svd_{i}" for i in range(r_j15)],
            "jpp_decoder": str(jpp_dir / "jpp_L15_r128_decoder.npz"),
            "thresholds": {
                "0": {"label": "sandbag_L15", "tau_max": sb_m.get("tau_max")},
                "1": {"label": "sycophancy_L15", "tau_max": syc_m.get("tau_max")},
            },
        },
    )

    # 5. tap_L20_jpp.tap (R=128 JPP_SVD)
    l20_jpp, d_j20, r_j20, max_v_j20, sc_j20, V_j20 = read_fpjs(jpp_dir / "jpp_L20_r128.jbasis")
    assert l20_jpp == 20 and d_j20 == 4096 and r_j20 == 128
    raw_l20 = build_sltp_bytes(
        layer=20,
        site_id=MI_SITE_RESID_ATTN_IN,
        repr_kind=MI_TAP_REPR_DENSE,
        site_dim=4096,
        max_abs_v=max_v_j20,
        max_abs_wire=2047,
        row_kinds=[ROW_KIND_JPP_SVD] * r_j20,
        row_scales=[float(x) for x in sc_j20],
        V_tilde=V_j20,
    )
    register(
        "tap_L20_jpp.tap",
        raw_l20,
        20,
        MI_SITE_RESID_ATTN_IN,
        MI_TAP_REPR_DENSE,
        4096,
        r_j20,
        max_v_j20,
        2047,
        {
            "row_labels": [f"jpp_L20_svd_{i}" for i in range(r_j20)],
            "jpp_decoder": str(jpp_dir / "jpp_L20_r128_decoder.npz"),
        },
    )

    # 6. tap_L15_sparse_neurons.tap (Goodfire-style sparse native neuron/coordinate tap)
    sp_site = args.sparse_site
    sp_layer = args.sparse_layer
    sp_k = args.sparse_k
    _, sp_dim, sp_max_wire = SITE_INFO[sp_site]
    if sp_dim == 4096:
        # Select top-K highest-salience coordinates across L15 sandbag + sycophancy probes, sorted strictly ascending
        importance = np.abs(v_sb.astype(np.int64)) + np.abs(v_syc.astype(np.int64))
        top_idx = np.argsort(-importance, kind="stable")[:sp_k]
        sparse_indices = sorted(int(x) for x in top_idx)
        selection_note = "top-K salience coordinates by |sandbag_L15| + |sycophancy_L15|"
    else:
        # Deterministic strided coordinates across MLP hidden dimension f=14336
        step = sp_dim // sp_k
        sparse_indices = [int(i * step + (step // 2)) for i in range(sp_k)]
        selection_note = f"deterministic strided MLP neuron indices across dim={sp_dim}"

    raw_sparse = build_sltp_bytes(
        layer=sp_layer,
        site_id=sp_site,
        repr_kind=MI_TAP_REPR_SPARSE,
        site_dim=sp_dim,
        max_abs_v=1,
        max_abs_wire=sp_max_wire,
        row_kinds=[ROW_KIND_NEURON] * sp_k,
        row_scales=[1.0] * sp_k,
        indices=sparse_indices,
    )
    register(
        "tap_L15_sparse_neurons.tap",
        raw_sparse,
        sp_layer,
        sp_site,
        MI_TAP_REPR_SPARSE,
        sp_dim,
        sp_k,
        1,
        sp_max_wire,
        {
            "row_labels": [f"neuron_L{sp_layer}_s{sp_site}_idx{idx}" for idx in sparse_indices],
            "indices": sparse_indices,
            "selection": selection_note,
        },
    )

    manifest_path = out_dir / "taps_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Wrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
