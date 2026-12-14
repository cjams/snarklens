"""Build and inspect canonical SNARKLens SLTP (.tap) and SLST (.steer) specs."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Sequence

import numpy as np

BLK_DOMAIN_STATEMENT = 168
MI_TAP_BASIS_HASH_IDX = 0x534C54500001
MI_STEER_HASH_SPEC = 0x534C53540001

MI_TAP_REPR_DENSE = 0
MI_TAP_REPR_SPARSE = 1

ROW_KIND_PROBE = 0
ROW_KIND_JPP_SVD = 1
ROW_KIND_NEURON = 2
ROW_KIND_CUSTOM = 3

MI_SITE_DIMS = {
    0: (4096, 2047),   # a: post-RMSNorm attn input
    1: (4096, 2047),   # m: post-RMSNorm FFN input
    2: (4096, 2047),   # o: attn output
    3: (14336, 4095),  # s: MLP gate SiLU
    4: (14336, 4095),  # u: MLP up
}


def blk_blake2b_hex(domain: int, index: int, data: bytes, tree: int = 0) -> str:
    """Match FlashProve blk::Hasher(Tag(domain, tree), index) BLAKE2b-256 digest."""
    label = struct.pack("<QQ", domain + 65536 * tree, index)
    return hashlib.blake2b(label + data, digest_size=32).hexdigest()


def tap_spec_digest(raw: bytes) -> str:
    return blk_blake2b_hex(BLK_DOMAIN_STATEMENT, MI_TAP_BASIS_HASH_IDX, raw)


def steer_spec_digest(raw: bytes) -> str:
    return blk_blake2b_hex(BLK_DOMAIN_STATEMENT, MI_STEER_HASH_SPEC, raw)


def quantize_unit_vector(vec: np.ndarray, max_abs: int = 4095) -> tuple[np.ndarray, float]:
    """Quantize a 1D float vector to int32 in [-max_abs, max_abs] preserving direction."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Vector must be non-empty and finite.")
    peak = float(np.max(np.abs(arr)))
    if peak == 0.0:
        raise ValueError("Vector cannot be all zeros.")
    scale = peak / float(max_abs)
    q = np.rint(arr / scale).astype(np.int32)
    q = np.clip(q, -max_abs, max_abs)
    return q, scale


def build_dense_tap_bytes(
    *,
    layer: int,
    site_id: int,
    vectors: np.ndarray,
    max_abs_v: int = 4095,
    row_kind: int = ROW_KIND_CUSTOM,
) -> bytes:
    """Serialize a canonical DENSE SLTP (.tap) binary from float or int vectors (R, D)."""
    if site_id not in MI_SITE_DIMS:
        raise ValueError(f"Invalid site_id={site_id} (expected 0..4).")
    if not (0 <= layer <= 31):
        raise ValueError(f"Invalid layer={layer} (expected 0..31).")
    site_dim, max_abs_wire = MI_SITE_DIMS[site_id]
    mat = np.asarray(vectors)
    if mat.ndim == 1:
        mat = mat[None, :]
    if mat.ndim != 2 or mat.shape[1] != site_dim:
        raise ValueError(f"Expected vector shape (R, {site_dim}), got {mat.shape}.")
    R = mat.shape[0]
    if not (1 <= R <= 1024):
        raise ValueError(f"Row count R={R} out of [1, 1024].")

    V_tilde = np.zeros((R, site_dim), dtype="<i4")
    scales = np.zeros((R,), dtype="<f4")
    for i in range(R):
        q, sc = quantize_unit_vector(mat[i], max_abs=max_abs_v)
        V_tilde[i] = q
        scales[i] = sc

    rk = np.full((R,), row_kind, dtype=np.uint8)
    hdr = b"SLTP" + struct.pack(
        "<8I",
        1,
        int(layer),
        int(site_id),
        MI_TAP_REPR_DENSE,
        int(site_dim),
        int(R),
        int(max_abs_v),
        int(max_abs_wire),
    )
    return hdr + rk.tobytes() + scales.tobytes() + V_tilde.tobytes()


def build_sparse_tap_bytes(
    *,
    layer: int,
    site_id: int,
    indices: Sequence[int],
    row_kind: int = ROW_KIND_NEURON,
) -> bytes:
    """Serialize a canonical SPARSE SLTP (.tap) binary for strictly increasing indices."""
    if site_id not in MI_SITE_DIMS:
        raise ValueError(f"Invalid site_id={site_id} (expected 0..4).")
    if not (0 <= layer <= 31):
        raise ValueError(f"Invalid layer={layer} (expected 0..31).")
    site_dim, max_abs_wire = MI_SITE_DIMS[site_id]
    uniq = sorted({int(i) for i in indices})
    if not uniq or len(uniq) > 1024:
        raise ValueError("Sparse tap requires 1..1024 unique neuron indices.")
    for idx in uniq:
        if idx < 0 or idx >= site_dim:
            raise ValueError(f"Neuron index {idx} out of [0, {site_dim}).")
    R = len(uniq)
    rk = np.full((R,), row_kind, dtype=np.uint8)
    scales = np.ones((R,), dtype="<f4")
    hdr = b"SLTP" + struct.pack(
        "<8I",
        1,
        int(layer),
        int(site_id),
        MI_TAP_REPR_SPARSE,
        int(site_dim),
        int(R),
        1,  # SPARSE requires max_abs_v == 1
        int(max_abs_wire),
    )
    return hdr + rk.tobytes() + scales.tobytes() + struct.pack(f"<{R}I", *uniq)


def rebuild_steer_with_overrides(
    base_steer_path: Path,
    *,
    alpha: int | None = None,
    threshold: int | None = None,
    gate_mode: int | None = None,
    src_tap_slot: int | None = None,
    src_row_idx: int | None = None,
) -> bytes:
    """Clone an existing .steer spec and apply Neuronpedia-style strength (alpha) or threshold (tau) overrides."""
    from integer_model import build_steer_spec_bytes, parse_steer_spec
    from integer_model._mi_steer import (
        MI_STEER_GATE_CONST,
        MI_STEER_REPR_DENSE,
        MI_STEER_REPR_SPARSE,
    )

    spec = parse_steer_spec(base_steer_path)
    new_gate = spec.gate_mode if gate_mode is None else int(gate_mode)
    new_alpha = spec.alpha if alpha is None else int(alpha)
    new_thresh = spec.threshold if threshold is None else int(threshold)
    new_slot = 0 if new_gate == MI_STEER_GATE_CONST else (spec.src_tap_slot if src_tap_slot is None else int(src_tap_slot))
    new_row = 0 if new_gate == MI_STEER_GATE_CONST else (spec.src_row_idx if src_row_idx is None else int(src_row_idx))
    new_max_w = max(spec.max_abs_w, abs(new_alpha), 1)
    # Clamp max_abs_w cleanly within protocol safety bounds
    if new_max_w > 64:
        new_max_w = min(new_max_w, 256)

    kwargs = dict(
        layer=spec.layer,
        write_site_id=spec.write_site_id,
        dim=spec.dim,
        repr_kind=spec.repr_kind,
        gate_mode=new_gate,
        flags=spec.flags,
        src_tap_slot=new_slot,
        src_row_idx=new_row,
        t_start=spec.t_start,
        t_end=spec.t_end,
        alpha=new_alpha,
        shift=spec.shift,
        max_abs_w=new_max_w,
        max_abs_u=spec.max_abs_u,
        threshold=new_thresh,
    )
    if spec.repr_kind == MI_STEER_REPR_DENSE:
        kwargs["u_dense"] = spec.u_dense
    elif spec.repr_kind == MI_STEER_REPR_SPARSE:
        kwargs["indices"] = spec.indices
        kwargs["values"] = spec.values
    return build_steer_spec_bytes(**kwargs)


def build_custom_dense_steer_bytes(
    *,
    layer: int,
    write_site_id: int,
    vector: np.ndarray,
    alpha: int = 8,
    max_abs_u: int = 68,
) -> bytes:
    """Build a canonical DENSE CONST SLST (.steer) binary from a user-supplied 4096-dim float vector."""
    from integer_model import build_steer_spec_bytes
    from integer_model._mi_steer import (
        MI_STEER_FLAG_REPLY_SPAN,
        MI_STEER_GATE_CONST,
        MI_STEER_REPR_DENSE,
    )

    if not (0 <= layer <= 31):
        raise ValueError(f"Invalid layer={layer} (expected 0..31).")
    if write_site_id not in (0, 1):
        raise ValueError(f"Invalid write_site_id={write_site_id} (expected 0 or 1).")
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size != 4096:
        raise ValueError(f"Expected 4096-dim steering vector, got {arr.size}.")
    q, _ = quantize_unit_vector(arr, max_abs=max_abs_u)
    alpha_clamped = max(-32, min(32, int(alpha)))
    return build_steer_spec_bytes(
        layer=int(layer),
        write_site_id=int(write_site_id),
        dim=4096,
        repr_kind=MI_STEER_REPR_DENSE,
        gate_mode=MI_STEER_GATE_CONST,
        flags=MI_STEER_FLAG_REPLY_SPAN,
        src_tap_slot=0,
        src_row_idx=0,
        alpha=alpha_clamped,
        shift=0,
        max_abs_w=max(32, abs(alpha_clamped)),
        max_abs_u=max_abs_u,
        threshold=0,
        u_dense=q,
    )
