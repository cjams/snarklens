"""Build and inspect canonical SNARKLens SLTP (.tap) and SLST (.steer) specs.

Pure Python + NumPy implementation (zero PyTorch or integer_model dependency)
locked byte-for-byte with FlashProve's `prover/mi/plan_rounds.h` and
`verifier/src/cp_verify.cpp`.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Protocol constants (locked byte-for-byte with FlashProve)
# ---------------------------------------------------------------------------

BLK_DOMAIN_STATEMENT = 168
MI_TAP_BASIS_HASH_IDX = 0x534C54500001  # "SLTP\0\1"
MI_TAP_COORDS_HASH_IDX = 0x534C54430001  # "SLTC\0\1"
MI_STEER_HASH_SPEC = 0x534C53540001  # "SLST\0\1"

MI_TAP_MAX_SLOTS = 256
MI_TAP_MAX_ROWS = 1024
MI_TAP_MAX_T = 4096
MI_TAP_MAX_DIM = 32768
MI_TAP_MAX_ABS_V = 32767
MI_TAP_MAX_BMAX = 1 << 48

MI_TAP_REPR_DENSE = 0
MI_TAP_REPR_SPARSE = 1

ROW_KIND_PROBE = 0
ROW_KIND_JPP_SVD = 1
ROW_KIND_NEURON = 2
ROW_KIND_CUSTOM = 3

MI_STEER_HEADER_BYTES = 76
MI_STEER_MAX_SLOTS = 256
MI_STEER_MAX_DIM = 32768
MI_STEER_MAX_SPARSE = 1024
MI_STEER_MAX_ABS_W = 65536
MI_STEER_MAX_ABS_U = 32767
MI_STEER_MAX_DELTA = 1 << 28
MI_STEER_MAX_SHIFT = 48

MI_STEER_SITE_POST_ATTN = 0  # "O"
MI_STEER_SITE_POST_FFN = 1  # "D"

MI_STEER_REPR_DENSE = 0
MI_STEER_REPR_SPARSE = 1

MI_STEER_GATE_CONST = 0
MI_STEER_GATE_COND_GT = 1
MI_STEER_GATE_COND_LT = 2
MI_STEER_GATE_COND_SPAN_MAX = 3
MI_STEER_GATE_PROPORTIONAL = 4

MI_STEER_FLAG_REPLY_SPAN = 1

GATE_MODE_NAMES = {
    MI_STEER_GATE_CONST: "CONST",
    MI_STEER_GATE_COND_GT: "COND_GT",
    MI_STEER_GATE_COND_LT: "COND_LT",
    MI_STEER_GATE_COND_SPAN_MAX: "COND_SPAN_MAX",
    MI_STEER_GATE_PROPORTIONAL: "PROPORTIONAL",
}

MI_SITE_DIMS = {
    0: (4096, 2047),   # a: post-RMSNorm attn input
    1: (4096, 2047),   # m: post-RMSNorm FFN input
    2: (4096, 2047),   # o: attn output
    3: (14336, 4095),  # s: MLP gate SiLU
    4: (14336, 4095),  # u: MLP up
}


def blk_blake2b(domain: int, index: int, data: bytes, tree: int = 0) -> bytes:
    """Match FlashProve blk::Hasher(Tag(domain, tree), index) BLAKE2b-256 digest."""
    label = struct.pack("<QQ", domain + 65536 * tree, index)
    return hashlib.blake2b(label + data, digest_size=32).digest()


def blk_blake2b_hex(domain: int, index: int, data: bytes, tree: int = 0) -> str:
    return blk_blake2b(domain, index, data, tree=tree).hex()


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


def quantize_l2_i16(vec: np.ndarray, target_l2: float = 1000.0) -> tuple[np.ndarray, int]:
    """Normalize a 1D float vector to L2 = target_l2 and quantize to int16."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Vector must be non-empty and finite.")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Vector cannot be all zeros.")
    scaled = np.rint((arr / norm) * float(target_l2)).astype(np.int64)
    max_abs = int(np.max(np.abs(scaled)))
    if max_abs > MI_STEER_MAX_ABS_U:
        scaled = np.rint((scaled / float(max_abs)) * float(MI_STEER_MAX_ABS_U)).astype(np.int64)
        max_abs = int(np.max(np.abs(scaled)))
    return scaled.astype(np.int16), max(1, max_abs)


# ---------------------------------------------------------------------------
# SLTP (.tap) builder & parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TapSpec:
    """Parsed canonical SLTP (.tap) specification."""

    layer: int
    site_id: int
    repr_kind: int
    site_dim: int
    rows: int
    max_abs_v: int
    max_abs_wire: int
    row_kinds: np.ndarray        # uint8[rows]
    row_scales: np.ndarray       # float32[rows]
    v_tilde: np.ndarray | None   # int32[rows, site_dim] if DENSE
    indices: np.ndarray | None   # uint32[rows] if SPARSE
    basis_digest: bytes          # 32-byte BLAKE2b digest
    source_path: str | None = None

    @property
    def digest_hex(self) -> str:
        return self.basis_digest.hex()


def parse_tap_spec(source: bytes | bytearray | memoryview | str | Path) -> TapSpec:
    """Parse and validate a canonical SLTP (.tap) file or raw bytes."""
    source_path: str | None = None
    if isinstance(source, (str, Path)):
        p = Path(source)
        source_path = str(p)
        raw = p.read_bytes()
    else:
        raw = bytes(source)

    if len(raw) < 36 or raw[:4] != b"SLTP":
        raise ValueError("Invalid SLTP header: bad magic or truncated.")
    ver, layer, site_id, repr_kind, site_dim, rows, max_abs_v, max_abs_wire = struct.unpack_from(
        "<8I", raw, 4
    )
    if ver != 1:
        raise ValueError(f"Unsupported SLTP version {ver} (expected 1).")
    if site_id not in MI_SITE_DIMS:
        raise ValueError(f"Unknown SLTP site_id={site_id}.")
    if not (1 <= site_dim <= MI_TAP_MAX_DIM):
        raise ValueError(f"SLTP site_dim={site_dim} out of [1, {MI_TAP_MAX_DIM}].")
    if not (1 <= rows <= MI_TAP_MAX_ROWS):
        raise ValueError(f"SLTP rows={rows} out of [1, {MI_TAP_MAX_ROWS}].")
    if not (1 <= max_abs_v <= MI_TAP_MAX_ABS_V):
        raise ValueError(f"SLTP max_abs_v={max_abs_v} out of [1, {MI_TAP_MAX_ABS_V}].")
    if not (1 <= max_abs_wire <= MI_TAP_MAX_ABS_V):
        raise ValueError(f"SLTP max_abs_wire={max_abs_wire} out of [1, {MI_TAP_MAX_ABS_V}].")
    if site_dim * max_abs_v * max_abs_wire > MI_TAP_MAX_BMAX:
        raise ValueError("SLTP B_max exceeds MI_TAP_MAX_BMAX (2^48).")

    off = 36
    if repr_kind == MI_TAP_REPR_DENSE:
        payload_bytes = 4 * rows * site_dim
    elif repr_kind == MI_TAP_REPR_SPARSE:
        if max_abs_v != 1:
            raise ValueError(f"SLTP SPARSE requires max_abs_v == 1, got {max_abs_v}.")
        payload_bytes = 4 * rows
    else:
        raise ValueError(f"Unknown SLTP repr_kind={repr_kind}.")

    expected_len = off + rows + 4 * rows + payload_bytes
    if len(raw) != expected_len:
        raise ValueError(f"SLTP size mismatch: got {len(raw)}, expected {expected_len}.")

    row_kinds = np.frombuffer(raw, dtype=np.uint8, count=rows, offset=off).copy()
    off += rows
    if np.any(row_kinds > ROW_KIND_CUSTOM):
        raise ValueError("SLTP contains invalid row_kind > 3.")

    row_scales = np.frombuffer(raw, dtype="<f4", count=rows, offset=off).copy()
    off += 4 * rows
    if not np.all(np.isfinite(row_scales)) or np.any(row_scales < 0):
        raise ValueError("SLTP row_scales must be finite and non-negative.")

    v_tilde: np.ndarray | None = None
    indices: np.ndarray | None = None
    if repr_kind == MI_TAP_REPR_DENSE:
        v_tilde = (
            np.frombuffer(raw, dtype="<i4", count=rows * site_dim, offset=off)
            .copy()
            .reshape(rows, site_dim)
        )
        if np.any(v_tilde < -int(max_abs_v)) or np.any(v_tilde > int(max_abs_v)):
            raise ValueError(f"SLTP V_tilde entry exceeds max_abs_v={max_abs_v}.")
    else:
        indices = np.frombuffer(raw, dtype="<u4", count=rows, offset=off).copy()
        if np.any(indices >= site_dim):
            raise ValueError(f"SLTP sparse index out of [0, {site_dim}).")
        if rows > 1 and np.any(indices[1:] <= indices[:-1]):
            raise ValueError("SLTP sparse indices must be strictly increasing.")

    digest = blk_blake2b(BLK_DOMAIN_STATEMENT, MI_TAP_BASIS_HASH_IDX, raw)
    return TapSpec(
        layer=int(layer),
        site_id=int(site_id),
        repr_kind=int(repr_kind),
        site_dim=int(site_dim),
        rows=int(rows),
        max_abs_v=int(max_abs_v),
        max_abs_wire=int(max_abs_wire),
        row_kinds=row_kinds,
        row_scales=row_scales,
        v_tilde=v_tilde,
        indices=indices,
        basis_digest=digest,
        source_path=source_path,
    )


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
    if not (1 <= R <= MI_TAP_MAX_ROWS):
        raise ValueError(f"Row count R={R} out of [1, {MI_TAP_MAX_ROWS}].")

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
    if not uniq or len(uniq) > MI_TAP_MAX_ROWS:
        raise ValueError(f"Sparse tap requires 1..{MI_TAP_MAX_ROWS} unique neuron indices.")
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


# ---------------------------------------------------------------------------
# SLST (.steer) builder & parser (pure Python + NumPy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SteerSpec:
    """Parsed canonical SLST (.steer) specification."""

    layer: int
    write_site_id: int
    dim: int
    repr_kind: int
    nnz: int
    gate_mode: int
    flags: int
    src_tap_slot: int
    src_row_idx: int
    t_start: int
    t_end: int
    alpha: int
    shift: int
    max_abs_w: int
    max_abs_u: int
    threshold: int
    u_dense: np.ndarray | None   # int16[dim] if DENSE
    indices: np.ndarray | None   # uint32[nnz] if SPARSE
    values: np.ndarray | None    # int16[nnz] if SPARSE
    steer_digest: bytes          # 32-byte BLAKE2b digest
    source_path: str | None = None

    @property
    def digest_hex(self) -> str:
        return self.steer_digest.hex()

    @property
    def reply_span(self) -> bool:
        return bool(self.flags & MI_STEER_FLAG_REPLY_SPAN)


def build_steer_spec_bytes(
    *,
    layer: int,
    write_site_id: int,
    dim: int,
    repr_kind: int,
    gate_mode: int,
    flags: int = 0,
    src_tap_slot: int = 0,
    src_row_idx: int = 0,
    t_start: int = 0,
    t_end: int = 0,
    alpha: int = 0,
    shift: int = 0,
    max_abs_w: int = 1,
    max_abs_u: int = 1,
    threshold: int = 0,
    u_dense: np.ndarray | Sequence[int] | None = None,
    indices: np.ndarray | Sequence[int] | None = None,
    values: np.ndarray | Sequence[int] | None = None,
) -> bytes:
    """Serialize a canonical SLST (.steer) binary and validate all protocol bounds."""
    if layer < 0:
        raise ValueError(f"layer must be >= 0, got {layer}.")
    if write_site_id not in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN):
        raise ValueError(f"Invalid write_site_id={write_site_id} (expected 0 or 1).")
    if not (1 <= dim <= MI_STEER_MAX_DIM):
        raise ValueError(f"dim={dim} out of [1, {MI_STEER_MAX_DIM}].")
    if gate_mode not in GATE_MODE_NAMES:
        raise ValueError(f"Invalid gate_mode={gate_mode} (expected 0..4).")
    if (flags & ~MI_STEER_FLAG_REPLY_SPAN) != 0:
        raise ValueError(f"Reserved flag bits set in flags=0x{flags:x}.")
    if gate_mode == MI_STEER_GATE_CONST and (src_tap_slot != 0 or src_row_idx != 0):
        raise ValueError("CONST gate_mode requires src_tap_slot == 0 and src_row_idx == 0.")
    if flags & MI_STEER_FLAG_REPLY_SPAN:
        if t_start != 0 or t_end != 0:
            raise ValueError("MI_STEER_FLAG_REPLY_SPAN requires t_start == 0 and t_end == 0.")
    elif t_start < 0 or t_end < t_start:
        raise ValueError(f"Invalid token span [{t_start}, {t_end}).")

    if not (1 <= max_abs_w <= MI_STEER_MAX_ABS_W):
        raise ValueError(f"max_abs_w={max_abs_w} out of [1, {MI_STEER_MAX_ABS_W}].")
    if not (1 <= max_abs_u <= MI_STEER_MAX_ABS_U):
        raise ValueError(f"max_abs_u={max_abs_u} out of [1, {MI_STEER_MAX_ABS_U}].")
    if int(max_abs_w) * int(max_abs_u) > MI_STEER_MAX_DELTA:
        raise ValueError(
            f"max_abs_w * max_abs_u = {max_abs_w * max_abs_u} exceeds {MI_STEER_MAX_DELTA}."
        )
    if abs(int(alpha)) > int(max_abs_w):
        raise ValueError(f"|alpha|={abs(alpha)} exceeds max_abs_w={max_abs_w}.")
    if gate_mode == MI_STEER_GATE_PROPORTIONAL:
        if not (0 <= shift <= MI_STEER_MAX_SHIFT):
            raise ValueError(f"PROPORTIONAL shift={shift} out of [0, {MI_STEER_MAX_SHIFT}].")
    elif shift != 0:
        raise ValueError(f"shift must be 0 for gate_mode={gate_mode}, got {shift}.")
    if gate_mode not in (
        MI_STEER_GATE_COND_GT,
        MI_STEER_GATE_COND_LT,
        MI_STEER_GATE_COND_SPAN_MAX,
    ) and threshold != 0:
        raise ValueError(f"threshold must be 0 for gate_mode={gate_mode}, got {threshold}.")

    if repr_kind == MI_STEER_REPR_DENSE:
        if u_dense is None or indices is not None or values is not None:
            raise ValueError("DENSE requires u_dense and forbids indices/values.")
        u_arr = np.asarray(u_dense, dtype=np.int64)
        if u_arr.shape != (dim,):
            raise ValueError(f"u_dense shape {u_arr.shape} != ({dim},).")
        if np.any(u_arr < -int(max_abs_u)) or np.any(u_arr > int(max_abs_u)):
            raise ValueError(f"u_dense entry out of [-{max_abs_u}, {max_abs_u}].")
        nnz = dim
        payload = np.ascontiguousarray(u_arr, dtype="<i2").tobytes()
    elif repr_kind == MI_STEER_REPR_SPARSE:
        if indices is None or values is None or u_dense is not None:
            raise ValueError("SPARSE requires indices and values, forbids u_dense.")
        idx_arr = np.asarray(indices, dtype=np.int64)
        val_arr = np.asarray(values, dtype=np.int64)
        if idx_arr.ndim != 1 or val_arr.ndim != 1 or idx_arr.shape != val_arr.shape:
            raise ValueError("SPARSE indices and values must be 1D with equal length.")
        nnz = int(idx_arr.shape[0])
        if not (1 <= nnz <= MI_STEER_MAX_SPARSE) or nnz > dim:
            raise ValueError(f"SPARSE nnz={nnz} out of [1, min({MI_STEER_MAX_SPARSE}, {dim})].")
        if np.any(idx_arr < 0) or np.any(idx_arr >= dim):
            raise ValueError(f"SPARSE index out of [0, {dim}).")
        if nnz > 1 and np.any(idx_arr[1:] <= idx_arr[:-1]):
            raise ValueError("SPARSE indices must be strictly increasing.")
        if np.any(val_arr < -int(max_abs_u)) or np.any(val_arr > int(max_abs_u)):
            raise ValueError(f"SPARSE value out of [-{max_abs_u}, {max_abs_u}].")
        payload = (
            np.ascontiguousarray(idx_arr, dtype="<u4").tobytes()
            + np.ascontiguousarray(val_arr, dtype="<i2").tobytes()
        )
    else:
        raise ValueError(f"Unknown repr_kind={repr_kind}.")

    hdr = b"SLST" + struct.pack(
        "<12Ii3Iq",
        1,
        int(layer),
        int(write_site_id),
        int(dim),
        int(repr_kind),
        int(nnz),
        int(gate_mode),
        int(flags),
        int(src_tap_slot),
        int(src_row_idx),
        int(t_start),
        int(t_end),
        int(alpha),
        int(shift),
        int(max_abs_w),
        int(max_abs_u),
        int(threshold),
    )
    assert len(hdr) == MI_STEER_HEADER_BYTES
    return hdr + payload


def parse_steer_spec(source: bytes | bytearray | memoryview | str | Path) -> SteerSpec:
    """Parse and strictly validate a canonical SLST (.steer) file or raw bytes."""
    source_path: str | None = None
    if isinstance(source, (str, Path)):
        p = Path(source)
        source_path = str(p)
        raw = p.read_bytes()
    else:
        raw = bytes(source)

    if len(raw) < MI_STEER_HEADER_BYTES or raw[:4] != b"SLST":
        raise ValueError("Invalid SLST header: bad magic or truncated.")

    (
        ver,
        layer,
        write_site_id,
        dim,
        repr_kind,
        nnz,
        gate_mode,
        flags,
        src_tap_slot,
        src_row_idx,
        t_start,
        t_end,
        alpha,
        shift,
        max_abs_w,
        max_abs_u,
        threshold,
    ) = struct.unpack_from("<12Ii3Iq", raw, 4)

    if ver != 1:
        raise ValueError(f"Unsupported SLST version {ver} (expected 1).")
    if write_site_id not in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN):
        raise ValueError(f"Unknown SLST write_site_id={write_site_id}.")
    if not (1 <= dim <= MI_STEER_MAX_DIM):
        raise ValueError(f"SLST dim={dim} out of [1, {MI_STEER_MAX_DIM}].")
    if gate_mode not in GATE_MODE_NAMES:
        raise ValueError(f"Unknown SLST gate_mode={gate_mode}.")
    if (flags & ~MI_STEER_FLAG_REPLY_SPAN) != 0:
        raise ValueError(f"SLST reserved flag bits set: 0x{flags:x}.")
    if gate_mode == MI_STEER_GATE_CONST and (src_tap_slot != 0 or src_row_idx != 0):
        raise ValueError("SLST CONST gate requires src_tap_slot == 0 and src_row_idx == 0.")
    if flags & MI_STEER_FLAG_REPLY_SPAN:
        if t_start != 0 or t_end != 0:
            raise ValueError("SLST REPLY_SPAN requires t_start == 0 and t_end == 0.")
    elif t_start > t_end:
        raise ValueError(f"SLST t_start ({t_start}) > t_end ({t_end}).")

    if not (1 <= max_abs_w <= MI_STEER_MAX_ABS_W):
        raise ValueError(f"SLST max_abs_w={max_abs_w} out of [1, {MI_STEER_MAX_ABS_W}].")
    if not (1 <= max_abs_u <= MI_STEER_MAX_ABS_U):
        raise ValueError(f"SLST max_abs_u={max_abs_u} out of [1, {MI_STEER_MAX_ABS_U}].")
    if int(max_abs_w) * int(max_abs_u) > MI_STEER_MAX_DELTA:
        raise ValueError(f"SLST max_abs_w * max_abs_u > {MI_STEER_MAX_DELTA}.")
    if abs(int(alpha)) > int(max_abs_w):
        raise ValueError(f"SLST |alpha|={abs(alpha)} > max_abs_w={max_abs_w}.")
    if gate_mode == MI_STEER_GATE_PROPORTIONAL:
        if shift > MI_STEER_MAX_SHIFT:
            raise ValueError(f"SLST PROPORTIONAL shift={shift} > {MI_STEER_MAX_SHIFT}.")
    elif shift != 0:
        raise ValueError(f"SLST shift must be 0 unless PROPORTIONAL, got {shift}.")
    if gate_mode not in (
        MI_STEER_GATE_COND_GT,
        MI_STEER_GATE_COND_LT,
        MI_STEER_GATE_COND_SPAN_MAX,
    ) and threshold != 0:
        raise ValueError(f"SLST threshold must be 0 for gate_mode={gate_mode}.")

    u_dense: np.ndarray | None = None
    indices: np.ndarray | None = None
    values: np.ndarray | None = None
    off = MI_STEER_HEADER_BYTES

    if repr_kind == MI_STEER_REPR_DENSE:
        if nnz != dim:
            raise ValueError(f"SLST DENSE requires nnz == dim ({dim}), got {nnz}.")
        expected_len = off + 2 * dim
        if len(raw) != expected_len:
            raise ValueError(f"SLST DENSE size mismatch: got {len(raw)}, expected {expected_len}.")
        u_dense = np.frombuffer(raw, dtype="<i2", count=dim, offset=off).copy()
        if np.any(u_dense.astype(np.int64) < -int(max_abs_u)) or np.any(
            u_dense.astype(np.int64) > int(max_abs_u)
        ):
            raise ValueError(f"SLST DENSE entry exceeds max_abs_u={max_abs_u}.")
    elif repr_kind == MI_STEER_REPR_SPARSE:
        if not (1 <= nnz <= MI_STEER_MAX_SPARSE) or nnz > dim:
            raise ValueError(f"SLST SPARSE nnz={nnz} out of [1, min({MI_STEER_MAX_SPARSE}, {dim})].")
        expected_len = off + 4 * nnz + 2 * nnz
        if len(raw) != expected_len:
            raise ValueError(f"SLST SPARSE size mismatch: got {len(raw)}, expected {expected_len}.")
        indices = np.frombuffer(raw, dtype="<u4", count=nnz, offset=off).copy()
        values = np.frombuffer(raw, dtype="<i2", count=nnz, offset=off + 4 * nnz).copy()
        if np.any(indices >= dim):
            raise ValueError(f"SLST sparse index >= dim ({dim}).")
        if nnz > 1 and np.any(indices[1:] <= indices[:-1]):
            raise ValueError("SLST sparse indices must be strictly increasing.")
        if np.any(values.astype(np.int64) < -int(max_abs_u)) or np.any(
            values.astype(np.int64) > int(max_abs_u)
        ):
            raise ValueError(f"SLST sparse value exceeds max_abs_u={max_abs_u}.")
    else:
        raise ValueError(f"Unknown SLST repr_kind={repr_kind}.")

    digest = blk_blake2b(BLK_DOMAIN_STATEMENT, MI_STEER_HASH_SPEC, raw)
    return SteerSpec(
        layer=int(layer),
        write_site_id=int(write_site_id),
        dim=int(dim),
        repr_kind=int(repr_kind),
        nnz=int(nnz),
        gate_mode=int(gate_mode),
        flags=int(flags),
        src_tap_slot=int(src_tap_slot),
        src_row_idx=int(src_row_idx),
        t_start=int(t_start),
        t_end=int(t_end),
        alpha=int(alpha),
        shift=int(shift),
        max_abs_w=int(max_abs_w),
        max_abs_u=int(max_abs_u),
        threshold=int(threshold),
        u_dense=u_dense,
        indices=indices,
        values=values,
        steer_digest=digest,
        source_path=source_path,
    )


def rebuild_steer_with_overrides(
    base_steer_path: Path | str,
    *,
    alpha: int | None = None,
    threshold: int | None = None,
    gate_mode: int | None = None,
    src_tap_slot: int | None = None,
    src_row_idx: int | None = None,
) -> bytes:
    """Clone an existing .steer spec and apply strength (alpha) or threshold (tau) overrides."""
    spec = parse_steer_spec(base_steer_path)
    new_gate = spec.gate_mode if gate_mode is None else int(gate_mode)
    new_alpha = spec.alpha if alpha is None else int(alpha)
    new_thresh = spec.threshold if threshold is None else int(threshold)
    new_slot = (
        0
        if new_gate == MI_STEER_GATE_CONST
        else (spec.src_tap_slot if src_tap_slot is None else int(src_tap_slot))
    )
    new_row = (
        0
        if new_gate == MI_STEER_GATE_CONST
        else (spec.src_row_idx if src_row_idx is None else int(src_row_idx))
    )
    new_max_w = max(spec.max_abs_w, abs(new_alpha), 1)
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
    target_l2: float = 1000.0,
    max_abs_u: int | None = None,
) -> bytes:
    """Build a canonical DENSE CONST SLST (.steer) binary from a user-supplied 4096-dim float vector.

    By default normalizes to L2 = 1000 (matching the canonical SNARKLens steering specs);
    if `max_abs_u` is passed explicitly, quantizes by L_inf to [-max_abs_u, max_abs_u].
    """
    if not (0 <= layer <= 31):
        raise ValueError(f"Invalid layer={layer} (expected 0..31).")
    if write_site_id not in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN):
        raise ValueError(f"Invalid write_site_id={write_site_id} (expected 0 or 1).")
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size != 4096:
        raise ValueError(f"Expected 4096-dim steering vector, got {arr.size}.")
    if max_abs_u is None:
        q, used_max_u = quantize_l2_i16(arr, target_l2=target_l2)
    else:
        q32, _ = quantize_unit_vector(arr, max_abs=int(max_abs_u))
        q = q32.astype(np.int16)
        used_max_u = int(max_abs_u)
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
        max_abs_u=used_max_u,
        threshold=0,
        u_dense=q,
    )
