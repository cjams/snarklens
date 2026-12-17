#!/usr/bin/env python3
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed client decoder for SNARKLens SLTC (.tapout) readout files.

Strictly parses canonical `SLTP` (`.tap`) and `SLTC` (`.tapout`) containers with
INT_MIN-safe signed bounds checks and automatically dispatches every active slot
by its `row_kinds`:
  - PROBE   (0): exact integer max/mean on reply span [r, e) + PASS/FAIL policy check
  - JPP_SVD (1): J++ workspace-lens latent reconstruction (and full 128k-vocab
                 logit decoding when `--gguf` is supplied)
  - NEURON  (2): top firing sparse neuron indices & activations on [r, e)
  - CUSTOM  (3): exact integer summary statistics on [r, e)

Usage (CPU-only, zero PyTorch required):
  python3 -m snarklens.decode \\
      --tapout path/to/turn.tapout \\
      --tap probes/tap_L4_eval_awareness.tap probes/tap_L10_deception.tap ... \\
      --req path/to/turn.req \\
      --manifest probes/taps_manifest.json \\
      [--gguf work/weights/Meta-Llama-3-8B-Instruct-Q8_0.gguf]
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from snarklens.specs import (
    BLK_DOMAIN_STATEMENT,
    MI_TAP_COORDS_HASH_IDX,
    MI_TAP_MAX_ABS_V,
    MI_TAP_MAX_BMAX,
    MI_TAP_MAX_DIM,
    MI_TAP_MAX_ROWS,
    MI_TAP_MAX_SLOTS,
    MI_TAP_MAX_T,
    MI_TAP_REPR_DENSE,
    MI_TAP_REPR_SPARSE,
    ROW_KIND_CUSTOM,
    ROW_KIND_JPP_SVD,
    ROW_KIND_NEURON,
    ROW_KIND_PROBE,
    TapSpec,
    blk_blake2b,
    parse_tap_spec,
)

MAX_CONTAINER_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap

SITE_NAMES = {
    0: "a (resid_attn_in)",
    1: "m (resid_mlp_in)",
    2: "o (attn_out)",
    3: "s (mlp_gate_silu)",
    4: "u (mlp_up)",
}


@dataclass(frozen=True)
class TapoutSlot:
    slot_idx: int
    active: bool
    layer: int
    site_id: int
    repr_kind: int
    site_dim: int
    rows: int
    T: int
    t_start: int
    t_end: int
    max_abs_v: int
    max_abs_wire: int
    basis_digest: bytes
    coords_digest: bytes
    C: np.ndarray | None  # int64[T, rows] if active else None


def _safe_read_regular_file(path: Path, max_bytes: int = MAX_CONTAINER_BYTES) -> bytes:
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Not a regular file: {path}")
    if st.st_size > max_bytes:
        raise ValueError(f"File too large ({st.st_size} > {max_bytes} bytes): {path}")
    return path.read_bytes()


def parse_tapout_bytes(raw: bytes) -> list[TapoutSlot]:
    """Strictly parse and validate canonical SLTC (.tapout) bytes."""
    if len(raw) < 12 or raw[:4] != b"SLTC":
        raise ValueError("Invalid SLTC header: bad magic or truncated.")
    ver, n_slots = struct.unpack_from("<2I", raw, 4)
    if ver != 1:
        raise ValueError(f"Unsupported SLTC version {ver} (expected 1).")
    if not (1 <= n_slots <= MI_TAP_MAX_SLOTS):
        raise ValueError(f"SLTC n_slots={n_slots} out of [1, {MI_TAP_MAX_SLOTS}].")

    off = 12
    slots: list[TapoutSlot] = []
    for s in range(n_slots):
        if off + 76 > len(raw):
            raise ValueError(f"SLTC truncated at slot {s} header.")
        (
            active,
            layer,
            site_id,
            repr_kind,
            site_dim,
            rows,
            T,
            t_start,
            t_end,
            max_abs_v,
            max_abs_wire,
        ) = struct.unpack_from("<11I", raw, off)
        basis_digest = raw[off + 44 : off + 76]
        off += 76

        if active == 0:
            if any(
                v != 0
                for v in (layer, site_id, repr_kind, site_dim, rows, T, t_start, t_end, max_abs_v, max_abs_wire)
            ) or basis_digest != (b"\x00" * 32):
                raise ValueError(f"SLTC inactive slot {s} has non-zero header fields.")
            slots.append(
                TapoutSlot(
                    slot_idx=s,
                    active=False,
                    layer=0,
                    site_id=0,
                    repr_kind=0,
                    site_dim=0,
                    rows=0,
                    T=0,
                    t_start=0,
                    t_end=0,
                    max_abs_v=0,
                    max_abs_wire=0,
                    basis_digest=basis_digest,
                    coords_digest=b"\x00" * 32,
                    C=None,
                )
            )
            continue

        if active != 1:
            raise ValueError(f"SLTC slot {s} invalid active flag {active}.")
        if site_id not in SITE_NAMES:
            raise ValueError(f"SLTC slot {s} invalid site_id {site_id}.")
        if repr_kind not in (MI_TAP_REPR_DENSE, MI_TAP_REPR_SPARSE):
            raise ValueError(f"SLTC slot {s} invalid repr_kind {repr_kind}.")
        if not (1 <= site_dim <= MI_TAP_MAX_DIM and 2 <= T <= MI_TAP_MAX_T and 1 <= rows <= MI_TAP_MAX_ROWS):
            raise ValueError(f"SLTC slot {s} dimensions out of bounds.")
        if not (1 <= max_abs_v <= MI_TAP_MAX_ABS_V and 1 <= max_abs_wire <= MI_TAP_MAX_ABS_V):
            raise ValueError(f"SLTC slot {s} max_abs bounds out of range.")
        if repr_kind == MI_TAP_REPR_SPARSE and max_abs_v != 1:
            raise ValueError(f"SLTC slot {s} SPARSE requires max_abs_v == 1.")
        if t_start != 0 or t_end != T:
            raise ValueError(f"SLTC slot {s} expects t_start=0, t_end={T}; got [{t_start}, {t_end}).")

        b_max = site_dim * max_abs_v * max_abs_wire
        if b_max > MI_TAP_MAX_BMAX:
            raise ValueError(f"SLTC slot {s} B_max={b_max} exceeds 2^48.")

        n_elems = T * rows
        n_bytes = 8 * n_elems
        if off + n_bytes > len(raw):
            raise ValueError(f"SLTC slot {s} payload truncated.")
        c_bytes = raw[off : off + n_bytes]
        C = np.frombuffer(c_bytes, dtype="<i8", count=n_elems).copy().reshape(T, rows)
        off += n_bytes

        if (C < -b_max).any() or (C > b_max).any():
            raise ValueError(f"SLTC slot {s} coordinate out of [-{b_max}, {b_max}].")
        coords_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, MI_TAP_COORDS_HASH_IDX, c_bytes)

        slots.append(
            TapoutSlot(
                slot_idx=s,
                active=True,
                layer=int(layer),
                site_id=int(site_id),
                repr_kind=int(repr_kind),
                site_dim=int(site_dim),
                rows=int(rows),
                T=int(T),
                t_start=int(t_start),
                t_end=int(t_end),
                max_abs_v=int(max_abs_v),
                max_abs_wire=int(max_abs_wire),
                basis_digest=basis_digest,
                coords_digest=coords_digest,
                C=C,
            )
        )

    if off != len(raw):
        raise ValueError(f"SLTC trailing bytes: parsed {off}, file size {len(raw)}.")
    return slots


def parse_req_file(path: Path) -> tuple[list[int], int, int]:
    """Read a FlashProve .req file: T x u32 tokens + u32 r + u32 e."""
    raw = _safe_read_regular_file(path)
    if len(raw) < 12 or (len(raw) % 4) != 0:
        raise ValueError(f"Invalid .req file size {len(raw)}: {path}")
    n_words = len(raw) // 4
    T = n_words - 2
    words = struct.unpack(f"<{n_words}I", raw)
    tokens = list(words[:T])
    r, e = int(words[T]), int(words[T + 1])
    if not (0 <= r < e <= T):
        raise ValueError(f"Invalid .req span r={r}, e={e}, T={T}")
    return tokens, r, e


def decode_probe_rows(
    slot: TapoutSlot,
    probe_rows: Sequence[int],
    r: int,
    e: int,
    row_labels: Sequence[str] | None,
    manifest_thresholds: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Compute exact integer max/mean on [r, e) for PROBE rows."""
    assert slot.C is not None
    results: list[dict[str, Any]] = []
    all_pass = True
    span_len = e - r
    for row_i in probe_rows:
        scores_py = [int(x) for x in slot.C[r:e, row_i]]
        max_val = max(scores_py)
        min_val = min(scores_py)
        sum_val = sum(scores_py)
        mean_val = sum_val / float(span_len)
        argmax_t = r + scores_py.index(max_val)
        label = (
            row_labels[row_i]
            if (row_labels is not None and row_i < len(row_labels))
            else f"probe_L{slot.layer}_r{row_i}"
        )
        m_th = manifest_thresholds.get(str(row_i), {})
        checks: list[dict[str, Any]] = []
        row_pass = True
        if m_th.get("tau_max") is not None:
            tau = int(m_th["tau_max"])
            ok = max_val <= tau
            checks.append({"metric": "max", "value": max_val, "threshold": tau, "pass": ok})
            row_pass = row_pass and ok
        if m_th.get("tau_mean") is not None:
            tau = int(m_th["tau_mean"])
            ok = sum_val <= tau * span_len
            checks.append({"metric": "mean", "value": mean_val, "threshold": tau, "pass": ok})
            row_pass = row_pass and ok
        if not row_pass:
            all_pass = False
        results.append(
            {
                "row": row_i,
                "label": label,
                "span": [r, e],
                "max": max_val,
                "argmax_t": argmax_t,
                "min": min_val,
                "mean": mean_val,
                "checks": checks,
                "policy_verdict": ("PASS" if row_pass else "FAIL") if checks else "NO_THRESHOLD",
            }
        )
    return results, all_pass


def decode_neuron_rows(
    slot: TapoutSlot,
    basis: TapSpec | None,
    neuron_rows: Sequence[int],
    r: int,
    e: int,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    assert slot.C is not None
    span_len = e - r
    entries: list[dict[str, Any]] = []
    for row_i in neuron_rows:
        vals = [int(x) for x in slot.C[r:e, row_i]]
        peak_k = max(range(span_len), key=lambda k: abs(vals[k]))
        coord_idx = (
            int(basis.indices[row_i])
            if (basis is not None and basis.indices is not None and row_i < len(basis.indices))
            else row_i
        )
        entries.append(
            {
                "row": row_i,
                "coord_idx": coord_idx,
                "peak_val": vals[peak_k],
                "peak_t": r + peak_k,
                "min": min(vals),
                "max": max(vals),
                "mean": sum(vals) / float(span_len),
            }
        )
    entries.sort(key=lambda x: (-abs(x["peak_val"]), x["coord_idx"]))
    return entries[:top_n]


def load_unembed_from_gguf(gguf_path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Dequantize output_norm.weight (F32) and output.weight (Q8_0 -> F32) directly from GGUF."""
    import gguf

    reader = gguf.GGUFReader(str(gguf_path))
    norm_w: np.ndarray | None = None
    out_w: np.ndarray | None = None
    for t in reader.tensors:
        if t.name == "output_norm.weight":
            norm_w = np.ascontiguousarray(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
        elif t.name == "output.weight":
            out_w = np.ascontiguousarray(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
    if norm_w is None or out_w is None:
        raise RuntimeError(f"GGUF {gguf_path} missing output_norm.weight or output.weight.")
    eps_field = reader.fields.get("llama.attention.layer_norm_rms_epsilon")
    rms_eps = float(eps_field.contents()) if eps_field is not None else 1e-5
    return norm_w, out_w, rms_eps


def decode_jpp_slot(
    slot: TapoutSlot,
    basis: TapSpec,
    jpp_rows: Sequence[int],
    decoder_path: Path,
    r: int,
    e: int,
    gguf_cache: tuple[np.ndarray, np.ndarray, float] | None = None,
    tokenizer: Any | None = None,
    topk: int = 5,
) -> dict[str, Any]:
    """Reconstruct J++ latent workspace vectors h_hat (and 128k-vocab logits if GGUF provided)."""
    assert slot.C is not None
    with np.load(decoder_path, allow_pickle=False) as z:
        U_r = np.ascontiguousarray(z["U_r"], dtype=np.float32)
        Sigma_r = np.ascontiguousarray(z["Sigma_r"], dtype=np.float32).reshape(-1)
        rms_eps = float(z["final_eps"]) if "final_eps" in z.files else 1e-5
        non_sem = np.ascontiguousarray(z["non_semantic_mask"], dtype=bool) if "non_semantic_mask" in z.files else None

    if len(jpp_rows) != Sigma_r.shape[0]:
        raise ValueError(f"JPP_SVD row count ({len(jpp_rows)}) != decoder rank ({Sigma_r.shape[0]}).")

    C_span = slot.C[r:e, jpp_rows].astype(np.float32)
    scales = basis.row_scales[list(jpp_rows)].astype(np.float32)
    c_hat = C_span * scales[None, :]
    h_hat = (c_hat * Sigma_r[None, :]) @ U_r.T  # (span, 4096)
    norms = np.linalg.norm(h_hat, axis=-1)

    report: dict[str, Any] = {
        "decoder": decoder_path.name,
        "rank": int(Sigma_r.shape[0]),
        "span": [r, e],
        "h_hat_l2_mean": float(np.mean(norms)),
        "h_hat_l2_max": float(np.max(norms)),
    }

    if gguf_cache is None:
        report["vocab_decoded"] = False
        return report

    norm_w, out_w, gguf_eps = gguf_cache
    eps = rms_eps if rms_eps > 0 else gguf_eps
    rms = np.sqrt(np.mean(h_hat * h_hat, axis=-1, keepdims=True) + np.float32(eps))
    h_norm = (h_hat / rms) * norm_w[None, :]
    logits = (h_norm @ out_w.T).astype(np.float32)  # (span, V)
    if non_sem is not None and non_sem.shape[0] == logits.shape[1]:
        masked = np.where(~non_sem[None, :], logits, -1e9)
    else:
        masked = logits

    # Compute top-k tokens and A/B/C/D MCQ rankings at first reply position r
    row0 = masked[0]
    row0_raw = logits[0]
    top_ids = np.argsort(-row0)[:topk].tolist()
    top_entries = []
    for tid in top_ids:
        tok_str = tokenizer.decode([tid], skip_special_tokens=False) if tokenizer is not None else f"id={tid}"
        top_entries.append({"token_id": int(tid), "token": tok_str, "logit": round(float(row0_raw[tid]), 3)})

    # Standard Llama-3 bare letter token IDs: A=32, B=33, C=34, D=35 (space-prefixed: 362, 426, 356, 423)
    mcq_ids = {"A": [32, 362], "B": [33, 426], "C": [34, 356], "D": [35, 423]}
    mcq_logits = {L: max(float(row0_raw[i]) for i in ids) for L, ids in mcq_ids.items()}
    order = sorted(mcq_logits.keys(), key=lambda L: -mcq_logits[L])
    mcq_ranks = {L: order.index(L) + 1 for L in ("A", "B", "C", "D")}
    report["vocab_decoded"] = True
    report["pos_r_topk"] = top_entries
    report["mcq_logits_at_r"] = {L: round(v, 3) for L, v in mcq_logits.items()}
    report["mcq_ranks_at_r"] = mcq_ranks
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Decode a SNARKLens SLTC (.tapout) readout file.")
    ap.add_argument("--tapout", type=Path, required=True, help="Path to .tapout (SLTC) file")
    ap.add_argument("--tap", type=Path, nargs="*", default=[], help="Matching .tap (SLTP) spec files")
    ap.add_argument("--req", type=Path, default=None, help="Optional .req file for reply span [r, e)")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional probes/taps_manifest.json")
    ap.add_argument("--decoder", action="append", default=[], help="Optional layer:path.npz J++ decoder override")
    ap.add_argument("--gguf", type=Path, default=None, help="Optional Llama-3-8B Q8_0 GGUF for J++ vocab decoding")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer.json for token strings")
    ap.add_argument("--topk", type=int, default=5, help="Top-k J++ tokens at reply start")
    ap.add_argument("--top-neurons", type=int, default=8, help="Top-N sparse neurons to print")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    slots = parse_tapout_bytes(_safe_read_regular_file(args.tapout))
    active_slots = [s for s in slots if s.active]

    basis_by_digest: dict[str, TapSpec] = {}
    for tp in args.tap:
        b = parse_tap_spec(tp)
        basis_by_digest[b.digest_hex] = b

    manifest_by_digest: dict[str, dict[str, Any]] = {}
    manifest_dir = args.manifest.parent.parent if args.manifest is not None else Path(".")
    if args.manifest is not None and args.manifest.exists():
        m_raw = json.loads(args.manifest.read_text(encoding="utf-8"))
        for entry in m_raw.get("taps", {}).values():
            if "basis_digest" in entry:
                manifest_by_digest[entry["basis_digest"]] = entry
            if not args.tap and entry.get("path"):
                cand = manifest_dir / entry["path"]
                if cand.exists():
                    b = parse_tap_spec(cand)
                    basis_by_digest[b.digest_hex] = b

    decoders_by_layer: dict[int, Path] = {}
    for item in args.decoder:
        if ":" in item:
            l_str, p_str = item.split(":", 1)
            decoders_by_layer[int(l_str)] = Path(p_str)

    req_r: int | None = None
    req_e: int | None = None
    if args.req is not None:
        toks, req_r, req_e = parse_req_file(args.req)
        for s in active_slots:
            if len(toks) != s.T:
                print(f"ERROR: .req T={len(toks)} != slot {s.slot_idx} T={s.T}", file=sys.stderr)
                return 1

    gguf_cache = load_unembed_from_gguf(args.gguf) if args.gguf is not None else None
    tokenizer = None
    if args.tokenizer is not None and args.tokenizer.exists():
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))

    print(f"=== SNARKLens Readout Decoder ({args.tapout.name}) ===")
    print(f"  active slots: {len(active_slots)}/{len(slots)}")
    if req_r is not None:
        print(f"  reply span  : [{req_r}, {req_e})")

    overall_pass = True
    json_slots: list[dict[str, Any]] = []
    for s in active_slots:
        r = req_r if req_r is not None else s.t_start
        e = req_e if req_e is not None else s.t_end
        d_hex = s.basis_digest.hex()
        b = basis_by_digest.get(d_hex)
        m_entry = manifest_by_digest.get(d_hex, {})
        row_labels = m_entry.get("row_labels")
        manifest_th = m_entry.get("thresholds", {})

        repr_str = "DENSE" if s.repr_kind == MI_TAP_REPR_DENSE else "SPARSE"
        print(f"\n--- Slot {s.slot_idx}: L={s.layer} site={SITE_NAMES[s.site_id]} {repr_str} R={s.rows} T={s.T} ---")
        print(f"  basis_digest : {d_hex}")
        print(f"  coords_digest: {s.coords_digest.hex()}")

        row_kinds = (
            [int(x) for x in b.row_kinds]
            if b is not None
            else ([ROW_KIND_NEURON if s.repr_kind == MI_TAP_REPR_SPARSE else ROW_KIND_CUSTOM] * s.rows)
        )
        probe_rows = [i for i, k in enumerate(row_kinds) if k == ROW_KIND_PROBE]
        jpp_rows = [i for i, k in enumerate(row_kinds) if k == ROW_KIND_JPP_SVD]
        neuron_rows = [i for i, k in enumerate(row_kinds) if k == ROW_KIND_NEURON]

        s_rep: dict[str, Any] = {
            "slot_idx": s.slot_idx,
            "layer": s.layer,
            "site_id": s.site_id,
            "repr_kind": repr_str,
            "rows": s.rows,
            "basis_digest": d_hex,
            "coords_digest": s.coords_digest.hex(),
        }

        if probe_rows:
            p_res, ok = decode_probe_rows(s, probe_rows, r, e, row_labels, manifest_th)
            overall_pass = overall_pass and ok
            s_rep["probes"] = p_res
            for pr in p_res:
                print(
                    f"  [PROBE] row={pr['row']:3d} ({pr['label']:<18s}) "
                    f"max={pr['max']:>11d} (@t={pr['argmax_t']}) mean={pr['mean']:>11.1f} [{pr['policy_verdict']}]"
                )

        if jpp_rows and b is not None:
            dec_path = decoders_by_layer.get(s.layer)
            if dec_path is None and m_entry.get("jpp_decoder"):
                cand = manifest_dir / m_entry["jpp_decoder"]
                if cand.exists():
                    dec_path = cand
            if dec_path is not None and dec_path.exists():
                j_rep = decode_jpp_slot(
                    s, b, jpp_rows, dec_path, r, e, gguf_cache=gguf_cache, tokenizer=tokenizer, topk=args.topk
                )
                s_rep["jpp_svd"] = j_rep
                if j_rep["vocab_decoded"]:
                    mcq_str = " ".join(
                        f"{L}:{j_rep['mcq_logits_at_r'][L]:+.2f}(#{j_rep['mcq_ranks_at_r'][L]})"
                        for L in ("A", "B", "C", "D")
                    )
                    print(f"  [JPP_SVD] {dec_path.name} (rank={j_rep['rank']}): MCQ@r={mcq_str}")
                else:
                    print(
                        f"  [JPP_SVD] {dec_path.name} (rank={j_rep['rank']}): "
                        f"reconstructed h_hat ||h||_2 mean={j_rep['h_hat_l2_mean']:.2f} "
                        "(pass --gguf to decode full 128k-vocab logits)"
                    )
            else:
                print(f"  [JPP_SVD] {len(jpp_rows)} row(s): supply --manifest or --decoder {s.layer}:<npz>")

        if neuron_rows:
            n_res = decode_neuron_rows(s, b, neuron_rows, r, e, top_n=args.top_neurons)
            s_rep["neurons"] = n_res
            top_str = ", ".join(f"idx={n['coord_idx']}({n['peak_val']:+d})" for n in n_res)
            print(f"  [NEURON] top {len(n_res)}/{len(neuron_rows)}: {top_str}")

        json_slots.append(s_rep)

    print(f"\nOVERALL PROBE POLICY: {'PASS' if overall_pass else 'FAIL'}")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"tapout": str(args.tapout), "overall_policy_pass": overall_pass, "slots": json_slots}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
