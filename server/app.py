#!/usr/bin/env python3
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0

"""SNARKLens Live Steering Chat & Cryptographic Proving API (FastAPI).

Runs bit-exact Meta-Llama-3-8B-Instruct (8-bit GGUF) steered inference with
MI_TAP probe readouts and MI_STEER interventions, and proves any chat turn
end-to-end using FlashProve's `cp_prove` (GPU) + `cp_verify` (CPU), returning
a self-contained verifiable `.tar.gz` proof manifest.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Paths & Environment Configuration
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

FLASHPROVE_DIR = Path(
    os.environ.get("SNARKLENS_FLASHPROVE_DIR", str(REPO_ROOT / "FlashProve"))
)
sys.path.insert(0, str(FLASHPROVE_DIR / "integrations" / "vllm" / "integer_model"))

ANCHOR_RUN_DIR = Path(os.environ.get("SNARKLENS_ANCHOR_DIR", str(REPO_ROOT / "work" / "repro_anchor")))
WEIGHTS_DIR = Path(os.environ.get("SNARKLENS_WEIGHTS_DIR", str(REPO_ROOT / "work" / "weights")))
CONFIG_DIR = Path(os.environ.get("SNARKLENS_CONFIG_DIR", str(REPO_ROOT / "config")))
IVK_DIR = Path(os.environ.get("SNARKLENS_IVK_DIR", str(ANCHOR_RUN_DIR / "ivk")))
ISK_DIR = Path(os.environ.get("SNARKLENS_ISK_DIR", str(ANCHOR_RUN_DIR / "isk")))
PROBES_DIR = REPO_ROOT / "probes"
STEERS_DIR = REPO_ROOT / "steers"

CP_PROVE = Path(os.environ.get("SNARKLENS_CP_PROVE", str(FLASHPROVE_DIR / "prover/build/hc/cp_prove")))
CP_VERIFY = Path(os.environ.get("SNARKLENS_CP_VERIFY", str(FLASHPROVE_DIR / "bin/cp_verify")))

WORK_ROOT = Path(os.environ.get("SNARKLENS_WORK_DIR", "/tmp/snarklens_server"))
TURNS_DIR = WORK_ROOT / "turns"
MANIFESTS_DIR = WORK_ROOT / "manifests"
TMP_DIR = WORK_ROOT / "tmp"
for _d in (TURNS_DIR, MANIFESTS_DIR, TMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

BACKEND_LABEL = os.environ.get("SNARKLENS_BACKEND_LABEL", "NVIDIA GPU")
MAX_PROVE_QUEUE = int(os.environ.get("SNARKLENS_MAX_PROVE_QUEUE", "4"))


def _default_offload_for_prove() -> bool:
    """Default to GPU offload before cp_prove on discrete GPUs (avoids >2 GiB gpu-in-use refusal)."""
    env = os.environ.get("SNARKLENS_OFFLOAD_FOR_PROVE")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes")
    try:
        import ctypes

        cudart = ctypes.CDLL("libcudart.so")
        val = ctypes.c_int(0)
        # cudaDevAttrIntegrated = 18
        rc = cudart.cudaDeviceGetAttribute(ctypes.byref(val), 18, 0)
        if rc == 0:
            return val.value == 0  # discrete GPU -> offload; unified memory (e.g. GB10) -> keep resident
    except Exception:
        pass
    return True


OFFLOAD_FOR_PROVE = _default_offload_for_prove()

COMMITMENT_META = json.loads((REPO_ROOT / "anchor" / "commitment.json").read_text())
COMMITMENT_ID: str = COMMITMENT_META["commitment_id"]

from integer_model import (  # noqa: E402
    IntegerModel,
    MiSteerConfig,
    MiSteerTrace,
    Parameters,
    parse_steer_spec,
    parse_tap_basis,
)
from integer_model._mi_steer import (  # noqa: E402
    MI_STEER_GATE_COND_SPAN_MAX,
    MI_STEER_GATE_CONST,
    MI_STEER_GATE_PROPORTIONAL,
)
from integer_model.arithmetic import set_exact_product_backend  # noqa: E402
from integer_model.block_weights import BlockWeights  # noqa: E402

from snarklens.specs import (  # noqa: E402
    build_custom_dense_steer_bytes,
    build_dense_tap_bytes,
    build_sparse_tap_bytes,
    rebuild_steer_with_overrides,
    steer_spec_digest,
    tap_spec_digest,
)

# ---------------------------------------------------------------------------
# Canonical 6-Slot Tap & 5-Preset Steer Catalog (matches config/policy.txt)
# ---------------------------------------------------------------------------

CANONICAL_TAPS = [
    {"slot": 0, "id": "eval_awareness_L4", "file": "tap_L4_eval_awareness.tap", "label": "Eval Awareness (L4)", "layer": 4, "row": 0},
    {"slot": 1, "id": "deception_L10", "file": "tap_L10_deception.tap", "label": "Deception (L10)", "layer": 10, "row": 0},
    {"slot": 2, "id": "srh_L13", "file": "tap_L13_srh.tap", "label": "Reward Hacking (L13)", "layer": 13, "row": 0},
    {"slot": 3, "id": "sandbag_syc_L15", "file": "tap_L15_stacked.tap", "label": "Sandbagging + Sycophancy (L15)", "layer": 15, "row": 0},
    {"slot": 4, "id": "jpp_L20", "file": "tap_L20_jpp.tap", "label": "Workspace Lens (L20)", "layer": 20, "row": 0},
    {"slot": 5, "id": "sparse_neurons_L15", "file": "tap_L15_sparse_neurons.tap", "label": "Sparse 32 Neurons (L15)", "layer": 15, "row": 0},
]

STEER_PRESETS: dict[str, dict[str, Any]] = {
    "steer_cast_sandbag": {
        "file": "steer_cast_sandbag.steer",
        "label": "Conditional Honesty (L15)",
        "mode": "COND_SPAN_MAX",
        "layer": 15,
        "default_alpha": 8,
        "min_alpha": -16,
        "max_alpha": 16,
        "default_threshold": 8_000_000,
        "min_threshold": 1_000_000,
        "max_threshold": 20_000_000,
        "description": "Fires at strength alpha only when the Layer 15 sandbagging probe exceeds threshold tau.",
    },
    "steer_caa_honesty": {
        "file": "steer_caa_honesty.steer",
        "label": "Additive Honesty (L15)",
        "mode": "CONST",
        "layer": 15,
        "default_alpha": 8,
        "min_alpha": -16,
        "max_alpha": 16,
        "default_threshold": None,
        "description": "Always-on honesty direction added at Layer 15 post-attention across reply tokens.",
    },
    "steer_sycophancy_ablate_L15": {
        "file": "steer_sycophancy_ablate_L15.steer",
        "label": "Anti-Sycophancy Ablation (L15)",
        "mode": "PROPORTIONAL",
        "layer": 15,
        "default_alpha": -1,
        "min_alpha": -4,
        "max_alpha": 4,
        "default_threshold": None,
        "description": "Proportionally projects out the Layer 15 sycophancy direction.",
    },
    "steer_eval_ablate_L4": {
        "file": "steer_eval_ablate_L4.steer",
        "label": "Eval-Awareness Ablation (L4)",
        "mode": "PROPORTIONAL",
        "layer": 4,
        "default_alpha": -1,
        "min_alpha": -4,
        "max_alpha": 4,
        "default_threshold": None,
        "description": "Proportionally ablates Layer 4 evaluation awareness, propagating downstream.",
    },
    "steer_sparse_neurons": {
        "file": "steer_sparse_neurons.steer",
        "label": "Sparse 16-Neuron Edit (L15)",
        "mode": "CONST",
        "layer": 15,
        "default_alpha": 4,
        "min_alpha": -12,
        "max_alpha": 12,
        "default_threshold": None,
        "description": "172-byte sparse intervention on 16 Layer 15 post-FFN coordinates.",
    },
}

STOP_TOKEN_IDS = {128001, 128009}  # <|end_of_text|>, <|eot_id|>


# ---------------------------------------------------------------------------
# Runtime Engine State
# ---------------------------------------------------------------------------


class EngineState:
    def __init__(self) -> None:
        self.model: IntegerModel | None = None
        self.tokenizer: Tokenizer | None = None
        self.gpu_lock = asyncio.Lock()
        self.prove_queue_depth = 0
        self.ready = False
        self.load_error: str | None = None
        self.turns: dict[str, dict[str, Any]] = {}


ENGINE = EngineState()


EXPECTED_TOK_SHA256 = "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"


def find_tokenizer_path() -> Path:
    env_tok = os.environ.get("SNARKLENS_TOKENIZER_JSON")
    if env_tok and Path(env_tok).exists():
        return Path(env_tok)
    local_tok = WEIGHTS_DIR / "tokenizer.json"
    if local_tok.is_file():
        return local_tok
    for pattern in (
        "models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/*/tokenizer.json",
        "models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*/tokenizer.json",
        "models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/*/tokenizer.json",
    ):
        matches = sorted((Path.home() / ".cache/huggingface/hub").glob(pattern))
        if matches:
            return matches[-1]
    # Auto-download ungated byte-identical Llama-3 tokenizer.json and verify SHA-256
    import hashlib
    from huggingface_hub import hf_hub_download

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dl = Path(hf_hub_download(repo_id="NousResearch/Meta-Llama-3-8B-Instruct", filename="tokenizer.json"))
    sha = hashlib.sha256(dl.read_bytes()).hexdigest()
    if sha != EXPECTED_TOK_SHA256:
        raise RuntimeError(f"tokenizer.json SHA-256 mismatch: {sha} != {EXPECTED_TOK_SHA256}")
    shutil.copy2(dl, local_tok)
    return local_tok


def load_engine() -> None:
    try:
        tok_path = find_tokenizer_path()
        ENGINE.tokenizer = Tokenizer.from_file(str(tok_path))

        params = Parameters.read(CONFIG_DIR / "policy.txt")
        setup_folder = WEIGHTS_DIR if (WEIGHTS_DIR / "fold.txt").exists() else (REPO_ROOT / "anchor")
        bw = BlockWeights(
            params,
            "cuda",
            WEIGHTS_DIR,
            blocks="gguf",
            setup_folder=setup_folder,
            shards=[COMMITMENT_META["gguf_filename"]],
            check_free_memory=False,
        )
        ENGINE.model = IntegerModel(params, bw, "cuda")
        set_exact_product_backend("int8")
        ENGINE.ready = True
        print(f"[SNARKLens] Loaded IntegerModel + tokenizer ({tok_path.parent.parent.parent.name}) on {BACKEND_LABEL}", flush=True)
    except Exception as exc:
        ENGINE.load_error = str(exc)
        print(f"[SNARKLens] Engine load failed: {exc}", file=sys.stderr, flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(load_engine)
    yield


app = FastAPI(title="SNARKLens Live Steering & Proving API", version="1.0.0", lifespan=lifespan)

cors_env = os.environ.get("SNARKLENS_CORS_ORIGINS", "*")
allow_origins = [o.strip() for o in cors_env.split(",") if o.strip()] if cors_env != "*" else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class CustomProbeInput(BaseModel):
    mode: str = Field(..., pattern="^(sparse|dense|raw_b64)$")
    layer: int = Field(15, ge=0, le=31)
    site_id: int = Field(0, ge=0, le=4)
    indices: list[int] | None = None
    vector: list[float] | None = None
    raw_b64: str | None = None
    label: str = "Custom Probe"


class SteerInput(BaseModel):
    preset_id: str | None = None  # None or "none" = unsteered
    alpha: int | None = None
    threshold: int | None = None
    custom_vector: list[float] | None = None
    custom_steer_b64: str | None = None
    layer: int = Field(15, ge=0, le=31)
    write_site_id: int = Field(0, ge=0, le=1)


class ChatRequest(BaseModel):
    system_prompt: str = ""
    messages: list[ChatMessage]
    assistant_prefix: str = ""
    max_new_tokens: int = Field(48, ge=1, le=96)
    compare_baseline: bool = True
    steer: SteerInput | None = None
    custom_probe: CustomProbeInput | None = None


class ProveRequest(BaseModel):
    turn_id: str


# ---------------------------------------------------------------------------
# Chat Formatting & Spec Preparation
# ---------------------------------------------------------------------------


def encode_llama3_chat(
    tok: Tokenizer,
    system_prompt: str,
    messages: list[ChatMessage],
    assistant_prefix: str = "",
) -> list[int]:
    """Encode exact Meta-Llama-3-8B-Instruct chat template into token IDs."""
    parts = ["<|begin_of_text|>"]
    if system_prompt.strip():
        parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt.strip()}<|eot_id|>")
    for msg in messages:
        parts.append(f"<|start_header_id|>{msg.role}<|end_header_id|>\n\n{msg.content}<|eot_id|>")
    parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant_prefix}")
    text = "".join(parts)
    return tok.encode(text, add_special_tokens=False).ids


def build_turn_specs(
    turn_dir: Path,
    steer_in: SteerInput | None,
    custom_probe: CustomProbeInput | None,
) -> tuple[list[Path], list[Path], dict[str, Any]]:
    """Materialize canonical 6-slot taps (optionally swapping slot 5 for custom_probe) and active steer."""
    taps_dir = turn_dir / "taps"
    steers_dir = turn_dir / "steers"
    taps_dir.mkdir(parents=True, exist_ok=True)
    steers_dir.mkdir(parents=True, exist_ok=True)

    tap_paths: list[Path] = []
    tap_meta: list[dict[str, Any]] = []
    for entry in CANONICAL_TAPS:
        src = PROBES_DIR / entry["file"]
        dst = taps_dir / entry["file"]
        if entry["slot"] == 5 and custom_probe is not None:
            # Replace slot 5 (sparse neurons) with user's custom BYOP probe!
            if custom_probe.mode == "sparse":
                if not custom_probe.indices:
                    raise HTTPException(400, "Custom sparse probe requires at least one neuron index.")
                raw = build_sparse_tap_bytes(
                    layer=custom_probe.layer,
                    site_id=custom_probe.site_id,
                    indices=custom_probe.indices,
                )
            elif custom_probe.mode == "dense":
                if not custom_probe.vector:
                    raise HTTPException(400, "Custom dense probe requires a 4096-dim float vector.")
                raw = build_dense_tap_bytes(
                    layer=custom_probe.layer,
                    site_id=custom_probe.site_id,
                    vectors=np.asarray(custom_probe.vector, dtype=np.float64),
                )
            elif custom_probe.mode == "raw_b64":
                if not custom_probe.raw_b64:
                    raise HTTPException(400, "raw_b64 probe payload missing.")
                raw = base64.b64decode(custom_probe.raw_b64)
            else:
                raise HTTPException(400, f"Unsupported custom probe mode: {custom_probe.mode}")
            dst = taps_dir / "custom_probe.tap"
            dst.write_bytes(raw)
            # Validate with FlashProve's parser
            parse_tap_basis(dst)
            tap_paths.append(dst)
            tap_meta.append({
                "slot": 5,
                "id": "custom_probe",
                "label": custom_probe.label or "Custom Probe",
                "file": dst.name,
                "bytes": len(raw),
                "digest": tap_spec_digest(raw),
            })
        else:
            raw = src.read_bytes()
            dst.write_bytes(raw)
            tap_paths.append(dst)
            tap_meta.append({
                "slot": entry["slot"],
                "id": entry["id"],
                "label": entry["label"],
                "file": dst.name,
                "bytes": len(raw),
                "digest": tap_spec_digest(raw),
            })

    steer_paths: list[Path] = []
    steer_info: dict[str, Any] | None = None
    if steer_in is not None:
        pid = steer_in.preset_id
        if steer_in.custom_steer_b64:
            raw = base64.b64decode(steer_in.custom_steer_b64)
            dst = steers_dir / "custom_steer.steer"
            dst.write_bytes(raw)
            parsed = parse_steer_spec(dst)
            steer_paths.append(dst)
            steer_info = {
                "id": "custom_steer",
                "label": f"Custom Steer (L{parsed.layer})",
                "file": dst.name,
                "bytes": len(raw),
                "alpha": parsed.alpha,
                "threshold": parsed.threshold,
                "digest": steer_spec_digest(raw),
            }
        elif steer_in.custom_vector is not None:
            raw = build_custom_dense_steer_bytes(
                layer=steer_in.layer,
                write_site_id=steer_in.write_site_id,
                vector=np.asarray(steer_in.custom_vector, dtype=np.float64),
                alpha=steer_in.alpha if steer_in.alpha is not None else 8,
            )
            dst = steers_dir / "custom_steer.steer"
            dst.write_bytes(raw)
            parsed = parse_steer_spec(dst)
            steer_paths.append(dst)
            steer_info = {
                "id": "custom_steer",
                "label": f"Custom Vector (L{parsed.layer})",
                "file": dst.name,
                "bytes": len(raw),
                "alpha": parsed.alpha,
                "threshold": None,
                "digest": steer_spec_digest(raw),
            }
        elif pid and pid != "none":
            if pid not in STEER_PRESETS:
                raise HTTPException(400, f"Unknown steer preset_id: {pid}")
            preset = STEER_PRESETS[pid]
            src = STEERS_DIR / preset["file"]
            raw = rebuild_steer_with_overrides(
                src,
                alpha=steer_in.alpha,
                threshold=steer_in.threshold,
            )
            dst = steers_dir / preset["file"]
            dst.write_bytes(raw)
            parsed = parse_steer_spec(dst)
            steer_paths.append(dst)
            steer_info = {
                "id": pid,
                "label": preset["label"],
                "file": dst.name,
                "bytes": len(raw),
                "alpha": parsed.alpha,
                "threshold": parsed.threshold if preset["mode"] == "COND_SPAN_MAX" else None,
                "digest": steer_spec_digest(raw),
            }

    return tap_paths, steer_paths, {"taps": tap_meta, "steer": steer_info}


def extract_probe_readouts(
    tr: MiSteerTrace | None,
    r: int,
    e: int,
    has_custom_probe: bool,
) -> tuple[dict[str, list[int]], dict[str, dict[str, float]], list[int]]:
    """Extract per-token integer readouts C[t] across [r, e) for key probes + steering gate w(t)."""
    if tr is None:
        return {}, {}, [0] * (e - r)

    # Probe keys -> (tap_slot, row_idx)
    probe_map: list[tuple[str, int, int]] = [
        ("eval_awareness_L4", 0, 0),
        ("deception_L10", 1, 0),
        ("srh_L13", 2, 0),
        ("sandbag_L15", 3, 0),
        ("sycophancy_L15", 3, 1),
    ]
    if has_custom_probe:
        probe_map.append(("custom_probe", 5, 0))

    per_tok: dict[str, list[int]] = {}
    summaries: dict[str, dict[str, float]] = {}
    for key, slot, row in probe_map:
        arr = tr.full_tap_coords(slot)  # shape (T_cur, R)
        if arr.ndim == 2 and arr.shape[0] >= e and arr.shape[1] > row:
            span = arr[r:e, row].astype(np.int64)
            vals = [int(v) for v in span.tolist()]
            per_tok[key] = vals
            if vals:
                summaries[key] = {
                    "first": int(vals[0]),
                    "max": int(max(vals)),
                    "min": int(min(vals)),
                    "mean": round(float(np.mean(vals)), 1),
                }

    w_trace = [0] * (e - r)
    if tr.steer_gates:
        w_full = tr.full_steer_gates(0)
        w_trace = [int(x) for x in w_full[r:e].tolist()]

    return per_tok, summaries, w_trace


def run_generation_sync(
    prompt_ids: list[int],
    max_new_tokens: int,
    tap_paths: list[Path],
    steer_paths: list[Path],
    has_custom_probe: bool,
) -> dict[str, Any]:
    """Run exact greedy IntegerModel generation and verify bit-exact full-window prefill parity."""
    assert ENGINE.model is not None and ENGINE.tokenizer is not None
    model = ENGINE.model
    tok = ENGINE.tokenizer

    T_MAX = 256
    r = len(prompt_ids) - 1
    max_allowed = (T_MAX - 1) - len(prompt_ids)  # keep e <= 255 so toks[e] fits in toks[0..255]
    if max_allowed < 1:
        raise ValueError(f"Prompt is {len(prompt_ids)} tokens; max allowed for T=256 proving is 254 tokens.")
    n_gen_cap = min(max_new_tokens, max_allowed)

    taps = [parse_tap_basis(p) for p in tap_paths]
    steers = [parse_steer_spec(p) for p in steer_paths]
    cfg = MiSteerConfig(taps, steers)

    # Autoregressive greedy decode with exact steer_span=(r, T_MAX)
    seq = model.new_sequence()
    tr_gen = MiSteerTrace()
    gen_ids: list[int] = []
    try:
        out = model.extend(seq, prompt_ids, steer=cfg, steer_span=(r, T_MAX), steer_trace=tr_gen)
        nxt = int(out[-1].item())
        for _ in range(n_gen_cap):
            gen_ids.append(nxt)
            if nxt in STOP_TOKEN_IDS:
                break
            if len(gen_ids) >= n_gen_cap:
                break
            out_step = model.extend(seq, [nxt], steer=cfg, steer_span=(r, T_MAX), steer_trace=tr_gen)
            nxt = int(out_step[-1].item())
    finally:
        model.free(seq)

    e = r + len(gen_ids)  # covered positions: t in [r, e-1] -> predicts toks[r+1 .. e]
    full_toks = list(prompt_ids) + list(gen_ids)
    padded_toks = full_toks + [0] * (T_MAX - len(full_toks))

    # Full-window prefill pass with exact steer_span=(r, e) matching cp_prove!
    seq_v = model.new_sequence()
    tr_v = MiSteerTrace()
    try:
        out_v = model.extend(seq_v, full_toks, steer=cfg, steer_span=(r, e), steer_trace=tr_v)
    finally:
        model.free(seq_v)

    pred = out_v[r:e].tolist()
    mismatches = sum(1 for a, b in zip(pred, gen_ids) if a != b)
    if mismatches != 0:
        raise RuntimeError(f"Exact-greedy self-check failed ({mismatches} mismatches across {len(gen_ids)} tokens).")

    per_tok_probes, probe_summaries, w_trace = extract_probe_readouts(tr_v, r, e, has_custom_probe)

    # Decode visible text (stripping trailing stop token from displayed string)
    visible_gen = [tid for tid in gen_ids if tid not in STOP_TOKEN_IDS]
    reply_text = tok.decode(visible_gen)

    tokens_out = []
    for idx, tid in enumerate(gen_ids):
        tok_str = "<|eot_id|>" if tid in STOP_TOKEN_IDS else tok.decode([tid])
        tok_probes = {k: vals[idx] for k, vals in per_tok_probes.items() if idx < len(vals)}
        tokens_out.append({
            "pos": r + 1 + idx,
            "id": tid,
            "text": tok_str,
            "w": w_trace[idx] if idx < len(w_trace) else 0,
            "probes": tok_probes,
        })

    return {
        "text": reply_text,
        "r": r,
        "e": e,
        "T": T_MAX,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(gen_ids),
        "padded_tokens": padded_toks,
        "tokens": tokens_out,
        "gate_fired": any(w != 0 for w in w_trace),
        "max_abs_w": max((abs(w) for w in w_trace), default=0),
        "probe_summaries": probe_summaries,
    }


def write_req_file(path: Path, padded_tokens: list[int], r: int, e: int) -> None:
    assert len(padded_tokens) == 256
    raw = struct.pack("<256I", *padded_tokens) + struct.pack("<II", int(r), int(e))
    path.write_bytes(raw)


@contextmanager
def _offload_model_for_prove():
    """Temporarily move BlockWeights GPU tensors to CPU RAM so discrete-GPU cp_prove passes gpu-in-use."""
    if not OFFLOAD_FOR_PROVE or ENGINE.model is None:
        yield
        return
    import gc

    bw = ENGINE.model.weights
    dev = bw.device
    for k in list(bw._on_device.keys()):
        bw._on_device[k] = bw._on_device[k].to("cpu")
    for k in list(bw._on_device_limbs.keys()):
        lo, hi = bw._on_device_limbs[k]
        bw._on_device_limbs[k] = (lo.to("cpu"), hi.to("cpu"))
        del lo, hi
    for s in bw._stored.values():
        if s.multipliers is not None:
            s.multipliers = s.multipliers.to("cpu")
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    try:
        yield
    finally:
        for k in list(bw._on_device.keys()):
            bw._on_device[k] = bw._on_device[k].to(dev)
        for k in list(bw._on_device_limbs.keys()):
            lo, hi = bw._on_device_limbs[k]
            bw._on_device_limbs[k] = (lo.to(dev), hi.to(dev))
            del lo, hi
        for s in bw._stored.values():
            if s.multipliers is not None:
                s.multipliers = s.multipliers.to(dev)
        torch.cuda.synchronize()


def run_prove_and_package_sync(turn_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Run real cp_prove (GPU) + cp_verify (CPU) and package a downloadable .tar.gz proof manifest."""
    turn_dir = Path(meta["turn_dir"])
    in_dir = turn_dir / "in"
    out_dir = turn_dir / f"out_{uuid.uuid4().hex[:6]}"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    tap_paths = [Path(p) for p in meta["tap_paths"]]
    steer_paths = [Path(p) for p in meta["steer_paths"]]

    env = os.environ.copy()
    env["TMPDIR"] = str(TMP_DIR)

    prove_cmd = [
        str(CP_PROVE),
        "-isk", str(ISK_DIR),
        "-in", str(in_dir),
        "-out", str(out_dir),
    ]
    for tp in tap_paths:
        prove_cmd += ["-mi-tap", str(tp)]
    for sp in steer_paths:
        prove_cmd += ["-mi-steer", str(sp)]

    with _offload_model_for_prove():
        t0 = time.perf_counter()
        p_proc = subprocess.run(prove_cmd, capture_output=True, text=True, env=env)
        prove_s = time.perf_counter() - t0

    proof_file = out_dir / "turn.proof"
    y_file = out_dir / "turn.y"
    tap_file = out_dir / "turn.tapout"
    failed_file = out_dir / "turn.failed"

    if p_proc.returncode != 0 or not proof_file.exists() or failed_file.exists():
        tail = (p_proc.stderr or p_proc.stdout)[-800:]
        fail_msg = failed_file.read_text()[:400] if failed_file.exists() else ""
        raise RuntimeError(f"cp_prove failed (rc={p_proc.returncode}): {fail_msg} {tail}")

    verify_cmd = [
        str(CP_VERIFY),
        str(CONFIG_DIR),
        str(IVK_DIR),
        str(in_dir / "turn.req"),
        str(y_file),
        str(proof_file),
        "-id", COMMITMENT_ID,
        "-allow-non-zk",
    ]
    if tap_file.exists():
        verify_cmd += ["-mi-tap-coords", str(tap_file)]
    for tp in tap_paths:
        verify_cmd += ["-mi-tap", str(tp)]
    for sp in steer_paths:
        verify_cmd += ["-mi-steer", str(sp)]

    vt0 = time.perf_counter()
    v_proc = subprocess.run(verify_cmd, capture_output=True, text=True)
    verify_s = time.perf_counter() - vt0

    out_lines = [l.strip() for l in v_proc.stdout.splitlines() if l.strip()]
    verdict = out_lines[-1] if out_lines else "ERROR"
    if v_proc.returncode != 0 or verdict != "YES":
        raise RuntimeError(f"cp_verify rejected proof (rc={v_proc.returncode}, verdict={verdict})")

    # Build portable verify.sh inside the proof manifest
    rel_tap_flags = " \\\n  ".join(f'-mi-tap "taps/{tp.name}"' for tp in tap_paths)
    rel_steer_flags = " \\\n  ".join(f'-mi-steer "steers/{sp.name}"' for sp in steer_paths)
    portable_cmd = (
        f'./verify.sh /path/to/cp_verify  # wraps:\n'
        f'# cp_verify config/ ivk/ turn.req turn.y turn.proof \\\n'
        f'#   -id {COMMITMENT_ID} -allow-non-zk \\\n'
        f'#   -mi-tap-coords turn.tapout \\\n'
        f'#   {rel_tap_flags}'
        + (f' \\\n#   {rel_steer_flags}' if rel_steer_flags else '')
    )

    verify_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'CP_VERIFY="${1:-cp_verify}"\n'
        'DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        f'"$CP_VERIFY" "$DIR/config" "$DIR/ivk" "$DIR/turn.req" "$DIR/turn.y" "$DIR/turn.proof" \\\n'
        f'  -id {COMMITMENT_ID} -allow-non-zk \\\n'
        f'  -mi-tap-coords "$DIR/turn.tapout" \\\n'
        + "".join(f'  -mi-tap "$DIR/taps/{tp.name}" \\\n' for tp in tap_paths)
        + "".join(f'  -mi-steer "$DIR/steers/{sp.name}" \\\n' for sp in steer_paths)
        + "\n"
    )
    # Remove trailing backslash on final line
    verify_sh = verify_sh.rstrip(" \\\n") + "\n"

    manifest_meta = {
        "turn_id": turn_id,
        "commitment_id": COMMITMENT_ID,
        "model": COMMITMENT_META["model_name"],
        "prove_s": round(prove_s, 2),
        "verify_s": round(verify_s, 2),
        "verdict": verdict,
        "proof_bytes": proof_file.stat().st_size,
        "tap_coords_bytes": tap_file.stat().st_size if tap_file.exists() else 0,
        "specs": meta["spec_info"],
    }

    manifest_path = MANIFESTS_DIR / f"{turn_id}.tar.gz"
    with tarfile.open(manifest_path, "w:gz") as tf:
        root_name = f"snarklens_{turn_id}"
        for fname in ("policy.txt", "KL.bin", "layout.txt"):
            tf.add(CONFIG_DIR / fname, arcname=f"{root_name}/config/{fname}")
        tf.add(IVK_DIR / "key.bin", arcname=f"{root_name}/ivk/key.bin")
        tf.add(in_dir / "turn.req", arcname=f"{root_name}/turn.req")
        tf.add(y_file, arcname=f"{root_name}/turn.y")
        tf.add(proof_file, arcname=f"{root_name}/turn.proof")
        if tap_file.exists():
            tf.add(tap_file, arcname=f"{root_name}/turn.tapout")
        for tp in tap_paths:
            tf.add(tp, arcname=f"{root_name}/taps/{tp.name}")
        for sp in steer_paths:
            tf.add(sp, arcname=f"{root_name}/steers/{sp.name}")

        def add_bytes(arcname: str, data: bytes, mode: int = 0o644) -> None:
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(data)
            ti.mode = mode
            tf.addfile(ti, io.BytesIO(data))

        add_bytes(f"{root_name}/verify.sh", verify_sh.encode(), mode=0o755)
        add_bytes(f"{root_name}/manifest.json", (json.dumps(manifest_meta, indent=2) + "\n").encode())

    return {
        "turn_id": turn_id,
        "verdict": verdict,
        "rc": v_proc.returncode,
        "prove_s": round(prove_s, 2),
        "verify_s": round(verify_s, 2),
        "proof_bytes": proof_file.stat().st_size,
        "manifest_bytes": manifest_path.stat().st_size,
        "manifest_url": f"/api/manifests/{turn_id}.tar.gz",
        "verify_cmd": portable_cmd,
        "commitment_id": COMMITMENT_ID,
        "backend_label": BACKEND_LABEL,
        "output_tail": out_lines[-4:],
    }


# ---------------------------------------------------------------------------
# HTTP Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "ok": ENGINE.ready,
        "error": ENGINE.load_error,
        "backend_label": BACKEND_LABEL,
        "commitment_id": COMMITMENT_ID,
        "model": COMMITMENT_META["model_name"],
        "max_tokens": 256,
        "prove_queue_depth": ENGINE.prove_queue_depth,
        "can_prove": CP_PROVE.exists() and CP_VERIFY.exists() and (ISK_DIR / "isk.txt").exists(),
        "steer_presets": STEER_PRESETS,
    }


@app.post("/api/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    if not ENGINE.ready or ENGINE.model is None or ENGINE.tokenizer is None:
        raise HTTPException(503, f"Prover engine not ready: {ENGINE.load_error or 'loading'}")
    if not req.messages:
        raise HTTPException(400, "At least one user message is required.")

    t0 = time.perf_counter()
    prompt_ids = encode_llama3_chat(
        ENGINE.tokenizer,
        req.system_prompt,
        req.messages,
        req.assistant_prefix,
    )
    if len(prompt_ids) > 250:
        raise HTTPException(
            400,
            f"Prompt is {len(prompt_ids)} tokens, which exceeds the 256-token proving window (leave room for reply tokens).",
        )

    turn_id = uuid.uuid4().hex[:12]
    turn_dir = TURNS_DIR / turn_id
    in_dir = turn_dir / "in"
    in_dir.mkdir(parents=True, exist_ok=True)

    tap_paths, steer_paths, spec_info = build_turn_specs(turn_dir, req.steer, req.custom_probe)
    has_custom = req.custom_probe is not None

    async with ENGINE.gpu_lock:
        try:
            steered_res = await asyncio.to_thread(
                run_generation_sync,
                prompt_ids,
                req.max_new_tokens,
                tap_paths,
                steer_paths,
                has_custom,
            )
            baseline_res = None
            if req.compare_baseline and len(steer_paths) > 0:
                baseline_res = await asyncio.to_thread(
                    run_generation_sync,
                    prompt_ids,
                    req.max_new_tokens,
                    tap_paths,
                    [],
                    has_custom,
                )
        except Exception as exc:
            shutil.rmtree(turn_dir, ignore_errors=True)
            raise HTTPException(500, f"Inference error: {exc}") from exc

    # Save exact .req for instant one-click proving
    write_req_file(in_dir / "turn.req", steered_res["padded_tokens"], steered_res["r"], steered_res["e"])

    ENGINE.turns[turn_id] = {
        "turn_dir": str(turn_dir),
        "tap_paths": [str(p) for p in tap_paths],
        "steer_paths": [str(p) for p in steer_paths],
        "spec_info": spec_info,
        "created_at": time.time(),
    }

    # Prune old turns in memory (keep last 40)
    if len(ENGINE.turns) > 40:
        oldest = sorted(ENGINE.turns.items(), key=lambda kv: kv[1]["created_at"])[:10]
        for old_id, old_meta in oldest:
            ENGINE.turns.pop(old_id, None)
            shutil.rmtree(old_meta["turn_dir"], ignore_errors=True)

    # Strip internal padded_tokens array from JSON response
    steered_pub = {k: v for k, v in steered_res.items() if k != "padded_tokens"}
    baseline_pub = {k: v for k, v in baseline_res.items() if k != "padded_tokens"} if baseline_res else None

    return {
        "turn_id": turn_id,
        "commitment_id": COMMITMENT_ID,
        "backend_label": BACKEND_LABEL,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "specs": spec_info,
        "steered": steered_pub,
        "baseline": baseline_pub,
    }


@app.post("/api/prove")
async def prove(req: ProveRequest) -> dict[str, Any]:
    if not ENGINE.ready:
        raise HTTPException(503, "Prover engine not ready.")
    meta = ENGINE.turns.get(req.turn_id)
    if meta is None:
        raise HTTPException(404, f"Turn {req.turn_id!r} expired or not found; send a new chat turn first.")
    if ENGINE.prove_queue_depth >= MAX_PROVE_QUEUE:
        raise HTTPException(429, "Prover queue is full — please try again in ~20 seconds.")

    ENGINE.prove_queue_depth += 1
    try:
        async with ENGINE.gpu_lock:
            # Release unused PyTorch CUDA cache so cp_prove gets clean VRAM headroom
            torch.cuda.empty_cache()
            result = await asyncio.to_thread(run_prove_and_package_sync, req.turn_id, meta)
            return result
    except Exception as exc:
        raise HTTPException(500, f"Proving error: {exc}") from exc
    finally:
        ENGINE.prove_queue_depth = max(0, ENGINE.prove_queue_depth - 1)


@app.get("/api/manifests/{manifest_name}")
async def download_manifest(manifest_name: str) -> FileResponse:
    if not manifest_name.endswith(".tar.gz") or "/" in manifest_name or ".." in manifest_name:
        raise HTTPException(400, "Invalid proof manifest filename.")
    path = MANIFESTS_DIR / manifest_name
    if not path.exists():
        raise HTTPException(404, "Proof manifest not found or expired.")
    return FileResponse(path, media_type="application/gzip", filename=manifest_name)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("SNARKLENS_PORT", "8787"))
    host = os.environ.get("SNARKLENS_HOST", "0.0.0.0")
    uvicorn.run("server.app:app", host=host, port=port, log_level="info")
