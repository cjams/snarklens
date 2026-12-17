"""Shared repo-relative paths, tokenizer resolution, and IntegerModel loader for experiments/."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
FLASHPROVE_DIR = Path(os.environ.get("SNARKLENS_FLASHPROVE_DIR", str(REPO_ROOT / "FlashProve")))
CONFIG_DIR = Path(os.environ.get("SNARKLENS_CONFIG_DIR", str(REPO_ROOT / "config")))
PROBES_DIR = REPO_ROOT / "probes"
STEERS_DIR = REPO_ROOT / "steers"
EXAMPLES_DIR = REPO_ROOT / "examples"

WORK_DIR = Path(os.environ.get("SNARKLENS_EXP_WORK_DIR", str(REPO_ROOT / "work")))
DATA_DIR = Path(os.environ.get("SNARKLENS_DATA_DIR", str(WORK_DIR / "data")))
WEIGHTS_DIR = Path(os.environ.get("SNARKLENS_WEIGHTS_DIR", str(WORK_DIR / "weights")))
EXP_OUT_DIR = Path(os.environ.get("SNARKLENS_EXP_OUT_DIR", str(WORK_DIR / "experiments")))

TOKENIZER_REPO = "NousResearch/Meta-Llama-3-8B-Instruct"
TOKENIZER_SHA256 = "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"
GGUF_FILENAME = "Meta-Llama-3-8B-Instruct-Q8_0.gguf"


def add_integer_model_to_path() -> None:
    """Ensure FlashProve's `integer_model` package and repo root are importable."""
    im_dir = str(FLASHPROVE_DIR / "integrations" / "vllm" / "integer_model")
    for p in (str(REPO_ROOT), str(Path(__file__).resolve().parent), im_dir):
        if p not in sys.path:
            sys.path.insert(0, p)


def resolve_tokenizer_path() -> Path:
    """Locate or download the ungated Llama-3-8B-Instruct tokenizer.json with SHA-256 verification."""
    env_tok = os.environ.get("SNARKLENS_TOKENIZER_PATH") or os.environ.get("SNARKLENS_TOKENIZER_JSON")
    if env_tok and Path(env_tok).exists():
        return Path(env_tok)

    local = WEIGHTS_DIR / "tokenizer.json"
    if local.exists():
        return local

    # Try downloading ungated tokenizer from NousResearch mirror
    from huggingface_hub import hf_hub_download

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    cached = Path(hf_hub_download(repo_id=TOKENIZER_REPO, filename="tokenizer.json"))
    raw = cached.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != TOKENIZER_SHA256:
        raise RuntimeError(f"tokenizer.json SHA-256 mismatch: got {got}, expected {TOKENIZER_SHA256}")
    local.write_bytes(raw)
    return local


def load_tokenizer() -> Tokenizer:
    return Tokenizer.from_file(str(resolve_tokenizer_path()))


def resolve_setup_folder(weights_dir: Path) -> Path:
    """Return weights_dir if it holds fold.txt/wsums.txt, else fall back to REPO_ROOT/anchor."""
    if (weights_dir / "fold.txt").exists() and (weights_dir / "wsums.txt").exists():
        return weights_dir
    return REPO_ROOT / "anchor"


def load_integer_model(
    *,
    policy_path: Path | None = None,
    weights_dir: Path | None = None,
    device: str = "cuda",
):
    """Load FlashProve's bit-exact IntegerModel (Meta-Llama-3-8B-Instruct Q8_0)."""
    add_integer_model_to_path()
    from integer_model import IntegerModel, Parameters
    from integer_model.block_weights import BlockWeights

    pol = policy_path or (CONFIG_DIR / "policy.txt")
    wdir = weights_dir or WEIGHTS_DIR
    gguf_path = wdir / GGUF_FILENAME
    if not gguf_path.exists():
        raise FileNotFoundError(
            f"Missing GGUF weights at {gguf_path}. Run ./scripts/reproduce_commitment.sh first "
            "or set SNARKLENS_WEIGHTS_DIR."
        )
    params = Parameters.read(pol)
    bw = BlockWeights(
        params,
        device,
        wdir,
        blocks="gguf",
        setup_folder=resolve_setup_folder(wdir),
        shards=[GGUF_FILENAME],
        check_free_memory=False,
    )
    model = IntegerModel(params, bw, device)
    return params, bw, model
