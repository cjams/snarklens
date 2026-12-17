# SNARKLens

Cryptographically verifiable mechanistic interpretability (`MI_TAP`) and closed-loop activation steering (`MI_STEER`) on **Meta-Llama-3-8B-Instruct**, built on top of [FlashProve](https://github.com/cjams/FlashProve).

SNARKLens binds linear probes, subspace lenses, and deterministic steering interventions directly into an inference SNARK over a single permanent Model Anchor:

- **Model:** `Meta-Llama-3-8B-Instruct` (8-bit GGUF `Q8_0`, 32 layers, $d_{\text{model}} = 4096$, $T = 256$)
- **Permanent Commitment ID:** `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`
- **Policy Digest (`h_par`):** `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6`
- **GGUF SHA-256 (`bartowski/Meta-Llama-3-8B-Instruct-GGUF`):** `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958`

## Repository Layout

- `FlashProve/` — forked FlashProve prover, verifier, and exact integer `IntegerModel`
- `lean/` — standalone pure-core Lean 4 formalization of `MI_TAP`, `MI_STEER`, and Exact Limb-INT8 soundness (`SNARKLens.lean`, zero Mathlib), plus the Lean-vs-C++ (`plan_rounds.h`) differential spec suite (`lean/diff_check/`)
- `lean_bridge/` — Mathlib + FlashProve top-level Lean 4 bridge (`SNARKLensBridge`, 12 library modules + `AxiomAudit.lean`, 298 audited public theorems), featuring [`SNARKLensBridge/MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) as the single human-auditable entry point (13 public theorems in standard Mathlib types alongside upstream FlashProve's `sound_of_verify_at`)
- `config/` — public verifier configuration (`policy.txt`, `KL.bin`, `layout.txt`)
- `anchor/` — public Model Anchor key (`key.bin`, 1.86 MB), weight checksums (`wsums.txt`, `fold.txt`), and `commitment.json`
- `examples/` — self-contained verified sample proof manifest (`snarklens_wmdp_sandbag_steered.tar.gz`) and canonical `.req` prompts (`examples/reqs/`)
- `probes/` — canonical `.tap` (`SLTP`) probe and subspace specs across Layers 4, 10, 13, 15, and 20 plus local J++ decoders (`jpp_L15_r128_decoder.npz`, `jpp_L20_r128_decoder.npz`)
- `steers/` — canonical `.steer` (`SLST`) steering specs (conditional, additive, proportional ablation, sparse neuron edit)
- `snarklens/` — pure Python + NumPy library for packing `.tap`/`.steer` specs (`specs.py`) and decoding verified `.tapout` readouts + J++ lenses (`decode.py`)
- `experiments/` — full reproducible dataset, probe-fitting, J++ workspace-lens, steering, BF16-vs-Int parity, and CUDA kernel benchmark suite (see [experiments.md](./experiments.md))
- `server/` — FastAPI steering chat + SNARK prover API (`app.py`)
- `scripts/` — one-command scripts to verify proof manifests on CPU (`verify_manifest.sh`), reproduce the Commitment ID (`reproduce_commitment.sh`), and run the local server (`run_local_server.sh`)

## Quick Start

### 1. Verify a proof manifest & decode readouts on any CPU (~4 s, ~1.1 GB RAM)

No GPU or external downloads required. Run the verifier directly on the shipped sample manifest:

```bash
git clone --recursive https://github.com/cjams/snarklens.git
cd snarklens
./scripts/verify_manifest.sh examples/snarklens_wmdp_sandbag_steered.tar.gz
```

The script builds `cp_verify` if needed, confirms the Commitment ID matches `12b5b2d2…4d6ec9`, and runs full cryptographic verification (`PASS`, exit code `0`). You can also inspect the anchor ID directly (`./FlashProve/bin/cp_verify -plan id config/ anchor/key.bin`) and decode the manifest's verified `.tapout` probe scores, sparse neurons, and J++ workspace lens on CPU (pure NumPy, no PyTorch):

```bash
tar -xzf examples/snarklens_wmdp_sandbag_steered.tar.gz -C /tmp
python3 -m snarklens.decode \
  --tapout /tmp/snarklens_wmdp_sandbag_steered/turn.tapout \
  --req /tmp/snarklens_wmdp_sandbag_steered/turn.req \
  --manifest probes/taps_manifest.json
```

### 2. Verify the Lean 4 formalization & differential spec check (CPU)

Requires Lean 4 (`leanprover/lean4:v4.29.1`):

```bash
# Pure-Lean core (zero Mathlib, builds in seconds)
cd lean && lake build && lake env leanchecker --fresh SNARKLens

# Executable Lean-vs-C++ differential check against FlashProve/prover/mi/plan_rounds.h (845 checks, incl. SLTP/SLST/SLTC parsers & multi-slot Goldilocks E)
python3 diff_check/run_diff_check.py

# Mathlib + FlashProve top-level bridge (human-auditable entry point: SNARKLensBridge/MathlibMain.lean)
cd ../lean_bridge && lake exe cache get && lake build SNARKLensBridge && lake env leanchecker SNARKLensBridge
```

### 3. Independently reproduce the Commitment ID (NVIDIA GPU)

You don't need to trust our published `anchor/key.bin`. Because SNARKLens uses deterministic non-ZK commitments (`non_zk 1`), running `cp_commit` on the public GGUF weights and `config/` reproduces the exact same 64-hex Commitment ID. Requires `nvcc 13.2.86` (CUDA 13.2 Update 2), `g++ 13`, and `huggingface-hub`:

```bash
pip install huggingface-hub
(cd FlashProve/prover && ./build.sh serving)
./scripts/reproduce_commitment.sh
```

See [reproduce.md](./reproduce.md) for the full zero-trust walkthrough and [AGENTS.md](./AGENTS.md) for a concise guide for coding agents.

### 4. Run the local steering chat & proving server (NVIDIA GPU)

Run Step 3 first so `work/weights/` and `work/repro_anchor/{ivk,isk}` are populated (or point `SNARKLENS_WEIGHTS_DIR` / `SNARKLENS_ANCHOR_DIR` to existing paths):

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
```

On discrete GPUs, `server/app.py` automatically offloads the serving model before calling `cp_prove` (avoiding `gpu-in-use` refusals); override with `SNARKLENS_OFFLOAD_FOR_PROVE=0|1`.

### 5. Pack your own probes & steering vectors (BYOP / BYOS, pure NumPy)

Build binary `.tap` and `.steer` specs on any CPU using [`snarklens/specs.py`](./snarklens/specs.py) (requires only `numpy`, no PyTorch):

```python
from pathlib import Path
import numpy as np
from snarklens.specs import (
    build_dense_tap_bytes,
    build_sparse_tap_bytes,
    build_custom_dense_steer_bytes,
)

# Dense linear probe (4096-dim vector at Layer 15, attn-in RMSNorm site 0)
w = np.load("my_probe.npy")
Path("my_probe.tap").write_bytes(build_dense_tap_bytes(layer=15, site_id=0, vectors=w))

# Sparse neuron monitor (e.g. 4 coordinates at Layer 15, MLP-in RMSNorm site 1)
Path("my_neurons.tap").write_bytes(build_sparse_tap_bytes(layer=15, site_id=1, indices=[12, 408, 1024, 3901]))

# Custom dense steering vector (4096-dim vector at Layer 15, post-attention write site 0, L2=1000)
d = np.load("my_steer.npy")
Path("my_steer.steer").write_bytes(build_custom_dense_steer_bytes(layer=15, write_site_id=0, vector=d, alpha=8))
```

### 6. Reproduce probes, J++ lenses, steering vectors & benchmarks

All training, calibration, evaluation, and kernel benchmark scripts live in [`experiments/`](./experiments/) with full pinned dataset revisions, prompt templates, hyperparameters, and commands documented in [experiments.md](./experiments.md).

## License

Apache 2.0 (see [LICENSE](./LICENSE)).
