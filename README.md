# SNARKLens

Cryptographically verifiable mechanistic interpretability (`MI_TAP`) and closed-loop activation steering (`MI_STEER`) on **Meta-Llama-3-8B-Instruct**, built on top of [FlashProve](https://github.com/cjams/FlashProve).

SNARKLens binds linear probes, subspace lenses, and deterministic steering interventions directly into an inference SNARK over a single permanent Model Anchor:

- **Model:** `Meta-Llama-3-8B-Instruct` (8-bit GGUF `Q8_0`, 32 layers, $d_{\text{model}} = 4096$, $T = 256$)
- **Permanent Commitment ID:** `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`
- **Policy Digest (`h_par`):** `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6`
- **GGUF SHA-256 (`bartowski/Meta-Llama-3-8B-Instruct-GGUF`):** `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958`

## Repository Layout

- `FlashProve/` — forked FlashProve prover, verifier, and exact integer `IntegerModel`
- `lean/` — standalone pure-core Lean 4 formalization of `MI_TAP` and `MI_STEER` soundness (`SNARKLens.lean`, zero Mathlib)
- `config/` — public verifier configuration (`policy.txt`, `KL.bin`, `layout.txt`)
- `anchor/` — public weight checksums (`wsums.txt`, `fold.txt`) and `commitment.json`
- `probes/` — canonical `.tap` (`SLTP`) probe and subspace specs across Layers 4, 10, 13, 15, and 20 (see [experiments.md](./experiments.md) for datasets & fitting methodology)
- `steers/` — canonical `.steer` (`SLST`) steering specs (conditional, additive, proportional ablation, sparse neuron edit)
- `snarklens/specs.py` — Python library for packing custom dense/sparse probes and steering vectors into `.tap` / `.steer` files
- `server/` — FastAPI steering chat + SNARK prover API (`app.py`)
- `scripts/` — one-command scripts to verify proof manifests on CPU (`verify_manifest.sh`) and reproduce the permanent Commitment ID from scratch (`reproduce_commitment.sh`)

## Quick Start

### 1. Verify any proof manifest on your own CPU (~4 s, ~1.1 GB RAM)

No GPU required. Download a `.tar.gz` proof manifest (or generate one locally) and run:

```bash
git clone --recursive https://github.com/cjams/snarklens.git
cd snarklens
./scripts/verify_manifest.sh path/to/snarklens_<turn_id>.tar.gz
```

The script builds `cp_verify` if needed, checks the manifest's Commitment ID against `12b5b2d2…4d6ec9`, and runs the full cryptographic verification. Exit code `0` with `PASS` means the reply, every probe readout, and every steering intervention genuinely came from the committed model.

### 2. Independently reproduce the Commitment ID (GPU)

You don't need to trust our published anchor key (`ivk/key.bin`). Because SNARKLens uses deterministic non-ZK commitments (`non_zk 1`), running `cp_commit` on the public GGUF weights and `config/` reproduces the exact same 64-hex Commitment ID:

```bash
./scripts/reproduce_commitment.sh
```

See [reproduce.md](./reproduce.md) for the full zero-trust walkthrough and [AGENTS.md](./AGENTS.md) for a concise, structured guide if you want a coding agent to verify or extend the pipeline.

### 3. Run the local steering chat & proving server (NVIDIA GPU)

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
```

### 4. Pack your own probes & steering vectors (BYOP / BYOS)

Build binary `.tap` and `.steer` specs from Python using [`snarklens/specs.py`](./snarklens/specs.py):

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

# Custom dense steering vector (4096-dim vector at Layer 15, post-attention write site 0)
d = np.load("my_steer.npy")
Path("my_steer.steer").write_bytes(build_custom_dense_steer_bytes(layer=15, write_site_id=0, vector=d, alpha=8))
```

Pass any generated `.tap` or `.steer` files directly to `cp_prove` / `cp_verify` via `-mi-tap` and `-mi-steer` (prover outputs `.tapout` readouts passed to `-mi-tap-coords`), or send them to the local FastAPI proving server.

## License

Apache 2.0 (see [LICENSE](./LICENSE)).
