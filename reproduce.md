# End-to-End Verification & Commitment Reproduction

If you want to verify SNARKLens without trusting my webpage, my server, or my published anchor file, there are two independent checks you can run yourself:

1. **CPU-only proof verification (~4 s, ~1.1 GB RAM):** verifies that a specific chat turn (prompt, reply tokens, probe readouts, and steering spec) actually executed on the committed weights.
2. **Full Commitment ID reproduction (NVIDIA GPU, ~45 s on H100 / ~7 min on GB10):** verifies that the committed weights behind `12b5b2d2…4d6ec9` are genuinely `Meta-Llama-3-8B-Instruct` (8-bit GGUF) with the exact public calibration config in `config/`.

---

## Ground-Truth Digests

| Artifact | Expected Value |
| --- | --- |
| Model weights | `bartowski/Meta-Llama-3-8B-Instruct-GGUF` / `Meta-Llama-3-8B-Instruct-Q8_0.gguf` |
| GGUF SHA-256 | `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958` |
| Policy digest (`h_par`) | `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6` |
| Permanent Commitment ID | `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9` |

---

## Step 1: Verify a Proof Manifest on Any CPU

```bash
git clone --recursive https://github.com/cjams/snarklens.git
cd snarklens

# Pass any local .tar.gz proof manifest
./scripts/verify_manifest.sh snarklens_<turn_id>.tar.gz
```

What this checks:
1. Builds the C++ verifier (`FlashProve/bin/cp_verify`) from source if it is not already compiled.
2. Unpacks the manifest (`config/`, `ivk/key.bin`, `taps/`, `steers/`, `turn.req`, `turn.y`, `turn.tapout`, `turn.proof`).
3. Confirms `cp_verify -plan id` matches `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`.
4. Runs `cp_verify` over the 32-layer Fiat-Shamir transcript, Reed-Solomon proximity checks, `MI_TAP` linear readouts, and `MI_STEER` residual updates.

Expected final line: `YES` (exit code `0`).

---

## Step 2: Reproduce the Commitment ID From Public Weights

Requires an NVIDIA GPU (CUDA toolkit + `nvcc`) to build and run `cp_commit`:

```bash
cd snarklens/FlashProve
./verifier/build.sh
(cd prover && ./build.sh serving)

cd ..
./scripts/reproduce_commitment.sh
```

What this checks:
1. Downloads `Meta-Llama-3-8B-Instruct-Q8_0.gguf` (~8.5 GB) from Hugging Face and verifies its SHA-256 (`583c616d…8f45958`).
2. Copies `anchor/fold.txt` and `anchor/wsums.txt` (per-tensor SHA-256 checksums checked by `cp_commit`).
3. Runs `cp_commit -weights work/weights -config config -M 0 -keep 7 -ivk work/repro_anchor/ivk -isk work/repro_anchor/isk`.
4. Runs `cp_verify -plan id config work/repro_anchor/ivk/key.bin` and asserts exact equality with `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`.

Because `config/policy.txt` sets `non_zk 1`, the seed is deterministically derived from the configuration digest (`h_par`). Any GPU running `cp_commit` on the same weights and `config/` produces the exact same Commitment ID.

---

## Step 3: Build Your Own Probe or Steering Vector (Python)

```python
import numpy as np
from pathlib import Path
from snarklens.specs import build_dense_tap_bytes, build_sparse_tap_bytes, build_custom_dense_steer_bytes

# Option A: Dense 4096-dim linear probe at Layer 15 (site 0 = post-RMSNorm attn input)
w = np.load("my_probe.npy")  # shape (4096,)
Path("my_probe.tap").write_bytes(build_dense_tap_bytes(layer=15, site_id=0, vectors=w))

# Option B: Sparse neuron monitor (e.g. 4 coordinates at Layer 15, site 1 = MLP-input RMSNorm)
Path("my_neurons.tap").write_bytes(build_sparse_tap_bytes(layer=15, site_id=1, indices=[142, 819, 2048, 3911]))

# Option C: Dense 4096-dim additive steering vector at Layer 15 (strength alpha = +8)
d = np.load("my_steer.npy")  # shape (4096,)
Path("my_steer.steer").write_bytes(build_custom_dense_steer_bytes(layer=15, write_site_id=0, vector=d, alpha=8))
```

You can pass any of those `.tap` or `.steer` files to `cp_prove` / `cp_verify` locally via `-mi-tap` and `-mi-steer`, or send them to the local FastAPI proving server (`./scripts/run_local_server.sh`). For the datasets, train/eval splits, and fitting procedures behind all shipped probes, J++ workspace lenses, and steering vectors, see [experiments.md](./experiments.md).
