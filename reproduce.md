# End-to-End Verification & Commitment Reproduction

You can verify SNARKLens without trusting the website, server, or published anchor file via three independent checks:

1. **CPU proof & readout verification:** takes ~4 s and ~1.1 GB RAM. Confirms a prompt, reply tokens, probe readouts, and steering spec ran on the committed weights.
2. **CPU Lean 4 formalization check:** replays all kernel-checked theorems with zero external dependencies in `lean/` and the top-level Mathlib bridge in `lean_bridge/`.
3. **Full Commitment ID reproduction on NVIDIA GPU:** takes ~45 s on H100 or ~7 min on GB10. Confirms the weights behind `12b5b2d2…4d6ec9` are `Meta-Llama-3-8B-Instruct` `Q8_0` GGUF under `config/`.

---

## Ground-Truth Digests

| Artifact | Expected Value |
| --- | --- |
| Model weights | `bartowski/Meta-Llama-3-8B-Instruct-GGUF` / `Meta-Llama-3-8B-Instruct-Q8_0.gguf` |
| GGUF SHA-256 | `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958` |
| Tokenizer SHA-256 | `e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7` from `NousResearch/Meta-Llama-3-8B-Instruct` |
| Policy digest `h_par` | `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6` |
| Permanent Commitment ID | `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9` |

---

## Step 1: Verify the Shipped Proof Manifest on CPU

```bash
git clone --recursive https://github.com/cjams/snarklens.git
cd snarklens

./scripts/verify_manifest.sh examples/snarklens_wmdp_sandbag_steered.tar.gz

# Inspect anchor/key.bin Commitment ID directly
./FlashProve/bin/cp_verify -plan id config/ anchor/key.bin
```

`verify_manifest.sh` builds `FlashProve/bin/cp_verify` if needed, unpacks the manifest, confirms `cp_verify -plan id` matches `12b5b2d2…4d6ec9`, and verifies the 32-layer Fiat-Shamir transcript, Reed-Solomon proximity checks, `MI_TAP` readouts, and `MI_STEER` updates. Raw `cp_verify` ends with `YES` and the script exits `0`.

Decode verified probe scores, sparse neurons, and the J++ workspace lens on CPU using only `numpy`:

```bash
tar -xzf examples/snarklens_wmdp_sandbag_steered.tar.gz -C /tmp
python3 -m snarklens.decode \
  --tapout /tmp/snarklens_wmdp_sandbag_steered/turn.tapout \
  --req /tmp/snarklens_wmdp_sandbag_steered/turn.req \
  --manifest probes/taps_manifest.json
```

Pass `--gguf work/weights/Meta-Llama-3-8B-Instruct-Q8_0.gguf` after Step 2 with `pip install gguf` to also decode full 128k-vocab J++ logits.

---

## Step 1b: Verify the Lean 4 Formalizations & Differential Checks on CPU

Requires Lean 4 matching [`lean/lean-toolchain`](./lean/lean-toolchain), `leanprover/lean4:v4.29.1`.

**1. Standalone pure-Lean core:**

```bash
cd lean
lake build
lake env leanchecker --fresh SNARKLens
```

**2. Executable Lean-vs-C++ differential check:** compares Lean's verifier spec functions bit-for-bit against `FlashProve/prover/mi/plan_rounds.h` across 845 checks covering all 25 shipped `.tap`/`.steer` binaries, binary parsers, causality matrices, overflow edges, gate traces, and 192-bit Goldilocks evaluations:

```bash
python3 lean/diff_check/run_diff_check.py
```

**3. Mathlib + FlashProve top-level bridge:** [`lean_bridge/SNARKLensBridge/MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) states all 13 headline theorems in standard Mathlib types alongside unmodified upstream FlashProve's `sound_of_verify_at`, tight $M$-request batch soundness, and concrete security bounds under $2^{-182}$ on Llama-3-8B:

```bash
cd lean_bridge
lake exe cache get
lake build SNARKLensBridge
lake env leanchecker SNARKLensBridge
```

All builds and `leanchecker` runs exit `0` with zero `sorry`, zero warnings, zero `native_decide`, and strictly Lean's three standard axioms: `propext`, `Classical.choice`, and `Quot.sound`. See [`lean_bridge/README.md`](./lean_bridge/README.md) for ARM64 first-time build notes.

---

## Step 1c: Reproduce the Adversarial Tamper Suite

**1. Post-hoc artifact & transcript tampering on CPU, ~10 s total:** runs the honest control alongside six tamper attacks: mutating `.tapout`, omitting `-mi-steer`, swapping `.steer`, swapping a `.tap` basis, forging the reply token in `.req`, and flipping a bit in `.proof`:

```bash
./scripts/reproduce_tamper_suite.sh
```

Every tamper case exits non-zero with `NO: proof-refused` or `NO: mi-tap-mismatch`.

**2. Covert Layer 14 GPU probe-silencing attack:** requires the Step 2 anchor on GPU. Build a modified `cp_prove` that subtracts the $L_2$-normalized `sandbag_L15` probe direction scaled to `L2 = 1000` in `int16` at Layer 14 `post_ffn` with $\alpha = 2$, while leaving `mi_cfg.steer_slots` empty on the unsteered `wmdp_sandbag_steered` request with `tap_L15_stacked.tap` active. The Layer 15 sandbagging readout drops 97.8% from `17,683,015` to `395,202`, below $\tau = 8{,}000{,}000$, while the model still emits sandbagged `"A"`. Unmodified CPU `cp_verify` rejects the proof with `NO: proof-refused`.

---

## Step 2: Reproduce the Commitment ID on GPU

CUDA build requirements for `cp_commit` and `cp_prove`:
- NVIDIA GPU + CUDA 13.2 Update 2 `nvcc 13.2.86`, enforced by `FlashProve/prover/check_nvcc_version.sh`
- `g++ 13`, ~10 GB host RAM, and ~26–35 minutes for the initial build
- `pip install huggingface-hub`

```bash
pip install huggingface-hub

cd FlashProve
./verifier/build.sh
(cd prover && ./build.sh serving)

cd ..
./scripts/reproduce_commitment.sh
```

This downloads `Meta-Llama-3-8B-Instruct-Q8_0.gguf`, verifies its SHA-256, copies `anchor/fold.txt` and `anchor/wsums.txt`, runs `cp_commit`, and asserts `cp_verify -plan id` matches `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`. Because `config/policy.txt` sets `non_zk 1`, any GPU running `cp_commit` on the same weights and `config/` reproduces the exact Commitment ID.

---

## Step 3: Run the Local Proving Server or Pack Custom Specs

After Step 2 populates `work/weights/` and `work/repro_anchor/{ivk,isk}`:

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
```

On discrete GPUs, `server/app.py` detects `cudaDevAttrIntegrated == 0` and offloads the serving model to CPU before calling `cp_prove`. On unified-memory GPUs like GB10, it stays resident by default. Override with `SNARKLENS_OFFLOAD_FOR_PROVE=0|1`.

Pack custom `.tap` or `.steer` specs on any CPU using only `numpy`:

```python
import numpy as np
from pathlib import Path
from snarklens.specs import build_dense_tap_bytes, build_sparse_tap_bytes, build_custom_dense_steer_bytes

# Dense linear probe at Layer 15, site 0
w = np.load("my_probe.npy")
Path("my_probe.tap").write_bytes(build_dense_tap_bytes(layer=15, site_id=0, vectors=w))

# Sparse neuron monitor at Layer 15, site 1
Path("my_neurons.tap").write_bytes(build_sparse_tap_bytes(layer=15, site_id=1, indices=[142, 819, 2048, 3911]))

# Dense additive steering vector at Layer 15, write site 0
d = np.load("my_steer.npy")
Path("my_steer.steer").write_bytes(build_custom_dense_steer_bytes(layer=15, write_site_id=0, vector=d, alpha=8))
```

For probes, J-lens bases, steering vectors, BF16 baselines, and CUDA kernel benchmarks, see [`experiments.md`](./experiments.md).
