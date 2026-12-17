# End-to-End Verification & Commitment Reproduction

If you want to verify SNARKLens without trusting my webpage, my server, or my published anchor file, there are three independent checks you can run yourself:

1. **CPU-only proof & readout verification (~4 s, ~1.1 GB RAM):** verifies that a specific turn (prompt, reply tokens, probe readouts, and steering spec) actually executed on the committed weights.
2. **CPU-only Lean 4 formalization check (~15–40 s):** replays all 1,600 kernel-checked theorems across 13 pure Lean 4 modules with zero external dependencies.
3. **Full Commitment ID reproduction (NVIDIA GPU, ~45 s on H100 / ~7 min on GB10):** verifies that the committed weights behind `12b5b2d2…4d6ec9` are genuinely `Meta-Llama-3-8B-Instruct` (8-bit GGUF) with the exact public calibration config in `config/`.

---

## Ground-Truth Digests

| Artifact | Expected Value |
| --- | --- |
| Model weights | `bartowski/Meta-Llama-3-8B-Instruct-GGUF` / `Meta-Llama-3-8B-Instruct-Q8_0.gguf` |
| GGUF SHA-256 | `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958` |
| Tokenizer (`NousResearch/Meta-Llama-3-8B-Instruct`) | `e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7` |
| Policy digest (`h_par`) | `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6` |
| Permanent Commitment ID | `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9` |

---

## Step 1: Verify the Shipped Proof Manifest on Any CPU

```bash
git clone --recursive https://github.com/cjams/snarklens.git
cd snarklens

# Verify the self-contained sample manifest (builds cp_verify automatically)
./scripts/verify_manifest.sh examples/snarklens_wmdp_sandbag_steered.tar.gz

# Optionally verify anchor/key.bin Commitment ID directly
./FlashProve/bin/cp_verify -plan id config/ anchor/key.bin
```

What `verify_manifest.sh` checks:
1. Builds the C++ verifier (`FlashProve/bin/cp_verify`) from source if it is not already compiled.
2. Unpacks the manifest (`config/`, `ivk/key.bin`, `taps/`, `steers/`, `turn.req`, `turn.y`, `turn.tapout`, `turn.proof`).
3. Confirms `cp_verify -plan id` matches `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`.
4. Runs `cp_verify` over the 32-layer Fiat-Shamir transcript, Reed-Solomon proximity checks, `MI_TAP` linear readouts, and `MI_STEER` residual updates.

Expected output: raw `cp_verify` ends with `YES`, and `verify_manifest.sh` exits `0` with `PASS: Proof cryptographically verified (YES) against Commitment ID 12b5b2d2…4d6ec9`.

To inspect the verified probe scores, sparse neurons, and J++ workspace lens from `turn.tapout` on CPU (requires only `numpy`):

```bash
tar -xzf examples/snarklens_wmdp_sandbag_steered.tar.gz -C /tmp
python3 -m snarklens.decode \
  --tapout /tmp/snarklens_wmdp_sandbag_steered/turn.tapout \
  --req /tmp/snarklens_wmdp_sandbag_steered/turn.req \
  --manifest probes/taps_manifest.json
# Add `--gguf work/weights/Meta-Llama-3-8B-Instruct-Q8_0.gguf` after Step 2 (requires `pip install gguf`) to also decode full 128k-vocab J++ logits.
```

---

## Step 1b: Verify the Lean 4 Formalizations & Differential Spec Check (CPU)

Requires Lean 4 matching [`lean/lean-toolchain`](./lean/lean-toolchain) (`leanprover/lean4:v4.29.1`).

**1. Standalone pure-Lean core (`lean/`, zero Mathlib):**

```bash
cd lean
lake build
lake env leanchecker --fresh SNARKLens
```

**2. Executable Lean-vs-C++ differential check (`lean/diff_check/`):**
Compares Lean's proven verifier spec functions (`tapCheckBounds`, `tapCheckSparseIndices`, `tapCheckCoordsRange`, `tapFoldWeightsDense`, `tapFoldWeightsSparse`, `tapEvalRhs`, `isCausal`, `steerCheckSpec`, `steerEvalGates`, `steerEvalDelta`) bit-for-bit against the compiled C++ verifier header `FlashProve/prover/mi/plan_rounds.h` (`-Wall -Wextra`, zero warnings) across all 25 shipped `.tap`/`.steer` binaries, binary `SLTP`/`SLST`/`SLTC` parser checks, the 32-case causality matrix, 36 heterogeneous multi-slot causality checks, overflow and `INT64_MIN` edges, empty-span and 128-bit proportional rounding across 591 gate traces, and 72 single-slot plus 19 multi-slot `mi_steer_eval_site_delta_E` 192-bit Goldilocks $\mathbb{F}_{p^3}$ algebraic evaluations (845 checks total, 0 mismatches):

```bash
python3 lean/diff_check/run_diff_check.py
```

**3. Mathlib + FlashProve top-level bridge (`lean_bridge/`):**
States all 13 headline theorems ($\mathbb{F}_p$ readout injectivity, dense and sparse `MI_TAP`, dense and sparse `MI_STEER`, causal acyclicity, and both same-segment shared-$z_t$ and cross-segment closed-loop soundness) strictly in standard Mathlib types and explicit numeric literals inside [`lean_bridge/SNARKLensBridge/MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) (zero custom `SNARKLens` symbols in public theorem statements) and pairs them with unmodified upstream FlashProve's `VerifierAndGoals.AtTheName.sound_of_verify_at`, tight $M$-request batch soundness (`qVer = 1,623,938,924`, closing upstream `GAPS.md` §70(c)), and concrete `R16b`-degree bounds (`< 2^{-182}` on Llama-3-8B, `< 2^{-173}` on 70B 256-slot saturation):

```bash
cd lean_bridge
lake exe cache get
lake build SNARKLensBridge
lake env leanchecker SNARKLensBridge
```

All builds and `leanchecker` runs exit `0` with zero `sorry`, zero warnings, zero `native_decide`, and strictly Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). See [`lean_bridge/README.md`](./lean_bridge/README.md) for ARM64 first-time upstream dependency build notes.

---

## Step 1c: Reproduce the Adversarial Tamper Suite

**1. Post-hoc artifact & transcript tampering (any CPU, ~10 s total):**
Runs the honest control (`YES`) alongside all six post-hoc tamper attacks from the evaluation suite (mutating `.tapout`, omitting `-mi-steer`, swapping `.steer`, swapping a `.tap` basis, forging the reply token in `.req`, and flipping a bit in `.proof`) against the shipped proof manifest:

```bash
./scripts/reproduce_tamper_suite.sh
```

Every tamper case deterministically exits non-zero (`NO: proof-refused` or `NO: mi-tap-mismatch`).

**2. Covert Layer 14 GPU probe-silencing attack (NVIDIA GPU, requires Step 2 anchor):**
To reproduce an adversarial prover that injects an unauthorized steering vector on GPU without declaring it in the proof, build a temporary copy of `cp_prove` that subtracts the $L_2$-normalized Layer 15 sandbagging probe direction (`sandbag_L15`, scaled to `L2 = 1000` in `int16`) at Layer 14 `post_ffn` ($\alpha = 2$) during the forward pass while keeping `mi_cfg.steer_slots` empty on the unsteered `wmdp_sandbag_steered` request (`tap_L15_stacked.tap` active). The Layer 15 sandbagging readout drops 97.8% (`17,683,015` to `395,202`, below $\tau = 8{,}000{,}000$) while the model still emits sandbagged `"A"`, and every spec digest and Layer 15 tap check matches, yet unmodified CPU `cp_verify` rejects the resulting proof with `BASE: the masked message in the proof does not satisfy the linear claim` (`NO: proof-refused`).

---

## Step 2: Reproduce the Commitment ID From Public Weights (GPU)

**Build requirements for FlashProve's CUDA prover (`cp_commit` / `cp_prove`):**
- NVIDIA GPU + **CUDA 13.2 Update 2 (`nvcc 13.2.86`)** — enforced strictly by `FlashProve/prover/check_nvcc_version.sh`
- `g++ 13`, ~10 GB host RAM, and ~26–35 minutes for the initial CUDA build
- Python `huggingface-hub` (`pip install huggingface-hub`) for downloading the public GGUF checkpoint

```bash
pip install huggingface-hub

cd FlashProve
./verifier/build.sh
(cd prover && ./build.sh serving)

cd ..
./scripts/reproduce_commitment.sh
```

What this checks:
1. Downloads `Meta-Llama-3-8B-Instruct-Q8_0.gguf` (~8.5 GB) from Hugging Face into `work/weights/` and verifies its SHA-256 (`583c616d…8f45958`).
2. Copies `anchor/fold.txt` and `anchor/wsums.txt` (per-tensor SHA-256 checksums checked by `cp_commit`).
3. Runs `cp_commit -weights work/weights -config config -M 0 -keep 7 -ivk work/repro_anchor/ivk -isk work/repro_anchor/isk`.
4. Runs `cp_verify -plan id config work/repro_anchor/ivk/key.bin` and asserts exact equality with `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`.

Because `config/policy.txt` sets `non_zk 1`, the seed is deterministically derived from `h_par`. Any GPU running `cp_commit` on the same weights and `config/` produces the exact same Commitment ID.

---

## Step 3: Run the Local Proving Server or Pack Custom Specs

Once Step 2 populates `work/weights/` and `work/repro_anchor/{ivk,isk}`:

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
```

On discrete NVIDIA GPUs (e.g., H100/A100/RTX 4090), `server/app.py` automatically detects `cudaDevAttrIntegrated == 0` and offloads the serving model to CPU before invoking `cp_prove` (preventing FlashProve's >2 GiB `gpu-in-use` refusal). On unified-memory GPUs (e.g., GB10), it keeps the model resident by default; override either way with `SNARKLENS_OFFLOAD_FOR_PROVE=0|1`.

To pack custom `.tap` or `.steer` specs on any CPU (requires only `numpy`):

```python
import numpy as np
from pathlib import Path
from snarklens.specs import build_dense_tap_bytes, build_sparse_tap_bytes, build_custom_dense_steer_bytes

# Option A: Dense 4096-dim linear probe at Layer 15 (site 0 = post-RMSNorm attn input)
w = np.load("my_probe.npy")  # shape (4096,)
Path("my_probe.tap").write_bytes(build_dense_tap_bytes(layer=15, site_id=0, vectors=w))

# Option B: Sparse neuron monitor (e.g. 4 coordinates at Layer 15, site 1 = MLP-input RMSNorm)
Path("my_neurons.tap").write_bytes(build_sparse_tap_bytes(layer=15, site_id=1, indices=[142, 819, 2048, 3911]))

# Option C: Dense 4096-dim additive steering vector at Layer 15 (L2=1000, strength alpha = +8)
d = np.load("my_steer.npy")  # shape (4096,)
Path("my_steer.steer").write_bytes(build_custom_dense_steer_bytes(layer=15, write_site_id=0, vector=d, alpha=8))
```

For full reproduction of all probes, J-lens workspace bases, J-space / Neuron-Atlas MLP / sub-KB `SPARSE` steering vectors (`experiments/make_jspace_neuron_steers.py`), BF16-vs-Int baselines, and CUDA kernel benchmarks, see [experiments.md](./experiments.md).
