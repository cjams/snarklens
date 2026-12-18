# SNARKLens

**[Read the interactive research writeup →](https://lab.connorjdavis.com/posts/snarklens/)**

SNARKLens is a research prototype for **cryptographically verifiable mechanistic interpretability and activation steering** on open-weight language models (`Meta-Llama-3-8B-Instruct`), built on top of Anthropic's [FlashProve](https://github.com/anthropics/FlashProve) (forked in [`FlashProve/`](./FlashProve)).

When you call an untrusted inference provider, you normally have to take their word that they ran the model you asked for, ran your safety probes faithfully, and did not silently tamper with internal activations. SNARKLens extends FlashProve's verifiable forward pass with two client-specified mechanisms:

- **Verifiable monitoring (`MI_TAP`):** proves that linear probes, low-rank workspace lenses (J++), or sparse neuron readouts were computed on the exact intermediate activations of the verified forward pass.
- **Verifiable steering (`MI_STEER`):** proves that client-chosen steering interventions (additive, conditional/CAST, proportional ablation, or sparse neuron edits) were applied at the specified layers, and that no other unauthorized changes were made to the activations.

By dropping FlashProve's weight-hiding zero-knowledge requirement for open- or mutually-known-weight models, anyone can independently verify a single permanent **Model Anchor** (Commitment ID) from public weights, and any client or third-party evaluator can specify probes and steering vectors per request.

> **Status & AI-assistance note:** This is an early research prototype built on FlashProve v0.16 (not yet rebased onto Anthropic's [newer FlashProve v2 release](https://www.anthropic.com/research/progress-on-flashprove)). Much of the C++, Python, Lean 4 code, and repository documentation was generated with Gemini 4 Neon agents, with adversarial review by Claude Opus 5.5 agents. Every experiment and proof check below is reproducible from this repo, and human review of the Lean theorems in [`MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) is very welcome.

---

## Start Here

Depending on what you want to do, here is the fastest entry point:

| Goal | Where to look | Hardware |
| :--- | :--- | :--- |
| Understand the protocol & explore interactive demos | [Interactive research writeup](https://lab.connorjdavis.com/posts/snarklens/) | Browser |
| Verify a real Llama-3-8B proof offline (~4 s) | [`./scripts/verify_manifest.sh`](./scripts/verify_manifest.sh) | Any CPU |
| Test tamper detection (6 attack checks) | [`./scripts/reproduce_tamper_suite.sh`](./scripts/reproduce_tamper_suite.sh) | Any CPU |
| Audit the Lean 4 soundness proofs | [`lean_bridge/SNARKLensBridge/MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) | Any CPU |
| Read the C++ `MI_TAP` / `MI_STEER` implementation | [`FlashProve/prover/mi/plan_rounds.h`](./FlashProve/prover/mi/plan_rounds.h) | Any CPU |
| Pack your own `.tap` probes or `.steer` vectors | [`snarklens/specs.py`](./snarklens/specs.py) | Any CPU |
| Independently reproduce the Commitment ID | [`reproduce.md`](./reproduce.md) | NVIDIA GPU |
| Reproduce probe training, steering evals & benchmarks | [`experiments.md`](./experiments.md) | NVIDIA GPU |

---

## Repository Map

```text
snarklens/
├── FlashProve/              # Forked FlashProve v0.16 prover, verifier & exact INT8 serving engine
│   ├── prover/mi/           #   plan_rounds.h: core MI_TAP & MI_STEER C++ protocol and spec parsers
│   ├── verifier/            #   CPU C++ verifier (builds FlashProve/bin/cp_verify)
│   └── integrations/vllm/   #   Exact Limb-INT8 serving engine (bit-exact match to the proof trace)
│
├── lean/                    # Standalone Lean 4 core proofs (zero Mathlib, builds in seconds)
│   ├── SNARKLens/           #   Tap, Steer, LimbInt8, NoWrap, GoldilocksField, JSpace, Completeness, etc.
│   └── diff_check/          #   845 Lean-vs-C++ differential tests against plan_rounds.h
├── lean_bridge/             # Top-level Mathlib + upstream FlashProve bridge
│   └── SNARKLensBridge/     #   MathlibMain.lean (human-auditable entry point, 13 public theorems)
│
├── anchor/                  # Public Model Anchor (key.bin, commitment.json, wsums.txt, fold.txt)
├── config/                  # Public verifier configuration (policy.txt, KL.bin, layout.txt)
├── examples/                # Shipped verified Llama-3-8B proof manifest & sample .req prompts
│
├── probes/                  # Canonical .tap probe/workspace/neuron specs + J++ decoders
├── steers/                  # Canonical .steer specs (CAA, CAST, ablation, J-lens, MLP neuron edits)
├── snarklens/               # Pure Python + NumPy helpers: specs.py (pack) & decode.py (readouts)
│
├── scripts/                 # One-command wrappers for verifying, tamper testing, committing & serving
├── server/                  # Local FastAPI steering chat & SNARK proving server (app.py)
├── experiments/             # Dataset prep, probe/lens fitting, steering sweeps & kernel benchmarks
│
├── reproduce.md             # Full zero-trust reproduction walkthrough
├── experiments.md           # Pinned datasets, hyperparameters & commands for all experiments
└── AGENTS.md                # Concise orientation guide for coding agents
```

### Where Key Pieces Live

- **C++ protocol & wire formats:** All `MI_TAP` (`SLTP`) and `MI_STEER` (`SLST`) proving/verifying logic and binary parsers live in [`FlashProve/prover/mi/plan_rounds.h`](./FlashProve/prover/mi/plan_rounds.h). The standalone CPU verifier binary (`cp_verify`) is built from [`FlashProve/verifier/`](./FlashProve/verifier/).
- **Lean 4 formalization:** Split into two layers. [`lean/`](./lean/) contains the fast, dependency-free core formalization of tap/steer soundness, no-wrap integer bounds, and exact Limb-INT8 arithmetic, plus [`lean/diff_check/run_diff_check.py`](./lean/diff_check/run_diff_check.py) which cross-checks the Lean spec directly against the C++ header. [`lean_bridge/SNARKLensBridge/MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) lifts the core theorems into standard Mathlib types alongside upstream FlashProve's `sound_of_verify_at` so reviewers have one top-level file to audit. Note that the Lean proofs verify the protocol specification; proving equivalence of the compiled C++ implementation remains future work.
- **Public artifacts & specs:** [`anchor/`](./anchor/) and [`config/`](./config/) hold everything needed to check proofs against Llama-3-8B without downloading the 8B weights. [`probes/`](./probes/) and [`steers/`](./steers/) hold the ready-to-use binary `.tap` and `.steer` specs along with their JSON manifests (`taps_manifest.json`, `steers_manifest.json`).
- **Python client tools:** [`snarklens/specs.py`](./snarklens/specs.py) packs arbitrary NumPy vectors into `.tap` and `.steer` files; [`snarklens/decode.py`](./snarklens/decode.py) decodes verified `.tapout` probe scores, sparse neuron readouts, and J++ workspace lenses on CPU with zero PyTorch dependency.

---

## Quick Start

### 1. Verify a proof manifest & decode readouts (CPU only, ~4 s, ~1.1 GB RAM)

No GPU or model download is required. Clone the repo (including the `FlashProve` submodule) and verify the shipped Llama-3-8B proof manifest:

```bash
git clone --recursive https://github.com/cjams/snarklens.git
cd snarklens
./scripts/verify_manifest.sh examples/snarklens_wmdp_sandbag_steered.tar.gz
```

The script compiles `cp_verify` if needed, checks that `anchor/key.bin` hashes to the canonical Commitment ID (`12b5b2d2…4d6ec9`), and verifies the full SNARK proof (`PASS`, exit code `0`).

To inspect the verified probe scores, sparse neuron activations, and J++ workspace lens readouts from that proof (pure NumPy, no PyTorch):

```bash
tar -xzf examples/snarklens_wmdp_sandbag_steered.tar.gz -C /tmp
python3 -m snarklens.decode \
  --tapout /tmp/snarklens_wmdp_sandbag_steered/turn.tapout \
  --req /tmp/snarklens_wmdp_sandbag_steered/turn.req \
  --manifest probes/taps_manifest.json
```

### 2. Run the adversarial tamper suite (CPU only)

Test the honest control alongside six post-hoc tamper attempts against the shipped proof (swapping specs, editing probe readouts, modifying tokens, etc.):

```bash
./scripts/reproduce_tamper_suite.sh
```

Every tampered artifact should be rejected by `cp_verify`.

### 3. Check the Lean 4 proofs & Lean-vs-C++ differential suite (CPU only)

Requires Lean 4 (`leanprover/lean4:v4.29.1`):

```bash
# 1. Pure-Lean core (zero Mathlib, builds in seconds)
cd lean && lake build && lake env leanchecker --fresh SNARKLens

# 2. 845 executable Lean-vs-C++ differential checks against FlashProve/prover/mi/plan_rounds.h
python3 diff_check/run_diff_check.py

# 3. Mathlib + FlashProve top-level bridge (entry point: SNARKLensBridge/MathlibMain.lean)
cd ../lean_bridge && lake exe cache get && lake build SNARKLensBridge && lake env leanchecker SNARKLensBridge
```

### 4. Independently reproduce the Commitment ID (NVIDIA GPU)

You do not need to trust our shipped `anchor/key.bin`. Because SNARKLens uses deterministic non-ZK commitments (`non_zk 1`), running `cp_commit` on the public Llama-3-8B GGUF weights and [`config/`](./config/) reproduces the exact same 64-hex Commitment ID. Requires `nvcc 13.2.86` (CUDA 13.2 Update 2), `g++ 13`, and `huggingface-hub`:

```bash
pip install huggingface-hub
(cd FlashProve/prover && ./build.sh serving)
./scripts/reproduce_commitment.sh
```

See [`reproduce.md`](./reproduce.md) for the full zero-trust walkthrough.

### 5. Run the local steering chat & proving server (NVIDIA GPU)

Run Step 4 first so `work/weights/` and `work/repro_anchor/{ivk,isk}` are populated (or set `SNARKLENS_WEIGHTS_DIR` and `SNARKLENS_ANCHOR_DIR`):

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
```

On discrete GPUs, [`server/app.py`](./server/app.py) automatically offloads the serving model before invoking `cp_prove` so proving does not hit `gpu-in-use` refusals. Override with `SNARKLENS_OFFLOAD_FOR_PROVE=0|1`.

### 6. Pack your own probes & steering vectors (CPU only, pure NumPy)

Build custom binary `.tap` and `.steer` specs using [`snarklens/specs.py`](./snarklens/specs.py):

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

# Sparse neuron monitor (4 coordinates at Layer 15, MLP-in RMSNorm site 1)
Path("my_neurons.tap").write_bytes(build_sparse_tap_bytes(layer=15, site_id=1, indices=[12, 408, 1024, 3901]))

# Custom dense steering vector (4096-dim vector at Layer 15, post-attention write site 0, L2=1000)
d = np.load("my_steer.npy")
Path("my_steer.steer").write_bytes(build_custom_dense_steer_bytes(layer=15, write_site_id=0, vector=d, alpha=8))
```

### 7. Reproduce probes, J++ lenses, steering evals & benchmarks

All training, calibration, evaluation, and CUDA kernel benchmark scripts live in [`experiments/`](./experiments/), with pinned dataset revisions, prompt templates, hyperparameters, and commands documented in [`experiments.md`](./experiments.md).

---

## Canonical Model Anchor Reference

All proofs, probes, and steering specs in this repository bind to the following public Llama-3-8B anchor:

| Field | Value |
| :--- | :--- |
| **Model** | `Meta-Llama-3-8B-Instruct` (`Q8_0` GGUF, 32 layers, `d_model = 4096`, `T = 256`) |
| **Permanent Commitment ID** | `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9` |
| **Policy Digest (`h_par`)** | `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6` |
| **GGUF SHA-256** (`bartowski/Meta-Llama-3-8B-Instruct-GGUF`) | `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958` |

## License

Apache 2.0 (see [`LICENSE`](./LICENSE)).
