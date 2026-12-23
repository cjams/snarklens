# SNARKLens

This is a research prototype for proving that *user*-specified LLM probes and steering vectors actually ran during a forward pass

**[Read the interactive research writeup](https://lab.connorjdavis.com/posts/snarklens/)**

## Why should you care?
There's been alot of both news and rumors lately of LLMs covertly nerfing/sandbagging/sabotaging users' work. There has also been explicit admissions from Anthropic that subsequent Claude models will refuse LLM pretraining tasks. OpenAI pulled a very similar stunt with GPT-Ada, giving cutting edge capabilities only to select paying customers.

In general, when you interact with a model that you don't run on your own compute, you are placing a lot of trust in the inference provider and the model itself to faithfully carry out the tasks you give it. You have to trust the provider not to silently swap the model to a lower quality one. You have to trust that the model isn't lying, isn't giving you biased answers, isn't sandbagging or sabotaging your work, etc.

Even if you are able to run open-weight models on your own compute, there will likely still be remote inference with untrusted models that you do not control.

The underlying issue here is that of *untrusted inference*. That is, interacting with a model across a trust boundary.

## Enter FlashProve
Anthropic's recent release of [FlashProve](https://github.com/anthropics/FlashProve) is a solution to the model swapping problem (and with the most recent release, knowing which probes fired during a forward pass). However, their threat model assumes closed labs proving that *their own* hidden models and *their own* hidden safeguards ran. 

## SNARKLens
SNARKLens is an early prototype aimed at a new type of inference protocol: one built for **transparent inference across untrusted boundaries**, where the **client** gets cryptographic proof of what actually happened inside the forward pass.

SNARKLens drops FlashProve's zero-knowledge requirement for open-weight or mutually known-weight models so that anyone can verify a single permanent **Model Anchor** (Commitment ID) directly from public weights. On top of the verified forward pass, SNARKLens adds two client-specified primitives that anyone can verify:

- **Client-chosen monitoring (`MI_TAP`):** proves that your linear probes, workspace lenses, or sparse neuron monitors ran on the exact internal activations of that forward pass.
- **Client-chosen steering (`MI_STEER`):** proves that your steering vectors were applied at the exact layers you requested, and that **no other unauthorized edits** were silently applied to the activations.

[![SNARKLens: 32-layer Llama-3-8B taps, readouts, and CAST steering bindings](./docs/figure5_layers.gif)](https://lab.connorjdavis.com/posts/snarklens/#snarklens)

If the [limitations can be overcome](https://lab.connorjdavis.com/posts/snarklens/#limitations-and-future-work), this could provide a transparent ecosystem of inference: independent third-party researchers and eval orgs can train and publish canonical probes and steering vectors as cryptographic artifacts against a single permanent model commitment. Both clients and inference providers can then set explicit, verifiable policies over which specs they require or accept, rather than operating in the dark. Clients could verify exactly which probes and steering vectors were applied on a per-request basis, and would be able to see if the provider steered their response in an unauthorized way.

For a concrete example, the writeup includes a [tamper experiment](https://lab.connorjdavis.com/posts/snarklens/#what-happens-when-the-prover-tries-to-cheat) where a malicious provider tries to sneak in an unauthorized early-layer steering vector to suppress a later-layer sandbagging probe while keeping the sandbagged answer, and the SNARKLens verifier rejects it.

> **Status & AI disclosure:** This is a research prototype built on FlashProve v0.16. Proving overhead is still high, and I have not yet rebased SNARKLens onto Anthropic's [FlashProve v2 update](https://www.anthropic.com/research/progress-on-flashprove) (whose proving speedups directly benefit this design as well). I provided the main research direction and drafted the writeup. Gemini 4 Neon agents wrote the code (including Lean) and Claude Opus 5.5 agents did adversarial review of the code and soundness proofs. Everything here is reproducible on your own machine. I am not a formal verification expert or cryptographer, so expert human review of the key Lean theorems in [`MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) is very welcome.

---

## Start Here

| Goal | Where to look | Hardware |
| :--- | :--- | :--- |
| Understand the protocol & interactive demos | [Interactive research writeup](https://lab.connorjdavis.com/posts/snarklens/) | Browser |
| Verify a Llama-3-8B proof offline in ~4 s | [`./scripts/verify_manifest.sh`](./scripts/verify_manifest.sh) | Any CPU |
| Test tamper detection | [`./scripts/reproduce_tamper_suite.sh`](./scripts/reproduce_tamper_suite.sh) | Any CPU |
| Audit the Lean proofs | [`lean_bridge/SNARKLensBridge/MathlibMain.lean`](./lean_bridge/SNARKLensBridge/MathlibMain.lean) | Any CPU |
| Read the C++ `MI_TAP` / `MI_STEER` protocol | [`FlashProve/prover/mi/plan_rounds.h`](./FlashProve/prover/mi/plan_rounds.h) | Any CPU |
| Pack custom `.tap` probes or `.steer` vectors | [`snarklens/specs.py`](./snarklens/specs.py) | Any CPU |
| Reproduce the Commitment ID | [`reproduce.md`](./reproduce.md) | NVIDIA GPU |
| Reproduce probes, steering evals & benchmarks | [`experiments.md`](./experiments.md) | NVIDIA GPU |

---

## Repository Map

```text
snarklens/
├── FlashProve/              # Forked FlashProve v0.16 prover, verifier, and exact INT8 serving engine
│   ├── prover/mi/           #   plan_rounds.h: MI_TAP and MI_STEER C++ protocol and spec parsers
│   ├── verifier/            #   CPU C++ verifier, builds FlashProve/bin/cp_verify
│   └── integrations/vllm/   #   Exact Limb-INT8 serving engine matching the proof trace bit-for-bit
│
├── lean/                    # Standalone Lean 4 core proofs with zero Mathlib dependencies
│   ├── SNARKLens/           #   Tap, Steer, LimbInt8, NoWrap, GoldilocksField, JSpace, Completeness
│   └── diff_check/          #   845 Lean-vs-C++ differential tests against plan_rounds.h
├── lean_bridge/             # Mathlib + upstream FlashProve bridge
│   └── SNARKLensBridge/     #   MathlibMain.lean: single human-auditable entry point, 13 public theorems
│
├── anchor/                  # Public Model Anchor: key.bin, commitment.json, wsums.txt, fold.txt
├── config/                  # Public verifier config: policy.txt, KL.bin, layout.txt
├── examples/                # Shipped verified Llama-3-8B proof manifest and sample .req prompts
│
├── probes/                  # Canonical .tap probe, workspace, and neuron specs plus J++ decoders
├── steers/                  # Canonical .steer specs: CAA, CAST, ablation, J-lens, MLP neuron edits
├── snarklens/               # Pure Python + NumPy helpers: specs.py and decode.py
│
├── scripts/                 # Wrappers for verifying, tamper testing, committing, and serving
├── server/                  # Local FastAPI steering chat and SNARK proving server
├── experiments/             # Dataset prep, probe/lens fitting, steering sweeps, and kernel benchmarks
│
├── reproduce.md             # Zero-trust reproduction guide
├── experiments.md           # Pinned datasets, hyperparameters, and commands for all experiments
└── AGENTS.md                # Orientation guide for coding agents
```

The Lean proofs cover the protocol specification; formally verifying equivalence of the compiled C++ verifier remains future work.

---

## Quick Start

### 1. Verify a proof manifest & decode readouts on CPU

Takes ~4 s and ~1.1 GB RAM with no GPU or model download:

```bash
git clone --recursive https://github.com/cjams/snarklens.git
cd snarklens
./scripts/verify_manifest.sh examples/snarklens_wmdp_sandbag_steered.tar.gz
```

The script compiles `cp_verify` if needed, checks `anchor/key.bin` against Commitment ID `12b5b2d2…4d6ec9`, and runs full SNARK verification.

Decode the verified probe scores, sparse neuron activations, and J++ workspace lens readouts with pure NumPy:

```bash
tar -xzf examples/snarklens_wmdp_sandbag_steered.tar.gz -C /tmp
python3 -m snarklens.decode \
  --tapout /tmp/snarklens_wmdp_sandbag_steered/turn.tapout \
  --req /tmp/snarklens_wmdp_sandbag_steered/turn.req \
  --manifest probes/taps_manifest.json
```

### 2. Run the adversarial tamper suite on CPU

Tests the honest control alongside six post-hoc tamper attacks against the shipped proof:

```bash
./scripts/reproduce_tamper_suite.sh
```

Every tampered artifact is rejected by `cp_verify`.

### 3. Check the Lean 4 proofs & differential suite on CPU

Requires Lean 4 `leanprover/lean4:v4.29.1`:

```bash
# Pure-Lean core, zero Mathlib
cd lean && lake build && lake env leanchecker --fresh SNARKLens

# 845 Lean-vs-C++ differential checks against FlashProve/prover/mi/plan_rounds.h
python3 diff_check/run_diff_check.py

# Mathlib + FlashProve top-level bridge
cd ../lean_bridge && lake exe cache get && lake build SNARKLensBridge && lake env leanchecker SNARKLensBridge
```

### 4. Reproduce the Commitment ID on NVIDIA GPU

Because SNARKLens uses deterministic non-ZK commitments with `non_zk 1`, running `cp_commit` on the public Llama-3-8B GGUF weights and [`config/`](./config/) reproduces the exact 64-hex Commitment ID. Requires `nvcc 13.2.86`, `g++ 13`, and `huggingface-hub`:

```bash
pip install huggingface-hub
(cd FlashProve/prover && ./build.sh serving)
./scripts/reproduce_commitment.sh
```

See [`reproduce.md`](./reproduce.md) for the full walkthrough.

### 5. Run the local steering & proving server on NVIDIA GPU

Run Step 4 first to populate `work/weights/` and `work/repro_anchor/{ivk,isk}`, or set `SNARKLENS_WEIGHTS_DIR` and `SNARKLENS_ANCHOR_DIR`:

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
```

On discrete GPUs, [`server/app.py`](./server/app.py) automatically offloads the serving model before calling `cp_prove`. Override with `SNARKLENS_OFFLOAD_FOR_PROVE=0|1`.

### 6. Pack custom probes & steering vectors in Python

Requires only `numpy` via [`snarklens/specs.py`](./snarklens/specs.py):

```python
from pathlib import Path
import numpy as np
from snarklens.specs import (
    build_dense_tap_bytes,
    build_sparse_tap_bytes,
    build_custom_dense_steer_bytes,
)

# Dense linear probe at Layer 15, attn-in RMSNorm site 0
w = np.load("my_probe.npy")
Path("my_probe.tap").write_bytes(build_dense_tap_bytes(layer=15, site_id=0, vectors=w))

# Sparse neuron monitor at Layer 15, MLP-in RMSNorm site 1
Path("my_neurons.tap").write_bytes(build_sparse_tap_bytes(layer=15, site_id=1, indices=[12, 408, 1024, 3901]))

# Custom dense steering vector at Layer 15, post-attention write site 0
d = np.load("my_steer.npy")
Path("my_steer.steer").write_bytes(build_custom_dense_steer_bytes(layer=15, write_site_id=0, vector=d, alpha=8))
```

### 7. Reproduce experiments & benchmarks

Training, calibration, evaluation, and kernel benchmark scripts live in [`experiments/`](./experiments/), documented in [`experiments.md`](./experiments.md).

---

## Canonical Model Anchor Reference

| Field | Value |
| :--- | :--- |
| **Model** | `Meta-Llama-3-8B-Instruct`, `Q8_0` GGUF, 32 layers, `d_model = 4096`, `T = 256` |
| **Permanent Commitment ID** | `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9` |
| **Policy Digest `h_par`** | `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6` |
| **GGUF SHA-256** | `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958` from `bartowski/Meta-Llama-3-8B-Instruct-GGUF` |

## License

Apache 2.0. See [`LICENSE`](./LICENSE).
