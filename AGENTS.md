# AGENTS.md — SNARKLens Verification & Development Guide

This file provides a compact, machine-actionable reference for coding agents verifying proofs, reproducing the Commitment ID, reproducing experiments, or extending SNARKLens.

## Canonical Constants (Do Not Guess)

- **Commitment ID:** `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`
- **Config Digest (`h_par`):** `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6`
- **GGUF Source:** `bartowski/Meta-Llama-3-8B-Instruct-GGUF` / `Meta-Llama-3-8B-Instruct-Q8_0.gguf`
- **GGUF SHA-256:** `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958`
- **Tokenizer Source:** `NousResearch/Meta-Llama-3-8B-Instruct` / `tokenizer.json` (`SHA-256 e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7`)
- **Policy Limits:** `T = 256` (`lt = 8`), `non_zk = 1`, `mi_tap = 6`, `mi_steer = 4`, `d_model = 4096`, `layers = 0..31`
- **Machine-Readable Anchor:** `anchor/commitment.json`, `anchor/key.bin`

## Task 1: Verify the Shipped Proof Manifest & Decode Readouts (CPU Only)

```bash
./scripts/verify_manifest.sh examples/snarklens_wmdp_sandbag_steered.tar.gz
./FlashProve/bin/cp_verify -plan id config/ anchor/key.bin
```

- **Pass condition:** Exit code `0`, raw verifier prints `YES`, script prints `PASS: Proof cryptographically verified (YES)...`.
- **Failure modes:** Non-zero exit (`NO: mi-tap-mismatch`, `NO: proof-refused`, or commitment ID mismatch).
- **Decode readouts (pure NumPy, zero PyTorch):**
  ```bash
  tar -xzf examples/snarklens_wmdp_sandbag_steered.tar.gz -C /tmp
  python3 -m snarklens.decode \
    --tapout /tmp/snarklens_wmdp_sandbag_steered/turn.tapout \
    --req /tmp/snarklens_wmdp_sandbag_steered/turn.req \
    --manifest probes/taps_manifest.json
  ```

## Task 1b: Verify the Lean 4 Formalization (CPU Only)

```bash
cd lean && lake build && lake env leanchecker --fresh SNARKLens
```

- **Toolchain:** `leanprover/lean4:v4.29.1` (zero Mathlib / external packages). Exit code `0`, zero `sorry`.

## Task 2: Reproduce the Permanent Commitment ID (CUDA GPU Required)

- **Prerequisites:** `pip install huggingface-hub`, **CUDA 13.2 Update 2 (`nvcc 13.2.86`)**, `g++ 13`, ~10 GB RAM (~26–35 min initial build).

```bash
(cd FlashProve/prover && ./build.sh serving)
./scripts/reproduce_commitment.sh [--weights-dir <dir>] [--out-dir <dir>]
```

- **Pass condition:** Exit code `0` and stdout prints `PASS: Independently reproduced exact Commitment ID: 12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`.

## Task 3: Run the Live Steering & Proving API Locally

Run Task 2 first (so `work/weights/` and `work/repro_anchor/{ivk,isk}` exist, or set `SNARKLENS_WEIGHTS_DIR` / `SNARKLENS_ANCHOR_DIR`).

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
curl -s http://127.0.0.1:8787/api/health
```

- `server/app.py` auto-enables `OFFLOAD_FOR_PROVE` on discrete GPUs (`cudaDevAttrIntegrated == 0`) to satisfy FlashProve's >2 GiB `gpu-in-use` check; override with `SNARKLENS_OFFLOAD_FOR_PROVE=0|1`.

### API Contract

- `GET /api/health` → `{ ok, backend_label, commitment_id, max_tokens, prove_queue_depth, can_prove, steer_presets }`
- `POST /api/chat` → `{ system_prompt, messages: [{role, content}], max_new_tokens, compare_baseline, steer, custom_probe }`
- `POST /api/prove` → `{ turn_id }` → `{ verdict: "YES", prove_s, verify_s, proof_bytes, manifest_bytes, manifest_url, verify_cmd, commitment_id }`
- `GET /api/manifests/{turn_id}.tar.gz` → self-contained verifiable proof manifest accepted directly by `./scripts/verify_manifest.sh`.

## Task 4: Reproduce Probes, J++ Lenses, Steering & Benchmarks

See [`experiments.md`](./experiments.md) and [`experiments/`](./experiments/):

```bash
pip install -r requirements.txt -r experiments/requirements.txt
python3 experiments/download_datasets.py
```

## Important Constraints

1. Total prompt + reply tokens must stay $\le 255$ so `.req` satisfies `r < e <= 255` under the `T = 256` anchor.
2. `cp_verify` requires `-allow-non-zk` when verifying `non_zk 1` proofs.
3. Custom `.tap` files must satisfy `site_dim * max_abs_v * max_abs_wire <= 2^48`; use pure-NumPy `snarklens/specs.py` rather than hand-packing bytes.
