# AGENTS.md: SNARKLens Verification & Development Guide

Machine-actionable reference for verifying proofs, reproducing the Commitment ID, running experiments, or extending SNARKLens.

## Canonical Constants

- **Commitment ID:** `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`
- **Config Digest `h_par`:** `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6`
- **GGUF Source:** `bartowski/Meta-Llama-3-8B-Instruct-GGUF` / `Meta-Llama-3-8B-Instruct-Q8_0.gguf`
- **GGUF SHA-256:** `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958`
- **Tokenizer Source:** `NousResearch/Meta-Llama-3-8B-Instruct` / `tokenizer.json`, SHA-256 `e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7`
- **Policy Limits:** `T = 256`, `lt = 8`, `non_zk = 1`, `mi_tap = 6`, `mi_steer = 4`, `d_model = 4096`, `layers = 0..31`
- **Machine-Readable Anchor:** `anchor/commitment.json`, `anchor/key.bin`

## Task 1: Verify Proof Manifest & Decode Readouts on CPU

```bash
./scripts/verify_manifest.sh examples/snarklens_wmdp_sandbag_steered.tar.gz
./FlashProve/bin/cp_verify -plan id config/ anchor/key.bin
```

- **Pass:** exit code `0`, raw verifier prints `YES`, script prints `PASS`.
- **Fail:** non-zero exit with `NO: mi-tap-mismatch`, `NO: proof-refused`, or commitment mismatch.
- **Decode readouts with pure NumPy:**

```bash
tar -xzf examples/snarklens_wmdp_sandbag_steered.tar.gz -C /tmp
python3 -m snarklens.decode \
  --tapout /tmp/snarklens_wmdp_sandbag_steered/turn.tapout \
  --req /tmp/snarklens_wmdp_sandbag_steered/turn.req \
  --manifest probes/taps_manifest.json
```

## Task 1b: Verify Lean 4 & Differential Checks on CPU

Toolchain: `leanprover/lean4:v4.29.1`. Exit code `0`, zero `sorry`.

```bash
cd lean && lake build && lake env leanchecker --fresh SNARKLens
python3 diff_check/run_diff_check.py
cd ../lean_bridge && lake exe cache get && lake build SNARKLensBridge && lake env leanchecker SNARKLensBridge
```

## Task 2: Reproduce Commitment ID on CUDA GPU

Prerequisites: `pip install huggingface-hub`, CUDA 13.2 Update 2 `nvcc 13.2.86`, `g++ 13`, ~10 GB RAM, ~26–35 min initial build.

```bash
(cd FlashProve/prover && ./build.sh serving)
./scripts/reproduce_commitment.sh [--weights-dir <dir>] [--out-dir <dir>]
```

- **Pass:** exit code `0` and stdout prints `PASS: Independently reproduced exact Commitment ID: 12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`.

## Task 3: Run Local Steering & Proving Server

Run Task 2 first to populate `work/weights/` and `work/repro_anchor/{ivk,isk}`, or set `SNARKLENS_WEIGHTS_DIR` and `SNARKLENS_ANCHOR_DIR`:

```bash
pip install -r requirements.txt
./scripts/run_local_server.sh
curl -s http://127.0.0.1:8787/api/health
```

`server/app.py` auto-enables `OFFLOAD_FOR_PROVE` on discrete GPUs with `cudaDevAttrIntegrated == 0`. Override with `SNARKLENS_OFFLOAD_FOR_PROVE=0|1`.

### API Contract

- `GET /api/health` → `{ ok, backend_label, commitment_id, max_tokens, prove_queue_depth, can_prove, steer_presets }`
- `POST /api/chat` → `{ system_prompt, messages: [{role, content}], max_new_tokens, compare_baseline, steer, custom_probe }`
- `POST /api/prove` → `{ turn_id }` → `{ verdict: "YES", prove_s, verify_s, proof_bytes, manifest_bytes, manifest_url, verify_cmd, commitment_id }`
- `GET /api/manifests/{turn_id}.tar.gz` → verifiable proof manifest for `./scripts/verify_manifest.sh`.

## Task 4: Reproduce Experiments

See [`experiments.md`](./experiments.md) and [`experiments/`](./experiments/):

```bash
pip install -r requirements.txt -r experiments/requirements.txt
python3 experiments/download_datasets.py
```

## Constraints

1. Total prompt + reply tokens must stay $\le 255$ so `.req` satisfies `r < e <= 255` under `T = 256`.
2. `cp_verify` requires `-allow-non-zk` when verifying `non_zk 1` proofs.
3. Custom `.tap` files must satisfy `site_dim * max_abs_v * max_abs_wire <= 2^48`; pack specs with `snarklens/specs.py`.
