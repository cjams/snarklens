# AGENTS.md — SNARKLens Verification & Development Guide

This file provides a compact, machine-actionable reference for coding agents verifying proofs, reproducing the Commitment ID, or extending SNARKLens.

## Canonical Constants (Do Not Guess)

- **Commitment ID:** `12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`
- **Config Digest (`h_par`):** `a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6`
- **GGUF Source:** `bartowski/Meta-Llama-3-8B-Instruct-GGUF` / `Meta-Llama-3-8B-Instruct-Q8_0.gguf`
- **GGUF SHA-256:** `583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958`
- **Policy Limits:** `T = 256` (`lt = 8`), `non_zk = 1`, `mi_tap = 6`, `mi_steer = 4`, `d_model = 4096`, `layers = 0..31`
- **Machine-Readable Anchor:** `anchor/commitment.json`

## Task 1: Verify a Proof Manifest (CPU Only)

```bash
./scripts/verify_manifest.sh <path/to/manifest.tar.gz>
```

- **Pass condition:** Exit code `0` and final verifier line `YES`.
- **Failure modes:** Non-zero exit (`NO: mi-tap-mismatch`, `NO: proof-refused`, or commitment ID mismatch).

## Task 2: Reproduce the Permanent Commitment ID (CUDA GPU Required)

```bash
./scripts/reproduce_commitment.sh [--weights-dir <dir>] [--out-dir <dir>]
```

- **Pass condition:** Exit code `0` and stdout prints `PASS: Independently reproduced exact Commitment ID: 12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9`.

## Task 3: Run the Live Steering & Proving API Locally

```bash
./scripts/run_local_server.sh
# Health check:
curl -s http://127.0.0.1:8787/api/health
```

### API Contract

- `GET /api/health` → `{ ok, backend_label, commitment_id, max_tokens, prove_queue_depth, can_prove, steer_presets }`
- `POST /api/chat` → `{ system_prompt, messages: [{role, content}], max_new_tokens, compare_baseline, steer, custom_probe }`
  - Returns `{ turn_id, steered: { text, tokens, r, e, gate_fired, max_abs_w, probe_summaries }, baseline, specs, elapsed_s }`.
- `POST /api/prove` → `{ turn_id }`
  - Runs `cp_prove` (GPU) + `cp_verify` (CPU) and returns `{ verdict: "YES", prove_s, verify_s, proof_bytes, manifest_bytes, manifest_url, verify_cmd, commitment_id }`.
- `GET /api/manifests/{turn_id}.tar.gz` → self-contained verifiable proof manifest accepted directly by `./scripts/verify_manifest.sh`.

## Important Constraints

1. Total prompt + reply tokens must stay $\le 255$ so `req.req` satisfies `r < e <= 255` under the `T = 256` anchor.
2. `cp_verify` requires `-allow-non-zk` when verifying `non_zk 1` proofs.
3. Custom `.tap` files must satisfy `site_dim * max_abs_v * max_abs_wire <= 2^48`; use `snarklens/specs.py` rather than hand-packing bytes.
