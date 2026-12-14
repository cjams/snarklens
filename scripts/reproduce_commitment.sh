#!/usr/bin/env bash
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Independently reproduce the permanent SNARKLens Commitment ID from public
# Meta-Llama-3-8B-Instruct 8-bit GGUF weights and the public calibration config.
#
# Requires an NVIDIA GPU with CUDA + FlashProve's `cp_commit` binary (~7 min on GB10,
# ~45 s on H100). Because SNARKLens uses deterministic non-ZK commitments (`non_zk 1`),
# this script derives the exact same 64-hex Commitment ID with zero secret randomness.
#
# Usage:
#   ./scripts/reproduce_commitment.sh [--weights-dir /path/to/weights] [--out-dir ./repro_out]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLASHPROVE_DIR="${SNARKLENS_FLASHPROVE_DIR:-$REPO_ROOT/FlashProve}"
WEIGHTS_DIR="$REPO_ROOT/work/weights"
OUT_DIR="$REPO_ROOT/work/repro_anchor"

GGUF_REPO="bartowski/Meta-Llama-3-8B-Instruct-GGUF"
GGUF_FILE="Meta-Llama-3-8B-Instruct-Q8_0.gguf"
EXPECTED_GGUF_SHA256="583c616da14b82930f887f991ab446711da0b029166200b67892d7c9f8f45958"
EXPECTED_H_PAR="a7a01ceccc4b2c738fa6424af5a990d5e3086202d1ec5f07e239762c3af3e1c6"
EXPECTED_COMMITMENT_ID="12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights-dir) WEIGHTS_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '4,14p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

CP_COMMIT="${SNARKLENS_CP_COMMIT:-$FLASHPROVE_DIR/prover/build/hc/cp_commit}"
CP_VERIFY="${SNARKLENS_CP_VERIFY:-$FLASHPROVE_DIR/bin/cp_verify}"

if [[ ! -x "$CP_COMMIT" || ! -x "$CP_VERIFY" ]]; then
  echo "ERROR: Missing cp_commit ($CP_COMMIT) or cp_verify ($CP_VERIFY)." >&2
  echo "Build FlashProve first: (cd $FLASHPROVE_DIR && ./verifier/build.sh && (cd prover && ./build.sh serving))" >&2
  exit 2
fi

mkdir -p "$WEIGHTS_DIR" "$OUT_DIR/tmp"
cp -f "$REPO_ROOT/anchor/fold.txt" "$WEIGHTS_DIR/fold.txt"
cp -f "$REPO_ROOT/anchor/wsums.txt" "$WEIGHTS_DIR/wsums.txt"

GGUF_PATH="$WEIGHTS_DIR/$GGUF_FILE"
if [[ ! -f "$GGUF_PATH" ]]; then
  echo "[1/4] Downloading public $GGUF_FILE (~8.5 GB) from Hugging Face ($GGUF_REPO)..."
  python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='$GGUF_REPO', filename='$GGUF_FILE', local_dir='$WEIGHTS_DIR')
"
else
  echo "[1/4] Using existing GGUF at $GGUF_PATH"
fi

echo "[2/4] Verifying GGUF SHA-256..."
ACTUAL_SHA="$(sha256sum "$GGUF_PATH" | awk '{print $1}')"
echo "      Actual:   $ACTUAL_SHA"
echo "      Expected: $EXPECTED_GGUF_SHA256"
if [[ "$ACTUAL_SHA" != "$EXPECTED_GGUF_SHA256" ]]; then
  echo "ERROR: GGUF SHA-256 mismatch!" >&2
  exit 1
fi

rm -rf "$OUT_DIR/ivk" "$OUT_DIR/isk"
echo "[3/4] Running deterministic cp_commit (non_zk 1, -M 0 -keep 7)..."
TMPDIR="$OUT_DIR/tmp" "$CP_COMMIT" \
  -weights "$WEIGHTS_DIR" \
  -config "$REPO_ROOT/config" \
  -M 0 \
  -keep 7 \
  -ivk "$OUT_DIR/ivk" \
  -isk "$OUT_DIR/isk"

echo "[4/4] Computing Commitment ID via cp_verify -plan id..."
PLAN_OUT="$("$CP_VERIFY" -plan id "$REPO_ROOT/config" "$OUT_DIR/ivk/key.bin" || true)"
echo "$PLAN_OUT"
ACTUAL_ID="$(echo "$PLAN_OUT" | awk '/commitment ID:/ {print $3}')"
ACTUAL_HPAR="$(echo "$PLAN_OUT" | awk -F= '/^h_par=/ {print $2}')"

if [[ "$ACTUAL_HPAR" != "$EXPECTED_H_PAR" ]]; then
  echo "FAIL: h_par mismatch ($ACTUAL_HPAR != $EXPECTED_H_PAR)" >&2
  exit 1
fi
if [[ "$ACTUAL_ID" != "$EXPECTED_COMMITMENT_ID" ]]; then
  echo "FAIL: Commitment ID mismatch ($ACTUAL_ID != $EXPECTED_COMMITMENT_ID)" >&2
  exit 1
fi

echo ""
echo "PASS: Independently reproduced exact Commitment ID:"
echo "      $ACTUAL_ID"
echo "      Public anchor key written to: $OUT_DIR/ivk/key.bin"
