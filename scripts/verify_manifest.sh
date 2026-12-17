#!/usr/bin/env bash
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Verify any SNARKLens proof manifest (.tar.gz) locally on your CPU.
# Usage:
#   ./scripts/verify_manifest.sh path/to/snarklens_<turn_id>.tar.gz

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLASHPROVE_DIR="${SNARKLENS_FLASHPROVE_DIR:-$REPO_ROOT/FlashProve}"
EXPECTED_ID="12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <manifest.tar.gz>" >&2
  exit 2
fi

MANIFEST="$1"
if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: proof manifest not found: $MANIFEST" >&2
  exit 2
fi

CP_VERIFY="${SNARKLENS_CP_VERIFY:-$FLASHPROVE_DIR/bin/cp_verify}"
if [[ ! -x "$CP_VERIFY" ]]; then
  echo "[1/3] Building C++ CPU verifier (cp_verify) from $FLASHPROVE_DIR..."
  (cd "$FLASHPROVE_DIR" && ./verifier/build.sh)
  CP_VERIFY="$FLASHPROVE_DIR/bin/cp_verify"
fi

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

echo "[2/3] Extracting proof manifest: $MANIFEST"
tar -xzf "$MANIFEST" -C "$WORKDIR"
MANIFEST_DIR="$(find "$WORKDIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
if [[ -z "$MANIFEST_DIR" || ! -f "$MANIFEST_DIR/verify.sh" ]]; then
  echo "ERROR: unexpected proof manifest layout (missing verify.sh)" >&2
  exit 2
fi

PLAN_OUT="$("$CP_VERIFY" -plan id "$MANIFEST_DIR/config" "$MANIFEST_DIR/ivk/key.bin" || true)"
ACTUAL_ID="$(echo "$PLAN_OUT" | awk '/commitment ID:/ {print $3}')"
echo "      Manifest Commitment ID: $ACTUAL_ID"
echo "      Expected Commitment ID: $EXPECTED_ID"
if [[ "$ACTUAL_ID" != "$EXPECTED_ID" ]]; then
  echo "ERROR: manifest commitment ID does not match expected Meta-Llama-3-8B-Instruct anchor!" >&2
  exit 1
fi

echo "[3/3] Running full cryptographic verification (cp_verify)..."
OUTPUT="$("$MANIFEST_DIR/verify.sh" "$CP_VERIFY" 2>&1)" || true
echo "$OUTPUT" | tail -n 8

VERDICT="$(echo "$OUTPUT" | awk 'NF{line=$0} END{print line}')"
if [[ "$VERDICT" == "YES" ]]; then
  echo ""
  echo "PASS: Proof cryptographically verified (YES) against Commitment ID $EXPECTED_ID."
  exit 0
else
  echo ""
  echo "FAIL: Verifier rejected proof manifest (last line: $VERDICT)." >&2
  exit 1
fi
