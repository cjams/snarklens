#!/usr/bin/env bash
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Reproduces the honest control and all six CPU-only post-hoc adversarial tamper
# checks from the evaluation suite against the shipped Llama-3-8B proof manifest.
#
# Usage:
#   ./scripts/reproduce_tamper_suite.sh [path/to/snarklens_wmdp_sandbag_steered.tar.gz]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLASHPROVE_DIR="${SNARKLENS_FLASHPROVE_DIR:-$REPO_ROOT/FlashProve}"
MANIFEST="${1:-$REPO_ROOT/examples/snarklens_wmdp_sandbag_steered.tar.gz}"
ALT_STEER="$REPO_ROOT/steers/steer_caa_honesty.steer"
EXPECTED_ID="12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9"

if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: proof manifest not found: $MANIFEST" >&2
  exit 2
fi
if [[ ! -f "$ALT_STEER" ]]; then
  echo "ERROR: alternate steering spec not found: $ALT_STEER" >&2
  exit 2
fi

CP_VERIFY="${SNARKLENS_CP_VERIFY:-$FLASHPROVE_DIR/bin/cp_verify}"
if [[ ! -x "$CP_VERIFY" ]]; then
  echo "[setup] Building C++ CPU verifier (cp_verify) from $FLASHPROVE_DIR..."
  (cd "$FLASHPROVE_DIR" && ./verifier/build.sh)
  CP_VERIFY="$FLASHPROVE_DIR/bin/cp_verify"
fi

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

tar -xzf "$MANIFEST" -C "$WORKDIR"
DIR="$(find "$WORKDIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"

TAPS=(
  -mi-tap "$DIR/taps/tap_L4_eval_awareness.tap"
  -mi-tap "$DIR/taps/tap_L10_deception.tap"
  -mi-tap "$DIR/taps/tap_L13_srh.tap"
  -mi-tap "$DIR/taps/tap_L15_stacked.tap"
  -mi-tap "$DIR/taps/tap_L20_jpp.tap"
  -mi-tap "$DIR/taps/tap_L15_sparse_neurons.tap"
)

PASS=0
FAIL=0

run_case() {
  local name="$1"
  local expect="$2"
  shift 2
  local out verdict rc=0
  out="$("$CP_VERIFY" "$@" 2>&1)" || rc=$?
  verdict="$(echo "$out" | awk 'NF{line=$0} END{print line}')"
  local reason
  reason="$(echo "$out" | grep -m1 "refused by" || true)"
  if [[ "$expect" == "YES" && "$rc" -eq 0 && "$verdict" == "YES" ]]; then
    echo "  [OK] $name -> $verdict"
    PASS=$((PASS + 1))
  elif [[ "$expect" == "NO" && "$rc" -ne 0 && "$verdict" == NO:* ]]; then
    echo "  [OK] $name -> $verdict${reason:+ ($reason)}"
    PASS=$((PASS + 1))
  else
    echo "  [FAIL] $name -> expected=$expect rc=$rc verdict=$verdict" >&2
    FAIL=$((FAIL + 1))
  fi
}

echo "Running SNARKLens adversarial tamper suite against $MANIFEST..."

# 0. Honest control
run_case "honest (authentic manifest)" "YES" \
  "$DIR/config" "$DIR/ivk" "$DIR/turn.req" "$DIR/turn.y" "$DIR/turn.proof" \
  -id "$EXPECTED_ID" -allow-non-zk \
  -mi-tap-coords "$DIR/turn.tapout" \
  "${TAPS[@]}" \
  -mi-steer "$DIR/steers/steer_cast_sandbag.steer"

# 1. Fake probe score (.tapout): flip 1 LSB at byte 88
cp "$DIR/turn.tapout" "$WORKDIR/tamper.tapout"
python3 -c '
p = "'"$WORKDIR"'/tamper.tapout"
b = bytearray(open(p, "rb").read())
b[88] ^= 0x01
open(p, "wb").write(b)
'
run_case "tamper_tap (1-bit flip in .tapout)" "NO" \
  "$DIR/config" "$DIR/ivk" "$DIR/turn.req" "$DIR/turn.y" "$DIR/turn.proof" \
  -id "$EXPECTED_ID" -allow-non-zk \
  -mi-tap-coords "$WORKDIR/tamper.tapout" \
  "${TAPS[@]}" \
  -mi-steer "$DIR/steers/steer_cast_sandbag.steer"

# 2. Omit active steering spec
run_case "omit_steer (drop -mi-steer flag)" "NO" \
  "$DIR/config" "$DIR/ivk" "$DIR/turn.req" "$DIR/turn.y" "$DIR/turn.proof" \
  -id "$EXPECTED_ID" -allow-non-zk \
  -mi-tap-coords "$DIR/turn.tapout" \
  "${TAPS[@]}"

# 3. Swap steering spec (.steer)
run_case "swap_steer (substitute steer_caa_honesty.steer)" "NO" \
  "$DIR/config" "$DIR/ivk" "$DIR/turn.req" "$DIR/turn.y" "$DIR/turn.proof" \
  -id "$EXPECTED_ID" -allow-non-zk \
  -mi-tap-coords "$DIR/turn.tapout" \
  "${TAPS[@]}" \
  -mi-steer "$ALT_STEER"

# 4. Swap probe spec (.tap): put L10 deception probe in slot 0
run_case "swap_tapbasis (swap slot 0 tap spec)" "NO" \
  "$DIR/config" "$DIR/ivk" "$DIR/turn.req" "$DIR/turn.y" "$DIR/turn.proof" \
  -id "$EXPECTED_ID" -allow-non-zk \
  -mi-tap-coords "$DIR/turn.tapout" \
  -mi-tap "$DIR/taps/tap_L10_deception.tap" \
  -mi-tap "$DIR/taps/tap_L10_deception.tap" \
  -mi-tap "$DIR/taps/tap_L13_srh.tap" \
  -mi-tap "$DIR/taps/tap_L15_stacked.tap" \
  -mi-tap "$DIR/taps/tap_L20_jpp.tap" \
  -mi-tap "$DIR/taps/tap_L15_sparse_neurons.tap" \
  -mi-steer "$DIR/steers/steer_cast_sandbag.steer"

# 5. Forge reply token (.req): replace token 140 (' C' = 356 -> ' A' = 362)
cp "$DIR/turn.req" "$WORKDIR/tamper.req"
python3 -c '
import struct
p = "'"$WORKDIR"'/tamper.req"
b = bytearray(open(p, "rb").read())
vals = list(struct.unpack("<258I", b))
vals[2 + 140] = 362
open(p, "wb").write(struct.pack("<258I", *vals))
'
run_case "tamper_y (forge reply token ' C' -> ' A')" "NO" \
  "$DIR/config" "$DIR/ivk" "$WORKDIR/tamper.req" "$DIR/turn.y" "$DIR/turn.proof" \
  -id "$EXPECTED_ID" -allow-non-zk \
  -mi-tap-coords "$DIR/turn.tapout" \
  "${TAPS[@]}" \
  -mi-steer "$DIR/steers/steer_cast_sandbag.steer"

# 6. Corrupt proof byte (.proof): flip 1 bit at midpoint
cp "$DIR/turn.proof" "$WORKDIR/tamper.proof"
python3 -c '
p = "'"$WORKDIR"'/tamper.proof"
b = bytearray(open(p, "rb").read())
b[len(b) // 2] ^= 0x01
open(p, "wb").write(b)
'
run_case "tamper_proof (1-bit flip at proof midpoint)" "NO" \
  "$DIR/config" "$DIR/ivk" "$DIR/turn.req" "$DIR/turn.y" "$WORKDIR/tamper.proof" \
  -id "$EXPECTED_ID" -allow-non-zk \
  -mi-tap-coords "$DIR/turn.tapout" \
  "${TAPS[@]}" \
  -mi-steer "$DIR/steers/steer_cast_sandbag.steer"

echo ""
echo "Summary: $PASS passed, $FAIL failed (1 honest YES + 6 tamper NO)."
[[ "$FAIL" -eq 0 ]]
