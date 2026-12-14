#!/usr/bin/env bash
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Launch the SNARKLens Live Steering Chat & Proving FastAPI backend locally.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${SNARKLENS_PYTHON:-python3}"
export SNARKLENS_HOST="${SNARKLENS_HOST:-0.0.0.0}"
export SNARKLENS_PORT="${SNARKLENS_PORT:-8787}"

cd "$REPO_ROOT"
exec "$PYTHON" -m uvicorn server.app:app --host "$SNARKLENS_HOST" --port "$SNARKLENS_PORT"
