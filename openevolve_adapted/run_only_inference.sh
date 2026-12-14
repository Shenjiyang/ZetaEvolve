#!/usr/bin/env bash
# Thin wrapper. The clean entry is the repo-root run.sh (starts SGLang, then evolve).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${ROOT}/run.sh" "$@"
