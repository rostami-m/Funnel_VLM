#!/usr/bin/env bash
# Fast offline check: no GPU, no model downloads, seconds.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
hr() { printf '\n%s\n' "------------------------------------------------------------"; }

hr; echo "environment"
python3 scripts/check_env.py

hr; echo "SMOKE TEST COMPLETE"
