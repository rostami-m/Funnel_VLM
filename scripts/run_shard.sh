#!/usr/bin/env bash
# Run shard i of n of the experiment grid.
#
#     scripts/run_shard.sh 0 1        # every experiment, one machine
#     EXP=funnel scripts/run_shard.sh 2 8
#
# Thin wrapper over experiments.py / run_local.py, so runner/launch.sh has the same entry
# point here as in every other repository in this collection. Cells are independent
# processes appending one JSON record each, so this fans out arbitrarily.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SHARD="${1:?usage: run_shard.sh <shard-index-0-based> <shard-count> [extra args]}"
NSHARDS="${2:?usage: run_shard.sh <shard-index-0-based> <shard-count> [extra args]}"
shift 2

RESULTS_DIR="${RESULTS_DIR:-./results_regen}"
mkdir -p "$RESULTS_DIR"

echo "== pre-flight"
python3 scripts/check_env.py

if [ -n "${EXP:-}" ]; then
  echo "== experiment=$EXP shard $SHARD/$NSHARDS -> $RESULTS_DIR"
  python3 experiments.py --exp "$EXP" --shard "$SHARD" --nshards "$NSHARDS" \
    --out "$RESULTS_DIR" "$@"
else
  echo "== all experiments, shard $SHARD/$NSHARDS -> $RESULTS_DIR"
  echo "   (experiments.py --help lists the experiment names; set EXP=<name> to run one)"
  python3 experiments.py --shard "$SHARD" --nshards "$NSHARDS" \
    --out "$RESULTS_DIR" "$@"
fi

echo "shard $SHARD complete. Then: scripts/collect.sh"
