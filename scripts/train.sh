#!/usr/bin/env bash
# Run any training script so it can be watched live with:
#   tail -f runs/v2_learn/latest.log
# Usage: scripts/train.sh <short_name> <script.py> [script args...]
# Also keeps a permanent copy in runs/v2_learn/expNN_<short_name>.log
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
LOGS="$ROOT/runs/v2_learn"; mkdir -p "$LOGS"
RL_ENV="${RL_ENV:-$HOME/miniconda3/envs/legged_rl}"     # Python 3.8 environment with Isaac Gym and PyTorch
NAME="$1"; SCRIPT="$2"; shift 2
source /opt/ros/humble/setup.bash
source "$ROOT/install/setup.bash"
export PATH="$RL_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$RL_ENV/lib:${LD_LIBRARY_PATH:-}"

LAST=$(ls "$LOGS" | sed -n 's/^exp\([0-9]\+\)_.*\.log$/\1/p' | sort -n | tail -1)
EXP="$LOGS/exp$(( ${LAST:-0} + 1 ))_${NAME}.log"
LATEST="$LOGS/latest.log"
# latest.log must be a real file: `tail -f` keeps following it from one training to the next.
# Older scripts made it a symlink; drop the link first so its target log is not truncated.
[ -L "$LATEST" ] && rm "$LATEST"
: > "$LATEST"
echo "[TRAIN] $NAME -> $EXP" | tee -a "$EXP" "$LATEST"
python -u "$ROOT/scripts/$SCRIPT" "$@" 2>&1 | tee -a "$EXP" "$LATEST"
