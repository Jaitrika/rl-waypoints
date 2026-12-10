#!/usr/bin/env bash
# SAC-wp baseline (the paper's Baselines/SAC-waypoints) on the OM-X: trains and evaluates it on the same task configs and
# with the same number of episodes as the rlwp models (Lift_omx 399, Stack_omx_rel 799), 3 seeds, 100 evaluation
# episodes with seed 1000+s, then rewrites Baselines/omx_comparison.md. Does not commit or push anything.
#
#   omp_tools/train_sacwp.sh                                          # in the foreground
#   nohup omp_tools/train_sacwp.sh > sacwp.out 2>&1 < /dev/null &     # survives logout
#
#   progress:   tail -f rlwp/logs/sacwp/sacwp_lift_s0_train.log       (one line per episode)
#
# Options (environment): TASKS (default "lift stack"), SEEDS ("0 1 2"), CUDA (auto (default) / 1 / 0),
# PYTHON (default ../.venv/bin/python), MUJOCO_GL (egl), SMOKE=1 (5 training / 3 eval episodes, run names smoke_*,
# comparison table untouched: pipeline check).
# Every (task, seed) run is one process (1 torch thread), all in parallel: 6 by default, sharing the GPU if there is one.
# Results: Baselines/SAC-waypoints/models/OpenManipulatorX/<task>/sacwp_<key>_s<seed>/, logs in rlwp/logs/sacwp/.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO/../.venv/bin/python}"
TASKS="${TASKS:-lift stack}"
SEEDS="${SEEDS:-0 1 2}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL="${MUJOCO_GL:-egl}"
SAC="$REPO/Baselines/SAC-waypoints"
LOGS="$REPO/rlwp/logs/sacwp"
mkdir -p "$LOGS"
cd "$REPO"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
command -v "$PYTHON" > /dev/null || { echo "no python at $PYTHON (set PYTHON=...)" >&2; exit 2; }

CUDA="${CUDA:-auto}"
if [ "$CUDA" = auto ]; then
    CUDA=0; "$PYTHON" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' 2>/dev/null && CUDA=1
fi
GPU=""; [ "$CUDA" = 1 ] && GPU="--cuda"

# task key -> rlwp config, SAC-wp run name
spec() {
    case "$1" in
        lift)  echo "Lift_omx|sacwp_lift" ;;
        stack) echo "Stack_omx_rel|sacwp_stack_rel" ;;
        *) echo "unknown task key $1" >&2; return 2 ;;
    esac
}
for t in $TASKS; do spec "$t" > /dev/null || exit 2; done
PREFIX=""; SMOKE_TRAIN=""; SMOKE_EVAL=""
if [ "${SMOKE:-0}" = 1 ]; then
    PREFIX="smoke_"; SMOKE_TRAIN="--num_episodes 5 --start_steps 3 --batch_size 4"; SMOKE_EVAL="--num_eval 3"
fi

echo "[$(stamp)] SAC-wp on the OM-X: tasks ($TASKS), seeds ($SEEDS), device $([ "$CUDA" = 1 ] && echo GPU || echo CPU)," \
     "host $(hostname), commit $(git rev-parse --short HEAD)"
t0=$(date +%s)
one() {  # one <task key> <seed>: train (episode budget from the task config), then evaluate with seed 1000+s
    local cfg name s=$2 run
    IFS='|' read -r cfg name <<< "$(spec "$1")"
    run="${PREFIX}${name}_s$s"
    # shellcheck disable=SC2086
    (cd "$SAC" && "$PYTHON" main.py --task "$cfg" --run_num "$run" --seed "$s" $GPU $SMOKE_TRAIN) > "$LOGS/${run}_train.log" 2>&1 \
        || { echo "[$(stamp)] $run: training FAILED, see $LOGS/${run}_train.log"; return 1; }
    # shellcheck disable=SC2086
    (cd "$SAC" && "$PYTHON" eval.py --task "$cfg" --run_num "$run" --seed "$((1000 + s))" $GPU $SMOKE_EVAL) > "$LOGS/${run}_eval.log" 2>&1 \
        || { echo "[$(stamp)] $run: evaluation FAILED, see $LOGS/${run}_eval.log"; return 1; }
    echo "[$(stamp)] $run done: $(grep -h '^EVAL' "$LOGS/${run}_eval.log")"
}
pids=()
for t in $TASKS; do for s in $SEEDS; do one "$t" "$s" & pids+=($!); done; done
echo "[$(stamp)] ${#pids[@]} runs started"
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
echo "[$(stamp)] all runs finished in $(( ($(date +%s) - t0) / 60 )) min$([ $failed = 1 ] && echo ', SOME FAILED')"

if [ "${SMOKE:-0}" != 1 ]; then
    if "$PYTHON" omp_tools/results_json.py --out "$LOGS/results.json" --compare-md Baselines/omx_comparison.md > /dev/null; then
        echo; cat Baselines/omx_comparison.md
    else
        echo "[$(stamp)] results_json.py FAILED"; failed=1
    fi
fi
exit $failed
