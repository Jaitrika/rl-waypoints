#!/usr/bin/env bash
# Train + evaluate ONE task, detached from the terminal and safe to close the laptop lid: 3 seeds trained in parallel
# (one thread each), evaluated with 20 optimiser restarts, summarised. Run one task at a time (start the next when this
# one has finished). While it runs it holds a systemd inhibitor (sleep, idle and lid switch), released when it ends.
#
#   cd rl-waypoints
#   setsid nohup omp_tools/train_task_detached.sh PickPlace_omx omx_pickplace > rlwp/logs/omx_pickplace.out 2>&1 < /dev/null &
#
#   progress:   tail -f rlwp/logs/omx_pickplace.out               (this script)
#               tail -f rlwp/logs/omx_pickplace/seed0_train.log    (one line per episode)
#   lid:        systemd-inhibit --list   shows "rlwp training" while it runs
#   stop:       pkill -f 'train_task_detache[d].sh PickPlace_omx'; pkill -f 'run_name=omx_pickplace_s'
#
# Arguments: TASK (rlwp/cfg/task/<TASK>.yaml), NAME (run name prefix; seed k is <NAME>_s<k>).
# Options (environment): SEEDS ("0 1 2"), THREADS (1 per run: keep THREADS x seeds <= half the CPU cores), N_INITS
# (20 optimiser restarts in the evaluation), SMOKE=1 (tiny schedule, pipeline check), PYTHON (default: the repo's .venv,
# else ../.venv). Results: rlwp/logs/<NAME>/summary.md, copied next to the models as <NAME>_summary.md. Nothing is
# committed or pushed.
set -uo pipefail

TASK="${1:?usage: train_task_detached.sh TASK NAME}"
NAME="${2:?usage: train_task_detached.sh TASK NAME}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"

# hold the lid / sleep inhibitor for the whole run: re-run this script under systemd-inhibit once
if [ -z "${RLWP_INHIBITED:-}" ] && command -v systemd-inhibit > /dev/null; then
    export RLWP_INHIBITED=1
    exec systemd-inhibit --what=handle-lid-switch:sleep:idle --who="rlwp training" \
        --why="training $TASK as $NAME (closing the lid must not suspend)" --mode=block "$0" "$@"
fi

if [ -z "${PYTHON:-}" ]; then
    PYTHON="$REPO/.venv/bin/python"
    [ -x "$PYTHON" ] || PYTHON="$REPO/../.venv/bin/python"
fi
export PYTHON
SEEDS="${SEEDS:-0 1 2}"
N_INITS="${N_INITS:-20}"
export OMP_NUM_THREADS="${THREADS:-1}" MKL_NUM_THREADS="${THREADS:-1}" OPENBLAS_NUM_THREADS="${THREADS:-1}" MUJOCO_GL=egl
SMOKE_ARG=()
[ "${SMOKE:-0}" = 1 ] && SMOKE_ARG=(--smoke)
[ -f "$REPO/rlwp/cfg/task/$TASK.yaml" ] || { echo "no task config rlwp/cfg/task/$TASK.yaml"; exit 2; }
LOGS="$REPO/rlwp/logs/$NAME"
mkdir -p "$LOGS"
cd "$REPO"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
echo "[$(stamp)] $NAME: task $TASK, seeds ($SEEDS), $OMP_NUM_THREADS thread(s) per run, commit $(git rev-parse --short HEAD), python $PYTHON"
if [ -n "${RLWP_INHIBITED:-}" ]; then echo "[$(stamp)] lid / sleep inhibitor held (systemd-inhibit)"; else echo "[$(stamp)] WARNING: no lid / sleep inhibitor (systemd-inhibit missing)"; fi

# 1) training, all seeds in parallel
t0=$(date +%s)
pids=()
for s in $SEEDS; do
    omp_tools/train_omp.sh -t "$TASK" -s "$s" -n "$NAME" --train-only "${SMOKE_ARG[@]}" > "$LOGS/launcher_train_s$s.out" 2>&1 &
    pids+=($!)
    echo "[$(stamp)] training seed $s started (pid $!)"
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
echo "[$(stamp)] training done in $(( ($(date +%s) - t0) / 60 )) min"
[ "$failed" = 0 ] || { echo "[$(stamp)] training of a seed FAILED:"; tail -20 "$LOGS"/launcher_train_s*.out; exit 1; }

# 2) evaluation with N_INITS optimiser restarts, seeds in parallel
pids=()
for s in $SEEDS; do
    omp_tools/train_omp.sh -t "$TASK" -s "$s" -n "$NAME" --eval-only "${SMOKE_ARG[@]}" -- n_inits="$N_INITS" > "$LOGS/launcher_eval_s$s.out" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || echo "[$(stamp)] an evaluation FAILED, see $LOGS/launcher_eval_s*.out"; done
echo "[$(stamp)] evaluation ($N_INITS restarts) done"
grep -h "^EVAL" "$LOGS"/seed*_eval.log 2>/dev/null

# 3) summary, also next to the models
"$PYTHON" omp_tools/summarize_runs.py "$NAME" --out "$LOGS/summary.md" > /dev/null 2>&1 || true
MODEL_DIR=$(ls -d rlwp/models/OpenManipulatorX/*/"${NAME}"_s* rlwp/models/OpenManipulatorX/*/*/"${NAME}"_s* 2>/dev/null | head -1 | xargs -r dirname)
if [ -f "$LOGS/summary.md" ] && [ -n "$MODEL_DIR" ]; then
    { cat "$LOGS/summary.md"; echo; echo "(evaluation with $N_INITS optimiser restarts)"; } > "$MODEL_DIR/${NAME}_summary.md"
    echo "[$(stamp)] summary: $MODEL_DIR/${NAME}_summary.md"
    cat "$LOGS/summary.md"
fi
echo "[$(stamp)] $NAME finished; the inhibitor is released when this script exits"
