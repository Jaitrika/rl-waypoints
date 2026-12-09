#!/usr/bin/env bash
# PPO-wp baseline (the paper's Baselines/PPO-waypoints) on the OM-X: trains and evaluates it on the same task configs and
# with the same number of episodes as the rlwp models, 3 seeds, then writes the rlwp vs PPO-wp comparison and (PUSH=1)
# commits + pushes the PPO-wp models and the comparison. Detached from the terminal (survives closing VS Code / logout):
#
#   cd ~/Documents/RL/rl-waypoints
#   setsid nohup omp_tools/train_ppowp_detached.sh > rlwp/logs/ppowp.out 2>&1 < /dev/null &
#
#   progress:   tail -f rlwp/logs/ppowp.out
#               tail -f rlwp/logs/ppowp/ppowp_stack_rel_s0_train.log      (one line per episode)
#   stop:       pkill -f 'train_ppowp_detache[d]'; pkill -f 'run_num ppowp_'
#
# Options (environment): TASKS (default "lift stack nut pickplace door"), SEEDS ("0 1 2"), PUSH=0 (no commit / push),
# SMOKE=1 (5 training / 3 eval episodes, no commit: pipeline check).
# Every (task, seed) run is one process (1 torch thread; the networks are tiny): 15 in parallel by default.
# Results: Baselines/PPO-waypoints/models/OpenManipulatorX/ppowp_vs_rlwp.md, logs in rlwp/logs/ppowp/.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO/../.venv/bin/python}"
TASKS="${TASKS:-lift stack nut pickplace door}"
SEEDS="${SEEDS:-0 1 2}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
PPO="$REPO/Baselines/PPO-waypoints"
LOGS="$REPO/rlwp/logs/ppowp"
COMPARE="Baselines/PPO-waypoints/models/OpenManipulatorX/ppowp_vs_rlwp.md"
mkdir -p "$LOGS"
cd "$REPO"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
START_COMMIT=$(git rev-parse --short HEAD)

# task key -> rlwp config, extra args, PPO-wp run name, model dir (under models/OpenManipulatorX)
spec() {
    case "$1" in
        lift)      echo "Lift_omx||ppowp_lift|Lift" ;;
        stack)     echo "Stack_omx_rel||ppowp_stack_rel|Stack" ;;
        nut)       echo "NutAssembly_omx||ppowp_nut|NutAssembly" ;;
        pickplace) echo "PickPlace_omx|--object can|ppowp_pickplace|PickPlace/can" ;;
        door)      echo "Door_omx||ppowp_door|Door/without_latch" ;;
        *) echo "unknown task key $1" >&2; exit 2 ;;
    esac
}
SMOKE_TRAIN=(); SMOKE_EVAL=()
if [ "${SMOKE:-0}" = 1 ]; then SMOKE_TRAIN=(--num_episodes 5); SMOKE_EVAL=(--num_eval 3); fi

echo "[$(stamp)] PPO-wp on the OM-X: tasks ($TASKS), seeds ($SEEDS), host $(hostname), commit $START_COMMIT"
t0=$(date +%s)
one() {  # one <task key> <seed>: train, then evaluate with seed 1000+s (as omp_tools/train_omp.sh does for rlwp)
    IFS='|' read -r cfg extra name _ <<< "$(spec "$1")"
    local s=$2 run="${name}_s$2"
    # shellcheck disable=SC2086
    (cd "$PPO" && "$PYTHON" main.py --task "$cfg" $extra --run_num "$run" --seed "$s" "${SMOKE_TRAIN[@]}") > "$LOGS/${run}_train.log" 2>&1 \
        || { echo "[$(stamp)] $run: training FAILED, see $LOGS/${run}_train.log"; return 1; }
    # shellcheck disable=SC2086
    (cd "$PPO" && "$PYTHON" eval.py --task "$cfg" $extra --run_num "$run" --seed "$((1000 + s))" "${SMOKE_EVAL[@]}") > "$LOGS/${run}_eval.log" 2>&1 \
        || { echo "[$(stamp)] $run: evaluation FAILED, see $LOGS/${run}_eval.log"; return 1; }
    echo "[$(stamp)] $run done: $(grep -h '^EVAL' "$LOGS/${run}_eval.log")"
}
pids=()
for t in $TASKS; do for s in $SEEDS; do one "$t" "$s" & pids+=($!); done; done
echo "[$(stamp)] ${#pids[@]} runs started"
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
echo "[$(stamp)] all runs finished in $(( ($(date +%s) - t0) / 60 )) min$([ $failed = 1 ] && echo ', SOME FAILED')"

# comparison table (+ the results page with both methods, for the artifact)
"$PYTHON" omp_tools/results_json.py --out "$LOGS/results.json" --every 4 --compare-md "$COMPARE" --page "$LOGS/omx_results.html" > /dev/null 2>&1 \
    || echo "[$(stamp)] results_json.py FAILED"
{
    echo
    echo "PPO-wp: Baselines/PPO-waypoints (PPO, action_std 0.1, update every 10 episodes, 80 epochs) run with --task, i.e. the"
    echo "rlwp environment, controller and waypoint bounds (Baselines/PPO-waypoints/omx.py). Trained with commit $START_COMMIT."
} >> "$COMPARE"

echo
echo "================================================================ FINISHED $(stamp), $(( ($(date +%s) - t0) / 60 )) min"
cat "$COMPARE" 2>/dev/null
echo
grep -h '^EVAL' "$LOGS"/*_eval.log 2>/dev/null

# commit the PPO-wp models and the comparison (only those paths), then push
if [ "${PUSH:-1}" = 1 ] && [ "${SMOKE:-0}" != 1 ]; then
    echo
    PATHS=("$COMPARE")
    for t in $TASKS; do
        IFS='|' read -r _ _ name mdir <<< "$(spec "$t")"
        for s in $SEEDS; do d="Baselines/PPO-waypoints/models/OpenManipulatorX/$mdir/${name}_s$s"; [ -d "$d" ] && PATHS+=("$d"); done
    done
    EVALS=$(grep -h '^EVAL' "$LOGS"/*_eval.log 2>/dev/null | sed -E 's/^EVAL PPO-wp OpenManipulatorX\///; s/ episodes, reward / ep, reward /')
    BRANCH=$(git rev-parse --abbrev-ref HEAD)
    if git add -- "${PATHS[@]}" && git commit -q -F - -- "${PATHS[@]}" <<MSG
PPO-wp baseline on the OM-X: $(echo $TASKS | wc -w) tasks, $(echo $SEEDS | wc -w) seeds, rlwp's episode budgets

Trained and evaluated by omp_tools/train_ppowp_detached.sh (code: $START_COMMIT).
Evaluation (100 episodes, policy mean):
$EVALS

Comparison with rlwp in $COMPARE.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
MSG
    then
        echo "[$(stamp)] committed $(git rev-parse --short HEAD) on $BRANCH"
        if GIT_TERMINAL_PROMPT=0 git push origin "$BRANCH" 2>&1 | tail -2; [ "${PIPESTATUS[0]}" = 0 ]; then
            echo "[$(stamp)] pushed to origin/$BRANCH"
        elif GIT_TERMINAL_PROMPT=0 git pull --rebase --autostash -q origin "$BRANCH" && GIT_TERMINAL_PROMPT=0 git push origin "$BRANCH"; then
            echo "[$(stamp)] pushed to origin/$BRANCH (after rebasing onto new remote commits)"
        else
            git rebase --abort 2>/dev/null
            echo "[$(stamp)] PUSH FAILED: the commit is local. Push it with:  cd $(pwd) && git push origin $BRANCH"
        fi
    else
        echo "[$(stamp)] nothing committed (git add / commit failed)"
    fi
fi
