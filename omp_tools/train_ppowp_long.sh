#!/usr/bin/env bash
# PPO-wp on the OM-X until it learns: same code and hyperparameters as train_ppowp_detached.sh, but no fixed episode
# budget. Every EVAL_EVERY episodes the policy mean is evaluated on EVAL_EPISODES episodes; a run stops once that
# reaches STOP_SUCCESS, or at MAX_EPISODES. Then the usual 100-episode evaluation (seed 1000+s), and the run's model +
# the progress table are committed and pushed right away (one run at a time, under a lock). Detached:
#
#   cd ~/Documents/RL/rl-waypoints
#   setsid nohup omp_tools/train_ppowp_long.sh > rlwp/logs/ppowp_long.out 2>&1 < /dev/null &
#
#   progress:   tail -f rlwp/logs/ppowp_long.out                  (run starts / ends, pushes)
#               grep EVAL rlwp/logs/ppowp_long/*_train.log        (periodic evaluations of every run)
#               ../.venv/bin/python omp_tools/ppowp_long_summary.py
#   stop:       pkill -f 'train_ppowp_lon[g]'; pkill -f 'run_num ppowp_long_'
#
# Options (environment): TASKS ("lift stack nut pickplace door"), SEEDS ("0 1 2"), MAX_EPISODES (20000), EVAL_EVERY (500),
# EVAL_EPISODES (50), STOP_SUCCESS (0.8), PUSH=0 (no commits), SMOKE=1 (tiny settings, no commits).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO/../.venv/bin/python}"
TASKS="${TASKS:-lift stack nut pickplace door}"
SEEDS="${SEEDS:-0 1 2}"
MAX_EPISODES="${MAX_EPISODES:-20000}"
EVAL_EVERY="${EVAL_EVERY:-500}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
STOP_SUCCESS="${STOP_SUCCESS:-0.8}"
NAME=ppowp_long
FINAL_EVAL=100
if [ "${SMOKE:-0}" = 1 ]; then MAX_EPISODES=6; EVAL_EVERY=3; EVAL_EPISODES=2; FINAL_EVAL=2; PUSH=0; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
PPO="$REPO/Baselines/PPO-waypoints"
LOGS="$REPO/rlwp/logs/$NAME"
TABLE="Baselines/PPO-waypoints/models/OpenManipulatorX/${NAME}_summary.md"
LOCK="$LOGS/git.lock"
mkdir -p "$LOGS"
cd "$REPO"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
START_COMMIT=$(git rev-parse --short HEAD)

spec() {  # task key -> rlwp config | extra args | model dir under models/OpenManipulatorX
    case "$1" in
        lift)      echo "Lift_omx||Lift" ;;
        stack)     echo "Stack_omx_rel||Stack" ;;
        nut)       echo "NutAssembly_omx||NutAssembly" ;;
        pickplace) echo "PickPlace_omx|--object can|PickPlace/can" ;;
        door)      echo "Door_omx||Door/without_latch" ;;
        *) echo "unknown task key $1" >&2; exit 2 ;;
    esac
}

table() {
    {
        echo "# PPO-wp on the OM-X, trained until it learns"
        echo
        echo "Stop rule: every $EVAL_EVERY episodes the policy mean is evaluated on $EVAL_EPISODES episodes; a run stops when that"
        echo "reaches $(awk "BEGIN{print $STOP_SUCCESS*100}")% or after $MAX_EPISODES episodes. Final eval: $FINAL_EVAL episodes, seed 1000+s, policy mean."
        echo "Original PPO-wp hyperparameters (action_std 0.1, update every 10 episodes, 80 epochs). Code: $START_COMMIT."
        echo "Updated $(stamp)."
        echo
        "$PYTHON" omp_tools/ppowp_long_summary.py --name "$NAME" --threshold "$(awk "BEGIN{print $STOP_SUCCESS*100}")%" 2>/dev/null
    } > "$TABLE"
}

push_paths() {  # push_paths <message> <paths...>: commit only these paths and push (serialised by the lock)
    local msg="$1"; shift
    [ "${PUSH:-1}" = 1 ] || return 0
    (
        flock 9
        table
        git add -- "$TABLE" "$@" && git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$TABLE" "$@" \
            || { echo "[$(stamp)] nothing committed for: $msg"; exit 0; }
        BRANCH=$(git rev-parse --abbrev-ref HEAD)
        if GIT_TERMINAL_PROMPT=0 git push -q origin "$BRANCH" 2>/dev/null \
           || { GIT_TERMINAL_PROMPT=0 git pull --rebase --autostash -q origin "$BRANCH" && GIT_TERMINAL_PROMPT=0 git push -q origin "$BRANCH"; }; then
            echo "[$(stamp)] pushed $(git rev-parse --short HEAD): $msg"
        else
            git rebase --abort 2>/dev/null
            echo "[$(stamp)] PUSH FAILED (commit is local): $msg"
        fi
    ) 9> "$LOCK"
}

echo "[$(stamp)] PPO-wp until learned: tasks ($TASKS), seeds ($SEEDS), max $MAX_EPISODES episodes, eval every $EVAL_EVERY" \
     "($EVAL_EPISODES episodes), stop at $STOP_SUCCESS; host $(hostname), commit $START_COMMIT"
t0=$(date +%s)
one() {
    IFS='|' read -r cfg extra mdir <<< "$(spec "$1")"
    local s=$2 run="${NAME}_$1_s$2" t1
    t1=$(date +%s)
    # shellcheck disable=SC2086
    (cd "$PPO" && "$PYTHON" main.py --task "$cfg" $extra --run_num "$run" --seed "$s" --num_episodes "$MAX_EPISODES" \
        --eval_every "$EVAL_EVERY" --eval_episodes "$EVAL_EPISODES" --stop_success "$STOP_SUCCESS") > "$LOGS/${run}_train.log" 2>&1 \
        || { echo "[$(stamp)] $run: training FAILED, see $LOGS/${run}_train.log"; return 1; }
    local res
    res=$(grep -h '^LEARNED' "$LOGS/${run}_train.log" || echo "not learned in $MAX_EPISODES episodes")
    # shellcheck disable=SC2086
    (cd "$PPO" && "$PYTHON" eval.py --task "$cfg" $extra --run_num "$run" --seed "$((1000 + s))" --num_eval "$FINAL_EVAL") > "$LOGS/${run}_eval.log" 2>&1 \
        || { echo "[$(stamp)] $run: evaluation FAILED, see $LOGS/${run}_eval.log"; return 1; }
    local ev
    ev=$(grep -h '^EVAL' "$LOGS/${run}_eval.log" | sed -E 's/^EVAL PPO-wp OpenManipulatorX\/[^:]*: //')
    echo "[$(stamp)] $run finished after $(( ($(date +%s) - t1) / 60 )) min: $res; final eval: $ev"
    push_paths "PPO-wp until learned: $run, $res" "Baselines/PPO-waypoints/models/OpenManipulatorX/$mdir/$run"
}
pids=()
for t in $TASKS; do for s in $SEEDS; do one "$t" "$s" & pids+=($!); done; done
echo "[$(stamp)] ${#pids[@]} runs started"
for p in "${pids[@]}"; do wait "$p"; done

echo
echo "================================================================ FINISHED $(stamp), $(( ($(date +%s) - t0) / 60 )) min"
table
cat "$TABLE"
push_paths "PPO-wp until learned: all runs finished (progress table)"
