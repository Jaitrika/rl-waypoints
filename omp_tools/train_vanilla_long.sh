#!/usr/bin/env bash
# Vanilla PPO and SAC (the paper's PPO / SAC baselines: Baselines/PPO-vanilla, Baselines/SAC-vanilla, low-level actions
# every step) on the OM-X, in one long run per (method, task, seed) that gives both comparisons:
#   * at rlwp's episode budget (Lift 399, Stack 799, ...): checkpoint + 100-episode evaluation (seed 1000+s), committed
#     and pushed as soon as it exists, with the comparison table Baselines/omx_comparison.md (rlwp, PPO-wp, PPO, SAC);
#   * then training goes on until the periodic evaluation (EVAL_EPISODES episodes every EVAL_EVERY, policy mean)
#     reaches STOP_SUCCESS, or MAX_EPISODES; final 100-episode evaluation; committed and pushed.
# Detached:
#
#   cd ~/Documents/RL/rl-waypoints
#   setsid nohup omp_tools/train_vanilla_long.sh > rlwp/logs/vanilla_long.out 2>&1 < /dev/null &
#
#   progress:   tail -f rlwp/logs/vanilla_long.out
#               grep -h 'EVAL' rlwp/logs/vanilla_long/*_train.log | tail
#   stop:       pkill -f 'train_vanilla_lon[g]'; pkill -f 'run_num ppo_lon[g]_'; pkill -f 'run_num sac_lon[g]_'
#
# Options (environment): METHODS ("ppo sac"), TASKS ("lift stack nut pickplace door"), SEEDS ("0 1 2"), MAX_EPISODES
# (20000), EVAL_EVERY (500), EVAL_EPISODES (50), STOP_SUCCESS (0.5), PUSH=0, SMOKE=1 (tiny settings, no commits).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO/../.venv/bin/python}"
METHODS="${METHODS:-ppo sac}"
TASKS="${TASKS:-lift stack nut pickplace door}"
SEEDS="${SEEDS:-0 1 2}"
MAX_EPISODES="${MAX_EPISODES:-20000}"
EVAL_EVERY="${EVAL_EVERY:-500}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
STOP_SUCCESS="${STOP_SUCCESS:-0.5}"
FINAL_EVAL=100
EXTRA_SMOKE=()
if [ "${SMOKE:-0}" = 1 ]; then
    MAX_EPISODES=6; EVAL_EVERY=3; EVAL_EPISODES=2; FINAL_EVAL=2; PUSH=0; EXTRA_SMOKE=(--budget_episode 4)
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
LOGS="$REPO/rlwp/logs/vanilla_long"
COMPARE="Baselines/omx_comparison.md"
LOCK="$REPO/rlwp/logs/ppowp_long/git.lock"  # shared with train_ppowp_long.sh: one git operation at a time
mkdir -p "$LOGS" "$(dirname "$LOCK")"
cd "$REPO"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
START_COMMIT=$(git rev-parse --short HEAD)
THR="$(awk "BEGIN{print $STOP_SUCCESS*100}")%"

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
mdir_of() { case "$1" in ppo) echo "Baselines/PPO-vanilla" ;; sac) echo "Baselines/SAC-vanilla" ;; esac; }
label_of() { case "$1" in ppo) echo "PPO (vanilla)" ;; sac) echo "SAC (vanilla)" ;; esac; }

tables() {  # the comparison table and one progress table per method (called under the lock)
    "$PYTHON" omp_tools/results_json.py --out "$LOGS/results.json" --every 4 --compare-md "$COMPARE" > /dev/null 2>&1
    for m in $METHODS; do
        {
            echo "# $(label_of "$m") on the OM-X, trained until it learns"
            echo
            echo "Low-level actions every step (100 steps per episode), original hyperparameters, rlwp's environments. Stop rule:"
            echo "every $EVAL_EVERY episodes the policy mean is evaluated on $EVAL_EPISODES episodes; stop at $THR or after $MAX_EPISODES episodes."
            echo "The evaluation at rlwp's budget and the final one: $FINAL_EVAL episodes, seed 1000+s. Code: $START_COMMIT. Updated $(stamp)."
            echo
            "$PYTHON" omp_tools/ppowp_long_summary.py --name "${m}_long" --models "$(mdir_of "$m")/models/OpenManipulatorX" \
                --label "$(label_of "$m")" --threshold "$THR" 2>/dev/null
        } > "$(mdir_of "$m")/models/OpenManipulatorX/${m}_long_summary.md"
    done
}

push_paths() {  # push_paths <message> <paths...>: commit only these paths (+ tables) and push, serialised by the lock
    local msg="$1"; shift
    [ "${PUSH:-1}" = 1 ] || return 0
    (
        flock 9
        tables
        local all=("$COMPARE" "$@")
        for m in $METHODS; do all+=("$(mdir_of "$m")/models/OpenManipulatorX/${m}_long_summary.md"); done
        git add -- "${all[@]}" && git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "${all[@]}" \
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

echo "[$(stamp)] vanilla baselines until learned: methods ($METHODS), tasks ($TASKS), seeds ($SEEDS), max $MAX_EPISODES" \
     "episodes, eval every $EVAL_EVERY ($EVAL_EPISODES episodes), stop at $THR; host $(hostname), commit $START_COMMIT"
t0=$(date +%s)
one() {  # one <method> <task key> <seed>
    local m=$1 t=$2 s=$3 cfg extra mdir
    IFS='|' read -r cfg extra mdir <<< "$(spec "$t")"
    local run="${m}_long_${t}_s${s}" dir="$(mdir_of "$m")/models/OpenManipulatorX/$mdir/${m}_long_${t}_s${s}" t1
    t1=$(date +%s)
    # shellcheck disable=SC2086
    (cd "$(mdir_of "$m")" && exec "$PYTHON" main.py --task "$cfg" $extra --run_num "$run" --seed "$s" --num_episodes "$MAX_EPISODES" \
        --eval_every "$EVAL_EVERY" --eval_episodes "$EVAL_EPISODES" --stop_success "$STOP_SUCCESS" --final_eval "$FINAL_EVAL" "${EXTRA_SMOKE[@]}") \
        > "$LOGS/${run}_train.log" 2>&1 &
    local pid=$!
    # the budget checkpoint: push it as soon as it is there (training goes on meanwhile)
    while kill -0 "$pid" 2>/dev/null && [ ! -f "$dir/eval_data_budget.pkl" ]; do sleep 30; done
    sleep 5
    if [ -f "$dir/eval_data_budget.pkl" ]; then
        local b
        b=$(grep -h '^BUDGET EVAL' "$LOGS/${run}_train.log" | sed -E 's/^BUDGET EVAL at //')
        echo "[$(stamp)] $run at rlwp's budget: $b"
        push_paths "$(label_of "$m") at rlwp's budget: $run, $b" "$dir/eval_data_budget.pkl" "$dir/data_budget.pkl" "$dir/models_budget"
    fi
    if ! wait "$pid"; then echo "[$(stamp)] $run: training FAILED, see $LOGS/${run}_train.log"; return 1; fi
    local res ev
    res=$(grep -h '^LEARNED' "$LOGS/${run}_train.log" || echo "not learned in $MAX_EPISODES episodes")
    ev=$(grep -h '^EVAL OpenManipulatorX' "$LOGS/${run}_train.log" | sed -E 's/^EVAL [^:]*: //')
    echo "[$(stamp)] $run finished after $(( ($(date +%s) - t1) / 60 )) min: $res; final eval: $ev"
    local paths=("$dir/data.pkl" "$dir/eval_data.pkl" "$dir/models")
    [ "$m" = ppo ] && [ -f "$dir/models_best" ] && paths+=("$dir/models_best")  # SAC checkpoints are 3 MB: final + budget only
    push_paths "$(label_of "$m") until learned: $run, $res" "${paths[@]}"
}
pids=()
for m in $METHODS; do for t in $TASKS; do for s in $SEEDS; do one "$m" "$t" "$s" & pids+=($!); done; done; done
echo "[$(stamp)] ${#pids[@]} runs started"
for p in "${pids[@]}"; do wait "$p"; done

echo
echo "================================================================ FINISHED $(stamp), $(( ($(date +%s) - t0) / 60 )) min"
(flock 9; tables) 9> "$LOCK"
cat "$COMPARE"
for m in $METHODS; do cat "$(mdir_of "$m")/models/OpenManipulatorX/${m}_long_summary.md"; done
push_paths "Vanilla PPO / SAC until learned: all runs finished (tables)"
