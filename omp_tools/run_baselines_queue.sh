#!/usr/bin/env bash
# All OM-X baselines, until they learn, as one priority queue on MAX_PARALLEL slots (default: one per CPU core):
#   1) Lift, Stack:                 vanilla SAC, then vanilla PPO, then PPO-wp   (3 seeds each)
#   2) NutAssembly, PickPlace, Door: vanilla SAC, then vanilla PPO, then PPO-wp
# A job = one (method, task, seed) run; the next job in this order starts as soon as a slot frees up.
#   vanilla SAC / PPO (Baselines/*-vanilla, low-level actions): checkpoint + 100-episode evaluation at rlwp's episode
#     budget (pushed right away), then training until learned; final evaluation;
#   PPO-wp (Baselines/PPO-waypoints): training until learned, then eval.py (100 episodes).
# "Until learned": every EVAL_EVERY episodes the policy mean is evaluated on EVAL_EPISODES episodes; a run stops at
# STOP_SUCCESS, or after MAX_EPISODES. Every finished experiment (and every budget evaluation) is committed and pushed
# with the tables: Baselines/omx_comparison.md (rlwp / PPO-wp / PPO / SAC at rlwp's budget) and the until-learned
# progress tables Baselines/{PPO-waypoints,PPO-vanilla,SAC-vanilla}/models/OpenManipulatorX/*_long_summary.md.
#
#   cd ~/Documents/RL/rl-waypoints
#   setsid nohup omp_tools/run_baselines_queue.sh > rlwp/logs/baselines_queue.out 2>&1 < /dev/null &
#
#   progress:   tail -f rlwp/logs/baselines_queue.out
#               grep -h EVAL rlwp/logs/baselines_queue/*_train.log | tail
#   stop:       pkill -f 'run_baselines_queu[e]'; pkill -f 'run_num ppo_lon[g]_'; pkill -f 'run_num sac_lon[g]_'; pkill -f 'run_num ppowp_lon[g]_'
#
# Options (environment): MAX_PARALLEL (nproc), SEEDS ("0 1 2"), MAX_EPISODES (20000), EVAL_EVERY (500), EVAL_EPISODES (50),
# STOP_SUCCESS (0.5), PUSH=0, SMOKE=1 (tiny settings, no commits), PHASES / METHODS to override the order.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO/../.venv/bin/python}"
MAX_PARALLEL="${MAX_PARALLEL:-$(nproc)}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-sac ppo ppowp}"
IFS=';' read -r -a PHASE_LIST <<< "${PHASES:-lift stack;nut pickplace door}"
MAX_EPISODES="${MAX_EPISODES:-20000}"
EVAL_EVERY="${EVAL_EVERY:-500}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
STOP_SUCCESS="${STOP_SUCCESS:-0.5}"
FINAL_EVAL=100
BUDGET_ARG=()
PREFIX=""
LOGS="$REPO/rlwp/logs/baselines_queue"
if [ "${SMOKE:-0}" = 1 ]; then  # own run names + logs: a smoke test must never touch real runs (it once did)
    MAX_EPISODES=6; EVAL_EVERY=3; EVAL_EPISODES=2; FINAL_EVAL=2; PUSH=0; BUDGET_ARG=(--budget_episode 4)
    PREFIX="smoke_"; LOGS="$REPO/rlwp/logs/baselines_queue_smoke"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
COMPARE="Baselines/omx_comparison.md"
LOCK="$LOGS/git.lock"
mkdir -p "$LOGS"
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
bdir() { case "$1" in ppo) echo "Baselines/PPO-vanilla" ;; sac) echo "Baselines/SAC-vanilla" ;; ppowp) echo "Baselines/PPO-waypoints" ;; esac; }
label() { case "$1" in ppo) echo "PPO (vanilla)" ;; sac) echo "SAC (vanilla)" ;; ppowp) echo "PPO-wp" ;; esac; }
table_of() { echo "$(bdir "$1")/models/OpenManipulatorX/$1_long_summary.md"; }

tables() {  # comparison + one until-learned table per method (called under the lock)
    "$PYTHON" omp_tools/results_json.py --out "$LOGS/results.json" --every 4 --compare-md "$COMPARE" > /dev/null 2>&1
    local m
    for m in sac ppo ppowp; do
        {
            echo "# $(label "$m") on the OM-X, trained until it learns"
            echo
            if [ "$m" = ppowp ]; then echo "Two waypoints per episode (the paper's PPO-wp), rlwp's environments, controller and waypoint bounds."
            else echo "Low-level actions every step (100 steps per episode), rlwp's environments."; fi
            echo "Original hyperparameters. Stop rule: every $EVAL_EVERY episodes the policy mean is evaluated on $EVAL_EPISODES episodes;"
            echo "a run stops at $THR or after $MAX_EPISODES episodes. Budget / final evaluations: $FINAL_EVAL episodes, seed 1000+s."
            echo "Queue: omp_tools/run_baselines_queue.sh, code $START_COMMIT. Updated $(stamp)."
            echo
            "$PYTHON" omp_tools/ppowp_long_summary.py --name "${m}_long" --models "$(bdir "$m")/models/OpenManipulatorX" \
                --label "$(label "$m")" --threshold "$THR" 2>/dev/null
        } > "$(table_of "$m")"
    done
}

push_paths() {  # push_paths <message> <paths...>: commit only these paths + the tables, push; one at a time
    local msg="$1"; shift
    [ "${PUSH:-1}" = 1 ] || return 0
    (
        flock 9
        tables
        local all=("$COMPARE" "$(table_of sac)" "$(table_of ppo)" "$(table_of ppowp)" "$@")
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

job() {  # job <method> <task key> <seed>
    local m=$1 t=$2 s=$3 cfg extra mdir
    IFS='|' read -r cfg extra mdir <<< "$(spec "$t")"
    local run="${PREFIX}${m}_long_${t}_s${s}" base dir t1 pid
    base="$(bdir "$m")"
    dir="$base/models/OpenManipulatorX/$mdir/$run"
    t1=$(date +%s)
    echo "[$(stamp)] start $run"
    local common=(--task "$cfg" $extra --run_num "$run" --seed "$s" --num_episodes "$MAX_EPISODES"
                  --eval_every "$EVAL_EVERY" --eval_episodes "$EVAL_EPISODES" --stop_success "$STOP_SUCCESS")
    if [ "$m" = ppowp ]; then
        (cd "$base" && exec "$PYTHON" main.py "${common[@]}") > "$LOGS/${run}_train.log" 2>&1
        local rc=$?
        [ $rc = 0 ] || { echo "[$(stamp)] $run: training FAILED, see $LOGS/${run}_train.log"; return 1; }
        (cd "$base" && exec "$PYTHON" eval.py --task "$cfg" $extra --run_num "$run" --seed "$((1000 + s))" --num_eval "$FINAL_EVAL") \
            > "$LOGS/${run}_eval.log" 2>&1 || { echo "[$(stamp)] $run: evaluation FAILED, see $LOGS/${run}_eval.log"; return 1; }
        local ev; ev=$(grep -h '^EVAL' "$LOGS/${run}_eval.log" | sed -E 's/^EVAL [^:]*: //')
        local paths=("$dir")
    else
        (cd "$base" && exec "$PYTHON" main.py "${common[@]}" --final_eval "$FINAL_EVAL" "${BUDGET_ARG[@]}") > "$LOGS/${run}_train.log" 2>&1 &
        pid=$!
        while kill -0 "$pid" 2>/dev/null && [ ! -f "$dir/eval_data_budget.pkl" ]; do sleep 30; done
        sleep 5
        if [ -f "$dir/eval_data_budget.pkl" ]; then  # the same-budget result: push it now, training goes on
            local b; b=$(grep -h '^BUDGET EVAL' "$LOGS/${run}_train.log" | sed -E 's/^BUDGET EVAL at //')
            echo "[$(stamp)] $run at rlwp's budget: $b"
            push_paths "$(label "$m") at rlwp's budget: $run, $b" "$dir/eval_data_budget.pkl" "$dir/data_budget.pkl" "$dir/models_budget"
        fi
        wait "$pid" || { echo "[$(stamp)] $run: training FAILED, see $LOGS/${run}_train.log"; return 1; }
        local ev; ev=$(grep -h '^EVAL OpenManipulatorX' "$LOGS/${run}_train.log" | sed -E 's/^EVAL [^:]*: //')
        local paths=("$dir/data.pkl" "$dir/eval_data.pkl" "$dir/models")
        [ "$m" = ppo ] && [ -f "$dir/models_best" ] && paths+=("$dir/models_best")  # SAC checkpoints are 3 MB: final + budget
    fi
    local res; res=$(grep -h '^LEARNED' "$LOGS/${run}_train.log" || echo "not learned in $MAX_EPISODES episodes")
    echo "[$(stamp)] $run finished after $(( ($(date +%s) - t1) / 60 )) min: $res; final eval: $ev"
    push_paths "$(label "$m") until learned: $run, $res" "${paths[@]}"
}

QUEUE=()
for phase in "${PHASE_LIST[@]}"; do for m in $METHODS; do for t in $phase; do for s in $SEEDS; do QUEUE+=("$m $t $s"); done; done; done; done
echo "[$(stamp)] baselines queue: ${#QUEUE[@]} jobs on $MAX_PARALLEL slots, max $MAX_EPISODES episodes, eval every $EVAL_EVERY" \
     "($EVAL_EPISODES episodes), stop at $THR; host $(hostname), commit $START_COMMIT"
echo "[$(stamp)] order: $(printf '%s, ' "${QUEUE[@]}" | sed 's/, $//')"
t0=$(date +%s)
for j in "${QUEUE[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do wait -n; done
    # shellcheck disable=SC2086
    job $j &
done
wait

echo
echo "================================================================ FINISHED $(stamp), $(( ($(date +%s) - t0) / 60 )) min"
[ "${SMOKE:-0}" = 1 ] && exit 0
(flock 9; tables) 9> "$LOCK"
cat "$COMPARE" "$(table_of sac)" "$(table_of ppo)" "$(table_of ppowp)"
push_paths "Baselines queue finished: all runs (tables)"
