#!/usr/bin/env bash
# Finish vanilla PPO / SAC runs of omp_tools/run_baselines_queue.sh early: stop their training (the queue then starts the
# next jobs in its order), evaluate the last checkpoint like a normal finish (omp_tools/finish_eval.py, 100 episodes),
# and commit + push each run with the tables, under the queue's git lock.
#
#   omp_tools/finish_early.sh sac_long_stack_s0 sac_long_stack_s1 ppo_long_stack_s2 ...
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO/../.venv/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
LOGS="$REPO/rlwp/logs/baselines_queue"
LOCK="$LOGS/git.lock"
COMPARE="Baselines/omx_comparison.md"
cd "$REPO"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }

spec() {  # task key -> rlwp config | object | model dir
    case "$1" in
        lift) echo "Lift_omx||Lift" ;; stack) echo "Stack_omx_rel||Stack" ;; nut) echo "NutAssembly_omx||NutAssembly" ;;
        pickplace) echo "PickPlace_omx|can|PickPlace/can" ;; door) echo "Door_omx||Door/without_latch" ;;
    esac
}
bdir() { case "$1" in ppo) echo "Baselines/PPO-vanilla" ;; sac) echo "Baselines/SAC-vanilla" ;; ppowp) echo "Baselines/PPO-waypoints" ;; esac; }
label() { case "$1" in ppo) echo "PPO (vanilla)" ;; sac) echo "SAC (vanilla)" ;; ppowp) echo "PPO-wp" ;; esac; }
table_of() { echo "$(bdir "$1")/models/OpenManipulatorX/$1_long_summary.md"; }

tables() {  # as run_baselines_queue.sh's tables() (that script can't be edited while it runs)
    "$PYTHON" omp_tools/results_json.py --out "$LOGS/results.json" --every 4 --compare-md "$COMPARE" > /dev/null 2>&1
    local m
    for m in sac ppo ppowp; do
        {
            echo "# $(label "$m") on the OM-X, trained until it learns"
            echo
            if [ "$m" = ppowp ]; then echo "Two waypoints per episode (the paper's PPO-wp), rlwp's environments, controller and waypoint bounds."
            else echo "Low-level actions every step (100 steps per episode), rlwp's environments."; fi
            echo "Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;"
            echo "a run stops at 50% or after 20000 episodes (or is stopped early: omp_tools/finish_early.sh). Budget / final"
            echo "evaluations: 100 episodes, seed 1000+s. Queue: omp_tools/run_baselines_queue.sh. Updated $(stamp)."
            echo
            "$PYTHON" omp_tools/ppowp_long_summary.py --name "${m}_long" --models "$(bdir "$m")/models/OpenManipulatorX" \
                --label "$(label "$m")" --threshold "50%" 2>/dev/null
        } > "$(table_of "$m")"
    done
}

finish() {  # finish <run>
    local run=$1 m t s cfg obj mdir
    m=${run%%_long_*}; t=${run#*_long_}; t=${t%_s*}; s=${run##*_s}
    IFS='|' read -r cfg obj mdir <<< "$(spec "$t")"
    local dir="$(bdir "$m")/models/OpenManipulatorX/$mdir/$run"
    [ "$m" = ppo ] || [ "$m" = sac ] || { echo "[$(stamp)] $run: only vanilla ppo / sac runs"; return 1; }
    pkill -f "run_num ${run} " ; sleep 3
    "$PYTHON" omp_tools/finish_eval.py --method "$m" --task "$cfg" --run "$run" --seed "$s" ${obj:+--object $obj} \
        > "$LOGS/${run}_finish.log" 2>&1 || { echo "[$(stamp)] $run: evaluation FAILED, see $LOGS/${run}_finish.log"; return 1; }
    local ev n
    ev=$(grep -h '^EVAL OpenManipulatorX' "$LOGS/${run}_finish.log" | sed -E 's/^EVAL [^:]*: //')
    n=$(grep -c '^Episode' "$LOGS/${run}_train.log")
    echo "[$(stamp)] $run stopped early after $n episodes; final eval: $ev"
    local paths=("$dir/data.pkl" "$dir/eval_data.pkl" "$dir/models")
    [ "$m" = ppo ] && [ -f "$dir/models_best" ] && paths+=("$dir/models_best")
    (
        flock 9
        tables
        local all=("$COMPARE" "$(table_of sac)" "$(table_of ppo)" "$(table_of ppowp)" "${paths[@]}")
        git add -- "${all[@]}" && git commit -q -m "$(label "$m") stopped early: $run after $n episodes, not learned; final eval $ev" \
            -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "${all[@]}" || exit 0
        BRANCH=$(git rev-parse --abbrev-ref HEAD)
        if GIT_TERMINAL_PROMPT=0 git push -q origin "$BRANCH" 2>/dev/null \
           || { GIT_TERMINAL_PROMPT=0 git pull --rebase --autostash -q origin "$BRANCH" && GIT_TERMINAL_PROMPT=0 git push -q origin "$BRANCH"; }; then
            echo "[$(stamp)] pushed $(git rev-parse --short HEAD): $run"
        else
            git rebase --abort 2>/dev/null; echo "[$(stamp)] PUSH FAILED (commit is local): $run"
        fi
    ) 9> "$LOCK"
}

for r in "$@"; do finish "$r" & done
wait
