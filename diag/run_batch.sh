#!/bin/bash
# Diagnostic batch (check 2 follow-up + checkpoint-provenance checks). All runs use the shipped eval code unmodified.
cd "$(dirname "$0")/.."
D=diag
jobs=()
# (a) authors' README command, unseeded, default threads, Door-latch, 4 runs on byte-identical copies of the shipped weights
for r in 1 2 3 4; do
  jobs+=("cd rlwp && ../../.venv/bin/python main.py test=True run_name=copy_rd$r render=False task=Door task.env.use_latch=True hydra.run.dir=../repro/hydra_out/rd$r > ../$D/readme_Door-latch_rd$r.log 2>&1 && cp models/Door/with_latch/copy_rd$r/eval_data.pkl ../$D/readme_Door-latch_rd${r}_eval_data.pkl && echo DONE readme rd$r || echo FAILED readme rd$r")
done
# (b) harness, shipped weights (copies), Door-latch, seeds 3..8
for s in 3 4 5 6 7 8; do
  jobs+=("OURS_RUN_NAME=copy_hs$s SEED=$s repro/cell.sh results_seed$s Ours:Door-latch")
done
# (c) pre-cleanup ours/models/*/test weights, seeds 1 and 2
for s in 1 2; do for t in Lift Stack NutAssembly PickPlace PickPlace-can PickPlace-milk Door-simple Door-latch; do
  jobs+=("OURS_RUN_NAME=hist_test_s$s SEED=$s repro/cell.sh results_hist_test_seed$s Ours:$t")
done; done
# (d) second Door-latch candidate: pre-cleanup ours/models/Door/with_latch_test, seed 0
jobs+=("OURS_RUN_NAME=hist_wlt SEED=0 repro/cell.sh results_hist_wlt Ours:Door-latch")
printf '%s\n' "${jobs[@]}" > $D/batch_jobs.txt
