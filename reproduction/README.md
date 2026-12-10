# Table I reproduction (original Franka Panda setup)

This folder is a reproduction of Table I of the paper (arXiv 2403.13281) on the paper's original
simulated Franka Panda setup, using the authors' released weights (no retraining).
The work was done on branch `repro-eval` of github.com/Jaitrika/rl-waypoints, and these files are copied from there.

It is separate from the OM-X lab-arm port on this branch and does not use or test any OM-X code.
The scripts in `repro/` were written for the authors' original repo layout and the vendored robosuite
from that branch, so run them from a `repro-eval` checkout, not from here.

Results and verdicts (MATCH / DIFFERS / NOT REPRODUCED) are in REPRODUCTION_REPORT.md; DIAGNOSIS.md looks into
why the "Ours" numbers differ. The CSVs are in `results/` (main run), `results_seed1/` and `results_seed2/` (repeat seeds)
and `results_mj337/` (MuJoCo 3.3.7 comparison).

## Notes

- `ISSUE_DRAFT.md` and the `diag/` scripts mentioned in the report are not included here; they are on branch
  `repro-eval` of github.com/Jaitrika/rl-waypoints. `../_shipped_results/` (the authors' shipped eval results, never opened)
  was deliberately kept outside the repo, so it is not on any branch.
- Apart from this README, the files in this folder are unchanged copies from `repro-eval`.
