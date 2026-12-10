# Diagnosis: why "Ours" differs from paper Table I (arXiv 2403.13281)

This is a read-only investigation of the gaps between our re-evaluation and the paper (see `REPRODUCTION_REPORT.md`):
- **No retraining.** No model or eval logic in the authors' code was changed.
- **`../_shipped_results/` was never opened.**
- **What was opened:** the in-tree "Ours" training logs (`rlwp/models/**/data.pkl`), code, and git metadata (commit lists, file names, blob hashes).
- **Historical weights:** some "Ours" weights were restored from git history and evaluated. Only `model_*` files were extracted; the result pickles stored next to them in history were not opened.
- **Generated content:** every table below is produced by `python diag/build_docs.py diag/DIAGNOSIS.template.md DIAGNOSIS.md` from `repro/analyze.py`, `diag/trainlog.py` and `diag/provenance.sh`.

Upstream commit evaluated: `0c1c732870a96c8dc8e9a041f7d336de38352be4`. Environment as in the report: Python 3.10.22, vendored robosuite 1.4.1, mujoco 2.3.7, torch 2.14.1 CPU, numpy 1.26.4, scipy 1.15.3.

## Summary

| # | Check | Finding | Conclusion |
|---|---|---|---|
| 1 | Train vs test code paths | Test mode differs from training in four ways: warm start, ensemble use, exploration noise, and which checkpoint gets saved (details below). The shipped config matches the paper's stated N = 10, SLSQP, 5 starts, T = 2 and H = 100. | Matches the paper's description. The train/test differences are facts from the code; whether they cause the gaps was **not tested**. |
| 2 | README command run directly vs our harness | Lift: 64.60 (README) vs 64.11 ± 1.40 over 8 harness seeds. Door-latch: 28.25 ± 11.32 over 5 README runs vs 28.04 ± 13.86 over 9 harness seeds. | **No harness bias detected.** "Ours" varies a lot from run to run on some tasks, so one 100-episode run is not a reliable estimate for those tasks. |
| 3 | In-tree training logs | Phase-2 training rollouts end well above our eval on 4 of 5 tasks. The PickPlace log is truncated (2 phase-2 episodes). | Table I is closer to end-of-training rollouts than to our eval on 4 of 5 tasks, but equals neither. **Inconclusive.** |
| 4 | Weight provenance | The shipped weights are complete and consistent with the config. None of their 120 files appears in the pre-cleanup history (0 of 1,900 blobs). The pre-cleanup `ours/models/*/test` weights, run through the *shipped* eval code, fall within 2 SE of the paper on Stack, NutAssembly, PickPlace (pooled over 3 objects) and Door-simple (seed 0). | **Strongest lead:** the shipped checkpoints may not be the ones behind Table I. Not proven: one candidate checkpoint, 3 seeds, high run-to-run spread. |
| 4b | PickPlace protocol | The authors' pre-cleanup `eval_rewards.py` pools milk, can and bread (n = 300) for PickPlace. Pooling our baseline CSVs that way turns PPO from 0.29 (z = −10.3) into 1.37 ± 0.11 against the paper's 1.37 ± 0.10. | Table I's PickPlace column is very likely pooled over three objects. Our bread-only comparison used the wrong protocol for that row. |
| 5 | Library drift (scipy) | Lift seed 0: scipy 1.10.1 gives 63.00 vs 62.97 with 1.15.3. | scipy version is **not** a meaningful factor (mujoco was already ruled out in the report). torch was not varied. |
| 6 | Internal consistency of Table I | Paper SE for "Ours"/Lift implies a per-episode std of 0.2; ours is about 8. The paper's Lift mean (68.83) exceeds every single Lift episode we observed (max 68.41). Paper SE for PPO-wp/Door-simple implies std 25.9 around mean 1.67; ours is 1.43. | These cells can't be reproduced from per-episode data like ours. No explanation offered. |

---

## Check 1: train mode vs `test=True` mode

**Files read:** `rlwp/main.py`, `rlwp/train.py`, `rlwp/method.py` (training), `rlwp/eval.py` (test), `rlwp/models.py`, `rlwp/memory.py`, `rlwp/cfg/config.yaml`, `rlwp/cfg/task/*.yaml`. Also the paper PDF shipped in the repo (`docs/static/resources/rl_waypoints.pdf`, Algorithm 1 and §IV–V), extracted with `pypdf`.

**How `main.py` dispatches:** `train=True` → `train(config)` → `method.Method`; `test=True` → `eval.evaluate(config)`, which uses its own `Method` class.

| Aspect | Training (`train.py` + `method.py`) | Test (`eval.py`) | Paper |
|---|---|---|---|
| Ensemble size | `n_models = 10` (hard-coded) | 10 loaded per waypoint (`model_{w}_{0..9}`) | N = 10 ✔ |
| Cost for earlier (frozen) waypoints | mean of the 10 frozen models | mean of 10 | Alg. 1 line 11: mean ✔ |
| Cost for the current waypoint | episodes `< ensemble_sampling_epoch`: **one random member** per episode (`reward_idx`; posterior sampling). After that: **mean of 10** | **mean of 10 always** (`reward_idx` is drawn but never used) | Alg. 1 line 14: sample. The paper doesn't say which is used at test time |
| Random exploration | episode `≤ exploration_epoch`: current waypoint drawn uniformly | none | — |
| Injected noise | `ensemble_sampling_epoch < ep < averaging_noise_epoch`: each of {gripper sign flip, pose + N(0, 0.05)} with probability 0.5 | none | — |
| Random model resets | 5 % per episode before `rand_reset_epoch` | none | — |
| Optimiser | SLSQP, `n_inits = 5` (hard-coded; the config's `n_inits: 5` is read but unused), `eps = 1e-6`, `maxiter = 1e6`, box ±`action_space` | identical | SLSQP with "multiple initial seeds" ✔ |
| Warm start (start 0 = `best_traj`; starts 1–4 = `best_traj` + N(0, 0.1)) | `best_traj` starts as uniform ±`action_space/2` and is **replaced by each new best training trajectory** (`set_init`) | `best_traj` is **drawn once** in `Method.__init__` and **never updated** (`set_init` is never called), so all 100 episodes share one random warm start | not described |
| Episode length | `wp_id × 50` (50 in phase 1, 100 in phase 2) | 100 | H = 100 ✔ |
| Which checkpoint is saved | `model_1_*`: on every new best and at the end of phase 1. `model_2_*`: **only on each new best `train_reward`**. The loop ends at `EPOCHS − 1`, so there is no end-of-phase save for waypoint 2 | loads `model_1_*`, `model_2_*` | "saved the learned models" |
| RNG seeding | none | none | not stated |
| Door-simple path | `self.env + 'without_latch/'` → `models/Doorwithout_latch/…` (the same bug as in eval) | fixed by us in `d546f31` | — |

**Does the shipped config match the paper?** Yes on every point the paper states: N = 10, SLSQP, 5 starts, T = 2 waypoints of 50 steps each, H = 100, and 100 eval episodes (`num_eval: 100`). Lift's `epoch_wp: 200` also matches the paper's "first 200 episodes" for Lift.

**Two code facts:**
1. As written, `train.py` would save Door-simple weights under `models/Doorwithout_latch/<run>/`, but the shipped weights sit in `models/Door/without_latch/test/`. So they weren't written there by this `train.py` unmodified.
2. In test mode, the run-level random warm start is shared by all 100 episodes. That is consistent with the large run-to-run spread in Check 2, but I did not test it as a cause; doing so would mean changing eval logic.

**Conclusion:** the shipped config matches the paper's stated hyperparameters. Test mode differs from training in four ways: deterministic ensemble mean, no exploration or noise, a random warm start that is never updated, and a best-so-far rather than final checkpoint. **None of these was tested as a cause** of the gaps.

## Check 2: the authors' README command, run directly

**Commands** (from `rlwp/`, `../../.venv`, default threads, **unseeded**, as in the README):

```
python main.py test=True run_name=test render=False task=Lift
python main.py test=True run_name=test render=False task=Door task.env.use_latch=True
# 4 more Door-latch runs, each on a byte-identical copy of the shipped weights so they could run in parallel:
python main.py test=True run_name=copy_rd{1..4} render=False task=Door task.env.use_latch=True
```

`num_eval` is 100 in the shipped config, and every run produced exactly 100 episodes. These runs are compared with harness runs (`repro/run_one.py`, seeded, single-threaded). Door-latch harness seeds 3–8 and the other tasks' seeds 3–7 were added for this check, each run on its own weight copy (`copy_hs<seed>`).

{{analyze:check2}}

All harness runs of "Ours" with the shipped weights:

{{analyze:seeds_all}}

**Conclusion:**
- **No harness bias.** README and harness run means overlap completely: the Door-latch means of means are 28.25 vs 28.04, and the Lift README run sits inside the harness range.
- **The first Door-latch README run (33.28) was not an outlier.** It falls within a wide run-to-run spread (harness 15.6–52.5, README 16.7–45.5).
- **Where the gap is consistent vs where it depends on the run:**
  - With 8 harness seeds, Lift, NutAssembly and Door-simple never reach the paper's value (0 of 8 each).
  - Stack (4 of 8), PickPlace-bread (2 of 8) and Door-latch (2 of 9) do reach it in some runs.
- For those three tasks, a single-run DIFFERS/MATCH verdict (as in the report's main table) is not a reliable indicator.

## Check 3: in-tree "Ours" training logs (`data.pkl`)

**What the log contains** (from `train.py`): `{'episode': [...], 'reward': [...]}`. Each entry is one training rollout's total shaped reward, `episode_reward`, summed over all steps of that episode:
- **Phase 1** (waypoint 1, 50-step episodes): episodes 1 … `epoch_wp − 1`.
- **Phase 2** (waypoint 2, 100-step episodes): the counter restarts at 0 (`i_episode % epoch_wp`) and runs to `epoch_wp − 1`.

Phase-2 rollouts include exploration and noise early on; from `averaging_noise_epoch` onward they use the ensemble mean with no injected noise, warm-started from the best training trajectory so far. Only phase 2 is comparable to a 100-step eval.

Command: `python diag/trainlog.py`

{{cmd:trainlog}}

**Observations:**
- **The PickPlace (bread) log is truncated.** It has 499 phase-1 and 2 phase-2 entries (expected 499 and 500). Its phase-1 *50-step* rollouts already average 98 at the end, above any 100-step eval mean we measured.
- **Which value Table I is closer to.** For the five complete logs, |Table I − end-of-training mean (last 50)| is smaller than |Table I − our eval mean| for Lift, NutAssembly, Door-simple and Door-latch. For Stack it's the other way round.
- **Table I equals neither:** training ends above the paper on Stack (85.0 vs 70.4) and Door-latch (63.2 vs 48.7).
- **Same weights, much lower eval:** on Stack, NutAssembly, Door-simple and Door-latch, end-of-training rollouts are well above our eval of the shipped weights. The train/test differences in Check 1 are candidate reasons; none was tested.

**Conclusion:** Table I is closer to end-of-training rollout performance than to our eval on 4 of 5 complete logs, but doesn't match training rollouts either. The paper says Table I comes from separate tests after training. **Inconclusive** on whether training-time numbers were used.

## Check 4: are the released "Ours" weights the ones the config and the paper expect?

Command: `bash diag/provenance.sh` (it compares only code and model-file blob hashes).

{{cmd:provenance}}

**Reading this:**
- **The shipped weights are complete and well-formed.** Every task has exactly `model_{1,2}_{0..9}`, input sizes match `wp·state_dim + |objects|`, and all 10 ensemble members differ from each other.
- **File modification times carry no information.** They are the clone time (2026-11-23).
- **All shipped "Ours" weights and logs were added in one commit,** `20f96df` (2024-03-19, "code cleanup for rlwp"). That commit deleted 5,727 files, including all earlier "Ours" runs (`ours/models/<task>/{t1..t5,test}`; the paper's Figure 2 is "averaged over five runs"), and also added `rlwp/eval.py` for the first time.
- **No shipped model file is byte-identical to any of the 1,900 pre-cleanup "Ours" model files.** A positive control (the SAC Lift baseline weights) is found, so the matching method works.
- **Before the cleanup,** the repo had `ours/oat_random_eval.py`, an earlier "Ours" eval script, and a top-level `eval_rewards.py` that computes mean and SE from `ours/models/<task>/<obj>/test/eval_reward.pkl`. In this investigation I read only their code.

**Follow-up test (evaluation only):**
- **What:** I extracted the 20 `model_*` files of each pre-cleanup `ours/models/<task>/test` folder (and PickPlace can and milk) into `rlwp/models/<task>/hist_test*` (gitignored). I ran them with the **shipped** `eval.py` through the same harness, seeds 0, 1 and 2.
- **Same weights under another name:** a second Door-latch folder, `ours/models/Door/with_latch_test`, turned out to be byte-identical to `Door_with_latch/test`, so it's the same checkpoint and adds nothing.
- **Caveat 1, training code:** the pre-cleanup weights may have been trained with pre-cleanup training code. The old eval script used a gripper phase starting at step 35 for every task, while the shipped one uses 40 for Lift and Door. I did not run the old eval script: the weights are CUDA-saved, and it calls `torch.load` without `map_location`, so it fails on CPU unless the authors' code is changed.

Seed 0, shipped vs pre-cleanup weights:

{{analyze:hist}}

Seeds 0–2:

{{analyze:hist_seeds}}

**Conclusion:**
- **Where the pre-cleanup weights match the paper:** with the shipped eval code, seed 0 falls within 2 combined SE of the paper on Stack, NutAssembly, PickPlace (pooled over three objects) and Door-simple. The shipped weights do so only on Stack.
- **NutAssembly and Door-simple** separate clearly across 3 seeds:
  - NutAssembly: pre-cleanup 176–223 vs shipped 98–142 (82–142 over 8 seeds).
  - Door-simple: pre-cleanup 50–68 vs shipped 32–38 (31–38 over 8 seeds).
- **Lift:** the pre-cleanup weights come closer (67.9 / 67.7 / 61.2), but no run reaches 68.83.
- **Door-latch and PickPlace** are dominated by run-to-run spread for both weight sets.
- **What this supports, and what it doesn't.** The data **support** that the shipped `rlwp/models/*/test` checkpoints are not the ones that produced Table I's "Ours" column. They **do not prove** it: I tested one candidate checkpoint per task, the paper doesn't name its checkpoint or seed, and spread between runs is large.

### Check 4b: PickPlace pooling protocol

The pre-cleanup `eval_rewards.py` (code only) sets `folders = ['milk/test', 'can/test', 'bread/test']`. It concatenates the three 100-episode reward lists for each method and prints `np.mean` and `np.std(...)/np.sqrt(300)`, i.e. ddof = 0 over 300 episodes. Applying the same protocol to our own CSVs:

{{analyze:pooled}}

**Conclusion:**
- **Pooling changes which baselines agree with the paper.** Bread-only, 2 of 4 baselines are within 2 SE (SAC, PPO-wp). Pooled, 3 of 4 are (SAC, PPO, SAC-wp). PPO moves most clearly: 0.29 → 1.37 ± 0.11 against the paper's 1.37 ± 0.10. PPO-wp moves the other way, from z = +1.0 to +2.5.
- **With pre-cleanup weights,** pooled "Ours" PickPlace is 87.38 ± 2.83 against the paper's 89.24 ± 2.87 at seed 0. Seeds 1 and 2 are lower (see Check 4).
- **So Table I's PickPlace row is very likely a three-object pool,** and the bread-only cells in our main table were compared against the wrong protocol.

## Check 5: library drift

**What the authors' code likely targeted, from repo evidence only:**
- Python 3.10 (shipped `cpython-310.pyc` files).
- robosuite 1.4.1 (vendored).
- `gym` (not gymnasium) in the "Ours" code.
- `hydra.main(version_base="1.2")`, which needs hydra-core ≥ 1.2.
- The CUDA-saved weights imply a GPU torch build.
- The "Ours" code and training logs date from 2024-03-09 to 2024-03-19 (commit dates and TensorBoard event-file timestamps).
- **No pinned versions anywhere:** no requirements, environment or setup file exists in any commit, outside the vendored robosuite.

**Test:**
- **Setup:** `../.venv-scipy110` is identical to `../.venv` except for `scipy==1.10.1`; `pip freeze` differs in that one line only.
- **Run:** "Ours" Lift, seed 0, same harness (`PY=../.venv-scipy110/bin/python SEED=0 repro/cell.sh results_scipy110 Ours:Lift`).

{{analyze:scipy}}

**Conclusion:**
- **scipy:** the version changes individual episodes slightly (SLSQP numerics), but not the mean. It is not a meaningful factor.
- **mujoco:** 2.3.7 vs 3.3.7 was already ruled out in the report (§8).
- **Not tested:** torch (only 2.14.1 CPU) and numpy (only 1.26.4) were not varied.

## Check 6: internal oddities in Table I

The paper's SE × √100 gives the per-episode standard deviation it implies. That is compared below with our per-episode std (seed 0, shipped weights; for PickPlace, bread only):

{{analyze:spread}}

**Observations, without interpretation:**
- **"Ours"/Lift.**
  - The paper's SE of 0.02 implies a per-episode std of 0.2. Our per-episode std is 7.9–12.8 with the shipped weights (8 seeds) and 1.41 / 4.93 / 13.01 with the pre-cleanup weights (seeds 0 / 1 / 2).
  - The paper's mean, 68.83, is **above every Lift episode we observed**: maxima are 68.36–68.38 across 800 shipped-weight eval episodes, 68.40–68.41 across 300 pre-cleanup-weight episodes, and 68.37 over all 200 phase-2 training rollouts in the log.
  - In this environment build, a 100-episode mean of 68.83 looks unreachable.
- **PPO-wp/Door-simple.** The paper's 1.67 ± 2.59 implies a per-episode std of 25.9 around a mean of 1.67. Ours is 0.50 ± 0.14 (std 1.43, max 10.62).
- **Elsewhere,** our per-episode std is within 0.5–2× of the paper-implied value in 16 of the 22 baseline cells with a nonzero paper SE. The other six are SAC-wp/Door-latch (0.01×), PPO-wp/Door-simple (0.06×), PPO-wp/Lift (0.27×), PPO/PickPlace (0.31×; the paper value is a three-object pool, see Check 4b), SAC-wp/PickPlace (2.46×) and SAC-wp/Lift (3.99×).
- **SE formula.** The paper's SE follows `np.std(...)/sqrt(n)`, i.e. ddof = 0 (per `eval_rewards.py`). We use ddof = 1, which differs by a factor of √(99/100) ≈ 0.995 and is negligible.

## What I could not determine

- **Which checkpoints and seeds produced Table I.** The paper names neither, and the history holds five runs plus `test` per task.
- **Whether the pre-cleanup weights were trained with the pre-cleanup or the cleaned-up training code,** and whether the old eval script (different gripper timing on Lift and Door) was used for Table I.
- **Whether Table I's "Ours" values came from a single evaluation run or a selected one.** Run-to-run spread is large on Stack, PickPlace and Door-latch.
- **How the paper's Lift value (68.83 ± 0.02) arose,** given that no episode in our data exceeds 68.40.
- **Whether the train/test differences in Check 1** (frozen random warm start, best-so-far checkpoint) explain the gap between training rollouts and eval. Testing that would mean changing eval logic.
- **torch or GPU numerics.** Only CPU torch 2.14.1 was used.

## Files

- `diag/trainlog.py`, `diag/provenance.sh`, `diag/build_docs.py`, `diag/run_batch.sh` (with its job lists `diag/batch_jobs*.txt`), `repro/analyze.py` (sections `check2`, `seeds_all`, `hist`, `hist_seeds`, `pooled`, `scipy`, `spread`).
- `diag/readme_*_eval_data.pkl` and `diag/readme_*.log`: our own README-command runs.
- `results_seed{3..8}/`: extra shipped-weight seeds.
- `results_hist_test/`, `results_hist_test_seed{1,2}/`: pre-cleanup `test` weights.
- `results_hist_wlt/`: the duplicate Door-latch folder.
- `results_scipy110/`: scipy 1.10.1 run.
- Weights restored from history and the per-run copies live in gitignored `rlwp/models/**/{hist_test*,hist_wlt,copy_*}/`. Restore them with `git show 20f96df^:ours/models/<task>/test/model_<w>_<i>`.
