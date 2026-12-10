# Reproduction report: Table I of "Waypoint-Based RL for Robot Manipulation Tasks" (arXiv 2403.13281)

This report covers evaluation only. I re-ran the authors' released pretrained weights with their eval scripts and retrained nothing. Every number under "ours" comes from runs made for this report. The shipped evaluation-result files were moved out of the tree before any run and were never opened.

## 1. Source and environment

| Item | Value |
|---|---|
| Repo | https://github.com/VT-Collab/rl-waypoints |
| Upstream commit evaluated | `0c1c732870a96c8dc8e9a041f7d336de38352be4` |
| Working branch | `repro-eval` (commits listed in §3) |
| Machine | macOS 26.7.3, Apple Silicon (arm64), CPU only (`torch.cuda.is_available() == False`) |
| Python | 3.10.22 (conda-provided interpreter, then `python -m venv`) |
| robosuite | 1.4.1, **the copy vendored in the repo** (`./robosuite`, installed with `pip install -e --no-deps`) |
| mujoco | 2.3.7 (primary); 3.3.7 (stretch run only) |
| torch | 2.14.1 (CPU) |
| numpy / scipy | 1.26.4 / 1.15.3 |
| gym / gymnasium | 0.26.2 / 1.4.0 |
| hydra-core / omegaconf | 1.3.8 / 2.3.1 |
| numba | 0.68.1 |
| Full pip freeze | `repro/requirements-mj237.lock`, `repro/requirements-mj337.lock` (the two differ only in mujoco and its new dependencies etils, importlib_resources, zipp) |

**Version choice.** The repo pins no versions: there is no requirements file, and the README lists none. The shipped `__pycache__/*.cpython-310.pyc` files point to Python 3.10. Following the task rules, I used Python 3.10, robosuite 1.4.1 and mujoco 2.3.x (2.3.7).

**Vendored robosuite.** The repo ships a modified robosuite 1.4.1. For example, `Lift.__init__` accepts `single_object_mode`, `object_type` and `use_latch`, which the eval scripts pass to every environment. PickPlace's staged reward also differs from upstream (see §6). I therefore used the vendored copy, not robosuite from PyPI. The run logs confirm robosuite was imported from `rlwp-clean/robosuite/robosuite/`.

**Settings.** `render=False`, no offscreen renderer. Torch, OpenMP and BLAS ran single-threaded (`OMP_NUM_THREADS=1` and related variables).

## 2. Shipped files and how they were handled

`git ls-files | grep -E '\.(pkl|pt|pth|npy)$'` lists 72 files. **None of them is a weight file.** The weights ship without an extension: `Baselines/*/models/**/models` for the baselines (32 files) and `rlwp/models/**/model_{1,2}_{0..9}` for "Ours" (120 files).

| Shipped `.pkl` | What writes it | Action |
|---|---|---|
| `Baselines/{SAC,SAC-waypoints}/models/**/eval_reward.pkl` (16) | `eval*.py` (per-episode eval rewards) | **Moved** to `../_shipped_results/` |
| `Baselines/{PPO,PPO-waypoints}/models/**/eval_rewards.pkl` (16) | `eval*.py` | **Moved** |
| `rlwp/models/Stack/test/eval_data.pkl` (1) | `rlwp/eval.py` | **Moved** |
| `rlwp/models/Lift/test/train_data.pkl` (1) | Not written by any script in the repo, so its contents can't be confirmed without opening it | **Moved** as a precaution and never opened |
| `**/data.pkl` (38) | `main*.py` / `train.py` (training logs) | Kept (not used for evaluation) |

That is 34 files moved in commit `281f274`. Each eval run deletes any existing result pickle before it starts, and `.gitignore` excludes the pickles our own runs write, so they can't be mistaken for shipped ones.

## 3. Changes to the code (one commit each)

Requested fixes:

| Commit | Change |
|---|---|
| `8a4c0c9` | `torch.load(..., map_location=self.device)` in `Baselines/SAC-vanilla/sac.py`, `Baselines/SAC-waypoints/sac.py` and `rlwp/eval.py`. PPO's `load()` already passed `map_location`, so it was left alone. `rlwp/method.py` (training path) was not touched. |
| `d546f31` | `rlwp/eval.py`: `self.env + 'without_latch/'` → `self.env + '/without_latch/'` (the old path resolved to `Doorwithout_latch/…`). |
| `ed6cd24` | `rlwp/eval.py`: `range(1, EPOCHS)` → `range(1, EPOCHS+1)`, so exactly 100 episodes run (previously 99). |

The baseline eval scripts needed no off-by-one fix: they loop over `itertools.count(1)` and exit at `i_episode == num_eval`, which is exactly 100 episodes. The harness checks that every CSV has exactly 100 rows.

Supporting files I added, which change no model or eval logic: `751e459`, `177d468` and `19eafa6` add `repro/run_one.py`, `repro/cell.sh`, `repro/sweep.sh`, `repro/analyze.py`, lockfiles and the result CSVs. `run_one.py` does the following:
- seeds `random`, `numpy.random` and `torch`;
- runs the authors' script unchanged through `runpy`, using the arguments from that method's `run.sh` or README;
- reads the pickle that script writes and saves it as `results/<method>_<task>.csv`.

## 4. Evaluation protocol

- **Seed:** 0 for the primary results. Seeding happens once, before the environment is built (robosuite placement samplers and the "Ours" optimiser use the global numpy RNG). Re-running SAC on Lift with seed 0 gave a byte-identical CSV.
- **Episodes:** 100 per cell. Each CSV holds per-episode returns (the sum of shaped rewards over the episode), exactly as the authors' scripts compute them.

Each method's command line follows the authors' `run.sh` or README:

| Method | Script | Args (beyond `--env/--num_eval 100/--run_num`) | Steps per episode |
|---|---|---|---|
| SAC | `Baselines/SAC-vanilla/eval.py` / `eval_door.py` | none (`run.sh`) | 100 |
| PPO | `Baselines/PPO-vanilla/eval.py` / `eval_door.py` | `--num_wp 2` (the eval lines in `run.sh`) | 100 |
| SAC-wp | `Baselines/SAC-waypoints/eval.py` / `eval_door.py` | none (`run.sh`), so the script default `num_wp=3` applies | 150 |
| PPO-wp | `Baselines/PPO-waypoints/eval.py` / `eval_door.py` | `--num_wp 2` (`run.sh`) | 100 |
| Ours | `rlwp/main.py test=True run_name=test render=False task=<T>` (README) | Door: `task.env.use_latch={False,True}`; PickPlace: `object=bread` | 100 |

- **Door-simple / Door-latch:** `use_latch` False or True. Baseline `run_num` is `without_latch_test` or `with_latch_test`; "Ours" loads `models/Door/{without,with}_latch/test`.
- **PickPlace:** "Ours" ships weights only for **bread**, so the Table I PickPlace cell uses bread for all five methods. The paper's PickPlace column may have been computed differently, for example averaged over objects; I did not test this. The baselines also ship can and milk weights, and those results are listed separately in §7.
- **Statistics:** mean, and SE = std(ddof=1)/√100.
- **Status rule:** MATCH if |ours − paper| ≤ 2·√(SE_ours² + SE_paper²), i.e. within about 2 combined SE; otherwise DIFFERS. *z* = (ours − paper)/√(SE_ours² + SE_paper²).

## 5. Results: paper Table I vs this reproduction (seed 0, mujoco 2.3.7)

| Task | Method | Paper (mean ± SE) | Ours (mean ± SE) | z | Status |
|---|---|---|---|---|---|
| Lift | SAC | 44.31 ± 2.06 | 53.52 ± 2.38 | +2.9 | DIFFERS |
| Lift | PPO | 17.58 ± 0.34 | 16.91 ± 0.45 | −1.2 | MATCH |
| Lift | SAC-wp | 0.46 ± 0.02 | 1.08 ± 0.08 | +7.5 | DIFFERS |
| Lift | PPO-wp | 0.22 ± 0.06 | 0.14 ± 0.02 | −1.3 | MATCH |
| Lift | Ours | 68.83 ± 0.02 | 62.97 ± 0.81 | −7.3 | DIFFERS |
| Stack | SAC | 12.20 ± 0.42 | 12.85 ± 0.48 | +1.0 | MATCH |
| Stack | PPO | 3.04 ± 0.19 | 3.00 ± 0.18 | −0.1 | MATCH |
| Stack | SAC-wp | 0.01 ± 0.00 | 0.011 ± 0.0003 | +4.4 | MATCH (rounding) |
| Stack | PPO-wp | 0.86 ± 0.09 | 0.72 ± 0.10 | −1.1 | MATCH |
| Stack | Ours | 70.37 ± 3.56 | 72.38 ± 2.62 | +0.5 | MATCH (seed 0 only, see §6) |
| NutAssembly | SAC | 9.51 ± 0.14 | 9.42 ± 0.15 | −0.5 | MATCH |
| NutAssembly | PPO | 8.54 ± 0.33 | 8.91 ± 0.36 | +0.8 | MATCH |
| NutAssembly | SAC-wp | 0.10 ± 0.01 | 0.11 ± 0.02 | +0.5 | MATCH |
| NutAssembly | PPO-wp | 0.74 ± 0.09 | 0.88 ± 0.13 | +0.9 | MATCH |
| NutAssembly | Ours | 190.14 ± 11.70 | 100.23 ± 7.03 | −6.6 | DIFFERS |
| PickPlace (bread) | SAC | 6.69 ± 0.24 | 6.63 ± 0.39 | −0.1 | MATCH |
| PickPlace (bread) | PPO | 1.37 ± 0.10 | 0.29 ± 0.03 | −10.3 | DIFFERS |
| PickPlace (bread) | SAC-wp | 1.11 ± 0.17 | −1.72 ± 0.42 | −6.3 | DIFFERS |
| PickPlace (bread) | PPO-wp | 0.24 ± 0.05 | 0.31 ± 0.05 | +1.0 | MATCH |
| PickPlace (bread) | Ours | 89.24 ± 2.87 | 63.16 ± 4.41 | −5.0 | DIFFERS |
| Door-simple | SAC | 9.78 ± 0.23 | 9.43 ± 0.27 | −1.0 | MATCH |
| Door-simple | PPO | 4.58 ± 0.20 | 4.66 ± 0.18 | +0.3 | MATCH |
| Door-simple | SAC-wp | 0.01 ± 0 | 0.007 ± 0.003 | −0.8 | MATCH |
| Door-simple | PPO-wp | 1.67 ± 2.59 | 0.50 ± 0.14 | −0.5 | MATCH |
| Door-simple | Ours | 63.01 ± 2.19 | 31.72 ± 3.18 | −8.1 | DIFFERS |
| Door-latch | SAC | 15.89 ± 0.17 | 15.75 ± 0.20 | −0.5 | MATCH |
| Door-latch | PPO | 6.64 ± 0.26 | 7.47 ± 0.28 | +2.2 | DIFFERS |
| Door-latch | SAC-wp | 0.14 ± 0.01 | 0.14 ± 0.00 | +0.5 | MATCH |
| Door-latch | PPO-wp | 0.29 ± 0.03 | 0.24 ± 0.03 | −1.2 | MATCH |
| Door-latch | Ours | 48.70 ± 2.58 | 19.20 ± 1.23 | −10.3 | DIFFERS |

No cell is NOT REPRODUCED. Every method has weights for every task and a working eval path, given the bread-only PickPlace choice above.

**Totals:** 19 MATCH, 1 MATCH (rounding) and 10 DIFFERS. In the first version of this report SAC-wp/Stack was labelled DIFFERS, giving 19 MATCH and 11 DIFFERS.
- **Baselines:** 18 of 24 MATCH and 1 MATCH (rounding), SAC-wp/Stack. Of the six cells first labelled DIFFERS, two are only just outside the threshold: SAC on Lift (z = +2.9) and PPO on Door-latch (+2.2). A third, SAC-wp on Stack (+4.4), is a rounding artefact at the 0.01 scale and is now labelled MATCH (rounding) (see the note below). The other three are clear differences: SAC-wp on Lift (+7.5), PPO on PickPlace (−10.3) and SAC-wp on PickPlace (−6.3).
- **Ours:** 1 of 6 MATCH (Stack). The other five are below the paper's mean by 8.5 % (Lift), 29 % (PickPlace), 47 % (NutAssembly), 50 % (Door-simple) and 61 % (Door-latch), with z from −5.0 to −10.3.

**Note on SAC-wp/Stack.** The paper reports 0.01 ± 0.0 (rounded). Ours is 0.0113 ± 0.0003. The DIFFERS label comes from treating the paper's SE as exactly 0 and its mean as exactly 0.01; at the paper's two-decimal precision the values agree. I first kept the mechanical label. It is now labelled **MATCH (rounding)** by a rule in `repro/analyze.py`: a cell that fails the 2-SE test only because the paper prints SE = 0, and whose mean rounded to 2 decimals equals the paper's, gets that label. No other cell qualifies.

## 6. Observations on the differences (only what I checked)

1. **"Ours" depends heavily on the seed.** I re-ran "Ours" on all six tasks with seeds 1 and 2 (mujoco 2.3.7, same harness):

   | Task | Paper (mean ± SE) | seed 0 | seed 1 | seed 2 | Seeds 0–2: mean ± SD across seeds | Range of means |
   |---|---|---|---|---|---|---|
   | Lift | 68.83 ± 0.02 | 62.97 ± 0.81 | 65.77 ± 0.98 | 65.30 ± 1.00 | 64.68 ± 1.50 | 62.97–65.77 |
   | Stack | 70.37 ± 3.56 | 72.38 ± 2.62 | 65.09 ± 2.66 | 58.11 ± 2.62 | 65.19 ± 7.14 | 58.11–72.38 |
   | NutAssembly | 190.14 ± 11.70 | 100.23 ± 7.03 | 142.39 ± 8.92 | 97.57 ± 8.39 | 113.40 ± 25.15 | 97.57–142.39 |
   | PickPlace | 89.24 ± 2.87 | 63.16 ± 4.41 | 67.84 ± 5.33 | 21.57 ± 3.98 | 50.86 ± 25.47 | 21.57–67.84 |
   | Door-simple | 63.01 ± 2.19 | 31.72 ± 3.18 | 38.16 ± 3.44 | 34.97 ± 3.15 | 34.95 ± 3.22 | 31.72–38.16 |
   | Door-latch | 48.70 ± 2.58 | 19.20 ± 1.23 | 15.62 ± 1.54 | 23.56 ± 1.01 | 19.46 ± 3.98 | 15.62–23.56 |

   The "Seeds 0–2" column is the mean of the three seed means ± their standard deviation (ddof = 1), generated by `python repro/analyze.py seeds`. PickPlace is bread only.

   - On Stack, PickPlace and NutAssembly, the means of different seeds differ by far more than the within-run SE. A 100-episode SE therefore understates the run-to-run uncertainty for "Ours", and a single-seed MATCH/DIFFERS verdict for "Ours" should be read with that in mind.
   - Stack's MATCH holds for seed 0. Seed 1 would also pass (z = −1.2) but seed 2 would not (z = −2.8).
   - For Lift, NutAssembly, PickPlace, Door-simple and Door-latch, **all three seeds' means fall below the paper's mean.** The seed variation I measured does not close those gaps.
   - The seed affects both the initial object placements and the random restarts of the "Ours" trajectory optimiser. I did not separate those two effects.
   - *Update (see §9 and `DIAGNOSIS.md`, Check 2):* with 8–9 seeds the spread is wider than seeds 0–2 suggested. Door-latch run means span 15.6–52.5 (2 of 9 within 2 SE of the paper), PickPlace-bread 21.6–95.0 (2 of 8) and Stack 53.6–72.4 (4 of 8). Lift, NutAssembly and Door-simple stay below the paper in all 8 seeds.

2. **Per-episode returns for "Ours" are bimodal.** On PickPlace (seed 0) the quartiles are 1.3 / 30.4 / 40.2 / 117.0 / 125.1. On Door-simple (seed 0) they are 0.1 / 0.4 / 14.8 / 69.0 / 74.1. Episodes tend to land either in a high band, consistent with task completion, or a low one, so the mean mostly reflects the share of high-band episodes. I did not measure task success directly.

3. **The physics version does not explain the gaps.** See §8: under mujoco 3.3.7 every "Ours" mean is within 0.4 combined SE of its mujoco 2.3.7 value.

4. **Negative returns on PickPlace are an environment property.** The vendored `robosuite/environments/manipulation/pick_place.py` adds the staged reward with the largest *absolute* value (`staged_rewards[argmax(abs(...))]`). It also subtracts 0.1 from the reaching term when the object is rotated away from its home orientation. Returns can therefore be negative, as with SAC-wp on bread (−1.72). I did not test whether the paper's numbers were produced with this version of the reward.

5. **Not tested:** whether the paper used different seeds, more or fewer episodes, other robosuite or mujoco builds, GPU numerics, a different PickPlace object protocol, or different checkpoints from those shipped. I make no claim about which of these, if any, accounts for the "Ours" gaps. *Update: the PickPlace protocol, seeds and checkpoint provenance were examined afterwards; see §9 and `DIAGNOSIS.md`.*

## 7. Supplementary: baselines on other PickPlace objects (seed 0, not in Table I comparison)

| Method | bread | can | milk |
|---|---|---|---|
| SAC | 6.63 ± 0.39 | 8.26 ± 0.37 | 4.66 ± 0.30 |
| PPO | 0.29 ± 0.03 | 2.87 ± 0.22 | 0.95 ± 0.15 |
| SAC-wp | −1.72 ± 0.42 | 0.63 ± 0.07 | 1.13 ± 2.83 |
| PPO-wp | 0.31 ± 0.05 | 0.14 ± 0.01 | 0.75 ± 0.10 |

These are reported for context only. "Ours" ships no can or milk weights, so this table can't be completed for all methods.

## 8. Stretch: "Ours" under mujoco 3.3.7 vs 2.3.7 (seed 0)

This used the same venv contents with only `mujoco==3.3.7` swapped in, the same vendored robosuite and the same seed.

| Task | Paper | mujoco 2.3.7 | mujoco 3.3.7 | Δ (3.3.7 − 2.3.7) | Δ / combined SE |
|---|---|---|---|---|---|
| Lift | 68.83 ± 0.02 | 62.97 ± 0.81 | 63.03 ± 0.80 | +0.06 | +0.1 |
| Stack | 70.37 ± 3.56 | 72.38 ± 2.62 | 72.24 ± 2.64 | −0.14 | −0.0 |
| NutAssembly | 190.14 ± 11.70 | 100.23 ± 7.03 | 102.00 ± 7.35 | +1.77 | +0.2 |
| PickPlace (bread) | 89.24 ± 2.87 | 63.16 ± 4.41 | 64.49 ± 4.35 | +1.34 | +0.2 |
| Door-simple | 63.01 ± 2.19 | 31.72 ± 3.18 | 29.85 ± 3.21 | −1.87 | −0.4 |
| Door-latch | 48.70 ± 2.58 | 19.20 ± 1.23 | 19.27 ± 1.24 | +0.07 | +0.0 |

The per-episode values differ slightly between the two versions, so the physics does change. But no task's mean moves by more than 0.4 combined SE, and every "Ours" gap to the paper from §5 remains. Within this setup, the physics version does not account for the differences.

## 9. Diagnostics (summary of `DIAGNOSIS.md`)

`DIAGNOSIS.md` is a read-only follow-up investigation. No retraining, no change to the authors' model or eval code, and `../_shipped_results/` stayed unopened. Each check below is described in full there, with its commands and generated tables.

1. **Train vs test code paths.**
   - The shipped config matches the paper's stated settings: N = 10, SLSQP with 5 starts, T = 2, H = 100, 100 eval episodes.
   - Test mode differs from training in four ways:
     - it always uses the ensemble mean;
     - it adds no exploration or noise;
     - its random warm start is drawn once per run and shared by all 100 episodes;
     - the waypoint-2 checkpoint is the one saved at the last best training episode, not the final one.
   - These differences were **not tested** as causes.
2. **The authors' README command, run directly, vs our harness.**
   - Run means agree: Lift 64.60 vs 64.11 ± 1.40 over 8 seeds; Door-latch 28.25 ± 11.32 over 5 README runs vs 28.04 ± 13.86 over 9 harness seeds.
   - **No harness bias was found.** Run-to-run spread for "Ours" is large on some tasks.
3. **In-tree training logs.**
   - Each entry is a training rollout's total reward. End-of-training rollouts are well above our eval of the same weights on Stack, NutAssembly, Door-simple and Door-latch.
   - Table I is closer to end-of-training rollouts than to our eval on 4 of the 5 complete logs, but equals neither. **Inconclusive.**
   - The PickPlace log is truncated after 2 waypoint-2 episodes.
4. **Weight provenance.**
   - The shipped weights are complete and consistent with the config. They first appear in the 2024-03-19 cleanup commit, and none of their 120 files matches any of the 1,900 earlier "Ours" model files in the repo's history.
   - I evaluated the pre-cleanup `ours/models/<task>/test` weights with the **shipped** eval code. At seed 0 they fall within 2 combined SE of the paper on Stack, NutAssembly, PickPlace (pooled) and Door-simple.
   - Across seeds 0–2 they separate clearly from the shipped weights on NutAssembly (176–223 vs 98–142) and Door-simple (50–68 vs 32–38). Lift is closer but not matched; Door-latch and PickPlace are dominated by run-to-run spread.
   - This suggests the shipped checkpoints may not be the ones behind Table I's "Ours" column. **It is not proven:** one candidate per task, 3 seeds, and the paper names no checkpoint.
5. **PickPlace protocol.**
   - The authors' pre-cleanup `eval_rewards.py` pools milk, can and bread (n = 300) for PickPlace.
   - Pooling our baseline CSVs the same way brings PPO from 0.29 to 1.37 ± 0.11 (paper 1.37 ± 0.10). 3 of 4 baselines then agree, against 2 of 4 bread-only.
   - Table I's PickPlace row is very likely a three-object pool.
6. **Library drift.** scipy 1.10.1 vs 1.15.3 moves "Ours"/Lift by +0.03, and mujoco 3.3.7 vs 2.3.7 was already ruled out (§8). Neither explains the gaps. torch was not varied.
7. **Table I internal consistency.** These cells can't be reproduced from per-episode data like ours; no explanation is offered:
   - **"Ours"/Lift:** the paper's SE of 0.02 implies a per-episode std of 0.2, against 7.9–12.8 in our runs, and its mean of 68.83 is above every Lift episode we observed (max 68.41).
   - **PPO-wp/Door-simple:** the paper's SE implies a per-episode std of 25.9, against our 1.43.

**Could not be determined:**
- which checkpoints and seeds produced Table I;
- whether the pre-cleanup weights were trained or evaluated with the pre-cleanup code (the old eval script uses different gripper timing on Lift and Door, and could not run on CPU without changing it);
- whether Table I's "Ours" values come from one evaluation run or several;
- how the Lift value of 68.83 ± 0.02 arose;
- whether the train/test code differences explain the gap between training rollouts and eval.

## 10. Conclusions

- **The baselines reproduce.**
  - With the shipped weights and the authors' eval scripts, 18 of 24 baseline cells MATCH and 1 is MATCH (rounding).
  - Of the 5 remaining DIFFERS cells, PPO and SAC-wp on PickPlace match once PickPlace is pooled over three objects, as the authors' own statistics script does (§9, item 5). PPO-wp on PickPlace goes the other way: it matched bread-only and differs once pooled.
  - Under that protocol, the baseline cells still outside 2 SE are SAC/Lift (z = +2.9), SAC-wp/Lift (+7.5), PPO/Door-latch (+2.2) and PPO-wp/PickPlace-pooled (+2.5).
- **The absolute "Ours" values do not reproduce with the shipped weights.** Paper vs ours at seed 0, and seeds 0–2 as mean ± SD across seeds:

  | Task | Paper | Seed 0 | Seeds 0–2 | Seeds that reach the paper |
  |---|---|---|---|---|
  | Lift | 68.83 | 62.97 | 64.68 ± 1.50 | none of 8 |
  | Stack | 70.37 | 72.38 | 65.19 ± 7.14 | 4 of 8 |
  | NutAssembly | 190.14 | 100.23 | 113.40 ± 25.15 | none of 8 |
  | PickPlace (bread) | 89.24 | 63.16 | 50.86 ± 25.47 | 2 of 8 |
  | Door-simple | 63.01 | 31.72 | 34.95 ± 3.22 | none of 8 |
  | Door-latch | 48.70 | 19.20 | 19.46 ± 3.98 | 2 of 9 |

  - The paper's PickPlace value is very likely a three-object pool, which can't be formed from the shipped weights because "Ours" ships only bread.
  - Stack is the one task where the shipped weights come close to the paper.
- **The ordering "Ours > baselines"** holds on Lift, Stack, NutAssembly, PickPlace and Door-simple in every seed run. On Door-latch it is **not clear**: seed 1 gives "Ours" 15.62, below SAC's 15.75, while "Ours" beats SAC in 8 of the 9 seeds run (§9; SAC was evaluated at seed 0 only).
- **Causes. Tested and not supported:**
  - harness bias;
  - mujoco version (2.3.7 vs 3.3.7);
  - scipy version (1.10.1 vs 1.15.3);
  - seed choice alone: Lift, NutAssembly and Door-simple stay below the paper over 8 seeds.
- **Causes. Tested and supported in part:**
  - **PickPlace pooling** explains the baselines' PickPlace mismatch and changes the comparison basis for "Ours".
  - **Checkpoints:** pre-cleanup checkpoints from the repo's history match the paper on more "Ours" cells than the shipped ones. That is the strongest lead, but it is unproven.
- **Causes. Not tested:**
  - the train/test code differences;
  - torch version and GPU numerics;
  - the authors' actual checkpoints, seeds and number of evaluation runs.
- **Details:** see `DIAGNOSIS.md`. Questions for the authors are drafted in `ISSUE_DRAFT.md`.

## 11. Files

- `results/<method>_<task>.csv`: 30 Table I cells plus 8 supplementary cells (seed 0, mujoco 2.3.7). Columns: `episode,reward`.
- `results_mj337/Ours_<task>.csv`: stretch run.
- `results_seed1/`, `results_seed2/`: "Ours" seed check.
- Files named `*_PickPlace.csv` are the bread runs; can and milk are `*_PickPlace-can.csv` and `*_PickPlace-milk.csv`.
- `results_seed{3..8}/`, `results_hist_test*/`, `results_hist_wlt/`, `results_scipy110/`, `diag/`: diagnostic runs and scripts, see `DIAGNOSIS.md`.
- `repro/run_one.py`, `repro/cell.sh`, `repro/sweep.sh`: harness. `repro/analyze.py` regenerates every table in this report from the CSVs.
- `logs/` (untracked): one stdout/stderr log per run.
- `../_shipped_results/`: the 34 moved files, never opened.

**To reproduce a cell:** `SEED=0 repro/cell.sh results Ours:Lift` (from `rlwp-clean/`, with `../.venv`). For mujoco 3.3.7, add `PY=../.venv-mj337/bin/python`.
