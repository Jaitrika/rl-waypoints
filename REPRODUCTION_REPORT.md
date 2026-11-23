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
| Stack | SAC-wp | 0.01 ± 0.00 | 0.011 ± 0.0003 | +4.4 | DIFFERS (see note) |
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

**Totals:** 19 MATCH and 11 DIFFERS.
- **Baselines:** 18 of 24 MATCH, and two of the six DIFFERS cells are only just outside the threshold: SAC on Lift (z = +2.9) and PPO on Door-latch (+2.2). A third, SAC-wp on Stack (+4.4), is a rounding artefact at the 0.01 scale (see the note below). The other three are clear differences: SAC-wp on Lift (+7.5), PPO on PickPlace (−10.3) and SAC-wp on PickPlace (−6.3).
- **Ours:** 1 of 6 MATCH (Stack). The other five are below the paper's mean by 8.5 % (Lift), 29 % (PickPlace), 47 % (NutAssembly), 50 % (Door-simple) and 61 % (Door-latch), with z from −5.0 to −10.3.

**Note on SAC-wp/Stack.** The paper reports 0.01 ± 0.0 (rounded). Ours is 0.0113 ± 0.0003. The DIFFERS label comes from treating the paper's SE as exactly 0 and its mean as exactly 0.01; at the paper's two-decimal precision the values agree. I keep the mechanical label and flag it here.

## 6. Observations on the differences (only what I checked)

1. **"Ours" depends heavily on the seed.** I re-ran "Ours" on all six tasks with seeds 1 and 2 (mujoco 2.3.7, same harness):

   | Task | Paper | seed 0 | seed 1 | seed 2 | Range of means |
   |---|---|---|---|---|---|
   | Lift | 68.83 ± 0.02 | 62.97 ± 0.81 | 65.77 ± 0.98 | 65.30 ± 1.00 | 62.97–65.77 |
   | Stack | 70.37 ± 3.56 | 72.38 ± 2.62 | 65.09 ± 2.66 | 58.11 ± 2.62 | 58.11–72.38 |
   | NutAssembly | 190.14 ± 11.70 | 100.23 ± 7.03 | 142.39 ± 8.92 | 97.57 ± 8.39 | 97.57–142.39 |
   | PickPlace (bread) | 89.24 ± 2.87 | 63.16 ± 4.41 | 67.84 ± 5.33 | 21.57 ± 3.98 | 21.57–67.84 |
   | Door-simple | 63.01 ± 2.19 | 31.72 ± 3.18 | 38.16 ± 3.44 | 34.97 ± 3.15 | 31.72–38.16 |
   | Door-latch | 48.70 ± 2.58 | 19.20 ± 1.23 | 15.62 ± 1.54 | 23.56 ± 1.01 | 15.62–23.56 |

   - On Stack, PickPlace and NutAssembly, the means of different seeds differ by far more than the within-run SE. A 100-episode SE therefore understates the run-to-run uncertainty for "Ours", and a single-seed MATCH/DIFFERS verdict for "Ours" should be read with that in mind.
   - Stack's MATCH holds for seed 0. Seed 1 would also pass (z = −1.2) but seed 2 would not (z = −2.8).
   - For Lift, NutAssembly, PickPlace, Door-simple and Door-latch, **all three seeds' means fall below the paper's mean.** The seed variation I measured does not close those gaps.
   - The seed affects both the initial object placements and the random restarts of the "Ours" trajectory optimiser. I did not separate those two effects.

2. **Per-episode returns for "Ours" are bimodal.** On PickPlace (seed 0) the quartiles are 1.3 / 30.4 / 40.2 / 117.0 / 125.1. On Door-simple (seed 0) they are 0.1 / 0.4 / 14.8 / 69.0 / 74.1. Episodes tend to land either in a high band, consistent with task completion, or a low one, so the mean mostly reflects the share of high-band episodes. I did not measure task success directly.

3. **The physics version does not explain the gaps.** See §8: under mujoco 3.3.7 every "Ours" mean is within 0.4 combined SE of its mujoco 2.3.7 value.

4. **Negative returns on PickPlace are an environment property.** The vendored `robosuite/environments/manipulation/pick_place.py` adds the staged reward with the largest *absolute* value (`staged_rewards[argmax(abs(...))]`). It also subtracts 0.1 from the reaching term when the object is rotated away from its home orientation. Returns can therefore be negative, as with SAC-wp on bread (−1.72). I did not test whether the paper's numbers were produced with this version of the reward.

5. **Not tested:** whether the paper used different seeds, more or fewer episodes, other robosuite or mujoco builds, GPU numerics, a different PickPlace object protocol, or different checkpoints from those shipped. I make no claim about which of these, if any, accounts for the "Ours" gaps.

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

## 9. Files

- `results/<method>_<task>.csv`: 30 Table I cells plus 8 supplementary cells (seed 0, mujoco 2.3.7). Columns: `episode,reward`.
- `results_mj337/Ours_<task>.csv`: stretch run.
- `results_seed1/`, `results_seed2/`: "Ours" seed check.
- `repro/run_one.py`, `repro/cell.sh`, `repro/sweep.sh`: harness. `repro/analyze.py` regenerates every table in this report from the CSVs.
- `logs/` (untracked): one stdout/stderr log per run.
- `../_shipped_results/`: the 34 moved files, never opened.

**To reproduce a cell:** `SEED=0 repro/cell.sh results Ours:Lift` (from `rlwp-clean/`, with `../.venv`). For mujoco 3.3.7, add `PY=../.venv-mj337/bin/python`.
