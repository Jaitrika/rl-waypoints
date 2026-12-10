<!-- DRAFT ONLY. Not posted. Intended for https://github.com/VT-Collab/rl-waypoints/issues -->

**Title:** Question about how Table I was produced (checkpoints, seeds, eval settings)

---

Hi, and thank you for releasing the code, the trained models and the baselines for *Waypoint-Based Reinforcement Learning for Robot Manipulation Tasks*. It made a careful re-evaluation possible.

We re-evaluated the released weights (no retraining) to reproduce Table I. The baselines reproduce well, but our numbers for "Ours" are lower than the paper on several tasks. We'd be grateful for a few details on how Table I was produced, so we can tell whether our setup differs from yours.

### What we ran

- **Repo commit:** `0c1c732870a96c8dc8e9a041f7d336de38352be4`
- **Platform:** macOS on Apple Silicon, CPU only, `render=False`.
- **Versions:** Python 3.10.22, the robosuite 1.4.1 vendored in the repo, mujoco 2.3.7 (also tried 3.3.7), torch 2.14.1 CPU, numpy 1.26.4, scipy 1.15.3 (also tried 1.10.1).
- **"Ours":** `python main.py test=True run_name=test task=<task>` with the shipped `rlwp/models/*/test` weights, 100 episodes.
- **Baselines:** the eval commands in each `Baselines/*/run.sh`, with the shipped weights.
- **Minimal fixes needed to run on CPU** (no logic changes):
  - `map_location` added to `torch.load` (the checkpoints are CUDA-saved);
  - the Door-simple path in `rlwp/eval.py` (`self.env + 'without_latch/'` resolves to `Doorwithout_latch/`);
  - `range(1, EPOCHS)` → `range(1, EPOCHS+1)` in `rlwp/eval.py`, so 100 episodes run instead of 99.

### What we see for "Ours"

Mean ± SE over 100 episodes. The last column is the range of run means across 8–9 seeds.

| Task | Paper | Ours, seed 0 | Range of means over 8–9 seeds |
|---|---|---|---|
| Lift | 68.83 ± 0.02 | 62.97 ± 0.81 | 62.5 – 65.8 |
| Stack | 70.37 ± 3.56 | 72.38 ± 2.62 | 53.6 – 72.4 |
| Nut Assembly | 190.14 ± 11.7 | 100.23 ± 7.03 | 81.8 – 142.4 |
| Pick-and-Place (bread) | 89.24 ± 2.87 | 63.16 ± 4.41 | 21.6 – 95.0 |
| Door-simple | 63.01 ± 2.19 | 31.72 ± 3.18 | 30.8 – 38.4 |
| Door-latch | 48.70 ± 2.58 | 19.20 ± 1.23 | 15.6 – 52.5 |

The baselines (SAC, PPO, SAC-wp, PPO-wp) mostly agree with Table I: 19 of 24 cells are within about 2 SE.

### Questions

1. **Checkpoints.** Were the Table I numbers for "Ours" computed with the weights now in `rlwp/models/<task>/test/`? Or with the earlier ones in `ours/models/<task>/test/` (or `t1`–`t5`), which the 2024-03-19 cleanup commit removed?
   - The shipped `rlwp/models` files don't appear byte-identical in the earlier history.
   - When we evaluate the earlier `ours/models/<task>/test` weights with the current `rlwp/eval.py`, our numbers come much closer to Table I on Stack, Nut Assembly, Pick-and-Place and Door-simple. Door-latch and Lift don't.
2. **Evaluation script and settings.** Was Table I produced with the current `rlwp/eval.py` or the earlier `ours/oat_random_eval.py`?
   - The two differ slightly: the gripper phase starts at step 35 in the old script vs `50 - gripper_steps` in the new one, and the waypoint bound is a fixed 0.5 in the old one vs `action_space` from the config.
   - Were any other test-time settings used, e.g. a different `n_inits` or warm start?
3. **Seeds and runs.** Which seed(s) were used, and is each Table I value a single 100-episode evaluation run?
   - In our runs, "Ours" varies a lot between runs on some tasks. For example, Door-latch run means range from 15.6 to 52.5 across seeds with the same weights.
   - We suspect part of this is because `eval.py` draws one random warm start (`best_traj`) per run and reuses it for all episodes, but we haven't tested that.
4. **Pick-and-Place.** Is the Pick-and-Place row averaged over milk, can and bread (300 episodes), as in the earlier `eval_rewards.py`?
   - Pooling our baseline results that way reproduces PPO's 1.37 ± 0.10 almost exactly.
   - If so, could the "Ours" can and milk checkpoints be released too? Only bread is in `rlwp/models`.
5. **Training vs evaluation rollouts.** Just to confirm: are the Table I values from separate evaluation rollouts after training, as the paper describes, rather than from the final training episodes in `data.pkl`?
6. **Two cells we couldn't reconcile.**
   - **Lift / Ours, 68.83 ± 0.02:** in our runs no single Lift episode scores above about 68.4, and the per-episode std is about 8–13, so an SE of 0.02 looks surprising.
   - **Door-simple / PPO-wp, 1.67 ± 2.59:** an SE of 2.59 implies a per-episode std of about 26; we see about 1.4.

   Could these be typos, or come from a different reward version or setting?

We're happy to share our per-episode CSVs, the scripts, and a PR with the small CPU and path fixes above if that would be useful. Thanks again for your time and for making the code available.
