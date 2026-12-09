"""
OpenMANIPULATOR-X support for the vanilla baselines (PPO-vanilla, SAC-vanilla: low-level actions every step, PPO /
SAC in the paper), used by their main.py --task <rlwp task config>.

The environment is rlwp's (via Baselines/PPO-waypoints/omx.py: robot, controller json, env_kwargs, turn phase of
object-relative configs), so the vanilla methods face the same task as rlwp and the -wp baselines. Their action stays
the original one: [dx, dy, dz, gripper] in [-1, 1] straight to the OSC controller (on the OM-X +-1 = 5 cm per step, the
same saturation as rlwp's 10 * error rule), for wp_steps * num_wp = 100 steps per episode as rlwp's episodes.

Evaluations use the policy mean and leave training untouched: budget_eval() saves / restores numpy's random state
(robosuite's object placement), so a run can be evaluated at rlwp's episode budget and then go on training.
"""
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "PPO-waypoints"))
from omx import load_task, make_env, get_objs, save_dir, run_turn, set_seed  # noqa: E402,F401


def episode_len(cfg, num_wp=2):
    return cfg["env"]["wp_steps"] * num_wp


def low_level(action):
    """the original vanilla mapping: xyz delta, no rotation, gripper"""
    return np.array(list(action[0:3]) + [0.] * 3 + [action[3]])


def eval_policy(env, cfg, act, n, object=None):
    """n episodes with the deterministic policy act(state) -> action; per-episode rewards and successes"""
    rews, succ = [], []
    for _ in range(n):
        obs = run_turn(env, cfg["env"], env.reset())
        rew, ok = 0.0, False
        for _ in range(episode_len(cfg)):
            state = np.r_[obs["robot0_eef_pos"], get_objs(cfg["name"], obs, object)]
            obs, r, _, _ = env.step(low_level(act(state)))
            rew += r
            ok = ok or env._check_success()
        rews.append(rew)
        succ.append(ok)
    return rews, succ


def budget_eval(env, cfg, act, n, seed, object=None):
    """n evaluation episodes with numpy seeded to `seed` (as eval.py / rlwp's evaluation: seed 1000 + training seed),
    then numpy's random state is restored so training continues as if nothing happened. eval_data.pkl format"""
    st = np.random.get_state()
    np.random.seed(seed)
    rews, succ = eval_policy(env, cfg, act, n, object)
    np.random.set_state(st)
    return {"episode": list(range(1, n + 1)), "reward": rews, "success": succ}


def after_episode(i_episode, save_data, save_name, env, cfg, act, save_model, args, object=None):
    """--task bookkeeping after training episode i_episode; True = stop training.
      * i_episode == args.budget_episode (rlwp's episode budget): checkpoint models_budget, data_budget.pkl, and the
        100-episode evaluation (seed 1000 + seed) eval_data_budget.pkl: the same-budget comparison with rlwp / -wp;
      * every args.eval_every episodes: args.eval_episodes episodes with the policy mean (eval_success in data.pkl,
        best model in models_best); stop once that reaches args.stop_success (learned_at)."""
    import pickle
    if args.budget_episode and i_episode == args.budget_episode:
        save_model(save_name + '/models_budget')
        pickle.dump(save_data, open(save_name + '/data_budget.pkl', 'wb'))
        ev = budget_eval(env, cfg, act, args.final_eval, 1000 + (args.seed or 0), object)
        pickle.dump(ev, open(save_name + '/eval_data_budget.pkl', 'wb'))
        print("BUDGET EVAL at episode {}: {} episodes, reward {:.2f} +- {:.2f}, success rate {:.0%}".format(
            i_episode, len(ev['reward']), np.mean(ev['reward']), np.std(ev['reward']), np.mean(ev['success'])), flush=True)
    if args.eval_every and i_episode % args.eval_every == 0:
        rews, succ = eval_policy(env, cfg, act, args.eval_episodes, object)
        sr = float(np.mean(succ))
        for k, v in (('eval_episode', i_episode), ('eval_success', sr), ('eval_reward', float(np.mean(rews)))):
            save_data.setdefault(k, []).append(v)
        print("EVAL at episode {}: success {:.0%}, reward {:.2f} ({} episodes, policy mean)".format(
            i_episode, sr, np.mean(rews), args.eval_episodes), flush=True)
        if sr > save_data.get('best_eval_success', -1):
            save_data['best_eval_success'], save_data['best_eval_episode'] = sr, i_episode
            save_model(save_name + '/models_best')
        if sr >= args.stop_success:
            save_data['learned_at'] = i_episode
            print("LEARNED at episode {}: success {:.0%} >= {:.0%}".format(i_episode, sr, args.stop_success), flush=True)
            return True
    return False


def final_eval(save_name, env, cfg, act, args, object=None):
    """the 100-episode evaluation of the final policy (seed 1000 + seed) -> eval_data.pkl, EVAL line as eval.py"""
    import pickle
    ev = budget_eval(env, cfg, act, args.final_eval, 1000 + (args.seed or 0), object)
    pickle.dump(ev, open(save_name + '/eval_data.pkl', 'wb'))
    print("EVAL {}: {} episodes, reward {:.2f} +- {:.2f}, success rate {:.0%}".format(
        save_name[len('models/'):], len(ev['reward']), np.mean(ev['reward']), np.std(ev['reward']), np.mean(ev['success'])), flush=True)


def add_args(p):
    """the --task options of the vanilla main.py files"""
    p.add_argument('--task', type=str, default=None, help='rlwp task config for the OM-X, e.g. Lift_omx, Stack_omx_rel')
    p.add_argument('--seed', type=int, default=None, help='--task runs: python / numpy / torch seed')
    p.add_argument('--budget_episode', type=int, default=None, help="--task: evaluate + checkpoint at this episode "
                   "(default: rlwp's budget epoch_wp * num_wp - 1; 0 = off)")
    p.add_argument('--eval_every', type=int, default=0, help='--task: evaluate the policy mean every N episodes (0 = never)')
    p.add_argument('--eval_episodes', type=int, default=50, help='episodes per --eval_every evaluation')
    p.add_argument('--stop_success', type=float, default=0.5, help='stop once an --eval_every evaluation reaches this')
    p.add_argument('--final_eval', type=int, default=100, help='--task: episodes of the budget / final evaluations')


def setup(args):
    """--task: load the config, set env name / defaults / seed; returns cfg (None without --task)"""
    if not args.task:
        return None
    cfg = load_task(args.task)
    args.env = cfg['name']
    if args.num_wp is None:
        args.num_wp = 2
    if args.budget_episode is None:
        args.budget_episode = cfg['task']['epoch_wp'] * args.num_wp - 1
    set_seed(args.seed)
    return cfg
