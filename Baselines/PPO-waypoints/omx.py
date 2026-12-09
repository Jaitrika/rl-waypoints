"""
OpenMANIPULATOR-X support for the PPO-wp baseline (main.py / eval.py --task <rlwp task config>, e.g. Lift_omx).

Everything that defines the environment comes from rlwp itself, so PPO-wp and rlwp (Ours) see the same task:
the robosuite env (robot, controller json, env_kwargs of rlwp/cfg/task/<task>.yaml), the turn phase of
object-relative configs (Stack_omx_rel), the per-step controller (rlwp's 10 * error rule, gripper open for the first
10 steps, gripper-only phase at the end of each segment, lift_first) and the waypoint bounds (env.workspace box + reach
ring). What stays PPO-wp's own (Baselines/PPO-waypoints, the paper's baseline): the PPO policy, which maps the state
(gripper + object positions) to the next waypoint, its hyperparameters, and the absolute waypoint representation.

Only change of representation: the policy's tanh output in [-1, 1] is mapped linearly onto the workspace box (the
original adds it to the start position in metres, i.e. +-1 m, far outside the OM-X's ~21 cm reach) and then clipped
into the reach ring, exactly like rlwp's targets.
"""
import os
import sys

import numpy as np
import torch
import yaml

RLWP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rlwp")
sys.path.append(RLWP)  # appended, not prepended: rlwp/models.py must not shadow anything here
from common import (get_controller_config, get_env_kwargs, get_save_name, lift_first_error, clip_waypoint,  # noqa: E402
                    run_turn, set_seed)

import robosuite as suite  # noqa: E402

__all__ = ["load_task", "make_env", "get_objs", "save_dir", "target", "Controller", "mean_action", "run_turn", "set_seed"]


def load_task(task):
    """rlwp/cfg/task/<task>.yaml as a dict (name, env, task blocks)"""
    cfg = yaml.safe_load(open(os.path.join(RLWP, "cfg", "task", task + ".yaml")))
    ec = cfg["env"]
    if ec.get("state_dim", 4) != 4 or ec.get("orientation_hold"):
        raise SystemExit("%s: only position waypoints (state_dim 4, no orientation_hold) are supported" % task)
    return cfg


def make_env(cfg, object=None, render=False):
    """the same suite.make call as rlwp/train.py"""
    ec = cfg["env"]
    return suite.make(env_name=cfg["name"], robots=ec["robot"], controller_configs=get_controller_config(ec),
                      has_renderer=render, reward_shaping=True, control_freq=10, has_offscreen_renderer=False,
                      use_camera_obs=False, initialization_noise=None, **get_env_kwargs(ec, object, ec["use_latch"]))


def get_objs(env_name, obs, object=None):
    """object positions in the policy's state (as rlwp's reset_env, plus the original main.py's cases)"""
    if env_name == "Stack":
        return np.concatenate((obs["cubeA_pos"], obs["cubeB_pos"]), axis=-1)
    if env_name == "Lift":
        return obs["cube_pos"]
    if env_name == "PickPlace":
        return obs[object + "_pos"]
    if env_name == "NutAssembly":
        return obs["RoundNut_pos"]
    if env_name == "Door":
        return np.concatenate((obs["door_pos"], obs["handle_pos"]), axis=-1)
    raise ValueError(env_name)


def save_dir(cfg, run_num, object=None):
    """models/<robot>/<env>[/<object> | /without_latch]/<run_num>, rlwp's layout"""
    ec = cfg["env"]
    return "models/" + get_save_name(cfg["name"], ec["robot"], run_num, object, ec["use_latch"])


def target(action, cfg):
    """policy output (xyz in [-1, 1], gripper) -> absolute waypoint: xyz mapped onto env.workspace, clipped into the
    reach ring like rlwp's waypoints; gripper command clipped to [-1, 1]"""
    ws = cfg["env"]["workspace"]
    lo, hi = np.array(ws["low"], float), np.array(ws["high"], float)
    t = lo + (np.clip(action[:3], -1.0, 1.0) + 1.0) / 2.0 * (hi - lo)
    rad = ws.get("radial")
    ring = None if rad is None else (np.array(rad["center"], float), float(rad["r_min"]), float(rad["r_max"]))
    return np.r_[clip_waypoint(t, lo, hi, ring), np.clip(action[3], -1.0, 1.0)]


class Controller:
    """rlwp's per-step action rule (rlwp/train.py get_action, with its time_s counter), one instance per episode"""

    def __init__(self, cfg):
        ec = cfg["env"]
        self.wp_steps, self.gripper_steps = ec["wp_steps"], ec["gripper_steps"]
        self.lift_first = ec.get("lift_first", False)
        self.timestep, self.time_s = 0, 0

    def action(self, waypoint, wp_idx, obs):
        error = lift_first_error(waypoint[:3] - obs["robot0_eef_pos"], wp_idx, self.lift_first)
        if self.timestep < 10:
            a = np.r_[10.0 * error, 0.0, 0.0, 0.0, -1.0]
        elif self.time_s >= self.wp_steps - self.gripper_steps:
            a = np.r_[np.zeros(6), waypoint[3]]
        else:
            a = np.r_[10.0 * error, 0.0, 0.0, 0.0, 0.0]
        self.timestep += 1
        self.time_s += 1
        if self.time_s >= self.wp_steps:
            self.time_s = 1
        return a


def mean_action(ppo_agent, state):
    """deterministic evaluation: the policy's mean action (the original eval.py samples with action_std)"""
    with torch.no_grad():
        return ppo_agent.policy_old.actor(torch.FloatTensor(state)).cpu().numpy().flatten()


def eval_policy(env, cfg, ppo_agent, n, object=None):
    """n episodes with the policy mean (no exploration noise, nothing added to the PPO buffer), the same episode as
    eval.py --task: (success rate, mean episode reward). Used by main.py --eval_every to stop once the task is learned"""
    env_name = cfg["name"]
    succ, rews = [], []
    for _ in range(n):
        obs = run_turn(env, cfg["env"], env.reset())
        ctrl, ok, rew = Controller(cfg), False, 0.0
        for wp_idx in range(2):
            state = np.r_[obs["robot0_eef_pos"], get_objs(env_name, obs, object)]
            wp = target(mean_action(ppo_agent, state), cfg)
            for _ in range(cfg["env"]["wp_steps"]):
                obs, r, _, _ = env.step(ctrl.action(wp, wp_idx, obs))
                rew += r
                ok = ok or env._check_success()
        succ.append(ok)
        rews.append(rew)
    return float(np.mean(succ)), float(np.mean(rews))
