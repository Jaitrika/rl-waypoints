"""
OpenMANIPULATOR-X support for the SAC-wp baseline (main.py / eval.py --task <rlwp task config>, e.g. Lift_omx).

The environment, waypoint bounds and per-step controller are PPO-wp's, i.e. rlwp's (loaded from
../PPO-waypoints/omx.py, so the two -wp baselines cannot drift apart): see that file. What stays SAC-wp's own: the SAC
policy, which maps the state (gripper + object positions) to the next waypoint, its hyperparameters, the random
waypoints of the first --start_steps episodes, and the absolute waypoint representation.

As in PPO-wp, the policy's output lives in [-1, 1] (the Panda code uses [-0.5, 0.5] metres around the start position)
and omx.target maps it linearly onto the workspace box, then clips it into the reach ring.
"""
import importlib.util
import os

import numpy as np
import torch

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PPO-waypoints", "omx.py")
_spec = importlib.util.spec_from_file_location("ppowp_omx", _PATH)  # by path: it is also called omx.py
_ppowp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ppowp)

load_task, make_env, get_objs, save_dir = _ppowp.load_task, _ppowp.make_env, _ppowp.get_objs, _ppowp.save_dir
target, Controller, run_turn, set_seed = _ppowp.target, _ppowp.Controller, _ppowp.run_turn, _ppowp.set_seed


def mean_action(agent, state):
    """deterministic evaluation: the policy's mean action (the original eval.py samples)"""
    with torch.no_grad():
        state = torch.FloatTensor(np.asarray(state)).to(agent.device).unsqueeze(0)
        return agent.policy.sample(state)[2].cpu().numpy()[0]
