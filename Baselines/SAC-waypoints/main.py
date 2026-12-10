import argparse
import datetime
try:
    import gymnasium as gym
except ImportError:  # only gym.spaces.Box is used; the OM-X venv may have gym
    import gym
import numpy as np
import itertools
import pickle
import os, sys
import torch
from sac import SAC
from torch.utils.tensorboard import SummaryWriter
from replay_memory import ReplayMemory
import robosuite as suite
from robosuite.controllers import load_controller_config
from scipy.spatial.transform import Rotation
import omx  # OpenMANIPULATOR-X: --task <rlwp task config> (see omx.py); without --task nothing below changes

parser = argparse.ArgumentParser(description='PyTorch Soft Actor-Critic Args')
# tune this to change the amount of noise in the actions
parser.add_argument('--alpha', type=float, default=0.1, metavar='G',
                    help='Temperature parameter α determines the relative importance of the entropy\
                            term against the reward (default: 0.1)')
# tune this to change the number of waypoints
parser.add_argument('--num_wp', type=int, default=None, metavar='N',
                    help='number of waypoints (default 3, or 2 with --task, as rlwp)')
parser.add_argument('--env', type=str, default=None, help='robosuite task (Panda); with --task it comes from the config')
parser.add_argument('--task', type=str, default=None, help='rlwp task config for the OM-X, e.g. Lift_omx, Stack_omx_rel')
parser.add_argument('--seed', type=int, default=None, help='--task runs: python / numpy / torch seed')
parser.add_argument('--run_num', type=str, default='test')
parser.add_argument('--object', type=str, default='test')
parser.add_argument('--render', action='store_true', default=False)
parser.add_argument('--num_episodes', type=int, default=None, help='default 999, or rlwp\'s budget with --task')

# tune this to change how many random waypoints at the start of the RL loop
parser.add_argument('--start_steps', type=int, default=75, metavar='N',
                    help='Steps sampling random waypoints')
# probably don't tune any of the rest
parser.add_argument('--policy', default="Gaussian",
                    help='Policy Type: Gaussian | Deterministic (default: Gaussian)')
parser.add_argument('--gamma', type=float, default=0.99, metavar='G',
                    help='discount factor for reward (default: 0.99)')
parser.add_argument('--tau', type=float, default=0.005, metavar='G',
                    help='target smoothing coefficient(τ) (default: 0.005)')
parser.add_argument('--lr', type=float, default=0.0001, metavar='G',
                    help='learning rate (default: 0.0003)')
parser.add_argument('--batch_size', type=int, default=128, metavar='N',
                    help='batch size (default: 256)')
parser.add_argument('--hidden_size', type=int, default=256, metavar='N',
                    help='hidden size (default: 256)')
parser.add_argument('--updates_per_step', type=int, default=1, metavar='N',
                    help='model updates per simulator step (default: 1)')
parser.add_argument('--target_update_interval', type=int, default=1, metavar='N',
                    help='Value target update per no. of updates per step (default: 1)')
parser.add_argument('--replay_size', type=int, default=1000000, metavar='N',
                    help='size of replay buffer (default: 10000000)')
parser.add_argument('--cuda', action="store_true",
                    help='run on CUDA (default: False)')
args = parser.parse_args()
if not args.env and not args.task:
    parser.error('--env or --task is required')
if args.cuda and not torch.cuda.is_available():
    parser.error('--cuda given but torch sees no CUDA device')


save_data = {'episode': [], 'reward': []}
cfg = omx.load_task(args.task) if args.task else None
obj = None if args.object == 'test' else args.object
if args.num_wp is None:
    args.num_wp = 2 if args.task else 3
if cfg is not None:
    args.env = cfg['name']
    save_data['success'] = []
    if args.num_episodes is None:  # rlwp's episode budget: epoch_wp * num_wp (its loop logs one fewer)
        args.num_episodes = cfg['task']['epoch_wp'] * args.num_wp - 1
    omx.set_seed(args.seed)
if args.num_episodes is None:
    args.num_episodes = 999

if cfg is not None:
    save_name = omx.save_dir(cfg, args.run_num, obj)
elif args.object == 'test':
    save_name = 'models/' + args.env + '/' + args.run_num
else:
    save_name = 'models/' + args.env + '/' + args.object + '/' + args.run_num

if not os.path.exists(save_name):
    os.makedirs(save_name)
# load default controller parameters for Operational Space Control (OSC)
controller_config = load_controller_config(default_controller="OSC_POSE")

# create environment instance
env = omx.make_env(cfg, obj, args.render) if cfg is not None else suite.make(
    env_name=args.env,
    robots="Panda",
    controller_configs=controller_config,
    has_renderer=args.render, # toggle this when we want to render
    reward_shaping=True,
    control_freq=10,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    initialization_noise=None,
    single_object_mode=2,
    object_type=args.object,
    use_latch=False,
)

obs = env.reset()
if cfg is not None:
    objs = omx.get_objs(args.env, obs, obj)
elif args.env == 'Stack':
    objs = np.concatenate((obs['cubeA_pos'], obs['cubeB_pos']), axis=-1) 
elif args.env == 'Lift':
    objs = obs['cube_pos']
elif args.env == 'PickPlace':
    objs = obs[args.object+'_pos']
elif args.env == 'NutAssembly':
    nut = 'RoundNut'# if obs['nut_id'] == 0 else 'RoundNut'
    objs = obs[nut + '_pos']


# Agent
# add dimensions to env_action_space if you also want to rotate the end-effector
bound = 0.5 if cfg is None else 1.0  # OM-X: [-1, 1], mapped onto the workspace box by omx.target
env_action_space = gym.spaces.Box(
            low=-bound,
            high=+bound,
            shape=(4,),
            dtype=np.float64)
if cfg is not None and args.seed is not None:
    env_action_space.seed(args.seed)  # the random waypoints of the first --start_steps episodes
# first argument is the dimension of the state space, will change for each environment
agent = SAC(len(obs['robot0_eef_pos']) + len(objs), env_action_space, args)

# Tensorboard
run_name = 'runs/sac_' + (args.task + '_' + args.run_num + '_' if args.task else '') + datetime.datetime.now().strftime("%H-%M")
writer = SummaryWriter(run_name)

# Memory
memory = ReplayMemory(args.replay_size)

# Training Loop
total_numsteps = 0
updates = 0

for i_episode in itertools.count(1):
    episode_reward = 0
    episode_steps = 0
    success = False
    obs = env.reset()
    if cfg is not None:
        obs = omx.run_turn(env, cfg['env'], obs)  # object-relative configs turn toward cubeA first (no-op otherwise)
        ctrl = omx.Controller(cfg)

    if cfg is not None:
        objs = omx.get_objs(args.env, obs, obj)
    elif args.env == 'Stack':
            objs = np.concatenate((obs['cubeA_pos'], obs['cubeB_pos']), axis=-1) 
    elif args.env == 'Lift':
        objs = obs['cube_pos']
    elif args.env == 'PickPlace':
        objs = obs[args.object+'_pos']
    elif args.env == 'NutAssembly':
        nut = 'RoundNut'# if obs['nut_id'] == 0 else 'RoundNut'
        objs = obs[nut + '_pos']


    # store home position
    robot_home = np.copy(obs['robot0_eef_pos'])

    for wp_idx in range(args.num_wp):

        # identify the state the policy should condition on
        # this will likely change for each different environment
        state = list(obs['robot0_eef_pos']) + list(objs)
        state = np.array(state)
        start_state = np.copy(state)
        segment_reward = 0

        # get segment waypoint
        if args.start_steps > i_episode:
            waypoint = env_action_space.sample()  # Sample random waypoint
        else:
            waypoint = agent.select_action(state)  # Sample waypoint from policy

        # center waypoint at the home position
        waypoint_normalized = np.copy(waypoint)
        waypoint_normalized[0:3] += robot_home
        if cfg is not None:  # OM-X: onto the workspace box / reach ring (omx.target)
            waypoint_normalized = omx.target(waypoint, cfg)

        # number of steps per waypoint
        for timestep in range(50 if cfg is None else cfg['env']['wp_steps']):
            if args.render:
                env.render()    # toggle this when we don't want to render

            if len(memory) > args.batch_size:
                for i in range(args.updates_per_step):
                    critic_1_loss, critic_2_loss, policy_loss = agent.update_parameters(memory, args.batch_size, updates)
                    writer.add_scalar('loss/critic_1', critic_1_loss, updates)
                    writer.add_scalar('loss/critic_2', critic_2_loss, updates)
                    writer.add_scalar('loss/policy', policy_loss, updates)
                    updates += 1

            if cfg is not None:  # OM-X: rlwp's controller (omx.Controller)
                obs, reward, _, _ = env.step(ctrl.action(waypoint_normalized, wp_idx, obs))
                episode_steps += 1
                total_numsteps += 1
                episode_reward += reward
                segment_reward += reward
                success = success or env._check_success()
                continue

            # get error between waypoint and current position and orientation around z axis
            error = waypoint_normalized[0:3] - obs['robot0_eef_pos']
            error_angle = 0 - Rotation.from_quat(obs['robot0_eef_quat']).as_euler('xyz')[-1]

            # # if you ever need the rotation around the z axis of an object or 
            # # of the robot end-effector, use this to get the angle:
            # angle = Rotation.from_quat(obs['robot0_eef_quat']).as_euler('xyz')[-1]

            if episode_steps < 10:
                full_action = np.array(list(10. * error) + [0.]*3 + [-1.])
            if timestep > 40:
                # open or close the gripper
                full_action = np.array([0.]*6 + [waypoint_normalized[3]])
            else:
                # move to the waypoint
                full_action = np.array(list(10. * error) + [0.]*4) #[0., 0., 1.0 * error_angle, 0.])

            # take action
            obs, reward, _, _ = env.step(full_action)
            episode_steps += 1
            total_numsteps += 1
            episode_reward += reward
            segment_reward += reward

        if cfg is not None:
            objs = omx.get_objs(args.env, obs, obj)
        elif args.env == 'Stack':
            objs = np.concatenate((obs['cubeA_pos'], obs['cubeB_pos']), axis=-1) 
        elif args.env == 'Lift':
            objs = obs['cube_pos']
        elif args.env == 'PickPlace':
            objs = obs[args.object+'_pos']
        elif args.env == 'NutAssembly':
            nut = 'RoundNut'# if obs['nut_id'] == 0 else 'RoundNut'
            objs = obs[nut + '_pos']

        # identify the state the policy should condition on
        # this will likely change for each different environment
        next_state = list(obs['robot0_eef_pos']) + list(objs)
        next_state = np.array(next_state)

        # notice that you push the start_state and "final_state" across the waypoint
        # OM-X runs: no bootstrapping past the episode's last waypoint (the original always uses mask 1)
        mask = 0.0 if cfg is not None and wp_idx == args.num_wp - 1 else 1.0
        memory.push(start_state, waypoint, segment_reward, next_state, mask)
    
    save_data['episode'].append(i_episode)
    save_data['reward'].append(episode_reward)
    writer.add_scalar('reward', episode_reward, i_episode)
    if cfg is None:
        print("Episode: {}, total numsteps: {}, episode steps: {}, reward: {}".format(i_episode, total_numsteps, episode_steps, round(episode_reward, 2)))
    else:
        save_data['success'].append(success)
        print("Episode: {}, total numsteps: {}, reward: {}, success: {}".format(i_episode, total_numsteps, round(episode_reward, 2), success), flush=True)
    pickle.dump(save_data, open(save_name + '/data.pkl', 'wb'))
    agent.save_checkpoint(args.env, ckpt_path=save_name + '/models')
    if i_episode == args.num_episodes:
        exit()

"""
Add heights for different objects in the Pick Place environment
"""