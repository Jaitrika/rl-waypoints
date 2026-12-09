import argparse
import datetime
try:
    import gymnasium as gym
except ImportError:  # only gym.spaces.Box is used; the OM-X venv has gym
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

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import omx_vanilla as omx  # OpenMANIPULATOR-X: --task <rlwp task config> (see ../omx_vanilla.py); without it nothing changes

parser = argparse.ArgumentParser(description='PyTorch Soft Actor-Critic Args')
# tune this to change the amount of noise in the actions
parser.add_argument('--alpha', type=float, default=0.1, metavar='G',
                    help='Temperature parameter α determines the relative importance of the entropy\
                            term against the reward (default: 0.1)')
# tune this to change the number of timesteps per interaction
parser.add_argument('--num_steps', type=int, default=100, metavar='N',
                    help='number of steps per episode (default: 100)')
parser.add_argument('--env', type=str, default=None)
parser.add_argument('--num_wp', type=int, default=None, help='--task: episode length wp_steps * num_wp (default 2)')
omx.add_args(parser)
parser.add_argument('--run_num', type=str, default='test')
parser.add_argument('--object', type=str, default='test')
parser.add_argument('--render', action='store_true', default=False)
parser.add_argument('--num_episodes', type=int, default=999)

# tune this to change how many random actions at the start of the RL loop
parser.add_argument('--start_steps', type=int, default=5000, metavar='N',
                    help='Steps sampling random actions')
# probably don't tune any of the rest
parser.add_argument('--policy', default="Gaussian",
                    help='Policy Type: Gaussian | Deterministic (default: Gaussian)')
parser.add_argument('--gamma', type=float, default=0.99, metavar='G',
                    help='discount factor for reward (default: 0.99)')
parser.add_argument('--tau', type=float, default=0.005, metavar='G',
                    help='target smoothing coefficient(τ) (default: 0.005)')
parser.add_argument('--lr', type=float, default=0.0003, metavar='G',
                    help='learning rate (default: 0.0003)')
parser.add_argument('--batch_size', type=int, default=256, metavar='N',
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


save_data = {'episode': [], 'reward': [], 'success': []}
cfg = omx.setup(args)
obj = None if args.object == 'test' else args.object
if cfg is not None:
    args.num_steps = omx.episode_len(cfg, args.num_wp)  # rlwp's episode length (100)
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
    objs = omx.get_objs(args.env, obs, args.object)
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
env_action_space = gym.spaces.Box(
            low=-1.0,
            high=+1.0,
            shape=(4,),
            dtype=np.float64)
# first argument is the dimension of the state space, will change for each environment
agent = SAC(len(obs['robot0_eef_pos']) + len(objs), env_action_space, args)

# Tensorboard
run_name = 'runs/sac_' + (args.task + '_' + args.run_num + '_' if args.task else '') + datetime.datetime.now().strftime("%H-%M")
writer = SummaryWriter(run_name)

# Memory
memory = ReplayMemory(args.replay_size)


def act(state):  # --task evaluations: the policy mean
    with torch.no_grad():
        return agent.policy.sample(torch.FloatTensor(state).unsqueeze(0))[2].cpu().numpy()[0]


def save_model(path):
    agent.save_checkpoint(args.env, ckpt_path=path)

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

    if cfg is not None:
        objs = omx.get_objs(args.env, obs, args.object)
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
    state = list(obs['robot0_eef_pos']) + list(objs)
    state = np.array(state)    
    
    for timestep in range(1, args.num_steps+1):

        if args.render:
            env.render()    # toggle this when we don't want to render

        if args.start_steps > total_numsteps:
            action = env_action_space.sample()  # Sample random action
        else:
            action = agent.select_action(state)  # Sample action from policy

        if len(memory) > args.batch_size:
            for i in range(args.updates_per_step):
                critic_1_loss, critic_2_loss, policy_loss = agent.update_parameters(memory, args.batch_size, updates)
                writer.add_scalar('loss/critic_1', critic_1_loss, updates)
                writer.add_scalar('loss/critic_2', critic_2_loss, updates)
                writer.add_scalar('loss/policy', policy_loss, updates)
                updates += 1

        # compute action for low-level controller
        full_action = list(action[0:3]) + [0.]*3 + [action[3]]
        full_action = np.array(full_action)

        # take action
        obs, reward, _, _ = env.step(full_action)
        if cfg is not None:
            success = success or env._check_success()
        episode_steps += 1
        total_numsteps += 1
        episode_reward += reward

        if cfg is not None:
            objs = omx.get_objs(args.env, obs, args.object)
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

        # OM-X runs: no bootstrapping past the episode's last step (the original always uses mask 1)
        memory.push(state, action, reward, next_state, 0.0 if cfg is not None and timestep == args.num_steps else 1.0)
        state = next_state

    save_data['episode'].append(i_episode)
    save_data['reward'].append(episode_reward)
    save_data['success'].append(success)
    writer.add_scalar('reward', episode_reward, i_episode)
    print("Episode: {}, total numsteps: {}, episode steps: {}, reward: {}, success: {}".format(i_episode, total_numsteps, episode_steps, round(episode_reward, 2), success), flush=True)
    stop = cfg is not None and omx.after_episode(i_episode, save_data, save_name, env, cfg, act, save_model, args, obj)
    pickle.dump(save_data, open(save_name + '/data.pkl', 'wb'))
    # agent.save_model(save_name)
    agent.save_checkpoint(args.env, ckpt_path=save_name + '/models')
    if i_episode == args.num_episodes or stop:
        if cfg is not None:
            omx.final_eval(save_name, env, cfg, act, args, obj)
        exit()


