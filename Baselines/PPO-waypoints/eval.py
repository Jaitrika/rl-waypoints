import os
import glob
import time
import datetime
import itertools
import argparse

import torch
import numpy as np

import gym

from PPO import PPO
from torch.utils.tensorboard import SummaryWriter

import robosuite as suite
from robosuite.controllers import load_controller_config

from scipy.spatial.transform import Rotation
import pickle
import os, sys

import omx  # OpenMANIPULATOR-X: --task <rlwp task config> (see omx.py); without --task nothing below changes


################################### Training ###################################
def train(args):
    save_data = {'episode': [], 'reward': [], 'success': []}
    cfg = omx.load_task(args.task) if args.task else None
    if cfg is not None:
        args.env = cfg['name']
        omx.set_seed(args.seed)
        save_name = omx.save_dir(cfg, args.run_num, None if args.object == 'test' else args.object)
    elif args.object == 'test':
        save_name = 'models/' + args.env + '/' + args.run_num
    else:
        save_name = 'models/' + args.env + '/' + args.object + '/' + args.run_num

    if not os.path.exists(save_name):
        os.makedirs(save_name)
    print("============================================================================================")

    ####### initialize environment hyperparameters ######
    
    has_continuous_action_space = True  # continuous action space; else discrete

    # parameters you may need to tune for each environment
    # probably you just need to tune the num_waypoints
    num_waypoints = args.num_wp         # number of waypoints
    action_std = args.action_std        # starting std (default 0.1) for action distribution (Multivariate Normal)
    action_std_decay_rate = 0.05        # linearly decay action_std (action_std = action_std - action_std_decay_rate)
    min_action_std = 0.05                # minimum action_std (stop decay after action_std <= min_action_std)

    # parameters you will not need to tune
    log_freq = num_waypoints * 2           # log avg reward in the interval (in num timesteps)
    save_model_freq = int(1e5)          # save model frequency (in num timesteps)
    action_std_decay_freq = int(2e5)  # action_std decay frequency (in num timesteps)

    #####################################################

    ################ PPO hyperparameters ################

    # default values recommended by repository
    # probably fine to leave these alone
    update_timestep = num_waypoints * 10      # update policy every n timesteps
    K_epochs = 80               # update policy for K epochs in one PPO update
    eps_clip = 0.2          # clip parameter for PPO
    gamma = 0.99            # discount factor
    lr_actor = 0.0003       # learning rate for actor network
    lr_critic = 0.001       # learning rate for critic network
    random_seed = 0         # set random seed if required (0 = no random seed)
    #####################################################

    # load default controller parameters for Operational Space Control (OSC)
    controller_config = load_controller_config(default_controller="OSC_POSE")

    # create environment instance
    env = omx.make_env(cfg, None if args.object == 'test' else args.object, args.render) if cfg is not None else suite.make(
        env_name=args.env, # try with other tasks like "Stack" and "Door"
        robots="Panda",  # try with other robots like "Sawyer" and "Jaco"
        controller_configs=controller_config,
        has_renderer=args.render,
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

    # state space dimension
    # modify this based on the state you are using for the current environment
    state_dim = len(obs['robot0_eef_pos']) + len(objs)
    # action space dimension
    # modify this if you want to rotate the gripper
    action_dim = 4

    #####################################################


    ############# print all hyperparameters #############
    print("--------------------------------------------------------------------------------------------")
    print("number of waypoints per episode : ", num_waypoints)
    print("model saving frequency : " + str(save_model_freq) + " timesteps")
    print("log frequency : " + str(log_freq) + " timesteps")
    print("--------------------------------------------------------------------------------------------")
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)
    print("--------------------------------------------------------------------------------------------")
    if has_continuous_action_space:
        print("Initializing a continuous action space policy")
        print("--------------------------------------------------------------------------------------------")
        print("starting std of action distribution : ", action_std)
        print("decay rate of std of action distribution : ", action_std_decay_rate)
        print("minimum std of action distribution : ", min_action_std)
        print("decay frequency of std of action distribution : " + str(action_std_decay_freq) + " timesteps")
    else:
        print("Initializing a discrete action space policy")
    print("--------------------------------------------------------------------------------------------")
    print("PPO update frequency : " + str(update_timestep) + " timesteps")
    print("PPO K epochs : ", K_epochs)
    print("PPO epsilon clip : ", eps_clip)
    print("discount factor (gamma) : ", gamma)
    print("--------------------------------------------------------------------------------------------")
    print("optimizer learning rate actor : ", lr_actor)
    print("optimizer learning rate critic : ", lr_critic)
    if random_seed:
        print("--------------------------------------------------------------------------------------------")
        print("setting random seed to ", random_seed)
        torch.manual_seed(random_seed)
        env.seed(random_seed)
        np.random.seed(random_seed)
    #####################################################

    print("============================================================================================")

    ################# training procedure ################

    # initialize a PPO agent
    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space, action_std)
    ppo_agent.load(save_name + '/models')

    # track total training time
    start_time = datetime.datetime.now().replace(microsecond=0)
    print("Started evaluation at (GMT) : ", start_time)

    print("============================================================================================")


    # Training Loop
    total_numsteps = 0
    updates = 0
    for i_episode in itertools.count(1):

        episode_reward = 0
        success = False
        obs = env.reset()
        if cfg is not None:
            obs = omx.run_turn(env, cfg['env'], obs)  # object-relative configs turn toward cubeA first (no-op otherwise)
            ctrl = omx.Controller(cfg)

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

        # store home position
        robot_home = np.copy(obs['robot0_eef_pos'])

        for wp_idx in range(num_waypoints):

            # identify the state the policy should condition on
            # this will likely change for each different environment
            state = list(obs['robot0_eef_pos']) + list(objs)
            state = np.array(state)  
            segment_reward = 0

            # get segment waypoint (OM-X runs: the policy mean unless --stochastic)
            waypoint = omx.mean_action(ppo_agent, state) if cfg is not None and not args.stochastic else ppo_agent.select_action(state)

            # center waypoint at the home position
            waypoint_normalized = np.copy(waypoint)
            waypoint_normalized[0:3] += robot_home
            if cfg is not None:  # OM-X: onto the workspace box / reach ring (omx.target)
                waypoint_normalized = omx.target(waypoint, cfg)

            # number of steps per waypoint
            for timestep in range(50 if cfg is None else cfg['env']['wp_steps']):
                
                if args.render:
                    env.render()    # toggle this when we don't want to render

                if cfg is not None:  # OM-X: rlwp's controller (omx.Controller)
                    obs, reward, _, _ = env.step(ctrl.action(waypoint_normalized, wp_idx, obs))
                    total_numsteps += 1
                    segment_reward += reward
                    episode_reward += reward
                    success = success or env._check_success()
                    continue

                # get error between waypoint and current position and orientation around z axis
                error = waypoint_normalized[0:3] - obs['robot0_eef_pos']
                error_angle = 0 - Rotation.from_quat(obs['robot0_eef_quat']).as_euler('xyz')[-1]

                # # if you ever need the rotation around the z axis of an object or 
                # # of the robot end-effector, use this to get the angle:
                # angle = Rotation.from_quat(obs['robot0_eef_quat']).as_euler('xyz')[-1]

                if timestep > 35:
                    # open or close the gripper
                    full_action = np.array([0.]*6 + [waypoint_normalized[3]])
                else:
                    # move to the waypoint
                    full_action = np.array(list(10. * error) + [0.]*4)#[[0., 0., 1.0 * error_angle, 0.]])

                # take action
                obs, reward, _, _ = env.step(full_action)
                total_numsteps += 1
                segment_reward += reward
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
            state = list(obs['robot0_eef_pos']) + list(objs)
            state = np.array(state)

        save_data['episode'].append(i_episode)
        save_data['reward'].append(episode_reward)
        save_data['success'].append(success)

        pickle.dump(save_data, open(save_name + '/eval_rewards.pkl', 'wb'))
        if cfg is None:
            print("Saved test data to {}".format(save_name + '/eval_reward.pkl'))
        else:  # OM-X runs: also rlwp's file name, so omp_tools/summarize_runs.py / results_json.py read it
            pickle.dump(save_data, open(save_name + '/eval_data.pkl', 'wb'))
        if i_episode == args.num_eval:
            break

    if cfg is not None:
        print("EVAL PPO-wp {}: {} episodes, reward {:.2f} +- {:.2f}, success rate {:.0%}".format(
            save_name[len('models/'):], len(save_data['reward']), np.mean(save_data['reward']), np.std(save_data['reward']), np.mean(save_data['success'])))


    # print total training time
    print("============================================================================================")
    end_time = datetime.datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print("============================================================================================")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--env', type=str, default=None, help='robosuite task (Panda); with --task it comes from the config')
    p.add_argument('--task', type=str, default=None, help='rlwp task config for the OM-X, e.g. Lift_omx, Stack_omx_rel')
    p.add_argument('--seed', type=int, default=None, help='--task runs: python / numpy / torch seed')
    p.add_argument('--action_std', type=float, default=0.1, help='std of the waypoint distribution (original 0.1)')
    p.add_argument('--stochastic', action='store_true', default=False, help='--task runs: sample waypoints (original eval) instead of the policy mean')
    p.add_argument('--run_num', type=str, default='test')
    p.add_argument('--object', type=str, default='test')
    p.add_argument('--num_wp', type=int, default=None, help='default 5, or 2 with --task (as rlwp)')
    p.add_argument('--render', action='store_true', default=False)
    p.add_argument('--num_eval', type=int, default=100)
    args = p.parse_args()
    if args.num_wp is None:
        args.num_wp = 2 if args.task else 5
    if not args.env and not args.task:
        p.error('--env or --task is required')
    train(args)
    