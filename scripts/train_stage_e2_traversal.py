#!/usr/bin/env python3
"""
Stage E.2 — Hierarchical A1 + Z1 Door Opening & Traversal High-Level PPO Training.

Reads ALL Stage E.2 rewards AND PPO hyperparameters from config/training_v2.yaml.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LEGGED_GYM_ROOT = os.environ.get('LEGGED_GYM_ROOT', os.path.expanduser('~/quadruped_rl'))     # holds legged_gym/ and rsl_rl/

import argparse
from datetime import datetime
import sys

sys.path.insert(0, REPO_ROOT + '/src')
sys.path.insert(0, LEGGED_GYM_ROOT + '/rsl_rl')

import isaacgym  # must precede torch
import torch

from manipulation_rl.envs.a1_z1_door_env import A1Z1DoorTraversalEnv, A1Z1DoorVecEnvWrapper
from manipulation_rl.monitoring import TrainingMonitor
from manipulation_rl.rewards.base import load_training_config
from rsl_rl.runners import OnPolicyRunner


def build_ppo_cfg(cfg: dict, max_iterations: int, save_interval: int):
    pc = cfg['rewards']['stage_e2_traversal']['ppo']
    return {
        'seed': int(pc.get('seed', 42)),
        'runner_class_name': 'OnPolicyRunner',
        'policy': {
            'init_noise_std': float(pc.get('init_noise_std', 0.5)),
            'actor_hidden_dims': list(pc.get('actor_hidden_dims', [128, 64])),
            'critic_hidden_dims': list(pc.get('critic_hidden_dims', [128, 64])),
            'activation': str(pc.get('activation', 'elu')),
        },
        'algorithm': {
            'value_loss_coef': float(pc.get('value_loss_coef', 1.0)),
            'use_clipped_value_loss': True,
            'clip_param': float(pc.get('clip_param', 0.2)),
            'entropy_coef': float(pc.get('entropy_coef', 0.005)),
            'num_learning_epochs': int(pc.get('num_learning_epochs', 5)),
            'num_mini_batches': int(pc.get('num_mini_batches', 4)),
            'learning_rate': float(pc.get('learning_rate', 3e-4)),
            'schedule': str(pc.get('schedule', 'adaptive')),
            'gamma': float(pc.get('gamma', 0.99)),
            'lam': float(pc.get('lam', 0.95)),
            'desired_kl': float(pc.get('desired_kl', 0.01)),
            'max_grad_norm': float(pc.get('max_grad_norm', 1.0)),
        },
        'runner': {
            'policy_class_name': 'ActorCritic',
            'algorithm_class_name': 'PPO',
            'num_steps_per_env': int(pc.get('num_steps_per_env', 24)),
            'max_iterations': max_iterations,
            'save_interval': save_interval,
            'experiment_name': 'stage_e2_traversal',
            'run_name': 'a1_z1_hierarchical',
            'resume': False,
            'load_run': -1,
            'checkpoint': -1,
            'resume_path': None,
        },
    }


class MonitoredTraversalRunner(OnPolicyRunner):
    def __init__(self, env, raw_env, train_cfg, log_dir, monitor: TrainingMonitor, device='cuda:0'):
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self._raw_env = raw_env
        self._monitor = monitor

    def log(self, locs, width=80, pad=35):
        super().log(locs, width=width, pad=pad)
        it = int(locs['it']) + 1
        ep = self._raw_env.extras.get('episode', {})
        if ep and (it % 10 == 0 or it == self.current_learning_iteration):
            comps = {k.replace('rew_', ''): float(v) for k, v in ep.items() if k.startswith('rew_')}
            pr = float(ep.get('pass_rate', 0.0))
            ep_ret = float(sum(comps.values())) if comps else 0.0
            self._monitor.log_episode(
                episode=it,
                iteration=it,
                ep_return=ep_ret,
                ep_length=self._raw_env.max_episode_length,
                success=(pr >= 0.5),
                collisions=0,
                reward_components=comps,
                extra_metrics={
                    'pass_rate': pr,
                    'push_pass_rate': float(ep.get('push_pass_rate', 0.0)),
                    'pull_pass_rate': float(ep.get('pull_pass_rate', 0.0)),
                    'unlatch_rate': float(ep.get('unlatch_rate', 0.0)),
                    'fall_rate': float(ep.get('fall_rate', 0.0)),
                    'mean_max_door_rad': float(ep.get('mean_max_door_rad', 0.0)),
                    'mean_max_robot_x': float(ep.get('mean_max_robot_x', 0.0)),
                },
            )


def main():
    parser = argparse.ArgumentParser(description='Train Stage E.2 Hierarchical A1+Z1 Door Traversal.')
    parser.add_argument('--num_envs', type=int, default=512)
    parser.add_argument('--max_iterations', type=int, default=300)
    parser.add_argument('--save_interval', type=int, default=50)
    parser.add_argument('--cfg', type=str, default=REPO_ROOT + '/config/training_v2.yaml')
    parser.add_argument('--a1_ckpt', type=str, default=REPO_ROOT + '/runs/phase3_manipulation_balance/20261221_123449/model_200.pt')
    parser.add_argument('--arm_ckpt', type=str, default=REPO_ROOT + '/runs/v2_learn/stage_d_door/20261221_231340/model_150.pt')
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--play', action='store_true')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--reset_noise_std', type=float, default=0.0, help='>0: restart exploration noise at this std after --resume')
    args = parser.parse_args()

    cfg = load_training_config(args.cfg)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(cfg['monitoring']['root_dir'], 'stage_e2_traversal', stamp)
    os.makedirs(run_dir, exist_ok=True)

    print(f'[SETUP] Stage E.2 A1+Z1 Door Traversal | num_envs={args.num_envs} | max_iters={args.max_iterations}')
    raw_env = A1Z1DoorTraversalEnv(
        num_envs=args.num_envs, cfg_path=args.cfg,
        a1_ckpt=args.a1_ckpt, arm_ckpt=args.arm_ckpt,
        device='cuda:0', headless=(not args.show),
    )
    vec_env = A1Z1DoorVecEnvWrapper(raw_env)
    monitor = TrainingMonitor('stage_e2_traversal', cfg, run_dir=run_dir)
    ppo_cfg = build_ppo_cfg(cfg, args.max_iterations, args.save_interval)
    runner = MonitoredTraversalRunner(vec_env, raw_env, ppo_cfg, log_dir=run_dir, monitor=monitor, device='cuda:0')

    if args.play:
        if not args.resume or not os.path.exists(args.resume):
            raise FileNotFoundError(f'Checkpoint not found: {args.resume}')
        print(f'[PLAY] Watching Stage E.2 checkpoint live: {args.resume}')
        runner.load(args.resume, load_optimizer=False)
        runner.alg.actor_critic.eval()
        raw_env.reset_idx(torch.arange(args.num_envs, device='cuda:0'))
        while True:
            with torch.no_grad():
                actions = runner.alg.actor_critic.act_inference(raw_env.obs_buf)
            vec_env.step(actions)
        return

    if args.resume and os.path.exists(args.resume):
        runner.load(args.resume)
        runner.current_learning_iteration = 0
        if args.reset_noise_std > 0.0:
            runner.alg.actor_critic.std.data.fill_(args.reset_noise_std)

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    final_ckpt = os.path.join(run_dir, f'model_{args.max_iterations}.pt')
    if not os.path.exists(final_ckpt):
        runner.save(final_ckpt)
    monitor.close()
    print('[DONE] Stage E.2 A1+Z1 Door Traversal training complete.')


if __name__ == '__main__':
    main()
