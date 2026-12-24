#!/usr/bin/env python3
"""
Phase 4.2 — Stage A (Arm Reach) Teacher PPO Training Script.

Trains the Z1 6-DOF arm (+1 gripper held open) in Isaac Gym using privileged
target handle pose/approach direction, modular reach_reward from config/training.yaml,
and lightweight CSV + optional TensorBoard monitoring.

Exports the trained actor weights to:
  models/z1_teacher_reach.npz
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
import numpy as np
import torch

from manipulation_rl.envs import Z1ReachEnv, Z1ReachVecEnvWrapper
from manipulation_rl.monitoring import TrainingMonitor
from manipulation_rl.rewards.base import load_training_config
from rsl_rl.runners import OnPolicyRunner


def build_ppo_cfg(max_iterations: int, save_interval: int):
    return {
        'seed': 42,
        'runner_class_name': 'OnPolicyRunner',
        'policy': {
            'init_noise_std': 0.5,
            'actor_hidden_dims': [256, 128, 64],
            'critic_hidden_dims': [256, 128, 64],
            'activation': 'elu',
        },
        'algorithm': {
            'value_loss_coef': 1.0,
            'use_clipped_value_loss': True,
            'clip_param': 0.2,
            'entropy_coef': 0.005,
            'num_learning_epochs': 5,
            'num_mini_batches': 4,
            'learning_rate': 5e-4,
            'schedule': 'adaptive',
            'gamma': 0.99,
            'lam': 0.95,
            'desired_kl': 0.01,
            'max_grad_norm': 1.0,
        },
        'runner': {
            'policy_class_name': 'ActorCritic',
            'algorithm_class_name': 'PPO',
            'num_steps_per_env': 24,
            'max_iterations': max_iterations,
            'save_interval': save_interval,
            'experiment_name': 'stage_a_reach',
            'run_name': 'z1_teacher_reach',
            'resume': False,
            'load_run': -1,
            'checkpoint': -1,
            'resume_path': None,
        },
    }


def export_reach_actor_npz(ckpt_path: str, out_npz: str):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt['model_state_dict']
    weights = {
        'w0': sd['actor.0.weight'].cpu().numpy().astype(np.float32),
        'b0': sd['actor.0.bias'].cpu().numpy().astype(np.float32),
        'w1': sd['actor.2.weight'].cpu().numpy().astype(np.float32),
        'b1': sd['actor.2.bias'].cpu().numpy().astype(np.float32),
        'w2': sd['actor.4.weight'].cpu().numpy().astype(np.float32),
        'b2': sd['actor.4.bias'].cpu().numpy().astype(np.float32),
        'w3': sd['actor.6.weight'].cpu().numpy().astype(np.float32),
        'b3': sd['actor.6.bias'].cpu().numpy().astype(np.float32),
    }
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez(out_npz, **weights)
    print(f'[EXPORT] Saved Stage A Teacher actor (36->7) to: {out_npz}')


class MonitoredRunner(OnPolicyRunner):
    """OnPolicyRunner that mirrors episode summaries to TrainingMonitor without resetting PPO state."""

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
            sr = float(ep.get('success_rate', 0.0))
            dist = float(ep.get('mean_final_dist', 0.0))
            ori = float(ep.get('mean_final_ori_err', 0.0))
            cols = int(round(float(ep.get('mean_collisions', 0.0))))
            ep_ret = float(sum(comps.values())) if comps else 0.0
            self._monitor.log_episode(
                episode=it,
                iteration=it,
                ep_return=ep_ret,
                ep_length=self._raw_env.max_episode_length,
                success=(sr >= 0.5),
                collisions=cols,
                reward_components=comps,
                extra_metrics={'stage_success_rate': sr, 'final_dist_m': dist, 'final_ori_err_rad': ori},
            )


def main():
    parser = argparse.ArgumentParser(description='Train Stage A (Z1 Arm Reach) Teacher PPO.')
    parser.add_argument('--num_envs', type=int, default=1024, help='Parallel Isaac Gym envs')
    parser.add_argument('--max_iterations', type=int, default=300, help='Total PPO iterations')
    parser.add_argument('--save_interval', type=int, default=50, help='Checkpoint save interval')
    parser.add_argument('--cfg', type=str, default=REPO_ROOT + '/config/training.yaml')
    parser.add_argument('--export_npz', type=str, default=REPO_ROOT + '/models/z1_teacher_reach.npz')
    parser.add_argument('--no_export', action='store_true', help='Skip .npz export (for smoke tests)')
    args = parser.parse_args()

    cfg = load_training_config(args.cfg)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(cfg['monitoring']['root_dir'], 'stage_a_reach', stamp)
    os.makedirs(run_dir, exist_ok=True)

    print(f'[SETUP] Stage A Arm Reach | num_envs={args.num_envs} | max_iters={args.max_iterations}')
    print(f'[SETUP] Run directory: {run_dir}')

    raw_env = Z1ReachEnv(num_envs=args.num_envs, cfg_path=args.cfg, device='cuda:0', headless=True)
    vec_env = Z1ReachVecEnvWrapper(raw_env)

    monitor = TrainingMonitor('stage_a_reach', cfg, run_dir=run_dir)
    ppo_cfg = build_ppo_cfg(args.max_iterations, args.save_interval)
    runner = MonitoredRunner(vec_env, raw_env, ppo_cfg, log_dir=run_dir, monitor=monitor, device='cuda:0')

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    final_ckpt = os.path.join(run_dir, f'model_{args.max_iterations}.pt')
    if not os.path.exists(final_ckpt):
        runner.save(final_ckpt)
    monitor.close()

    if not args.no_export:
        export_reach_actor_npz(final_ckpt, args.export_npz)
    print('[DONE] Stage A Arm Reach Teacher training complete.')


if __name__ == '__main__':
    main()
