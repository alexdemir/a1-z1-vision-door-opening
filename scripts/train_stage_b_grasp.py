#!/usr/bin/env python3
"""
Phase 4.3 — Stage B (Grasp) Teacher PPO Training Script.

Warm-starts from the latest Stage A (Arm Reach) checkpoint (exact 36 -> 7 interface),
unlocks jointGripper, and trains verified handle grasping using grasp_reward from
config/training.yaml + lightweight CSV/TensorBoard monitoring.

Exports the trained actor weights to:
  models/z1_teacher_grasp.npz
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LEGGED_GYM_ROOT = os.environ.get('LEGGED_GYM_ROOT', os.path.expanduser('~/quadruped_rl'))     # holds legged_gym/ and rsl_rl/

import argparse
from datetime import datetime
import glob
import sys

sys.path.insert(0, REPO_ROOT + '/src')
sys.path.insert(0, LEGGED_GYM_ROOT + '/rsl_rl')

import isaacgym  # must precede torch
import numpy as np
import torch

from manipulation_rl.envs import Z1GraspEnv, Z1GraspVecEnvWrapper
from manipulation_rl.monitoring import TrainingMonitor
from manipulation_rl.rewards.base import load_training_config
from rsl_rl.runners import OnPolicyRunner


def find_latest_stage_a_ckpt() -> str:
    pattern = REPO_ROOT + '/runs/manipulation/stage_a_reach/*/model_*.pt'
    files = glob.glob(pattern)
    if not files:
        return ''
    # Prefer trained checkpoints (iter >= 100) over 0-iter smoke-test checkpoints
    trained = [p for p in files if int(os.path.basename(p).split('_')[1].split('.')[0]) >= 100]
    pool = trained if trained else files
    pool.sort(key=lambda p: (os.path.getmtime(p), int(os.path.basename(p).split('_')[1].split('.')[0])))
    return pool[-1]


def build_ppo_cfg(max_iterations: int, save_interval: int):
    return {
        'seed': 42,
        'runner_class_name': 'OnPolicyRunner',
        'policy': {
            'init_noise_std': 0.15,  # keep Stage A reaching tight; gripper std is raised to 0.35 below
            'actor_hidden_dims': [256, 128, 64],
            'critic_hidden_dims': [256, 128, 64],
            'activation': 'elu',
        },
        'algorithm': {
            'value_loss_coef': 1.0,
            'use_clipped_value_loss': True,
            'clip_param': 0.15,
            'entropy_coef': 0.001,
            'num_learning_epochs': 5,
            'num_mini_batches': 4,
            'learning_rate': 1e-4,
            'schedule': 'fixed',
            'gamma': 0.99,
            'lam': 0.95,
            'desired_kl': 0.008,
            'max_grad_norm': 1.0,
        },
        'runner': {
            'policy_class_name': 'ActorCritic',
            'algorithm_class_name': 'PPO',
            'num_steps_per_env': 24,
            'max_iterations': max_iterations,
            'save_interval': save_interval,
            'experiment_name': 'stage_b_grasp',
            'run_name': 'z1_teacher_grasp',
            'resume': False,
            'load_run': -1,
            'checkpoint': -1,
            'resume_path': None,
        },
    }


class MonitoredGraspRunner(OnPolicyRunner):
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
            gr = float(ep.get('grasp_active_rate', 0.0))
            dist = float(ep.get('mean_final_dist', 0.0))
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
                extra_metrics={'stage_success_rate': sr, 'grasp_active_rate': gr, 'final_dist_m': dist},
            )


def export_grasp_actor_npz(ckpt_path: str, out_npz: str):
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
    print(f'[EXPORT] Saved Stage B Teacher actor (36->7) to: {out_npz}')


def main():
    parser = argparse.ArgumentParser(description='Train Stage B (Z1 Handle Grasp) Teacher PPO.')
    parser.add_argument('--num_envs', type=int, default=1024)
    parser.add_argument('--max_iterations', type=int, default=400)
    parser.add_argument('--save_interval', type=int, default=100)
    parser.add_argument('--warm_start', type=str, default='', help='Stage A .pt checkpoint (auto-detected if empty)')
    parser.add_argument('--cfg', type=str, default=REPO_ROOT + '/config/training.yaml')
    parser.add_argument('--export_npz', type=str, default=REPO_ROOT + '/models/z1_teacher_grasp.npz')
    parser.add_argument('--no_export', action='store_true')
    parser.add_argument('--show', action='store_true', help='Open Isaac Gym 3D viewer window during training')
    parser.add_argument('--play', action='store_true', help='Watch latest (or --resume) Stage B checkpoint live without training')
    parser.add_argument('--resume', type=str, default='', help='Stage B .pt checkpoint to resume or play')
    args = parser.parse_args()

    cfg = load_training_config(args.cfg)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(cfg['monitoring']['root_dir'], 'stage_b_grasp', stamp)
    os.makedirs(run_dir, exist_ok=True)

    warm_ckpt = args.warm_start or find_latest_stage_a_ckpt()
    print(f'[SETUP] Stage B Handle Grasp | num_envs={args.num_envs} | max_iters={args.max_iterations}')
    print(f'[SETUP] Run directory: {run_dir}')

    raw_env = Z1GraspEnv(num_envs=args.num_envs, cfg_path=args.cfg, device='cuda:0', headless=(not args.show))
    vec_env = Z1GraspVecEnvWrapper(raw_env)

    monitor = TrainingMonitor('stage_b_grasp', cfg, run_dir=run_dir)
    ppo_cfg = build_ppo_cfg(args.max_iterations, args.save_interval)
    runner = MonitoredGraspRunner(vec_env, raw_env, ppo_cfg, log_dir=run_dir, monitor=monitor, device='cuda:0')

    if args.play:
        ckpt_path = args.resume
        if not ckpt_path:
            cands = glob.glob(REPO_ROOT + '/runs/manipulation/stage_b_grasp/*/model_*.pt')
            cands.sort(key=lambda p: (os.path.getmtime(p), int(os.path.basename(p).split('_')[1].split('.')[0])))
            ckpt_path = cands[-1] if cands else ''
        if not ckpt_path or not os.path.exists(ckpt_path):
            raise FileNotFoundError('No Stage B checkpoint found to play.')
        print(f'[PLAY] Watching checkpoint live: {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location='cuda:0')
        runner.alg.actor_critic.load_state_dict(ckpt['model_state_dict'])
        runner.alg.actor_critic.eval()
        raw_env.reset_idx(torch.arange(args.num_envs, device='cuda:0'))
        while True:
            with torch.no_grad():
                actions = runner.alg.actor_critic.act_inference(raw_env.obs_buf)
            vec_env.step(actions)
        return

    if args.resume and os.path.exists(args.resume):
        print(f'[RESUME] Loading Stage B checkpoint (fixed lr=4e-5): {args.resume}')
        runner.load(args.resume)
        runner.current_learning_iteration = 0
        for pg in runner.alg.optimizer.param_groups:
            pg['lr'] = 4e-5
    elif warm_ckpt and os.path.exists(warm_ckpt):
        print(f'[WARM-START] Loading Stage A Actor weights ONLY (fresh Critic & optimizer) from: {warm_ckpt}')
        ckpt = torch.load(warm_ckpt, map_location='cuda:0')
        sd = ckpt['model_state_dict']
        actor_sd = {k: v for k, v in sd.items() if k.startswith('actor.')}
        # Stage A never trained output 6 (gripper); initialize bias[6] = 0.0 so jaw holds its -1.05 open reset pose on approach
        if 'actor.6.bias' in actor_sd:
            actor_sd['actor.6.bias'] = actor_sd['actor.6.bias'].clone()
            actor_sd['actor.6.bias'][6] = 0.0
        runner.alg.actor_critic.load_state_dict(actor_sd, strict=False)
        runner.current_learning_iteration = 0
        # Keep Stage A arm joints tight (0.15); gripper joint 6 is driven by closed-loop GraspGripperController
        with torch.no_grad():
            runner.alg.actor_critic.std[:6].fill_(0.15)
            runner.alg.actor_critic.std[6].fill_(0.05)
    else:
        print('[WARN] No Stage A checkpoint found; training Stage B from scratch.')

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    final_ckpt = os.path.join(run_dir, f'model_{args.max_iterations}.pt')
    if not os.path.exists(final_ckpt):
        runner.save(final_ckpt)
    monitor.close()

    if not args.no_export:
        export_grasp_actor_npz(final_ckpt, args.export_npz)
    print('[DONE] Stage B Handle Grasp Teacher training complete.')


if __name__ == '__main__':
    main()
