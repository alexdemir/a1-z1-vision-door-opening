#!/usr/bin/env python3
"""
Phase 3 — Locomotion Payload Fine-Tuning for Unitree A1 carrying the 5.22 kg Unitree Z1 Arm.

Does NOT modify the legged_gym checkout. Subclasses LeggedRobot to inject accurate
stowed-Z1 mass (randomized over [1.5, 6.0] kg), elevated center of mass (z ~ +0.18m),
and parallel-axis rotational inertia onto the A1 trunk, while preserving the EXACT
235 -> 512 -> 256 -> 128 -> 12 policy architecture and observation/action layout.

Resumes from the verified pretrained checkpoint (model_3500.pt) and exports the
fine-tuned policy to src/a1_description/config/a1_policy_z1_payload.npz.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LEGGED_GYM_ROOT = os.environ.get('LEGGED_GYM_ROOT', os.path.expanduser('~/quadruped_rl'))     # holds legged_gym/ and rsl_rl/

import argparse
import sys
from datetime import datetime

# Add quadruped_rl packages cleanly without modifying them
sys.path.insert(0, LEGGED_GYM_ROOT + '/legged_gym')
sys.path.insert(0, LEGGED_GYM_ROOT + '/rsl_rl')

import isaacgym  # must be imported before torch
from isaacgym import gymapi
import numpy as np
import torch

from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils.helpers import class_to_dict
from rsl_rl.runners import OnPolicyRunner


DEFAULT_PRETRAINED = (
    LEGGED_GYM_ROOT + '/legged_gym/logs/rough_a1/'
    'Nov26_11-25-34_gazebo_perceptive_sym/model_3500.pt'
)
DEFAULT_EXPORT_NPZ = (
    REPO_ROOT + '/src/a1_description/config/a1_policy_z1_payload.npz'
)


def _mat33_to_np(m: gymapi.Mat33) -> np.ndarray:
    return np.array([
        [m.x.x, m.x.y, m.x.z],
        [m.y.x, m.y.y, m.y.z],
        [m.z.x, m.z.y, m.z.z],
    ], dtype=np.float64)


def _np_to_mat33(a: np.ndarray) -> gymapi.Mat33:
    m = gymapi.Mat33()
    m.x = gymapi.Vec3(float(a[0, 0]), float(a[0, 1]), float(a[0, 2]))
    m.y = gymapi.Vec3(float(a[1, 0]), float(a[1, 1]), float(a[1, 2]))
    m.z = gymapi.Vec3(float(a[2, 0]), float(a[2, 1]), float(a[2, 2]))
    return m


def _parallel_axis(mass: float, d: np.ndarray) -> np.ndarray:
    return mass * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))


class A1Z1PayloadCfg(A1RoughCfg):
    class env(A1RoughCfg.env):
        num_envs = 512

    class terrain(A1RoughCfg.terrain):
        mesh_type = 'plane'
        curriculum = False
        measure_heights = True  # keeps exact 235-dim obs (height scan = -0.90 at z=0.32m)

    class commands(A1RoughCfg.commands):
        class ranges(A1RoughCfg.commands.ranges):
            lin_vel_x = [-0.6, 0.8]
            lin_vel_y = [-0.4, 0.4]
            ang_vel_yaw = [-0.8, 0.8]

    class domain_rand(A1RoughCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.6, 1.4]
        randomize_base_mass = True
        # Overlaps previous [-0.5, 1.5] kg top end smoothly up to 6.0 kg (covers 5.22 kg Z1 + gripper)
        added_mass_range = [1.5, 6.0]
        # Stowed Z1 CoM in trunk frame: x=+0.0131, y=0.0, z=0.0585+0.1220=+0.1805 m
        arm_com_nominal = [0.0131, 0.0, 0.1805]
        arm_com_jitter = [0.025, 0.015, 0.020]
        arm_ref_mass = 5.221
        arm_ref_inertia_diag = [0.025, 0.095, 0.090]
        push_robots = True
        push_interval_s = 10
        max_push_vel_xy = 0.5

    class rewards(A1RoughCfg.rewards):
        base_height_target = 0.31
        class scales(A1RoughCfg.rewards.scales):
            orientation = -1.5    # suppress high-CoM pitch/roll oscillation
            base_height = -2.0    # prevent crouching under 5.22 kg arm
            ang_vel_xy = -0.08
            action_rate = -0.01
            stumble = 0.0         # flat ground (no stair risers)
            collision = -1.0


class A1Z1PayloadCfgPPO(A1RoughCfgPPO):
    class algorithm(A1RoughCfgPPO.algorithm):
        learning_rate = 3e-4      # gentle LR for fine-tuning from pretrained model_3500.pt
        entropy_coef = 0.008
        symmetry_loss_coef = 0.25

    class runner(A1RoughCfgPPO.runner):
        max_iterations = 600
        save_interval = 100
        experiment_name = 'a1_z1_payload'
        run_name = 'z1_payload_1p5_to_6kg'


class A1Z1PayloadEnv(LeggedRobot):
    """LeggedRobot subclass that adds realistic elevated Z1 mass, CoM shift, and inertia."""

    def _process_rigid_body_props(self, props, env_id):
        if not hasattr(self, 'env_arm_masses'):
            self.env_arm_masses = np.zeros(self.num_envs, dtype=np.float32)
        if self.cfg.domain_rand.randomize_base_mass:
            dr = self.cfg.domain_rand
            m_arm = float(np.random.uniform(dr.added_mass_range[0], dr.added_mass_range[1]))
            self.env_arm_masses[env_id] = m_arm
            c_arm = np.array(dr.arm_com_nominal, dtype=np.float64) + np.random.uniform(
                -np.array(dr.arm_com_jitter), np.array(dr.arm_com_jitter)
            )

            m0 = float(props[0].mass)
            c0 = np.array([props[0].com.x, props[0].com.y, props[0].com.z], dtype=np.float64)
            I0 = _mat33_to_np(props[0].inertia)

            I_arm_self = np.diag(dr.arm_ref_inertia_diag) * (m_arm / dr.arm_ref_mass)

            m_tot = m0 + m_arm
            c_tot = (m0 * c0 + m_arm * c_arm) / m_tot
            I_tot = (
                I0 + _parallel_axis(m0, c0 - c_tot)
                + I_arm_self + _parallel_axis(m_arm, c_arm - c_tot)
            )

            props[0].mass = m_tot
            props[0].com = gymapi.Vec3(float(c_tot[0]), float(c_tot[1]), float(c_tot[2]))
            props[0].inertia = _np_to_mat33(I_tot)
        return props

    def reset_idx(self, env_ids):
        if len(env_ids) > 0 and hasattr(self, 'env_arm_masses'):
            ep_len_s = (self.episode_length_buf[env_ids].float() * self.dt).cpu().numpy()
            masses = self.env_arm_masses[env_ids.cpu().numpy()]
            timeout = self.time_out_buf[env_ids].cpu().numpy()
        else:
            ep_len_s, masses, timeout = None, None, None

        super().reset_idx(env_ids)

        if ep_len_s is not None and len(ep_len_s) > 0 and "episode" in self.extras:
            for lo, hi in [(1.5, 3.0), (3.0, 4.5), (4.5, 6.0)]:
                mask = (masses >= lo) & (masses < hi + (0.01 if hi == 6.0 else 0.0))
                if np.any(mask):
                    self.extras["episode"][f"surv_s_{lo}_{hi}kg"] = float(np.mean(ep_len_s[mask]))
            ok = timeout | (ep_len_s >= 0.8 * self.max_episode_length_s)
            if np.any(ok):
                self.extras["episode"]["max_stable_arm_kg"] = float(np.max(masses[ok]))
            else:
                self.extras["episode"]["max_stable_arm_kg"] = 0.0


def export_actor_to_npz(ckpt_path: str, out_npz: str):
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
    assert weights['w0'].shape == (512, 235), f"Unexpected w0 shape: {weights['w0'].shape}"
    assert weights['w3'].shape == (12, 128), f"Unexpected w3 shape: {weights['w3'].shape}"
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez(out_npz, **weights)
    print(f'[EXPORT] Saved 235->12 payload policy to: {out_npz}')


def main():
    parser = argparse.ArgumentParser(description='Fine-tune A1 locomotion policy for 1.5-6.0 kg elevated Z1 payload.')
    parser.add_argument('--num_envs', type=int, default=512, help='Parallel Isaac Gym envs (512 safe on RTX 3050 4GB)')
    parser.add_argument('--max_iterations', type=int, default=600, help='PPO fine-tuning iterations')
    parser.add_argument('--save_interval', type=int, default=100, help='Checkpoint save interval')
    parser.add_argument('--min_mass', type=float, default=1.5, help='Minimum added arm mass (kg)')
    parser.add_argument('--max_mass', type=float, default=6.0, help='Maximum added arm mass (kg)')
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_PRETRAINED, help='Pretrained .pt checkpoint to resume')
    parser.add_argument('--export_npz', type=str, default=DEFAULT_EXPORT_NPZ, help='Output .npz path')
    parser.add_argument('--no_export', action='store_true', help='Skip exporting .npz (for smoke tests)')
    parser.add_argument('--headless', action='store_true', default=True, help='Run headless (default True)')
    args = parser.parse_args()

    env_cfg = A1Z1PayloadCfg()
    env_cfg.env.num_envs = args.num_envs
    env_cfg.domain_rand.added_mass_range = [args.min_mass, args.max_mass]

    train_cfg = A1Z1PayloadCfgPPO()
    train_cfg.runner.max_iterations = args.max_iterations
    train_cfg.runner.save_interval = args.save_interval

    sim_params = gymapi.SimParams()
    sim_params.dt = env_cfg.sim.dt
    sim_params.substeps = env_cfg.sim.substeps
    sim_params.gravity = gymapi.Vec3(*env_cfg.sim.gravity)
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = env_cfg.sim.physx.num_threads
    sim_params.physx.solver_type = env_cfg.sim.physx.solver_type
    sim_params.physx.num_position_iterations = env_cfg.sim.physx.num_position_iterations
    sim_params.physx.num_velocity_iterations = env_cfg.sim.physx.num_velocity_iterations
    sim_params.physx.contact_offset = env_cfg.sim.physx.contact_offset
    sim_params.physx.rest_offset = env_cfg.sim.physx.rest_offset
    sim_params.physx.bounce_threshold_velocity = env_cfg.sim.physx.bounce_threshold_velocity
    sim_params.physx.max_depenetration_velocity = env_cfg.sim.physx.max_depenetration_velocity
    sim_params.physx.max_gpu_contact_pairs = env_cfg.sim.physx.max_gpu_contact_pairs
    sim_params.physx.default_buffer_size_multiplier = env_cfg.sim.physx.default_buffer_size_multiplier
    sim_params.physx.contact_collection = gymapi.ContactCollection(env_cfg.sim.physx.contact_collection)

    print(f'[SETUP] Creating A1Z1PayloadEnv: num_envs={args.num_envs}, mass=[{args.min_mass}, {args.max_mass}] kg, '
          f'CoM={env_cfg.domain_rand.arm_com_nominal}')
    env = A1Z1PayloadEnv(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=gymapi.SIM_PHYSX,
        sim_device='cuda:0',
        headless=True,
    )

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(REPO_ROOT + '/runs/phase3_locomotion_finetune', stamp)
    os.makedirs(log_dir, exist_ok=True)
    print(f'[SETUP] Logging run to: {log_dir}')

    train_cfg_dict = class_to_dict(train_cfg)
    runner = OnPolicyRunner(env, train_cfg_dict, log_dir=log_dir, device='cuda:0')

    if os.path.exists(args.checkpoint):
        print(f'[RESUME] Loading pretrained weights (fresh optimizer) from: {args.checkpoint}')
        runner.load(args.checkpoint, load_optimizer=False)
        # Reset iteration counter to 0 for clean fine-tuning logs & checkpoints
        runner.current_learning_iteration = 0
    else:
        raise FileNotFoundError(f'Pretrained checkpoint not found: {args.checkpoint}')

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    final_ckpt = os.path.join(log_dir, f'model_{args.max_iterations}.pt')
    if not os.path.exists(final_ckpt):
        runner.save(final_ckpt)

    if not args.no_export:
        export_actor_to_npz(final_ckpt, args.export_npz)
    print('[DONE] Payload fine-tuning complete.')


if __name__ == '__main__':
    main()
