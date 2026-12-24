#!/usr/bin/env python3
"""
Phase 3.5 — Manipulation-Balance Locomotion Fine-Tuning for Unitree A1 + Extended Z1 Arm.

Does NOT modify the legged_gym checkout. Subclasses LeggedRobot to train A1's 12-leg
locomotion policy (exact 235 -> 512 -> 256 -> 128 -> 12 architecture) to maintain rock-solid
balance under:
  1. Full Z1 arm reach CoM & inertia shift:
       mass in [2.0, 6.2] kg,
       CoM x in [-0.02, +0.40] m (stowed -> max forward reach),
       CoM y in [-0.14, +0.14] m (lateral reach),
       CoM z in [+0.14, +0.42] m (handle-height / elevated reach).
  2. Sustained door-interaction reaction forces & moments applied in trunk LOCAL_SPACE:
       Fx in [-40, +40] N, Fy in [-25, +25] N, Fz in [-30, +25] N,
       Tx in [-10, +10] Nm, Ty in [-25, +25] Nm (worst-case nose-down/nose-up pitch torque).
  3. 40% zero-velocity bracing/standing commands + 60% walking/stepping commands.

Resumes from Phase 3's trained checkpoint (model_600.pt) with fixed LR (1e-4) and exports
to src/a1_description/config/a1_policy_z1_payload.npz.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LEGGED_GYM_ROOT = os.environ.get('LEGGED_GYM_ROOT', os.path.expanduser('~/quadruped_rl'))     # holds legged_gym/ and rsl_rl/

import argparse
from datetime import datetime
import shutil
import sys

sys.path.insert(0, LEGGED_GYM_ROOT + '/legged_gym')
sys.path.insert(0, LEGGED_GYM_ROOT + '/rsl_rl')

import isaacgym  # must precede torch
from isaacgym import gymapi, gymtorch
import numpy as np
import torch

from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils.helpers import class_to_dict
from rsl_rl.runners import OnPolicyRunner


DEFAULT_PHASE3_CKPT = (
    REPO_ROOT + '/runs/phase3_locomotion_finetune/'
    '20261211_134230/model_600.pt'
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


class A1ManipulationBalanceCfg(A1RoughCfg):
    class env(A1RoughCfg.env):
        num_envs = 1024

    class terrain(A1RoughCfg.terrain):
        mesh_type = 'plane'
        curriculum = False
        measure_heights = True  # preserves exact 235-dim obs layout

    class commands(A1RoughCfg.commands):
        class ranges(A1RoughCfg.commands.ranges):
            lin_vel_x = [-0.5, 0.7]
            lin_vel_y = [-0.35, 0.35]
            ang_vel_yaw = [-0.7, 0.7]

    class domain_rand(A1RoughCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.6, 1.5]
        randomize_base_mass = True
        added_mass_range = [2.0, 6.2]
        # Full Z1 reach envelope: stowed (x~0.01) to worst-case full forward extension (x~+0.40)
        arm_com_x_range = [-0.02, 0.40]
        arm_com_y_range = [-0.14, 0.14]
        arm_com_z_range = [0.14, 0.42]
        arm_ref_mass = 5.221
        arm_ref_inertia_diag = [0.035, 0.140, 0.130]
        push_robots = True
        push_interval_s = 8
        max_push_vel_xy = 0.45

        # Sustained door push/pull wrench applied to trunk in LOCAL_SPACE
        enable_door_wrench = True
        wrench_active_prob = 0.70
        wrench_fx_range = [-40.0, 40.0]
        wrench_fy_range = [-25.0, 25.0]
        wrench_fz_range = [-30.0, 25.0]
        wrench_tx_range = [-10.0, 10.0]
        wrench_ty_range = [-25.0, 25.0]
        wrench_duration_s = [1.5, 3.5]

    class rewards(A1RoughCfg.rewards):
        base_height_target = 0.32

        class scales(A1RoughCfg.rewards.scales):
            orientation = -6.0      # keep trunk ultra-flat under worst-case arm & door pitch torque
            base_height = -30.0     # strongly prevent crouching under extended 6.2 kg arm (hold z ~ 0.31-0.32m)
            ang_vel_xy = -0.25      # damp roll/pitch wobble during rapid arm extension
            action_rate = -0.015    # smoother leg torque transitions
            stand_still = -0.50     # calm 4-foot stance when cmd_vel ~ 0 unless bracing
            stumble = 0.0
            collision = -1.5


class A1ManipulationBalanceCfgPPO(A1RoughCfgPPO):
    class algorithm(A1RoughCfgPPO.algorithm):
        learning_rate = 5e-5        # gentle polish LR to damp wobble while preserving 100% upright balance
        schedule = 'fixed'
        clip_param = 0.15
        entropy_coef = 0.005
        symmetry_loss_coef = 0.25

    class runner(A1RoughCfgPPO.runner):
        max_iterations = 500
        save_interval = 100
        experiment_name = 'a1_manipulation_balance'
        run_name = 'z1_extended_arm_and_door_wrench'


class A1ManipulationBalanceEnv(LeggedRobot):
    """LeggedRobot subclass with worst-case extended-Z1 CoM/inertia and sustained door-reaction wrenches."""

    def _init_buffers(self):
        super()._init_buffers()
        self.ext_forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float32)
        self.ext_torques = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float32)
        self.target_trunk_force = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_trunk_torque = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.wrench_steps_left = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._resample_door_wrench(torch.arange(self.num_envs, device=self.device))

    def _process_rigid_body_props(self, props, env_id):
        if not hasattr(self, 'env_arm_masses'):
            self.env_arm_masses = np.zeros(self.num_envs, dtype=np.float32)
            self.env_arm_com_x = np.zeros(self.num_envs, dtype=np.float32)
        if self.cfg.domain_rand.randomize_base_mass:
            dr = self.cfg.domain_rand
            m_arm = float(np.random.uniform(dr.added_mass_range[0], dr.added_mass_range[1]))
            cx = float(np.random.uniform(dr.arm_com_x_range[0], dr.arm_com_x_range[1]))
            cy = float(np.random.uniform(dr.arm_com_y_range[0], dr.arm_com_y_range[1]))
            cz = float(np.random.uniform(dr.arm_com_z_range[0], dr.arm_com_z_range[1]))
            self.env_arm_masses[env_id] = m_arm
            self.env_arm_com_x[env_id] = cx
            c_arm = np.array([cx, cy, cz], dtype=np.float64)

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

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        if len(env_ids) == 0:
            return
        # 40% of episodes practice calm zero-velocity standing/bracing under arm reach & door wrench
        zero_mask = torch.rand(len(env_ids), device=self.device) < 0.40
        zero_ids = env_ids[zero_mask]
        if len(zero_ids) > 0:
            self.commands[zero_ids, :3] = 0.0

    def _resample_door_wrench(self, env_ids):
        if len(env_ids) == 0:
            return
        dr = self.cfg.domain_rand
        n = len(env_ids)
        if not dr.enable_door_wrench:
            self.target_trunk_force[env_ids] = 0.0
            self.target_trunk_torque[env_ids] = 0.0
            self.wrench_steps_left[env_ids] = 100
            return

        active = (torch.rand(n, device=self.device) < dr.wrench_active_prob).float().unsqueeze(-1)
        f = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        f[:, 0] = torch.empty(n, device=self.device).uniform_(*dr.wrench_fx_range)
        f[:, 1] = torch.empty(n, device=self.device).uniform_(*dr.wrench_fy_range)
        f[:, 2] = torch.empty(n, device=self.device).uniform_(*dr.wrench_fz_range)

        tau = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        tau[:, 0] = torch.empty(n, device=self.device).uniform_(*dr.wrench_tx_range)
        tau[:, 1] = torch.empty(n, device=self.device).uniform_(*dr.wrench_ty_range)

        self.target_trunk_force[env_ids] = f * active
        self.target_trunk_torque[env_ids] = tau * active
        dur_s = torch.empty(n, device=self.device).uniform_(*dr.wrench_duration_s)
        self.wrench_steps_left[env_ids] = torch.clamp((dur_s / self.dt).long(), min=20)

    def step(self, actions):
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        self.render()

        # Smoothly ramp external door wrench (0.2s time constant) so PhysX sees realistic contact build-up
        alpha = 0.12
        self.ext_forces[:, 0, :] = (1.0 - alpha) * self.ext_forces[:, 0, :] + alpha * self.target_trunk_force
        self.ext_torques[:, 0, :] = (1.0 - alpha) * self.ext_torques[:, 0, :] + alpha * self.target_trunk_torque

        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.apply_rigid_body_force_tensors(
                self.sim,
                gymtorch.unwrap_tensor(self.ext_forces),
                gymtorch.unwrap_tensor(self.ext_torques),
                gymapi.LOCAL_SPACE,
            )
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)

        self.wrench_steps_left -= 1
        expired = (self.wrench_steps_left <= 0).nonzero(as_tuple=False).flatten()
        if len(expired) > 0:
            self._resample_door_wrench(expired)

        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def reset_idx(self, env_ids):
        if len(env_ids) > 0 and hasattr(self, 'env_arm_com_x'):
            ep_len_s = (self.episode_length_buf[env_ids].float() * self.dt).cpu().numpy()
            com_x = self.env_arm_com_x[env_ids.cpu().numpy()]
            timeout = self.time_out_buf[env_ids].cpu().numpy()
            tilt_rad = torch.acos(torch.clamp(-self.projected_gravity[env_ids, 2], -1.0, 1.0)).cpu().numpy()
        else:
            ep_len_s, com_x, timeout, tilt_rad = None, None, None, None

        super().reset_idx(env_ids)

        if len(env_ids) > 0 and hasattr(self, 'ext_forces'):
            self.ext_forces[env_ids] = 0.0
            self.ext_torques[env_ids] = 0.0
            self._resample_door_wrench(env_ids)

        if ep_len_s is not None and len(ep_len_s) > 0 and 'episode' in self.extras:
            if not hasattr(self, '_last_com_surv'):
                self._last_com_surv = {}
            for lo, hi in [(-0.02, 0.14), (0.14, 0.28), (0.28, 0.40)]:
                key = f'surv_s_comx_{lo:.2f}_{hi:.2f}'
                mask = (com_x >= lo) & (com_x <= hi)
                if np.any(mask):
                    self._last_com_surv[key] = float(np.mean(ep_len_s[mask]))
                self.extras['episode'][key] = self._last_com_surv.get(key, 0.0)
            self.extras['episode']['mean_survival_frac'] = float(np.mean(ep_len_s / max(self.max_episode_length_s, 1e-3)))
            self.extras['episode']['mean_end_tilt_deg'] = float(np.degrees(np.mean(tilt_rad)))
            ok = timeout | (ep_len_s >= 0.85 * self.max_episode_length_s)
            self.extras['episode']['timeout_rate'] = float(np.mean(ok))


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
    assert weights['w0'].shape == (512, 235), f'Unexpected w0 shape: {weights["w0"].shape}'
    assert weights['w3'].shape == (12, 128), f'Unexpected w3 shape: {weights["w3"].shape}'
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    bak = out_npz.replace('.npz', '_phase3_bak.npz')
    if os.path.exists(out_npz) and not os.path.exists(bak):
        shutil.copy2(out_npz, bak)
        print(f'[BACKUP] Backed up previous Phase 3 policy to: {bak}')
    np.savez(out_npz, **weights)
    print(f'[EXPORT] Saved 235->12 manipulation-balance policy to: {out_npz}')


def main():
    parser = argparse.ArgumentParser(description='Fine-tune A1 policy for extended Z1 arm CoM & door reaction wrenches.')
    parser.add_argument('--num_envs', type=int, default=1024)
    parser.add_argument('--max_iterations', type=int, default=500)
    parser.add_argument('--save_interval', type=int, default=100)
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_PHASE3_CKPT)
    parser.add_argument('--export_npz', type=str, default=DEFAULT_EXPORT_NPZ)
    parser.add_argument('--no_export', action='store_true')
    parser.add_argument('--show', action='store_true', help='Open Isaac Gym 3D viewer window')
    parser.add_argument('--play', action='store_true', help='Watch checkpoint live without training')
    parser.add_argument('--orientation_scale', type=float, default=None)
    parser.add_argument('--ang_vel_xy_scale', type=float, default=None)
    parser.add_argument('--base_height_scale', type=float, default=None)
    parser.add_argument('--stand_still_scale', type=float, default=None)
    parser.add_argument('--lr', type=float, default=None)
    args = parser.parse_args()

    env_cfg = A1ManipulationBalanceCfg()
    env_cfg.env.num_envs = args.num_envs
    if args.orientation_scale is not None:
        env_cfg.rewards.scales.orientation = args.orientation_scale
    if args.ang_vel_xy_scale is not None:
        env_cfg.rewards.scales.ang_vel_xy = args.ang_vel_xy_scale
    if args.base_height_scale is not None:
        env_cfg.rewards.scales.base_height = args.base_height_scale
    if args.stand_still_scale is not None:
        env_cfg.rewards.scales.stand_still = args.stand_still_scale

    train_cfg = A1ManipulationBalanceCfgPPO()
    train_cfg.runner.max_iterations = args.max_iterations
    train_cfg.runner.save_interval = args.save_interval
    if args.lr is not None:
        train_cfg.algorithm.learning_rate = args.lr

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

    print(
        f'[SETUP] A1ManipulationBalanceEnv | num_envs={args.num_envs} | max_iters={args.max_iterations} | '
        f'CoM_x={env_cfg.domain_rand.arm_com_x_range} | wrench_Fx={env_cfg.domain_rand.wrench_fx_range} | '
        f'wrench_Ty={env_cfg.domain_rand.wrench_ty_range}'
    )
    env = A1ManipulationBalanceEnv(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=gymapi.SIM_PHYSX,
        sim_device='cuda:0',
        headless=(not args.show),
    )

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(REPO_ROOT + '/runs/phase3_manipulation_balance', stamp)
    os.makedirs(log_dir, exist_ok=True)
    print(f'[SETUP] Run directory: {log_dir}')

    train_cfg_dict = class_to_dict(train_cfg)
    runner = OnPolicyRunner(env, train_cfg_dict, log_dir=log_dir, device='cuda:0')

    if args.play:
        ckpt_path = args.checkpoint
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
        print(f'[PLAY] Watching A1 balance checkpoint live: {ckpt_path}')
        runner.load(ckpt_path, load_optimizer=False)
        policy = runner.get_inference_policy(device='cuda:0')
        obs = env.get_observations()
        while True:
            with torch.no_grad():
                actions = policy(obs)
            obs, _, _, _, _ = env.step(actions)
        return

    if os.path.exists(args.checkpoint):
        print(f'[RESUME] Loading Phase 3 weights (fresh optimizer, fixed lr=1e-4) from: {args.checkpoint}')
        runner.load(args.checkpoint, load_optimizer=False)
        runner.current_learning_iteration = 0
        for pg in runner.alg.optimizer.param_groups:
            pg['lr'] = float(train_cfg.algorithm.learning_rate)
    else:
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    final_ckpt = os.path.join(log_dir, f'model_{args.max_iterations}.pt')
    if not os.path.exists(final_ckpt):
        runner.save(final_ckpt)

    if not args.no_export:
        export_actor_to_npz(final_ckpt, args.export_npz)
    print('[DONE] A1 Manipulation-Balance fine-tuning complete.')


if __name__ == '__main__':
    main()
