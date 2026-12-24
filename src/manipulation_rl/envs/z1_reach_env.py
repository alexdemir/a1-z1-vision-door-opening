"""
Stage A (Arm Reach) — Vectorized Isaac Gym Teacher Environment for Unitree Z1.

- Fixed A1 trunk reference frame (Z1 mounted at [0.075, 0.0, 0.0585] matching
  config/transforms.yaml; trunk collision box included for self-collision checks).
- Uses exact official Z1 URDF limits, 25 Hz delta-q action mapping, and modular
  reach_reward weights/tolerances loaded directly from config/training.yaml.
- Exposes a VecEnv wrapper compatible with rsl_rl OnPolicyRunner.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import math
from typing import Any, Dict, Tuple

from isaacgym import gymapi, gymtorch
import numpy as np
import torch

from manipulation_rl.rewards.base import load_training_config

Z1_ISAAC_URDF_DIR = REPO_ROOT + '/src/z1_description/urdf'
Z1_ISAAC_URDF_FILE = 'z1_reach_isaac.urdf'


def _quat_rotate_vec(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector v by xyzw quaternion q: shape (N, 4), (N, 3) -> (N, 3)."""
    q_xyz = q[:, :3]
    q_w = q[:, 3:4]
    t = 2.0 * torch.cross(q_xyz, v, dim=-1)
    return v + q_w * t + torch.cross(q_xyz, t, dim=-1)


class Z1ReachEnv:
    """GPU-accelerated Isaac Gym Stage A (Arm Reach) Teacher environment."""

    def __init__(
        self,
        num_envs: int = 256,
        cfg_path: str = REPO_ROOT + '/config/training.yaml',
        device: str = 'cuda:0',
        headless: bool = True,
    ):
        self.num_envs = int(num_envs)
        self.device = device
        self.headless = headless
        self.cfg = load_training_config(cfg_path)

        acfg = self.cfg['arm_control']
        self.rcfg = self.cfg['rewards']['reach']
        self.control_dt = 1.0 / float(acfg['control_rate_hz'])  # 0.04s (25 Hz)
        self.sim_dt = 0.004
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))  # 10 substeps
        self.max_episode_length = 125  # 5.0 seconds @ 25 Hz

        self.num_dofs = 7
        self.num_obs = 36
        self.num_privileged_obs = None
        self.num_actions = 7

        self.dof_lower = torch.tensor(acfg['lower_limits'], device=self.device, dtype=torch.float32)
        self.dof_upper = torch.tensor(acfg['upper_limits'], device=self.device, dtype=torch.float32)
        self.max_delta = torch.tensor(acfg['max_delta_rad'], device=self.device, dtype=torch.float32)
        self.stow_pose = torch.tensor(acfg['stow_pose'], device=self.device, dtype=torch.float32)
        self.soft_margin = float(acfg.get('soft_limit_margin_rad', 0.08))

        self._create_sim()
        self._init_buffers()
        self.reset_idx(torch.arange(self.num_envs, device=self.device))

    def _create_sim(self):
        self.gym = gymapi.acquire_gym()
        sim_params = gymapi.SimParams()
        sim_params.dt = self.sim_dt
        sim_params.substeps = 1
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        sim_params.use_gpu_pipeline = True
        sim_params.physx.use_gpu = True
        sim_params.physx.num_threads = 4
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 6
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.contact_offset = 0.005
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.max_gpu_contact_pairs = 2**20

        self.sim = self.gym.create_sim(0, 0 if self.headless else 0, gymapi.SIM_PHYSX, sim_params)
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

        asset_opts = gymapi.AssetOptions()
        asset_opts.fix_base_link = True
        asset_opts.collapse_fixed_joints = False  # keep z1_ee_link
        asset_opts.flip_visual_attachments = True  # Unitree .dae meshes require Y-up -> Z-up flip in Isaac Gym
        asset_opts.disable_gravity = False
        asset_opts.default_dof_drive_mode = gymapi.DOF_MODE_POS
        asset_opts.armature = 0.01
        self.robot_asset = self.gym.load_asset(self.sim, Z1_ISAAC_URDF_DIR, Z1_ISAAC_URDF_FILE, asset_opts)

        self.ee_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'z1_ee_link')
        self.trunk_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'trunk')
        assert self.ee_body_idx >= 0, 'z1_ee_link not found in Isaac Gym asset'
        self.num_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)

        dof_props = self.gym.get_asset_dof_properties(self.robot_asset)
        # Match Gazebo PD gains from a1_z1_controllers.yaml
        kps = [30.0, 120.0, 120.0, 15.0, 8.0, 5.0, 4.0]
        kds = [0.5, 1.5, 1.2, 0.2, 0.08, 0.04, 0.02]
        for i in range(self.num_dofs):
            dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            dof_props['stiffness'][i] = kps[i]
            dof_props['damping'][i] = kds[i]

        self.envs = []
        self.actor_handles = []
        spacing = 1.5
        per_row = int(math.sqrt(self.num_envs))
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        # Spawn trunk at z=0.30m (matching standing A1 height z=0.291..0.30m)
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0.0, 0.0, 0.30)

        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, lower, upper, per_row)
            # filter=1 disables internal URDF mount overlap false positives while keeping ground/door collisions
            handle = self.gym.create_actor(env, self.robot_asset, pose, f'z1_{i}', i, 1)
            self.gym.set_actor_dof_properties(env, handle, dof_props)
            self.envs.append(env)
            self.actor_handles.append(handle)

        self.gym.prepare_sim(self.sim)

    def _init_buffers(self):
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rb_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        net_cf_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor).view(self.num_envs, self.num_dofs, 2)
        self.dof_pos = self.dof_state[..., 0]
        self.dof_vel = self.dof_state[..., 1]

        self.rb_state = gymtorch.wrap_tensor(rb_state_tensor).view(self.num_envs, self.num_bodies, 13)
        self.net_cf = gymtorch.wrap_tensor(net_cf_tensor).view(self.num_envs, self.num_bodies, 3)

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float32)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.prev_actions = torch.zeros_like(self.actions)
        self.dof_targets = torch.zeros((self.num_envs, self.num_dofs), device=self.device, dtype=torch.float32)

        # Target pre-grasp handle pose in trunk frame (x_trunk=0, y_trunk=0, z_trunk=0 -> world z=0.30)
        self.trunk_origin = torch.tensor([0.0, 0.0, 0.30], device=self.device, dtype=torch.float32)
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd[:, 0] = 1.0  # +X approach direction toward door handle

        self.prev_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_ori_err = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.stage_completed_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.collision_count_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Per-episode reward component accumulators for monitoring
        self.comp_names = ('dist_progress', 'dist_shaping', 'ori_progress', 'ori_shaping', 'action_rate', 'joint_limit', 'collision')
        self.ep_comp_sums = {k: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32) for k in self.comp_names}
        self.extras: Dict[str, Any] = {}

    def _ee_pos_and_fwd(self) -> Tuple[torch.Tensor, torch.Tensor]:
        ee_pos_world = self.rb_state[:, self.ee_body_idx, 0:3]
        ee_pos_trunk = ee_pos_world - self.trunk_origin.unsqueeze(0)
        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        x_axis = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        x_axis[:, 0] = 1.0
        ee_fwd = _quat_rotate_vec(ee_quat, x_axis)
        return ee_pos_trunk, ee_fwd

    def reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        n = len(env_ids)

        # Log completed episode stats before resetting
        if hasattr(self, '_has_stepped') and self._has_stepped:
            self.extras['episode'] = {
                'success_rate': float(self.stage_completed_buf[env_ids].float().mean().item()),
                'mean_final_dist': float(self.prev_dist[env_ids].mean().item()),
                'mean_final_ori_err': float(self.prev_ori_err[env_ids].mean().item()),
                'mean_collisions': float(self.collision_count_buf[env_ids].float().mean().item()),
            }
            for k in self.comp_names:
                self.extras['episode'][f'rew_{k}'] = float(self.ep_comp_sums[k][env_ids].mean().item())

        # Randomize initial arm pose slightly around ready-to-reach posture (gripper open at -1.0 rad)
        q_init = self.stow_pose.unsqueeze(0).repeat(n, 1)
        q_init[:, 0] = torch.empty(n, device=self.device).uniform_(-0.3, 0.3)
        q_init[:, 1] = torch.empty(n, device=self.device).uniform_(0.35, 0.90)
        q_init[:, 2] = torch.empty(n, device=self.device).uniform_(-0.90, -0.30)
        q_init[:, 3] = torch.empty(n, device=self.device).uniform_(-0.3, 0.3)
        q_init[:, 6] = -1.0  # Gripper open during Stage A reach
        q_init = torch.clamp(q_init, self.dof_lower, self.dof_upper)

        self.dof_pos[env_ids] = q_init
        self.dof_vel[env_ids] = 0.0
        self.dof_targets[env_ids] = q_init

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            n,
        )
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_targets),
            gymtorch.unwrap_tensor(env_ids_int32),
            n,
        )

        # Sample reachable handle pre-grasp target in trunk frame (inside dexterous workspace, away from elbow singularity)
        self.target_pos[env_ids, 0] = torch.empty(n, device=self.device).uniform_(0.38, 0.62)
        self.target_pos[env_ids, 1] = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        self.target_pos[env_ids, 2] = torch.empty(n, device=self.device).uniform_(0.22, 0.52)

        # Target approach vector mostly +X with slight yaw variation
        yaw = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        self.target_fwd[env_ids, 0] = torch.cos(yaw)
        self.target_fwd[env_ids, 1] = torch.sin(yaw)
        self.target_fwd[env_ids, 2] = 0.0

        self.gym.refresh_rigid_body_state_tensor(self.sim)
        ee_pos, ee_fwd = self._ee_pos_and_fwd()
        self.prev_dist[env_ids] = torch.norm(self.target_pos[env_ids] - ee_pos[env_ids], dim=-1)
        self.prev_ori_err[env_ids] = self._compute_ori_err(ee_fwd)[env_ids]

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.hold_steps[env_ids] = 0
        self.stage_completed_buf[env_ids] = False
        self.collision_count_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        for k in self.comp_names:
            self.ep_comp_sums[k][env_ids] = 0.0

        self._compute_observations()

    def _compute_observations(self):
        ee_pos, ee_fwd = self._ee_pos_and_fwd()
        mid = 0.5 * (self.dof_lower + self.dof_upper)
        half = 0.5 * (self.dof_upper - self.dof_lower) + 1e-6
        q_norm = (self.dof_pos - mid) / half
        pos_err = self.target_pos - ee_pos

        self.obs_buf = torch.cat([
            q_norm,                     # 7
            self.dof_vel * 0.2,         # 7
            ee_pos,                     # 3
            self.target_pos,            # 3
            pos_err,                    # 3
            ee_fwd,                     # 3
            self.target_fwd,            # 3
            self.actions,               # 7
        ], dim=-1)

    def step(self, actions: torch.Tensor):
        self._has_stepped = True
        self.prev_actions.copy_(self.actions)
        self.actions = torch.clamp(actions.to(self.device), -1.0, 1.0)

        # Stage A keeps gripper open (-1.0 rad) and constrains wrist roll (joint6) to ±0.20 rad so jaws stay vertical
        self.dof_targets = torch.clamp(self.dof_targets + self.actions * self.max_delta, self.dof_lower, self.dof_upper)
        self.dof_targets[:, 5] = torch.clamp(self.dof_targets[:, 5], -0.20, 0.20)
        self.dof_targets[:, 6] = -1.0
        # Anti-windup: keep target within 2*max_delta of actual joint position (allows gravity compensation lag without run-away)
        self.dof_targets = torch.clamp(self.dof_targets, self.dof_pos - 2.0 * self.max_delta, self.dof_pos + 2.0 * self.max_delta)

        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_targets))

        for _ in range(self.decimation):
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self.episode_length_buf += 1
        self._compute_reward_and_termination()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
        else:
            self._compute_observations()

        return self.obs_buf, None, self.rew_buf, self.reset_buf, self.extras

    def _compute_ori_err(self, ee_fwd: torch.Tensor) -> torch.Tensor:
        """Combined forward (+X) and upright (+Z) error so wrist roll (joint6) stays ~0."""
        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        z_axis = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        z_axis[:, 2] = 1.0
        ee_up = _quat_rotate_vec(ee_quat, z_axis)
        cos_fwd = torch.clamp(torch.sum(ee_fwd * self.target_fwd, dim=-1), -1.0, 1.0)
        cos_up = torch.clamp(ee_up[:, 2], -1.0, 1.0)
        return 0.5 * (torch.acos(cos_fwd) + torch.acos(cos_up))

    def _compute_reward_and_termination(self):
        ee_pos, ee_fwd = self._ee_pos_and_fwd()
        dist = torch.norm(self.target_pos - ee_pos, dim=-1)
        ori_err = self._compute_ori_err(ee_fwd)

        # Trunk / ground self-collision detection
        cf_mag = torch.norm(self.net_cf, dim=-1)
        arm_cf = torch.sum(cf_mag[:, 1:], dim=-1)  # non-trunk links contacting trunk or ground
        collision = arm_cf > 5.0
        self.collision_count_buf += collision.long()

        # Soft joint limit violation
        low_viol = torch.clamp((self.dof_lower + self.soft_margin) - self.dof_pos, min=0.0)
        high_viol = torch.clamp(self.dof_pos - (self.dof_upper - self.soft_margin), min=0.0)
        jl_excess = torch.sum(low_viol[:, :6] + high_viol[:, :6], dim=-1)

        w = self.rcfg['weights']
        clip_p = float(self.rcfg['max_progress_clip'])
        d_prog = torch.clamp(self.prev_dist - dist, -clip_p, clip_p)
        o_prog = torch.clamp(self.prev_ori_err - ori_err, -0.25, 0.25)
        act_rate = torch.sum((self.actions[:, :6] - self.prev_actions[:, :6]) ** 2, dim=-1)

        c_dp = float(w['dist_progress']) * d_prog
        c_ds = float(w['dist_shaping']) * torch.exp(-float(self.rcfg['dist_shaping_k']) * dist)
        # Gate orientation shaping by proximity so the arm cannot farm orientation reward far from the handle
        near_gate = torch.exp(-5.0 * dist)
        c_op = float(w['ori_progress']) * o_prog * near_gate
        c_os = float(w['ori_shaping']) * torch.exp(-float(self.rcfg['ori_shaping_k']) * ori_err) * near_gate
        c_ar = float(w['action_rate']) * act_rate
        c_jl = float(w['joint_limit']) * jl_excess
        c_cl = float(w['collision']) * collision.float()

        self.rew_buf = c_dp + c_ds + c_op + c_os + c_ar + c_jl + c_cl

        for k, v in zip(self.comp_names, (c_dp, c_ds, c_op, c_os, c_ar, c_jl, c_cl)):
            self.ep_comp_sums[k] += v

        # Separate success criterion (distance + orientation + zero collision for N consecutive steps)
        scfg = self.rcfg['success']
        success_step = (dist <= float(scfg['dist_tol_m'])) & (ori_err <= float(scfg['ori_tol_rad'])) & (~collision)
        self.hold_steps = torch.where(success_step, self.hold_steps + 1, torch.zeros_like(self.hold_steps))
        self.stage_completed_buf |= (self.hold_steps >= int(scfg['hold_steps']))

        self.prev_dist.copy_(dist)
        self.prev_ori_err.copy_(ori_err)

        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = self.time_out_buf | collision
        self.extras['time_outs'] = self.time_out_buf


class Z1ReachVecEnvWrapper:
    """Thin VecEnv interface adapter expected by rsl_rl OnPolicyRunner."""

    def __init__(self, env: Z1ReachEnv):
        self.env = env
        self.num_envs = env.num_envs
        self.num_obs = env.num_obs
        self.num_privileged_obs = env.num_privileged_obs
        self.num_actions = env.num_actions
        self.max_episode_length = env.max_episode_length
        self.device = env.device
        self.obs_buf = env.obs_buf
        self.rew_buf = env.rew_buf
        self.reset_buf = env.reset_buf
        self.episode_length_buf = env.episode_length_buf
        self.extras = env.extras

    def get_observations(self):
        return self.env.obs_buf

    def get_privileged_observations(self):
        return None

    def reset(self):
        self.env.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.env.obs_buf, None

    def step(self, actions: torch.Tensor):
        obs, priv, rew, dones, extras = self.env.step(actions)
        self.obs_buf = obs
        self.rew_buf = rew
        self.reset_buf = dones
        self.episode_length_buf = self.env.episode_length_buf
        self.extras = extras
        return obs, priv, rew, dones, extras
