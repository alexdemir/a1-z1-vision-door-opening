"""
Stage B (Grasp) — Vectorized Isaac Gym Teacher Environment for Unitree Z1.

Adds a physical door-lever handle cylinder (r=0.015m, L=0.13m along Y) and
backing door-leaf collision panel (+0.06m behind the handle) matching
src/door_simulation/models/push_door/model.sdf.

Preserves the EXACT 36-dim observation and 7-dim integrated delta-q action
interface from Stage A so Stage A's trained weights warm-start Stage B directly,
with jointGripper (index 6) now unlocked for grasping.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import math
from typing import Any, Dict, Tuple

from isaacgym import gymapi, gymtorch
import numpy as np
import torch

from arm_control.gripper_controller import VectorizedGripperController
from manipulation_rl.rewards.base import load_training_config
from manipulation_rl.envs.z1_reach_env import Z1_ISAAC_URDF_DIR, Z1_ISAAC_URDF_FILE, _quat_rotate_vec


HANDLE_URDF_DIR = REPO_ROOT + '/src/z1_description/urdf'
HANDLE_URDF_FILE = 'door_handle_prop.urdf'


def _ensure_handle_prop_urdf():
    os.makedirs(HANDLE_URDF_DIR, exist_ok=True)
    path = os.path.join(HANDLE_URDF_DIR, HANDLE_URDF_FILE)
    urdf = '''<?xml version="1.0"?>
<robot name="door_handle_prop">
  <link name="handle_base">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="5.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
    <!-- Lever bar: r=0.015m, L=0.13m along Y (matching push_door/model.sdf) -->
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="0.015" length="0.13"/></geometry>
      <material name="gold"><color rgba="0.95 0.78 0.12 1.0"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="0.015" length="0.13"/></geometry>
    </collision>
    <!-- Backing door-leaf panel (+0.085m behind handle, matching push_door/model.sdf) -->
    <visual>
      <origin xyz="0.105 0 0" rpy="0 0 0"/>
      <geometry><box size="0.04 0.50 0.60"/></geometry>
      <material name="wood"><color rgba="0.60 0.42 0.24 1.0"/></material>
    </visual>
    <collision>
      <origin xyz="0.105 0 0" rpy="0 0 0"/>
      <geometry><box size="0.04 0.50 0.60"/></geometry>
    </collision>
  </link>
</robot>
'''
    with open(path, 'w', encoding='utf-8') as f:
        f.write(urdf)
    return path


class Z1GraspEnv:
    """GPU-accelerated Isaac Gym Stage B (Grasp) Teacher environment."""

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
        self.gcfg = self.cfg['rewards']['grasp']
        self.control_dt = 1.0 / float(acfg['control_rate_hz'])  # 0.04s (25 Hz)
        self.sim_dt = 0.004
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))
        self.max_episode_length = 125  # 5.0 seconds @ 25 Hz

        self.num_dofs = 7
        self.num_obs = 36
        self.num_privileged_obs = None
        self.num_actions = 7

        self.dof_lower = torch.tensor(acfg['lower_limits'], device=self.device, dtype=torch.float32)
        self.dof_upper = torch.tensor(acfg['upper_limits'], device=self.device, dtype=torch.float32)
        self.max_delta = torch.tensor(acfg['max_delta_rad'], device=self.device, dtype=torch.float32)
        self.stow_pose = torch.tensor(acfg['stow_pose'], device=self.device, dtype=torch.float32)

        _ensure_handle_prop_urdf()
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
        sim_params.physx.num_position_iterations = 8
        sim_params.physx.num_velocity_iterations = 2
        sim_params.physx.contact_offset = 0.004
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.max_gpu_contact_pairs = 2**20

        self.sim = self.gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
        self.viewer = None
        if not self.headless:
            cam_props = gymapi.CameraProperties()
            self.viewer = self.gym.create_viewer(self.sim, cam_props)
            self.gym.viewer_camera_look_at(
                self.viewer, None, gymapi.Vec3(1.2, -1.0, 1.1), gymapi.Vec3(0.3, 0.0, 0.65)
            )
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

        # Load Z1 robot asset
        robot_opts = gymapi.AssetOptions()
        robot_opts.fix_base_link = True
        robot_opts.collapse_fixed_joints = False
        robot_opts.flip_visual_attachments = True  # Unitree .dae meshes require Y-up -> Z-up flip in Isaac Gym
        robot_opts.disable_gravity = False
        robot_opts.default_dof_drive_mode = gymapi.DOF_MODE_POS
        robot_opts.armature = 0.01
        self.robot_asset = self.gym.load_asset(self.sim, Z1_ISAAC_URDF_DIR, Z1_ISAAC_URDF_FILE, robot_opts)

        self.ee_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'z1_ee_link')
        self.stator_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperStator')
        self.mover_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperMover')
        self.num_robot_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)

        # Load handle prop asset (1 rigid body, fixed in world)
        prop_opts = gymapi.AssetOptions()
        prop_opts.fix_base_link = True
        self.handle_asset = self.gym.load_asset(self.sim, HANDLE_URDF_DIR, HANDLE_URDF_FILE, prop_opts)
        self.num_prop_bodies = self.gym.get_asset_rigid_body_count(self.handle_asset)
        self.total_bodies_per_env = self.num_robot_bodies + self.num_prop_bodies
        self.handle_body_idx = self.num_robot_bodies  # index inside env's rigid body slice

        # High-friction firm gripper (kp=10.0, matched in Gazebo a1_z1_controllers.yaml)
        dof_props = self.gym.get_asset_dof_properties(self.robot_asset)
        kps = [30.0, 120.0, 120.0, 15.0, 8.0, 5.0, 10.0]
        kds = [0.5, 1.5, 1.2, 0.2, 0.08, 0.04, 0.05]
        for i in range(self.num_dofs):
            dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            dof_props['stiffness'][i] = kps[i]
            dof_props['damping'][i] = kds[i]

        self.envs = []
        self.robot_handles = []
        self.prop_handles = []
        spacing = 1.6
        per_row = int(math.sqrt(self.num_envs))
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        robot_pose = gymapi.Transform()
        robot_pose.p = gymapi.Vec3(0.0, 0.0, 0.30)
        prop_pose = gymapi.Transform()
        prop_pose.p = gymapi.Vec3(0.50, 0.0, 0.70)

        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, lower, upper, per_row)
            r_h = self.gym.create_actor(env, self.robot_asset, robot_pose, f'z1_{i}', i, 1)
            self.gym.set_actor_dof_properties(env, r_h, dof_props)

            # Set high friction on gripper jaws
            rs_props = self.gym.get_actor_rigid_shape_properties(env, r_h)
            for p in rs_props:
                p.friction = 1.5
            self.gym.set_actor_rigid_shape_properties(env, r_h, rs_props)

            # Handle prop in collision group i (collides with z1_i's gripper/arm, not other envs)
            p_h = self.gym.create_actor(env, self.handle_asset, prop_pose, f'handle_{i}', i, 0)
            ps_props = self.gym.get_actor_rigid_shape_properties(env, p_h)
            for p in ps_props:
                p.friction = 1.5
            self.gym.set_actor_rigid_shape_properties(env, p_h, ps_props)

            self.envs.append(env)
            self.robot_handles.append(r_h)
            self.prop_handles.append(p_h)

        self.gym.prepare_sim(self.sim)
        # Prime GPU PhysX pipeline once so the very first reset_idx applies DOF & root states cleanly
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)

    def _init_buffers(self):
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rb_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        net_cf_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)

        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor).view(self.num_envs, self.num_dofs, 2)
        self.dof_pos = self.dof_state[..., 0]
        self.dof_vel = self.dof_state[..., 1]

        self.rb_state = gymtorch.wrap_tensor(rb_state_tensor).view(self.num_envs, self.total_bodies_per_env, 13)
        self.net_cf = gymtorch.wrap_tensor(net_cf_tensor).view(self.num_envs, self.total_bodies_per_env, 3)
        self.root_state = gymtorch.wrap_tensor(root_state_tensor).view(self.num_envs, 2, 13)  # 0=robot, 1=handle_prop

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float32)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.prev_actions = torch.zeros_like(self.actions)
        self.dof_targets = torch.zeros((self.num_envs, self.num_dofs), device=self.device, dtype=torch.float32)

        self.trunk_origin = torch.tensor([0.0, 0.0, 0.30], device=self.device, dtype=torch.float32)
        # Store raw handle center (hx, hy, hz); target_pos.z adapts automatically from approach (-12mm) to grasp (+6mm)
        self.handle_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd[:, 0] = 1.0

        self.prev_grasp_verified = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.prev_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.stage_completed_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.collision_count_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Indices of non-gripper arm links (link01..link06) that must NOT collide with door/handle
        self.arm_col_indices = [
            self.gym.find_asset_rigid_body_index(self.robot_asset, n)
            for n in ('link01', 'link02', 'link03', 'link04', 'link05', 'link06')
        ]

        self.comp_names = (
            'pregrasp_align', 'grasp_established', 'grasp_hold',
            'slip_or_drop', 'excessive_force', 'action_rate', 'joint_limit', 'collision',
        )
        self.soft_margin = float(self.gcfg.get('soft_limit_margin_rad', 0.15))
        self.ep_comp_sums = {k: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32) for k in self.comp_names}
        self.last_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.last_grip_cf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.last_grasp_rate = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.gripper_fsm = VectorizedGripperController(self.num_envs, device=self.device)
        self.extras: Dict[str, Any] = {}

    def _ee_pos_and_fwd(self) -> Tuple[torch.Tensor, torch.Tensor]:
        ee_pos_world = self.rb_state[:, self.ee_body_idx, 0:3]
        ee_pos_trunk = ee_pos_world - self.trunk_origin.unsqueeze(0)
        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        x_axis = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        x_axis[:, 0] = 1.0
        return ee_pos_trunk, _quat_rotate_vec(ee_quat, x_axis)

    def reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        n = len(env_ids)

        if hasattr(self, '_has_stepped') and self._has_stepped:
            self.extras['episode'] = {
                'success_rate': float(self.stage_completed_buf[env_ids].float().mean().item()),
                'grasp_active_rate': float(self.prev_grasp_verified[env_ids].float().mean().item()),
                'mean_final_dist': float(self.last_dist[env_ids].mean().item()),
                'mean_q_grip_rad': float(self.dof_pos[env_ids, 6].mean().item()),
                'mean_grip_cf_N': float(self.last_grip_cf[env_ids].mean().item()),
                'mean_collisions': float(self.collision_count_buf[env_ids].float().mean().item()),
            }
            for k in self.comp_names:
                self.extras['episode'][f'rew_{k}'] = float(self.ep_comp_sums[k][env_ids].mean().item())

        # Start from ready-to-reach posture with gripper wide open (-1.1 rad)
        q_init = self.stow_pose.unsqueeze(0).repeat(n, 1)
        q_init[:, 0] = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        q_init[:, 1] = torch.empty(n, device=self.device).uniform_(0.40, 0.90)
        q_init[:, 2] = torch.empty(n, device=self.device).uniform_(-0.90, -0.35)
        q_init[:, 3] = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        q_init[:, 6] = float(self.gripper_fsm.cfg.open_rad)  # Open (-1.00 rad) controlled by closed-loop GraspGripperController
        q_init = torch.clamp(q_init, self.dof_lower, self.dof_upper)
        self.gripper_fsm.reset_idx(env_ids)

        self.dof_pos[env_ids] = q_init
        self.dof_vel[env_ids] = 0.0
        self.dof_targets[env_ids] = q_init

        robot_actor_indices = (env_ids * 2).to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(robot_actor_indices), n,
        )
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_targets), gymtorch.unwrap_tensor(robot_actor_indices), n,
        )

        # Randomize physical handle position in trunk frame (matches Stage A reachable region)
        hx = torch.empty(n, device=self.device).uniform_(0.42, 0.60)
        hy = torch.empty(n, device=self.device).uniform_(-0.20, 0.20)
        hz = torch.empty(n, device=self.device).uniform_(0.26, 0.50)
        # Store physical handle center; start in OPEN_APPROACH at hz - 12mm so lower jaw slides cleanly UNDER handle with 0N collision
        self.handle_pos[env_ids, 0] = hx
        self.handle_pos[env_ids, 1] = hy
        self.handle_pos[env_ids, 2] = hz
        self.target_pos[env_ids, 0] = hx - 0.030
        self.target_pos[env_ids, 1] = hy
        self.target_pos[env_ids, 2] = hz + float(self.gripper_fsm.cfg.approach_z_offset)
        self.target_fwd[env_ids, 0] = 1.0
        self.target_fwd[env_ids, 1] = 0.0
        self.target_fwd[env_ids, 2] = 0.0

        # Move physical handle actor in world frame (root_state index 1 per env)
        self.root_state[env_ids, 1, 0] = hx
        self.root_state[env_ids, 1, 1] = hy
        self.root_state[env_ids, 1, 2] = hz + 0.30
        self.root_state[env_ids, 1, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.root_state[env_ids, 1, 7:13] = 0.0

        prop_actor_indices = (env_ids * 2 + 1).to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_state), gymtorch.unwrap_tensor(prop_actor_indices), n,
        )

        self.gym.refresh_rigid_body_state_tensor(self.sim)
        ee_pos, _ = self._ee_pos_and_fwd()
        self.prev_dist[env_ids] = torch.norm(self.target_pos[env_ids] - ee_pos[env_ids], dim=-1)
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.prev_grasp_verified[env_ids] = False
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
            q_norm,
            self.dof_vel * 0.2,
            ee_pos,
            self.target_pos,
            pos_err,
            ee_fwd,
            self.target_fwd,
            self.actions,
        ], dim=-1)

    def step(self, actions: torch.Tensor):
        self._has_stepped = True
        self.prev_actions.copy_(self.actions)
        self.actions = torch.clamp(actions.to(self.device), -1.0, 1.0)

        # Hybrid industry-standard Stage B:
        # - Arm joints 0..5 use integrated delta-q from PPO (wrist roll joint6 clamped ±0.20 rad)
        # - Compliance while clamped (FSM==HOLD): damp arm delta-q to 0.35x so arm holds rock-steady without yanking off handle
        # - Gripper joint 6 is driven by the shared closed-loop GraspGripperController FSM
        arm_scale = torch.where(
            (self.gripper_fsm.state == 2).unsqueeze(-1),
            torch.full((self.num_envs, 1), 0.60, device=self.device),
            torch.ones((self.num_envs, 1), device=self.device),
        )
        self.dof_targets[:, :6] = torch.clamp(
            self.dof_targets[:, :6] + self.actions[:, :6] * (self.max_delta[:6] * arm_scale),
            self.dof_lower[:6],
            self.dof_upper[:6],
        )
        self.dof_targets[:, 5] = torch.clamp(self.dof_targets[:, 5], -0.20, 0.20)
        self.dof_targets[:, :6] = torch.clamp(
            self.dof_targets[:, :6],
            self.dof_pos[:, :6] - 2.0 * self.max_delta[:6],
            self.dof_pos[:, :6] + 2.0 * self.max_delta[:6],
        )

        ee_pos_pre, ee_fwd_pre = self._ee_pos_and_fwd()
        ee_quat_pre = self.rb_state[:, self.ee_body_idx, 3:7]
        z_ax = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        z_ax[:, 2] = 1.0
        ee_up_pre = _quat_rotate_vec(ee_quat_pre, z_ax)
        ori_pre = 0.5 * (
            torch.acos(torch.clamp(torch.sum(ee_fwd_pre * self.target_fwd, dim=-1), -1.0, 1.0))
            + torch.acos(torch.clamp(ee_up_pre[:, 2], -1.0, 1.0))
        )
        err_pre = ee_pos_pre - self.target_pos
        q_grip_cmd, fsm_state = self.gripper_fsm.step(
            err_pre[:, 0], err_pre[:, 1], err_pre[:, 2], ori_pre,
            self.dof_pos[:, 6], self.dof_vel[:, 6],
        )
        self.dof_targets[:, 6] = q_grip_cmd
        # Smooth ramped Z-offset (-8mm approach -> +2mm pinch at 2mm/step) so arm never yanks off handle
        des_z = self.handle_pos[:, 2] + torch.where(
            fsm_state >= 1,
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.grasp_z_offset), device=self.device),
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.approach_z_offset), device=self.device),
        )
        step_z = float(self.gripper_fsm.cfg.z_ramp_step_m)
        self.target_pos[:, 2] += torch.clamp(des_z - self.target_pos[:, 2], -step_z, step_z)

        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.dof_targets))

        for _ in range(self.decimation):
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)

        if self.viewer is not None:
            self.gym.step_graphics(self.sim)
            self.gym.draw_viewer(self.viewer, self.sim, True)
            self.gym.sync_frame_time(self.sim)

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

    def _compute_reward_and_termination(self):
        ee_pos, ee_fwd = self._ee_pos_and_fwd()
        dist = torch.norm(self.target_pos - ee_pos, dim=-1)
        self.last_dist.copy_(dist)

        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        z_axis = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        z_axis[:, 2] = 1.0
        ee_up = _quat_rotate_vec(ee_quat, z_axis)
        cos_fwd = torch.clamp(torch.sum(ee_fwd * self.target_fwd, dim=-1), -1.0, 1.0)
        # Require upright +Z (not -Z) so joint6 stays near 0 rad instead of hitting ±2.79 rad limit
        cos_up = torch.clamp(ee_up[:, 2], -1.0, 1.0)
        ori_err = 0.5 * (torch.acos(cos_fwd) + torch.acos(cos_up))

        # Separate gripper grasp contact from non-gripper arm collisions!
        cf_mag = torch.norm(self.net_cf, dim=-1)
        stator_cf = cf_mag[:, self.stator_body_idx]
        mover_cf = cf_mag[:, self.mover_body_idx]
        gripper_cf = stator_cf + mover_cf
        self.last_grip_cf.copy_(gripper_cf)

        arm_col_cf = torch.sum(cf_mag[:, self.arm_col_indices], dim=-1)
        collision = arm_col_cf > 8.0
        self.collision_count_buf += collision.long()

        # Verified grasp requires BOTH jaws (stator AND mover) pinching the 13 cm handle bar INSIDE the mouth:
        # dx >= -0.020 guarantees jaw tips extend past handle center hx (blocks poking from front);
        # |dy| <= 0.055 allows grasping anywhere along the 13 cm horizontal lever bar (instead of only dead-center Y).
        err_vec = ee_pos - self.target_pos
        dx, dy, dz = err_vec[:, 0], err_vec[:, 1], err_vec[:, 2]
        q_grip = self.dof_pos[:, 6]
        both_jaws_contact = (stator_cf > 1.0) & (mover_cf > 1.0)
        handle_inside_mouth = (dx >= -0.020) & (dx <= 0.035) & (torch.abs(dz) <= 0.035) & (torch.abs(dy) <= 0.055)
        jaw_closed_on_handle = (q_grip >= -0.45) & (q_grip <= -0.05)
        grasp_verified = (
            handle_inside_mouth
            & (ori_err <= 0.50)
            & jaw_closed_on_handle
            & both_jaws_contact
            & (~collision)
        )

        w = self.gcfg['weights']
        max_force = float(self.gcfg['max_safe_force_n'])
        # Clamp normalized excess force so a single rigid-body PhysX impulse spike never blows up Value loss
        excess_force = torch.clamp((gripper_cf - max_force) / max(max_force, 1.0), min=0.0, max=2.0)
        lost_grasp = self.prev_grasp_verified & (~grasp_verified)
        newly_grasped = grasp_verified & (~self.prev_grasp_verified)
        act_rate = torch.sum((self.actions[:, :6] - self.prev_actions[:, :6]) ** 2, dim=-1)

        d_prog = torch.clamp(self.prev_dist - dist, -0.05, 0.05)
        self.prev_dist.copy_(dist)
        near_gate = torch.exp(-3.0 * dist)
        w_dp = float(w.get('dist_progress', 15.0))
        w_oa = float(w.get('ori_align', 0.35))
        w_zo = float(w.get('z_align_open', 0.60))
        w_zc = float(w.get('z_align_close', 1.20))
        w_ob = float(w.get('outside_bump', -0.15))
        ori_align = w_oa * torch.exp(-2.5 * ori_err) * near_gate
        z_weight = torch.where(self.gripper_fsm.state >= 1, torch.full_like(dz, w_zc), torch.full_like(dz, w_zo))
        z_align = z_weight * torch.exp(-25.0 * torch.abs(dz)) * near_gate
        dy_bar = torch.clamp(torch.abs(dy) - 0.045, min=0.0)
        dist_bar = torch.sqrt(dx * dx + dy_bar * dy_bar + dz * dz + 1e-8)
        outside_bump_pen = w_ob * ((dist_bar > 0.080) & (gripper_cf > 20.0)).float()
        c_align = (
            float(w['pregrasp_align']) * torch.exp(-float(self.gcfg['align_k']) * dist)
            + w_dp * d_prog
            + ori_align
            + z_align
            + outside_bump_pen
        )
        low_viol = torch.clamp((self.dof_lower + self.soft_margin) - self.dof_pos, min=0.0)
        high_viol = torch.clamp(self.dof_pos - (self.dof_upper - self.soft_margin), min=0.0)
        jl_excess = torch.sum(low_viol[:, :6] + high_viol[:, :6], dim=-1)

        c_est = float(w['grasp_established']) * newly_grasped.float()
        c_hold = float(w['grasp_hold']) * grasp_verified.float()
        c_slip = float(w['slip_or_drop']) * lost_grasp.float()
        c_ef = float(w['excessive_force']) * excess_force
        c_ar = float(w['action_rate']) * act_rate
        c_jl = float(w.get('joint_limit', -1.5)) * jl_excess
        c_cl = float(w['collision']) * collision.float()

        self.rew_buf = c_align + c_est + c_hold + c_slip + c_ef + c_ar + c_jl + c_cl

        for k, v in zip(self.comp_names, (c_align, c_est, c_hold, c_slip, c_ef, c_ar, c_jl, c_cl)):
            self.ep_comp_sums[k] += v

        # Stage B success gate: verified grasp + safe force + no collision for hold_steps consecutive steps
        success_step = grasp_verified & (excess_force == 0.0) & (~collision)
        self.hold_steps = torch.where(success_step, self.hold_steps + 1, torch.zeros_like(self.hold_steps))
        self.stage_completed_buf |= (self.hold_steps >= int(self.gcfg['success']['hold_steps']))
        self.prev_grasp_verified.copy_(grasp_verified)

        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = self.time_out_buf | collision
        self.extras['time_outs'] = self.time_out_buf


class Z1GraspVecEnvWrapper:
    """Thin VecEnv interface adapter expected by rsl_rl OnPolicyRunner."""

    def __init__(self, env: Z1GraspEnv):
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
