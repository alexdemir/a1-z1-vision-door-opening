"""
Stage C (Handle Operation) — Vectorized Isaac Gym Teacher Environment for Unitree Z1.

Uses an articulated push-door URDF matching src/door_simulation/models/push_door/model.sdf:
  - door_hinge_joint  (revolute +Z, locked at 0.0 rad in Stage C)
  - door_handle_joint (revolute -X, [0..0.7854 rad / 45 deg], spring_stiffness=1.5, damping=0.3)

Hybrid industry-standard control:
  - Arm joints 0..5 driven by integrated delta-q from PPO (wrist roll joint6 clamped
    to [-0.20, +0.20] rad during OPEN_APPROACH and symmetrically unlocked to
    [-0.90, +0.90] rad once grasping so both left- and right-handed doors are supported).
  - Gripper joint 6 driven by the shared sensor-only closed-loop VectorizedGripperController.

Observation space: 39 dims = Stage B's exact 36 dims + [handle_angle_norm, door_angle_norm, fsm_state_norm],
allowing zero-degradation warm-starting of actor.0.weight[:, :36] from Stage B.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import math
from typing import Any, Dict, Tuple

from isaacgym import gymapi, gymtorch
import torch

from arm_control.gripper_controller import VectorizedGripperController
from manipulation_rl.envs.z1_reach_env import Z1_ISAAC_URDF_DIR, Z1_ISAAC_URDF_FILE, _quat_rotate_vec
from manipulation_rl.rewards.base import load_training_config


DOOR_URDF_DIR = REPO_ROOT + '/src/z1_description/urdf'
DOOR_URDF_FILE = 'push_door_isaac.urdf'


def ensure_push_door_isaac_urdf() -> str:
    """Generate articulated push-door URDF matching src/door_simulation/models/push_door/model.sdf."""
    os.makedirs(DOOR_URDF_DIR, exist_ok=True)
    path = os.path.join(DOOR_URDF_DIR, DOOR_URDF_FILE)
    urdf = '''<?xml version="1.0"?>
<robot name="push_door_isaac">
  <link name="frame_link">
    <inertial>
      <origin xyz="0 0 1.0" rpy="0 0 0"/>
      <mass value="40.0"/>
      <inertia ixx="5.0" ixy="0" ixz="0" iyy="5.0" iyz="0" izz="5.0"/>
    </inertial>
    <!-- Left frame post (+Y hinge side) -->
    <visual>
      <origin xyz="0 0.49 1.005" rpy="0 0 0"/>
      <geometry><box size="0.10 0.10 1.99"/></geometry>
      <material name="frame_gray"><color rgba="0.35 0.35 0.38 1.0"/></material>
    </visual>
    <collision>
      <origin xyz="0 0.49 1.005" rpy="0 0 0"/>
      <geometry><box size="0.10 0.10 1.99"/></geometry>
    </collision>
    <!-- Right frame post (-Y latch side) -->
    <visual>
      <origin xyz="0 -0.515 1.005" rpy="0 0 0"/>
      <geometry><box size="0.10 0.10 1.99"/></geometry>
      <material name="frame_gray"><color rgba="0.35 0.35 0.38 1.0"/></material>
    </visual>
    <collision>
      <origin xyz="0 -0.515 1.005" rpy="0 0 0"/>
      <geometry><box size="0.10 0.10 1.99"/></geometry>
    </collision>
    <!-- Top beam -->
    <visual>
      <origin xyz="0 0 2.05" rpy="0 0 0"/>
      <geometry><box size="0.10 1.08 0.10"/></geometry>
      <material name="frame_gray"><color rgba="0.35 0.35 0.38 1.0"/></material>
    </visual>
  </link>

  <!-- Revolute Door Hinge on left edge (y = +0.44m); +Z opens away (+X push), -Z opens toward robot (-X pull) -->
  <joint name="door_hinge_joint" type="revolute">
    <parent link="frame_link"/>
    <child link="door_leaf_link"/>
    <origin xyz="0 0.44 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.8326" upper="1.8326" effort="100.0" velocity="3.0"/>
    <dynamics damping="1.5" friction="0.2"/>
  </joint>

  <!-- Door leaf panel (bottom starts at z=0.30 so vertical randomization never clips ground plane) -->
  <link name="door_leaf_link">
    <inertial>
      <origin xyz="0 -0.44 1.00" rpy="0 0 0"/>
      <mass value="8.0"/>
      <inertia ixx="2.5" ixy="0" ixz="0" iyy="2.0" iyz="0" izz="0.55"/>
    </inertial>
    <visual>
      <origin xyz="0 -0.44 1.00" rpy="0 0 0"/>
      <geometry><box size="0.04 0.88 1.98"/></geometry>
      <material name="door_wood"><color rgba="0.60 0.42 0.24 1.0"/></material>
    </visual>
    <collision>
      <origin xyz="0 -0.44 1.00" rpy="0 0 0"/>
      <geometry><box size="0.04 0.88 1.98"/></geometry>
    </collision>
  </link>

  <!-- Revolute Handle Joint: -X axis rotates +Y lever downward (-Z) for positive angle [0..45 deg] -->
  <joint name="door_handle_joint" type="revolute">
    <parent link="door_leaf_link"/>
    <child link="door_handle_link"/>
    <origin xyz="-0.02 -0.78 0.65" rpy="0 0 0"/>
    <axis xyz="-1 0 0"/>
    <limit lower="0.0" upper="0.7854" effort="20.0" velocity="5.0"/>
    <dynamics damping="0.3" friction="0.05"/>
  </joint>

  <!-- Lever handle matching push_door/model.sdf (stem 6cm + horizontal bar r=1.5cm, L=13cm along +Y) -->
  <link name="door_handle_link">
    <inertial>
      <origin xyz="-0.04 0.05 0" rpy="0 0 0"/>
      <mass value="0.45"/>
      <inertia ixx="0.0012" ixy="0" ixz="0" iyy="0.0005" iyz="0" izz="0.0012"/>
    </inertial>
    <visual>
      <origin xyz="-0.03 0 0" rpy="0 1.5707963 0"/>
      <geometry><cylinder radius="0.014" length="0.06"/></geometry>
      <material name="handle_brass"><color rgba="0.85 0.70 0.10 1.0"/></material>
    </visual>
    <collision>
      <origin xyz="-0.03 0 0" rpy="0 1.5707963 0"/>
      <geometry><cylinder radius="0.014" length="0.06"/></geometry>
    </collision>
    <visual>
      <origin xyz="-0.065 0.065 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="0.015" length="0.13"/></geometry>
      <material name="handle_gold"><color rgba="0.98 0.80 0.08 1.0"/></material>
    </visual>
    <collision>
      <origin xyz="-0.065 0.065 0" rpy="1.5707963 0 0"/>
      <geometry><cylinder radius="0.015" length="0.13"/></geometry>
    </collision>
  </link>
</robot>
'''
    with open(path, 'w', encoding='utf-8') as f:
        f.write(urdf)
    return path


class Z1HandleOpEnv:
    """GPU-accelerated Isaac Gym Stage C (Handle Operation) Teacher environment."""

    def __init__(
        self,
        num_envs: int = 1024,
        cfg_path: str = REPO_ROOT + '/config/training.yaml',
        device: str = 'cuda:0',
        headless: bool = True,
    ):
        self.num_envs = int(num_envs)
        self.device = device
        self.headless = headless
        self.cfg = load_training_config(cfg_path)

        acfg = self.cfg['arm_control']
        self.hcfg = self.cfg['rewards']['handle_operation']
        self.control_dt = 1.0 / float(acfg['control_rate_hz'])  # 0.04 s (25 Hz)
        self.sim_dt = 0.004
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))
        self.max_episode_length = 175  # 7.0 seconds @ 25 Hz

        self.num_robot_dofs = 7
        self.num_door_dofs = 2
        self.total_dofs_per_env = self.num_robot_dofs + self.num_door_dofs
        self.num_obs = 39  # 36 Stage B obs + [handle_angle_norm, door_angle_norm, fsm_state_norm]
        self.num_privileged_obs = None
        self.num_actions = 7

        self.dof_lower = torch.tensor(acfg['lower_limits'], device=self.device, dtype=torch.float32)
        self.dof_upper = torch.tensor(acfg['upper_limits'], device=self.device, dtype=torch.float32)
        self.max_delta = torch.tensor(acfg['max_delta_rad'], device=self.device, dtype=torch.float32)
        self.stow_pose = torch.tensor(acfg['stow_pose'], device=self.device, dtype=torch.float32)

        ensure_push_door_isaac_urdf()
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
                self.viewer, None, gymapi.Vec3(1.1, -1.2, 1.15), gymapi.Vec3(0.35, 0.0, 0.72)
            )
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

        # Load Z1 robot asset
        robot_opts = gymapi.AssetOptions()
        robot_opts.fix_base_link = True
        robot_opts.collapse_fixed_joints = False
        robot_opts.flip_visual_attachments = True  # Unitree .dae meshes require Y-up -> Z-up flip
        robot_opts.disable_gravity = False
        robot_opts.default_dof_drive_mode = gymapi.DOF_MODE_POS
        robot_opts.armature = 0.01
        self.robot_asset = self.gym.load_asset(self.sim, Z1_ISAAC_URDF_DIR, Z1_ISAAC_URDF_FILE, robot_opts)

        self.ee_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'z1_ee_link')
        self.stator_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperStator')
        self.mover_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperMover')
        self.num_robot_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)

        # Load articulated push-door asset
        door_opts = gymapi.AssetOptions()
        door_opts.fix_base_link = True
        door_opts.collapse_fixed_joints = False
        door_opts.disable_gravity = False
        door_opts.default_dof_drive_mode = gymapi.DOF_MODE_POS
        door_opts.armature = 0.005
        self.door_asset = self.gym.load_asset(self.sim, DOOR_URDF_DIR, DOOR_URDF_FILE, door_opts)
        self.num_door_bodies = self.gym.get_asset_rigid_body_count(self.door_asset)
        self.total_bodies_per_env = self.num_robot_bodies + self.num_door_bodies
        self.handle_body_idx = self.num_robot_bodies + self.gym.find_asset_rigid_body_index(
            self.door_asset, 'door_handle_link'
        )
        self.hinge_dof_local_idx = self.gym.find_asset_dof_index(self.door_asset, 'door_hinge_joint')
        self.handle_dof_local_idx = self.gym.find_asset_dof_index(self.door_asset, 'door_handle_joint')

        # Robot PD gains (matching Stage B)
        robot_dof_props = self.gym.get_asset_dof_properties(self.robot_asset)
        kps = [30.0, 120.0, 120.0, 15.0, 8.0, 5.0, 10.0]
        kds = [0.5, 1.5, 1.2, 0.2, 0.08, 0.04, 0.05]
        for i in range(self.num_robot_dofs):
            robot_dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            robot_dof_props['stiffness'][i] = kps[i]
            robot_dof_props['damping'][i] = kds[i]

        # Door DOF properties: hinge physically latched closed (upper=0.001 rad) in Stage C;
        # handle has 1.5 N*m/rad return spring matching push_door/model.sdf.
        door_dof_props = self.gym.get_asset_dof_properties(self.door_asset)
        door_dof_props['driveMode'][self.hinge_dof_local_idx] = gymapi.DOF_MODE_POS
        door_dof_props['lower'][self.hinge_dof_local_idx] = 0.0
        door_dof_props['upper'][self.hinge_dof_local_idx] = 0.001
        door_dof_props['effort'][self.hinge_dof_local_idx] = 5000.0
        door_dof_props['stiffness'][self.hinge_dof_local_idx] = 5000.0
        door_dof_props['damping'][self.hinge_dof_local_idx] = 200.0
        door_dof_props['driveMode'][self.handle_dof_local_idx] = gymapi.DOF_MODE_POS
        door_dof_props['stiffness'][self.handle_dof_local_idx] = 1.5
        door_dof_props['damping'][self.handle_dof_local_idx] = 0.3

        self.envs = []
        self.robot_handles = []
        self.door_handles = []
        spacing = 2.0
        per_row = int(math.sqrt(self.num_envs))
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        robot_pose = gymapi.Transform()
        robot_pose.p = gymapi.Vec3(0.0, 0.0, 0.30)
        door_pose = gymapi.Transform()
        door_pose.p = gymapi.Vec3(0.60, 0.275, 0.0)

        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, lower, upper, per_row)
            # Filter bitmask: robot=1 (no self-col), door=2 (no door internal self-col); (1 & 2) == 0 -> robot collides with door!
            r_h = self.gym.create_actor(env, self.robot_asset, robot_pose, f'z1_{i}', i, 1)
            self.gym.set_actor_dof_properties(env, r_h, robot_dof_props)
            rs_props = self.gym.get_actor_rigid_shape_properties(env, r_h)
            for p in rs_props:
                p.friction = 1.5
            self.gym.set_actor_rigid_shape_properties(env, r_h, rs_props)

            d_h = self.gym.create_actor(env, self.door_asset, door_pose, f'door_{i}', i, 2)
            self.gym.set_actor_dof_properties(env, d_h, door_dof_props)
            ds_props = self.gym.get_actor_rigid_shape_properties(env, d_h)
            for p in ds_props:
                p.friction = 1.4
            self.gym.set_actor_rigid_shape_properties(env, d_h, ds_props)

            self.envs.append(env)
            self.robot_handles.append(r_h)
            self.door_handles.append(d_h)

        self.gym.prepare_sim(self.sim)
        # Prime GPU PhysX pipeline once so the first reset_idx applies indexed resets cleanly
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

        self.all_dof_state = gymtorch.wrap_tensor(dof_state_tensor).view(
            self.num_envs, self.total_dofs_per_env, 2
        )
        self.dof_pos = self.all_dof_state[:, :self.num_robot_dofs, 0]
        self.dof_vel = self.all_dof_state[:, :self.num_robot_dofs, 1]
        self.door_dof_pos = self.all_dof_state[:, self.num_robot_dofs:, 0]
        self.door_dof_vel = self.all_dof_state[:, self.num_robot_dofs:, 1]

        self.rb_state = gymtorch.wrap_tensor(rb_state_tensor).view(
            self.num_envs, self.total_bodies_per_env, 13
        )
        self.net_cf = gymtorch.wrap_tensor(net_cf_tensor).view(
            self.num_envs, self.total_bodies_per_env, 3
        )
        self.root_state = gymtorch.wrap_tensor(root_state_tensor).view(self.num_envs, 2, 13)

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float32)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.prev_actions = torch.zeros_like(self.actions)
        self.all_dof_targets = torch.zeros(
            (self.num_envs, self.total_dofs_per_env), device=self.device, dtype=torch.float32
        )
        self.dof_targets = self.all_dof_targets[:, :self.num_robot_dofs]

        self.trunk_origin = torch.tensor([0.0, 0.0, 0.30], device=self.device, dtype=torch.float32)
        self.local_bar_center = torch.tensor([-0.065, 0.065, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_x = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_y = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_z = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)

        self.z_offset = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd[:, 0] = 1.0

        self.prev_grasp_verified = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.prev_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.best_handle_angle = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.max_handle_angle_ep = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.stage_completed_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.collision_count_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.arm_col_indices = [
            self.gym.find_asset_rigid_body_index(self.robot_asset, n)
            for n in ('link01', 'link02', 'link03', 'link04', 'link05', 'link06')
        ]

        self.comp_names = (
            'pregrasp_align', 'grasp_established', 'grasp_maintained',
            'handle_progress', 'handle_hold', 'lost_grasp',
            'excessive_force', 'action_rate', 'joint_limit', 'collision',
        )
        self.soft_margin = float(self.hcfg.get('soft_limit_margin_rad', 0.15))
        self.ep_comp_sums = {k: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32) for k in self.comp_names}
        self.last_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.last_grip_cf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.gripper_fsm = VectorizedGripperController(self.num_envs, device=self.device)
        self.extras: Dict[str, Any] = {}

    def _ee_frame(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ee_pos_trunk = self.rb_state[:, self.ee_body_idx, 0:3] - self.trunk_origin.unsqueeze(0)
        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        return ee_pos_trunk, _quat_rotate_vec(ee_quat, self.unit_x), _quat_rotate_vec(ee_quat, self.unit_z)

    def _live_handle_frame(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_pos_world = self.rb_state[:, self.handle_body_idx, 0:3]
        h_quat = self.rb_state[:, self.handle_body_idx, 3:7]
        bar_world = h_pos_world + _quat_rotate_vec(h_quat, self.local_bar_center)
        bar_trunk = bar_world - self.trunk_origin.unsqueeze(0)
        h_fwd = _quat_rotate_vec(h_quat, self.unit_x)
        h_left = _quat_rotate_vec(h_quat, self.unit_y)
        h_up = _quat_rotate_vec(h_quat, self.unit_z)
        return bar_trunk, h_fwd, h_left, h_up

    def _update_live_target(self):
        bar_trunk, h_fwd, _, h_up = self._live_handle_frame()
        self.target_pos = bar_trunk - 0.030 * h_fwd + self.z_offset.unsqueeze(-1) * h_up
        self.target_fwd = h_fwd

    def reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        n = len(env_ids)

        if hasattr(self, '_has_stepped') and self._has_stepped:
            handle_q = self.door_dof_pos[env_ids, self.handle_dof_local_idx]
            self.extras['episode'] = {
                'success_rate': float(self.stage_completed_buf[env_ids].float().mean().item()),
                'grasp_active_rate': float(self.prev_grasp_verified[env_ids].float().mean().item()),
                'mean_max_handle_rad': float(self.max_handle_angle_ep[env_ids].mean().item()),
                'mean_end_handle_rad': float(handle_q.mean().item()),
                'mean_final_dist': float(self.last_dist[env_ids].mean().item()),
                'mean_grip_cf_N': float(self.last_grip_cf[env_ids].mean().item()),
                'mean_collisions': float(self.collision_count_buf[env_ids].float().mean().item()),
            }
            for k in self.comp_names:
                self.extras['episode'][f'rew_{k}'] = float(self.ep_comp_sums[k][env_ids].mean().item())

        # Reset robot arm to ready-to-reach posture with gripper open (-1.00 rad)
        q_init = self.stow_pose.unsqueeze(0).repeat(n, 1)
        q_init[:, 0] = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        q_init[:, 1] = torch.empty(n, device=self.device).uniform_(0.40, 0.90)
        q_init[:, 2] = torch.empty(n, device=self.device).uniform_(-0.90, -0.35)
        q_init[:, 3] = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        q_init[:, 6] = float(self.gripper_fsm.cfg.open_rad)
        q_init = torch.clamp(q_init, self.dof_lower, self.dof_upper)
        self.gripper_fsm.reset_idx(env_ids)

        self.dof_pos[env_ids] = q_init
        self.dof_vel[env_ids] = 0.0
        self.door_dof_pos[env_ids] = 0.0
        self.door_dof_vel[env_ids] = 0.0

        self.all_dof_targets[env_ids, :self.num_robot_dofs] = q_init
        self.all_dof_targets[env_ids, self.num_robot_dofs:] = 0.0

        both_actor_indices = torch.cat([env_ids * 2, env_ids * 2 + 1]).to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.all_dof_state), gymtorch.unwrap_tensor(both_actor_indices), 2 * n,
        )
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.all_dof_targets), gymtorch.unwrap_tensor(both_actor_indices), 2 * n,
        )

        # Randomize door root so handle bar rest center spans reachable region around Gazebo geometry (hz=0.50m)
        hx = torch.empty(n, device=self.device).uniform_(0.44, 0.58)
        hy = torch.empty(n, device=self.device).uniform_(-0.16, 0.16)
        hz = torch.empty(n, device=self.device).uniform_(0.32, 0.52)

        # In frame_link frame, rest lever center is at (-0.085, -0.275, +0.800)
        self.root_state[env_ids, 1, 0] = hx + 0.085
        self.root_state[env_ids, 1, 1] = hy + 0.275
        self.root_state[env_ids, 1, 2] = hz + 0.30 - 0.65
        self.root_state[env_ids, 1, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.root_state[env_ids, 1, 7:13] = 0.0

        door_actor_indices = (env_ids * 2 + 1).to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_state), gymtorch.unwrap_tensor(door_actor_indices), n,
        )

        self.z_offset[env_ids] = float(self.gripper_fsm.cfg.approach_z_offset)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self._update_live_target()

        ee_pos, _, _ = self._ee_frame()
        self.prev_dist[env_ids] = torch.norm(self.target_pos[env_ids] - ee_pos[env_ids], dim=-1)
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.prev_grasp_verified[env_ids] = False
        self.best_handle_angle[env_ids] = 0.0
        self.max_handle_angle_ep[env_ids] = 0.0
        self.hold_steps[env_ids] = 0
        self.stage_completed_buf[env_ids] = False
        self.collision_count_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        for k in self.comp_names:
            self.ep_comp_sums[k][env_ids] = 0.0

        self._compute_observations()

    def _compute_observations(self):
        ee_pos, ee_fwd, _ = self._ee_frame()
        mid = 0.5 * (self.dof_lower + self.dof_upper)
        half = 0.5 * (self.dof_upper - self.dof_lower) + 1e-6
        q_norm = (self.dof_pos - mid) / half
        pos_err = self.target_pos - ee_pos

        handle_norm = (self.door_dof_pos[:, self.handle_dof_local_idx] / 0.7854).unsqueeze(-1)
        door_norm = (self.door_dof_pos[:, self.hinge_dof_local_idx] / 1.8326).unsqueeze(-1)
        fsm_norm = (self.gripper_fsm.state.float() * 0.5).unsqueeze(-1)

        self.obs_buf = torch.cat([
            q_norm,
            self.dof_vel * 0.2,
            ee_pos,
            self.target_pos,
            pos_err,
            ee_fwd,
            self.target_fwd,
            self.actions,
            handle_norm,
            door_norm,
            fsm_norm,
        ], dim=-1)

    def step(self, actions: torch.Tensor):
        self._has_stepped = True
        self.prev_actions.copy_(self.actions)
        self.actions = torch.clamp(actions.to(self.device), -1.0, 1.0)

        # Slightly damped arm speed in HOLD (0.75x) for smooth, controlled lever turning
        in_hold = self.gripper_fsm.state == 2
        arm_scale = torch.where(
            in_hold.unsqueeze(-1),
            torch.full((self.num_envs, 1), 0.75, device=self.device),
            torch.ones((self.num_envs, 1), device=self.device),
        )
        self.dof_targets[:, :6] = torch.clamp(
            self.dof_targets[:, :6] + self.actions[:, :6] * (self.max_delta[:6] * arm_scale),
            self.dof_lower[:6],
            self.dof_upper[:6],
        )
        # Symmetric wrist roll limit: [-0.20, +0.20] on approach, [-0.90, +0.90] once grasping
        j6_lim = torch.where(
            self.gripper_fsm.state >= 1,
            torch.full((self.num_envs,), 0.90, device=self.device),
            torch.full((self.num_envs,), 0.20, device=self.device),
        )
        self.dof_targets[:, 5] = torch.clamp(self.dof_targets[:, 5], -j6_lim, j6_lim)
        self.dof_targets[:, :6] = torch.clamp(
            self.dof_targets[:, :6],
            self.dof_pos[:, :6] - 2.0 * self.max_delta[:6],
            self.dof_pos[:, :6] + 2.0 * self.max_delta[:6],
        )

        # Evaluate gripper FSM in the live handle local frame
        ee_pos_pre, ee_fwd_pre, ee_up_pre = self._ee_frame()
        _, h_fwd_pre, h_left_pre, h_up_pre = self._live_handle_frame()
        ori_pre = 0.5 * (
            torch.acos(torch.clamp(torch.sum(ee_fwd_pre * h_fwd_pre, dim=-1), -1.0, 1.0))
            + torch.acos(torch.clamp(torch.sum(ee_up_pre * h_up_pre, dim=-1), -1.0, 1.0))
        )
        err_pre = ee_pos_pre - self.target_pos
        dx_pre = torch.sum(err_pre * h_fwd_pre, dim=-1)
        dy_pre = torch.sum(err_pre * h_left_pre, dim=-1)
        dz_pre = torch.sum(err_pre * h_up_pre, dim=-1)

        q_grip_cmd, fsm_state = self.gripper_fsm.step(
            dx_pre, dy_pre, dz_pre, ori_pre,
            self.dof_pos[:, 6], self.dof_vel[:, 6],
        )
        self.dof_targets[:, 6] = q_grip_cmd
        self.all_dof_targets[:, self.num_robot_dofs:] = 0.0  # hinge locked at 0, handle spring rest at 0

        # Smooth Z-offset ramp along handle_up (-8mm approach -> +6mm pinch at 2mm/step)
        des_z_off = torch.where(
            fsm_state >= 1,
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.grasp_z_offset), device=self.device),
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.approach_z_offset), device=self.device),
        )
        step_z = float(self.gripper_fsm.cfg.z_ramp_step_m)
        self.z_offset += torch.clamp(des_z_off - self.z_offset, -step_z, step_z)

        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.all_dof_targets))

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

        self._update_live_target()
        self.episode_length_buf += 1
        self._compute_reward_and_termination()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
        else:
            self._compute_observations()

        return self.obs_buf, None, self.rew_buf, self.reset_buf, self.extras

    def _compute_reward_and_termination(self):
        ee_pos, ee_fwd, ee_up = self._ee_frame()
        _, h_fwd, h_left, h_up = self._live_handle_frame()

        err_vec = ee_pos - self.target_pos
        dist = torch.norm(err_vec, dim=-1)
        self.last_dist.copy_(dist)

        dx = torch.sum(err_vec * h_fwd, dim=-1)
        dy = torch.sum(err_vec * h_left, dim=-1)
        dz = torch.sum(err_vec * h_up, dim=-1)

        cos_fwd = torch.clamp(torch.sum(ee_fwd * h_fwd, dim=-1), -1.0, 1.0)
        cos_up = torch.clamp(torch.sum(ee_up * h_up, dim=-1), -1.0, 1.0)
        ori_err = 0.5 * (torch.acos(cos_fwd) + torch.acos(cos_up))

        cf_mag = torch.norm(self.net_cf, dim=-1)
        stator_cf = cf_mag[:, self.stator_body_idx]
        mover_cf = cf_mag[:, self.mover_body_idx]
        gripper_cf = stator_cf + mover_cf
        self.last_grip_cf.copy_(gripper_cf)

        arm_col_cf = torch.sum(cf_mag[:, self.arm_col_indices], dim=-1)
        collision = arm_col_cf > 8.0
        self.collision_count_buf += collision.long()

        # Strict verified two-jaw pinch in the live (tilting) handle local frame:
        # - Entering grasp requires BOTH jaws contacting the bar simultaneously (blocks single-jaw leaning).
        # - Once already grasped (prev_grasp_verified), pushing the spring-loaded lever downward transfers
        #   normal force onto the upper jaw (mover) while PhysX leaves a sub-mm gap on the lower jaw (stator),
        #   so maintaining grasp requires >=1 jaw in contact while the bar remains physically wedged inside
        #   the closed mouth (q_grip in [-0.45, -0.05]) and aligned.
        q_grip = self.dof_pos[:, 6]
        both_jaws_contact = (stator_cf > 1.0) & (mover_cf > 1.0)
        any_jaw_contact = (stator_cf > 1.0) | (mover_cf > 1.0)
        jaw_contact_ok = torch.where(self.prev_grasp_verified, any_jaw_contact, both_jaws_contact)
        handle_inside_mouth = (dx >= -0.025) & (dx <= 0.035) & (torch.abs(dz) <= 0.038) & (torch.abs(dy) <= 0.055)
        jaw_closed_on_handle = (q_grip >= -0.45) & (q_grip <= -0.05)
        grasp_verified = (
            handle_inside_mouth
            & (ori_err <= 0.50)
            & jaw_closed_on_handle
            & jaw_contact_ok
            & (~collision)
        )

        handle_angle = self.door_dof_pos[:, self.handle_dof_local_idx]
        self.max_handle_angle_ep = torch.maximum(self.max_handle_angle_ep, handle_angle)

        w = self.hcfg['weights']
        target_rad = float(self.hcfg['success']['target_handle_rad'])
        max_force = float(self.hcfg['max_safe_force_n'])
        excess_force = torch.clamp((gripper_cf - max_force) / max(max_force, 1.0), min=0.0, max=2.0)

        lost_grasp = self.prev_grasp_verified & (~grasp_verified)
        newly_grasped = grasp_verified & (~self.prev_grasp_verified)
        act_rate = torch.sum((self.actions[:, :6] - self.prev_actions[:, :6]) ** 2, dim=-1)

        # Approach & live handle tracking alignment (Stage B continuity)
        d_prog = torch.clamp(self.prev_dist - dist, -0.05, 0.05)
        self.prev_dist.copy_(dist)
        near_gate = torch.exp(-3.0 * dist)
        w_dp = float(w.get('dist_progress', 12.0))
        w_oa = float(w.get('ori_align', 0.45))
        w_zo = float(w.get('z_align_open', 0.60))
        w_zc = float(w.get('z_align_close', 1.20))
        ori_align = w_oa * torch.exp(-2.5 * ori_err) * near_gate
        z_weight = torch.where(self.gripper_fsm.state >= 1, torch.full_like(dz, w_zc), torch.full_like(dz, w_zo))
        z_align = z_weight * torch.exp(-25.0 * torch.abs(dz)) * near_gate
        c_align = (
            float(w['pregrasp_align']) * torch.exp(-float(self.hcfg['align_k']) * dist)
            + w_dp * d_prog
            + ori_align
            + z_align
        )

        # Monotonic one-time handle progress (impossible to farm by oscillating or slapping without grasp)
        new_best = torch.maximum(self.best_handle_angle, handle_angle)
        delta_best = new_best - self.best_handle_angle
        # Only update best_handle_angle when physically grasped so slapping without grasp earns 0 and never steals credit
        self.best_handle_angle = torch.where(grasp_verified, new_best, self.best_handle_angle)
        c_hprog = float(w['handle_progress']) * delta_best * grasp_verified.float()

        # Dense turning shaping + target-angle hold bonus, strictly gated on verified two-jaw grasp
        turn_frac = torch.clamp(handle_angle / max(target_rad, 1e-4), 0.0, 1.15)
        at_target = (handle_angle >= target_rad) & grasp_verified
        c_hhold = float(w['handle_hold']) * (turn_frac * grasp_verified.float() + at_target.float())

        low_viol = torch.clamp((self.dof_lower + self.soft_margin) - self.dof_pos, min=0.0)
        high_viol = torch.clamp(self.dof_pos - (self.dof_upper - self.soft_margin), min=0.0)
        jl_excess = torch.sum(low_viol[:, :6] + high_viol[:, :6], dim=-1)

        c_est = float(w['grasp_established']) * newly_grasped.float()
        c_maint = float(w['grasp_maintained']) * grasp_verified.float()
        c_lost = float(w['lost_grasp']) * lost_grasp.float()
        c_ef = float(w['excessive_force']) * excess_force
        c_ar = float(w['action_rate']) * act_rate
        c_jl = float(w.get('joint_limit', -1.5)) * jl_excess
        c_cl = float(w['collision']) * collision.float()

        self.rew_buf = c_align + c_est + c_maint + c_hprog + c_hhold + c_lost + c_ef + c_ar + c_jl + c_cl

        for k, v in zip(
            self.comp_names,
            (c_align, c_est, c_maint, c_hprog, c_hhold, c_lost, c_ef, c_ar, c_jl, c_cl),
        ):
            self.ep_comp_sums[k] += v

        # Stage C success gate: verified grasp + handle >= target_handle_rad + safe force + no collision for hold_steps
        success_step = at_target & (excess_force == 0.0) & (~collision)
        self.hold_steps = torch.where(success_step, self.hold_steps + 1, torch.zeros_like(self.hold_steps))
        self.stage_completed_buf |= (self.hold_steps >= int(self.hcfg['success']['hold_steps']))
        self.prev_grasp_verified.copy_(grasp_verified)

        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = self.time_out_buf | collision
        self.extras['time_outs'] = self.time_out_buf


class Z1HandleOpVecEnvWrapper:
    """Thin VecEnv interface adapter expected by rsl_rl OnPolicyRunner."""

    def __init__(self, env: Z1HandleOpEnv):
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
