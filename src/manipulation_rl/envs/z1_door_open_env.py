"""
Stage D (Door Opening — Push & Pull) — Vectorized Isaac Gym Teacher Environment.

Supports BOTH push (+1, +X opening) and pull (-1, -X opening) doors in a single
40-dim observation policy:
  - 39 Stage C dims + door_dir (+1.0 push, -1.0 pull)
  - Physical mechanical latch: door_hinge_joint is locked at 0.0 rad until
    door_handle_joint >= 0.42 rad (24 deg), or door has already swung past
    the strike plate (|door_angle| > 0.05 rad).
  - Frame stop: prevents opening in the wrong direction (door_dir * door_q < 0).

Warm-starts directly from Stage C (39->7) with column 39 zero-initialized.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import math
from typing import Any, Dict, Tuple

from isaacgym import gymapi, gymtorch
import torch

from arm_control.gripper_controller import VectorizedGripperController
from manipulation_rl.envs.z1_handle_env import (
    DOOR_URDF_DIR,
    DOOR_URDF_FILE,
    ensure_push_door_isaac_urdf,
)
from manipulation_rl.envs.z1_reach_env import Z1_ISAAC_URDF_DIR, Z1_ISAAC_URDF_FILE, _quat_rotate_vec
from manipulation_rl.rewards.base import load_training_config


def _rot_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return _quat_rotate_vec(torch.cat([-q[:, :3], q[:, 3:4]], dim=-1), v)


class Z1DoorOpenEnv:
    """GPU-accelerated Isaac Gym Stage D (Push & Pull Door Opening) Teacher environment."""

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
        self.dcfg = self.cfg['rewards']['door_opening']
        self.control_dt = 1.0 / float(acfg['control_rate_hz'])  # 0.04 s (25 Hz)
        self.sim_dt = 0.004
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))
        self.max_episode_length = 225  # 9.0 seconds @ 25 Hz (reach + grasp + unlatch + open)

        self.num_robot_dofs = 7
        self.num_door_dofs = 2
        self.total_dofs_per_env = self.num_robot_dofs + self.num_door_dofs
        self.num_obs = 40  # 39 Stage C obs + door_dir (+1 push, -1 pull)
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

        robot_opts = gymapi.AssetOptions()
        robot_opts.fix_base_link = True
        robot_opts.collapse_fixed_joints = False
        robot_opts.flip_visual_attachments = True
        robot_opts.disable_gravity = False
        robot_opts.default_dof_drive_mode = gymapi.DOF_MODE_POS
        robot_opts.armature = 0.01
        self.robot_asset = self.gym.load_asset(self.sim, Z1_ISAAC_URDF_DIR, Z1_ISAAC_URDF_FILE, robot_opts)

        self.ee_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'z1_ee_link')
        self.stator_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperStator')
        self.mover_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperMover')
        self.num_robot_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)

        door_opts = gymapi.AssetOptions()
        door_opts.fix_base_link = True
        door_opts.collapse_fixed_joints = False
        door_opts.disable_gravity = False
        door_opts.default_dof_drive_mode = gymapi.DOF_MODE_POS
        door_opts.armature = 0.005
        # Handle height is randomised by moving the whole door, so this env keeps the raised leaf (30 cm floor gap):
        # the full-height leaf used by the walking env would be pushed into the ground.
        door_file = str(self.dcfg.get('door_urdf_file', DOOR_URDF_FILE))
        self.door_asset = self.gym.load_asset(self.sim, DOOR_URDF_DIR, door_file, door_opts)
        self.num_door_bodies = self.gym.get_asset_rigid_body_count(self.door_asset)
        self.total_bodies_per_env = self.num_robot_bodies + self.num_door_bodies
        self.leaf_body_idx = self.num_robot_bodies + self.gym.find_asset_rigid_body_index(
            self.door_asset, 'door_leaf_link'
        )
        self.handle_body_idx = self.num_robot_bodies + self.gym.find_asset_rigid_body_index(
            self.door_asset, 'door_handle_link'
        )
        self.hinge_dof_local_idx = self.gym.find_asset_dof_index(self.door_asset, 'door_hinge_joint')
        self.handle_dof_local_idx = self.gym.find_asset_dof_index(self.door_asset, 'door_handle_joint')

        robot_dof_props = self.gym.get_asset_dof_properties(self.robot_asset)
        kps = [30.0, 120.0, 120.0, 15.0, 8.0, 5.0, 10.0]
        kds = [0.5, 1.5, 1.2, 0.2, 0.08, 0.04, 0.05]
        for i in range(self.num_robot_dofs):
            robot_dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            robot_dof_props['stiffness'][i] = kps[i]
            robot_dof_props['damping'][i] = kds[i]

        # Door hinge uses DOF_MODE_EFFORT so GPU torque simulates both the mechanical latch lock and frame stop!
        # Door handle keeps DOF_MODE_POS spring return (1.5 N*m/rad) matching push_door/model.sdf.
        door_dof_props = self.gym.get_asset_dof_properties(self.door_asset)
        door_dof_props['driveMode'][self.hinge_dof_local_idx] = gymapi.DOF_MODE_EFFORT
        door_dof_props['lower'][self.hinge_dof_local_idx] = -1.8326
        door_dof_props['upper'][self.hinge_dof_local_idx] = 1.8326
        door_dof_props['effort'][self.hinge_dof_local_idx] = 500.0
        door_dof_props['stiffness'][self.hinge_dof_local_idx] = 0.0
        door_dof_props['damping'][self.hinge_dof_local_idx] = 0.8
        door_dof_props['friction'][self.hinge_dof_local_idx] = 0.0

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
        door_x = float(self.dcfg.get('door_pose_x', 0.60))
        door_pose.p = gymapi.Vec3(door_x, 0.275, 0.0)

        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, lower, upper, per_row)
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
        self.prev_path = torch.zeros(self.num_envs, device=self.device)
        self.path_fresh = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.prev_actions = torch.zeros_like(self.actions)
        self.all_dof_targets = torch.zeros(
            (self.num_envs, self.total_dofs_per_env), device=self.device, dtype=torch.float32
        )
        self.all_dof_efforts = torch.zeros(
            (self.num_envs, self.total_dofs_per_env), device=self.device, dtype=torch.float32
        )
        self.dof_targets = self.all_dof_targets[:, :self.num_robot_dofs]

        self.trunk_origin = torch.tensor([0.0, 0.0, 0.30], device=self.device, dtype=torch.float32)
        self.local_bar_center = torch.tensor([-0.065, 0.065, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_x = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_y = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_z = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)

        # +1.0 = push door (+X opening), -1.0 = pull door (-X opening)
        self.door_dir = torch.ones(self.num_envs, device=self.device, dtype=torch.float32)
        self.unlatched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.z_offset = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.target_fwd[:, 0] = 1.0

        self.prev_grasp_verified = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.prev_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.best_handle_angle = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.max_handle_angle_ep = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.best_door_open = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.max_door_open_ep = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.stage_completed_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.collision_count_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.arm_col_indices = [
            self.gym.find_asset_rigid_body_index(self.robot_asset, n)
            for n in ('link01', 'link02', 'link03', 'link04', 'link05', 'link06')
        ]

        self.comp_names = (
            'pregrasp_align', 'grasp_established', 'grasp_maintained',
            'handle_progress', 'handle_hold', 'door_progress', 'door_hold',
            'unlatched_push', 'lost_grasp', 'excessive_force', 'action_rate',
            'joint_limit', 'collision', 'open_jaw_press', 'jaw_tilt',
        )
        # Grip-first design: the door only pays when it was unlatched by a real two-jaw grip
        self.require_grip = bool(self.dcfg.get('require_grip_to_open', False))
        self.grip_unlatched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.was_unlatched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.ever_grip = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.grip_open_ep = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.any_open_ep = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.close_tilt = torch.full((self.num_envs,), -1.0, device=self.device)
        self.open_jaw_lever = torch.zeros(self.num_envs, device=self.device)
        self._last_rates: Dict[str, float] = {}
        self.soft_margin = float(self.dcfg.get('soft_limit_margin_rad', 0.15))
        self.unlatch_rad = float(self.dcfg.get('unlatch_handle_rad', 0.42))
        self.ep_comp_sums = {k: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32) for k in self.comp_names}
        self.last_dist = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.last_grip_cf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.gripper_fsm = VectorizedGripperController(self.num_envs, device=self.device)
        self.gripper_fsm.cfg.dz_tol = float(self.dcfg.get('jaw_close_dz_m', self.gripper_fsm.cfg.dz_tol))
        self.gripper_fsm.cfg.ori_tol = float(self.dcfg.get('jaw_close_ori_rad', self.gripper_fsm.cfg.ori_tol))
        self.extras: Dict[str, Any] = {}

    def _trunk_pos(self) -> torch.Tensor:
        return self.trunk_origin.unsqueeze(0)  # bolted base

    def _ee_frame(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Trunk frame (the trunk may be tilted)
        tq = self.root_state[:, 0, 3:7]
        ee_pos_trunk = _rot_inv(tq, self.rb_state[:, self.ee_body_idx, 0:3] - self._trunk_pos())
        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        return ee_pos_trunk, _rot_inv(tq, _quat_rotate_vec(ee_quat, self.unit_x)), _rot_inv(tq, _quat_rotate_vec(ee_quat, self.unit_z))

    def _live_handle_frame(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_pos_world = self.rb_state[:, self.handle_body_idx, 0:3]
        h_quat = self.rb_state[:, self.handle_body_idx, 3:7]
        bar_world = h_pos_world + _quat_rotate_vec(h_quat, self.local_bar_center)
        tq = self.root_state[:, 0, 3:7]
        bar_trunk = _rot_inv(tq, bar_world - self._trunk_pos())
        h_fwd = _rot_inv(tq, _quat_rotate_vec(h_quat, self.unit_x))
        h_left = _rot_inv(tq, _quat_rotate_vec(h_quat, self.unit_y))
        h_up = _rot_inv(tq, _quat_rotate_vec(h_quat, self.unit_z))
        return bar_trunk, h_fwd, h_left, h_up

    def _update_live_target(self):
        bar_trunk, h_fwd, _, h_up = self._live_handle_frame()
        door_q = self.door_dof_pos[:, self.hinge_dof_local_idx]
        open_angle = torch.clamp(self.door_dir * door_q, min=0.0)
        target_door_rad = float(self.dcfg['success']['target_door_rad'])
        # Once unlatched and below target angle, taper virtual lead smoothly to 0 at target_door_rad
        # so the gripper stops pulling/pushing past the bar once open and holds grasp cleanly.
        taper = torch.clamp(1.0 - open_angle / max(float(self.dcfg.get('lead_taper_rad', target_door_rad)), 1e-4), 0.0, 1.0)
        lead_x = torch.where(self.unlatched, 0.025 * self.door_dir * taper, torch.zeros_like(self.door_dir))
        self.target_pos = bar_trunk + (lead_x - 0.030).unsqueeze(-1) * h_fwd + self.z_offset.unsqueeze(-1) * h_up
        self.target_fwd = h_fwd

    def _apply_latch_and_stop_torques(self):
        """Enforce mechanical latch lock (until handle >= 0.42 rad) and frame stop (prevent wrong-dir swing)."""
        h_idx = self.num_robot_dofs + self.hinge_dof_local_idx
        door_q = self.door_dof_pos[:, self.hinge_dof_local_idx]
        door_dq = self.door_dof_vel[:, self.hinge_dof_local_idx]
        handle_q = self.door_dof_pos[:, self.handle_dof_local_idx]

        # Realistic latch: open only while handle >= unlatch_rad OR door leaf is already past strike plate (> 0.05 rad)
        self.unlatched = (handle_q >= self.unlatch_rad) | (torch.abs(door_q) > 0.05)
        still_latched = ~self.unlatched
        wrong_dir = (self.door_dir * door_q) < -0.002

        lock_mask = still_latched | wrong_dir
        tau_lock = torch.clamp(-6000.0 * door_q - 120.0 * door_dq, -500.0, 500.0)
        self.all_dof_efforts.zero_()
        self.all_dof_efforts[:, h_idx] = torch.where(lock_mask, tau_lock, torch.zeros_like(tau_lock))
        self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.all_dof_efforts))

    def reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        n = len(env_ids)

        self._log_episode(env_ids)

        # Alternate 50% push (+1.0) and 50% pull (-1.0) doors
        rand_sign = torch.where(
            torch.rand(n, device=self.device) >= float(self.dcfg.get('pull_prob', 0.5)),
            torch.ones(n, device=self.device),
            -torch.ones(n, device=self.device),
        )
        self.door_dir[env_ids] = rand_sign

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

        # Randomize door root within reachable range (hx 0.46..0.56 avoids shoulder self-squeeze on Pull)
        hx = torch.empty(n, device=self.device).uniform_(0.46, 0.56)
        hy = torch.empty(n, device=self.device).uniform_(-0.14, 0.14)
        hz_min = float(self.dcfg.get('handle_z_min_trunk', 0.34))
        hz_max = float(self.dcfg.get('handle_z_max_trunk', 0.50))
        urdf_handle_z = float(self.dcfg.get('urdf_handle_z', 0.65))
        hz = torch.empty(n, device=self.device).uniform_(hz_min, hz_max)

        self.root_state[env_ids, 1, 0] = hx + 0.085
        self.root_state[env_ids, 1, 1] = hy + 0.275
        self.root_state[env_ids, 1, 2] = hz + 0.30 - urdf_handle_z
        self.root_state[env_ids, 1, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.root_state[env_ids, 1, 7:13] = 0.0

        # Random trunk roll/pitch (fixed per episode): in deployment the arm sits on a trunk that is never level
        tilt = math.radians(float(self.dcfg.get('trunk_tilt_deg', 0.0)))
        half = 0.5 * torch.empty((n, 2), device=self.device).uniform_(-1.0, 1.0) * tilt
        cr, sr, cp, sp = torch.cos(half[:, 0]), torch.sin(half[:, 0]), torch.cos(half[:, 1]), torch.sin(half[:, 1])
        self.root_state[env_ids, 0, 3:7] = torch.stack([sr * cp, cr * sp, -sr * sp, cr * cp], dim=-1)
        self.root_state[env_ids, 0, 0:3] = self.trunk_origin
        self.root_state[env_ids, 0, 7:13] = 0.0

        root_actor_indices = torch.cat([env_ids * 2, env_ids * 2 + 1]).to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_state), gymtorch.unwrap_tensor(root_actor_indices), 2 * n,
        )

        self.unlatched[env_ids] = False
        self.z_offset[env_ids] = float(self.gripper_fsm.cfg.approach_z_offset)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self._update_live_target()

        ee_pos, _, _ = self._ee_frame()
        self.prev_dist[env_ids] = torch.norm(self.target_pos[env_ids] - ee_pos[env_ids], dim=-1)
        self._clear_episode(env_ids)

        self._compute_observations()

    def _log_episode(self, env_ids: torch.Tensor):
        if hasattr(self, '_has_stepped') and self._has_stepped:
            push_m = self.door_dir[env_ids] > 0
            pull_m = ~push_m
            push_sr = float(self.stage_completed_buf[env_ids][push_m].float().mean().item()) if push_m.any() else 0.0
            pull_sr = float(self.stage_completed_buf[env_ids][pull_m].float().mean().item()) if pull_m.any() else 0.0
            self.extras['episode'] = {
                'success_rate': float(self.stage_completed_buf[env_ids].float().mean().item()),
                'push_success_rate': push_sr,
                'pull_success_rate': pull_sr,
                'grasp_active_rate': float(self.prev_grasp_verified[env_ids].float().mean().item()),
                'unlatch_rate': float(self.unlatched[env_ids].float().mean().item()),
                'mean_max_handle_rad': float(self.max_handle_angle_ep[env_ids].mean().item()),
                'mean_max_door_rad': float(self.max_door_open_ep[env_ids].mean().item()),
                'mean_final_dist': float(self.last_dist[env_ids].mean().item()),
                'mean_collisions': float(self.collision_count_buf[env_ids].float().mean().item()),
            }
            closed = self.close_tilt[env_ids] >= 0
            for name, vals, mask in (
                ('push_gripped', self.ever_grip[env_ids], push_m), ('pull_gripped', self.ever_grip[env_ids], pull_m),
                ('push_grip_open', self.grip_open_ep[env_ids], push_m), ('pull_grip_open', self.grip_open_ep[env_ids], pull_m),
                ('push_any_open', self.any_open_ep[env_ids], push_m), ('pull_any_open', self.any_open_ep[env_ids], pull_m),
                ('jaw_tilt_deg', torch.rad2deg(self.close_tilt[env_ids]), closed),
                ('open_jaw_lever_deg', torch.rad2deg(self.open_jaw_lever[env_ids]), torch.ones_like(closed)),
            ):
                if mask.any():
                    self._last_rates[name] = float(vals[mask].float().mean().item())
                self.extras['episode'][name] = self._last_rates.get(name, 0.0)
            for k in self.comp_names:
                self.extras['episode'][f'rew_{k}'] = float(self.ep_comp_sums[k][env_ids].mean().item())

    def _clear_episode(self, env_ids: torch.Tensor):
        self.path_fresh[env_ids] = True
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.prev_grasp_verified[env_ids] = False
        for buf in (self.grip_unlatched, self.was_unlatched, self.ever_grip, self.grip_open_ep, self.any_open_ep):
            buf[env_ids] = False
        self.close_tilt[env_ids] = -1.0
        self.open_jaw_lever[env_ids] = 0.0
        self.best_handle_angle[env_ids] = 0.0
        self.max_handle_angle_ep[env_ids] = 0.0
        self.best_door_open[env_ids] = 0.0
        self.max_door_open_ep[env_ids] = 0.0
        self.hold_steps[env_ids] = 0
        self.stage_completed_buf[env_ids] = False
        self.collision_count_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        for k in self.comp_names:
            self.ep_comp_sums[k][env_ids] = 0.0

    def _compute_observations(self):
        ee_pos, ee_fwd, _ = self._ee_frame()
        mid = 0.5 * (self.dof_lower + self.dof_upper)
        half = 0.5 * (self.dof_upper - self.dof_lower) + 1e-6
        q_norm = (self.dof_pos - mid) / half
        pos_err = self.target_pos - ee_pos

        handle_norm = (self.door_dof_pos[:, self.handle_dof_local_idx] / 0.7854).unsqueeze(-1)
        door_norm = (self.door_dof_pos[:, self.hinge_dof_local_idx] / 1.8326).unsqueeze(-1)
        fsm_norm = (self.gripper_fsm.state.float() * 0.5).unsqueeze(-1)
        dir_obs = self.door_dir.unsqueeze(-1)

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
            dir_obs,
        ], dim=-1)
        nz = float(self.dcfg.get('obs_noise', 0.0))
        if nz > 0.0:
            sigma = torch.zeros(self.num_obs, device=self.device)
            sigma[0:7] = 0.01       # normalised joint position
            sigma[7:14] = 0.02      # joint velocity * 0.2
            sigma[14:23] = 0.004    # hand position, handle position, their difference [m]
            sigma[23:29] = 0.02     # hand / handle directions
            sigma[36:38] = 0.02     # lever and door angle
            self.obs_buf = self.obs_buf + nz * sigma * torch.randn_like(self.obs_buf)

    def step(self, actions: torch.Tensor, override_q_grip: torch.Tensor = None, override_fsm_state: torch.Tensor = None):
        self._has_stepped = True
        self.prev_actions.copy_(self.actions)
        self.actions = torch.clamp(actions.to(self.device), -1.0, 1.0)

        in_hold_turning = (self.gripper_fsm.state == 2) & (~self.unlatched)
        arm_scale = torch.where(
            in_hold_turning.unsqueeze(-1),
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

        if override_q_grip is not None and override_fsm_state is not None:
            q_grip_cmd = override_q_grip
            fsm_state = override_fsm_state
            self.gripper_fsm.state.copy_(fsm_state)
        else:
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
        self.all_dof_targets[:, self.num_robot_dofs:] = 0.0

        des_z_off = torch.where(
            fsm_state >= 1,
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.grasp_z_offset), device=self.device),
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.approach_z_offset), device=self.device),
        )
        step_z = float(self.gripper_fsm.cfg.z_ramp_step_m)
        self.z_offset += torch.clamp(des_z_off - self.z_offset, -step_z, step_z)

        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.all_dof_targets))

        for _ in range(self.decimation):
            self._apply_latch_and_stop_torques()
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)

        if self.viewer is not None:
            self.gym.step_graphics(self.sim)
            self.gym.draw_viewer(self.viewer, self.sim, True)
            self.gym.sync_frame_time(self.sim)

        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self._update_live_target()
        self.episode_length_buf += 1
        self._compute_reward_and_termination()

        dones_out = self.reset_buf.clone()  # reset_idx clears reset_buf; PPO must still see the episode end
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
        else:
            self._compute_observations()

        return self.obs_buf, None, self.rew_buf, dones_out, self.extras

    def _compute_reward_and_termination(self):
        ee_pos, ee_fwd, ee_up = self._ee_frame()
        bar_trunk, h_fwd, h_left, h_up = self._live_handle_frame()

        err_vec = ee_pos - self.target_pos
        dist = torch.norm(err_vec, dim=-1)
        self.last_dist.copy_(dist)

        # Measure physical mouth containment against the TRUE handle bar (not the virtual lead target)
        true_bar_target = bar_trunk - 0.030 * h_fwd + self.z_offset.unsqueeze(-1) * h_up
        true_err_vec = ee_pos - true_bar_target
        dx = torch.sum(true_err_vec * h_fwd, dim=-1)
        dy = torch.sum(true_err_vec * h_left, dim=-1)
        dz = torch.sum(true_err_vec * h_up, dim=-1)

        cos_fwd = torch.clamp(torch.sum(ee_fwd * h_fwd, dim=-1), -1.0, 1.0)
        cos_up = torch.clamp(torch.sum(ee_up * h_up, dim=-1), -1.0, 1.0)
        ori_err = 0.5 * (torch.acos(cos_fwd) + torch.acos(cos_up))

        cf_mag = torch.norm(self.net_cf, dim=-1)
        stator_cf = cf_mag[:, self.stator_body_idx]
        mover_cf = cf_mag[:, self.mover_body_idx]
        gripper_cf = stator_cf + mover_cf
        leaf_cf = cf_mag[:, self.leaf_body_idx]
        self.last_grip_cf.copy_(gripper_cf)

        arm_col_cf = torch.sum(cf_mag[:, self.arm_col_indices], dim=-1)
        collision = arm_col_cf > 8.0
        self.collision_count_buf += collision.long()

        q_grip = self.dof_pos[:, 6]
        handle_angle = self.door_dof_pos[:, self.handle_dof_local_idx]
        door_angle = self.door_dof_pos[:, self.hinge_dof_local_idx]
        door_dq = self.door_dof_vel[:, self.hinge_dof_local_idx]
        open_angle = torch.clamp(self.door_dir * door_angle, min=0.0)
        self.max_handle_angle_ep = torch.maximum(self.max_handle_angle_ep, handle_angle)
        self.max_door_open_ep = torch.maximum(self.max_door_open_ep, open_angle)

        both_jaws_contact = (stator_cf > 1.0) & (mover_cf > 1.0)
        any_jaw_contact = (stator_cf > 1.0) | (mover_cf > 1.0)
        jaw_contact_ok = torch.where(self.prev_grasp_verified, any_jaw_contact, both_jaws_contact)
        handle_inside_mouth = (dx >= -0.035) & (dx <= 0.045) & (torch.abs(dz) <= 0.042) & (torch.abs(dy) <= 0.065)
        jaw_closed_on_handle = (q_grip >= -0.50) & (q_grip <= -0.05)
        ori_limit = torch.where(open_angle > 0.05, torch.full_like(ori_err, 0.70), torch.full_like(ori_err, 0.50))
        grasp_verified = (
            handle_inside_mouth
            & (ori_err <= ori_limit)
            & jaw_closed_on_handle
            & jaw_contact_ok
            & (~collision)
        )

        # Was the latch released by a real grip? Decided at the moment it releases; a re-latched door gets a new chance.
        first_grip = grasp_verified & (~self.ever_grip)
        self.ever_grip |= grasp_verified
        gripping = grasp_verified | (self.ever_grip & (self.gripper_fsm.state == 2))
        newly_unlatched = self.unlatched & (~self.was_unlatched)
        self.grip_unlatched = torch.where(newly_unlatched, gripping, self.grip_unlatched & self.unlatched)
        self.was_unlatched.copy_(self.unlatched)
        grip_ok = self.grip_unlatched if self.require_grip else torch.ones_like(self.grip_unlatched)
        first_close = (self.close_tilt < 0) & (self.gripper_fsm.state >= 1)
        self.close_tilt = torch.where(first_close, ori_err, self.close_tilt)
        self.open_jaw_lever = torch.where((self.gripper_fsm.state == 0) & (open_angle < 0.05),
                                          torch.maximum(self.open_jaw_lever, handle_angle), self.open_jaw_lever)

        w = self.dcfg['weights']
        target_door_rad = float(self.dcfg['success']['target_door_rad'])
        max_force = float(self.dcfg['max_safe_force_n'])
        excess_force = torch.clamp((gripper_cf - max_force) / max(max_force, 1.0), min=0.0, max=2.0)

        lost_grasp = self.prev_grasp_verified & (~grasp_verified)
        newly_grasped = grasp_verified & (~self.prev_grasp_verified)
        act_rate = torch.sum((self.actions[:, :6] - self.prev_actions[:, :6]) ** 2, dim=-1)

        d_prog = torch.clamp(self.prev_dist - dist, -0.05, 0.05)
        self.prev_dist.copy_(dist)
        # Optional path distance: a hand that is not level with the lever must first return to the point `path_front_m`
        # in front of it, so diving under the lever costs progress and backing out earns it. It is a pure function of
        # the hand position and is always charged, so moving back and forth sums to zero.
        path_front = float(self.dcfg.get('path_front_m', 0.0))
        c_path = c_jam = torch.zeros_like(dist)
        if path_front > 0.0:
            ahead = -dx
            off = torch.sqrt((0.6 * dy) ** 2 + dz ** 2)
            mis = torch.clamp((off - float(self.dcfg.get('path_tol_m', 0.03))) / 0.03, 0.0, 1.0)
            path = (1.0 - mis) * torch.norm(true_err_vec, dim=-1) + mis * (torch.sqrt((ahead - path_front) ** 2 + off ** 2) + path_front)
            self.prev_path = torch.where(self.path_fresh, path, self.prev_path)
            self.path_fresh[:] = False
            c_path = float(w.get('path_progress', 0.0)) * (self.prev_path - path)
            self.prev_path = path.clone()
            c_jam = float(w.get('misplaced_near', 0.0)) * mis * ((ahead < 0.08) & (self.gripper_fsm.state == 0) & (open_angle < 0.05)).float()
        near_gate = torch.exp(-3.0 * dist)
        w_dp = float(w.get('dist_progress', 12.0))
        w_oa = float(w.get('ori_align', 0.45))
        w_zo = float(w.get('z_align_open', 0.60))
        w_zc = float(w.get('z_align_close', 1.20))
        ori_align = w_oa * torch.exp(-2.5 * ori_err) * near_gate
        z_weight = torch.where(self.gripper_fsm.state >= 1, torch.full_like(dz, w_zc), torch.full_like(dz, w_zo))
        z_align = z_weight * torch.exp(-25.0 * torch.abs(dz)) * near_gate
        # Once unlatched, reduce static align/hold rewards so standing at 0 deg cannot beat opening the door
        align_unlatch_scale = float(w.get('align_unlatched_scale', 0.30))
        align_scale = torch.where(self.unlatched, torch.full_like(dist, align_unlatch_scale), torch.ones_like(dist))
        c_align = align_scale * (
            float(w['pregrasp_align']) * torch.exp(-float(self.dcfg['align_k']) * dist)
            + w_dp * d_prog
            + ori_align
            + z_align
        ) + c_path + c_jam

        # Stage C preservation: modest unlatch progress & hold
        new_best_h = torch.maximum(self.best_handle_angle, handle_angle)
        delta_best_h = new_best_h - self.best_handle_angle
        self.best_handle_angle = torch.where(grasp_verified, new_best_h, self.best_handle_angle)
        c_hprog = float(w['handle_progress']) * delta_best_h * grasp_verified.float()
        h_frac = torch.clamp(handle_angle / max(self.unlatch_rad, 1e-4), 0.0, 1.0)
        hhold_w = float(w.get('handle_hold', 0.25))
        hhold_unlatch_scale = float(w.get('handle_hold_unlatched_scale', 1.0))
        hhold_scale = torch.where(self.unlatched, torch.full_like(dist, hhold_unlatch_scale), torch.ones_like(dist))
        c_hhold = hhold_scale * hhold_w * h_frac * grasp_verified.float()

        # Stage D: monotonic door opening progress + opening velocity + hold
        # Pull requires verified grasp; Push also accepts active palm/jaw contact after unlatching
        push_contact = (self.door_dir > 0) & (open_angle > 0.05) & (gripper_cf > 1.0) & (~collision)
        can_open = self.unlatched & (grasp_verified | push_contact) & grip_ok
        dprog_cap = float(self.dcfg.get('door_progress_cap_rad', 10.0))
        capped_open = torch.clamp(open_angle, max=dprog_cap)
        new_best_d = torch.maximum(self.best_door_open, capped_open)
        delta_best_d = new_best_d - self.best_door_open
        self.best_door_open = torch.where(can_open, new_best_d, self.best_door_open)
        open_vel = torch.clamp(self.door_dir * door_dq, 0.0, 1.5)
        w_dprog = float(w.get('door_progress', 40.0))
        w_dvel = float(w.get('door_open_vel', 2.5))
        c_dprog = (w_dprog * delta_best_d + w_dvel * open_vel) * can_open.float()

        d_frac = torch.clamp(open_angle / max(target_door_rad, 1e-4), 0.0, 1.15)
        req_contact_at_target = bool(self.dcfg.get('require_contact_at_target', True))
        if req_contact_at_target:
            at_target = (open_angle >= target_door_rad) & can_open
        else:
            at_target = (open_angle >= target_door_rad) & self.unlatched & grip_ok
        w_dhold = float(w.get('door_hold', 4.0))
        c_dhold = w_dhold * (d_frac * can_open.float()) + float(w['target_reached_bonus']) * at_target.float()

        # Anti-hack: penalize forcing door leaf before handle is unlatched
        forcing_latched = (~self.unlatched) & (leaf_cf > 15.0)
        unlatched_push_scale = float(w.get('unlatched_push_scale', 0.1))
        c_unlatched_push = float(w['unlatched_push']) * forcing_latched.float() * unlatched_push_scale

        low_viol = torch.clamp((self.dof_lower + self.soft_margin) - self.dof_pos, min=0.0)
        high_viol = torch.clamp(self.dof_pos - (self.dof_upper - self.soft_margin), min=0.0)
        jl_excess = torch.sum(low_viol[:, :6] + high_viol[:, :6], dim=-1)

        # Paid once per episode when configured: a repeatable bonus above |lost_grasp| could be farmed by letting go
        est_event = first_grip if bool(self.dcfg.get('grasp_bonus_once', False)) else newly_grasped
        c_est = float(w['grasp_established']) * est_event.float()
        maint_unlatch_val = float(w.get('grasp_maintained_unlatched', 0.30))
        maint_w = torch.where(self.unlatched, torch.full_like(dist, maint_unlatch_val), torch.full_like(dist, float(w['grasp_maintained'])))
        c_maint = maint_w * grasp_verified.float()
        c_lost = float(w['lost_grasp']) * lost_grasp.float()
        c_ef = float(w['excessive_force']) * excess_force
        c_ar = float(w['action_rate']) * act_rate
        c_jl = float(w.get('joint_limit', -1.5)) * jl_excess
        c_cl = float(w['collision']) * collision.float()
        reached = (open_angle >= target_door_rad) & self.unlatched
        self.any_open_ep |= reached
        self.grip_open_ep |= reached & self.grip_unlatched

        # Pressing the lever without holding it (self-gated: a lever that is not touched does not turn)
        door_shut = open_angle < 0.05
        press = (handle_angle > float(self.dcfg.get('open_jaw_press_rad', 0.21))) & (~gripping) & door_shut
        c_press = float(w.get('open_jaw_press', 0.0)) * press.float()
        # Jaw tilt vs handle; same distance gate as pregrasp_align, so being near always pays more than staying away
        c_tilt = float(w.get('jaw_tilt', 0.0)) * ori_err * torch.exp(-float(self.dcfg['align_k']) * dist) * door_shut.float()

        self.rew_buf = (
            c_align + c_est + c_maint + c_hprog + c_hhold
            + c_dprog + c_dhold + c_unlatched_push
            + c_lost + c_ef + c_ar + c_jl + c_cl + c_press + c_tilt
        )

        for k, v in zip(
            self.comp_names,
            (c_align, c_est, c_maint, c_hprog, c_hhold, c_dprog, c_dhold, c_unlatched_push, c_lost, c_ef, c_ar, c_jl, c_cl, c_press, c_tilt),
        ):
            self.ep_comp_sums[k] += v

        success_step = at_target & (excess_force == 0.0) & (~collision)
        self.hold_steps = torch.where(success_step, self.hold_steps + 1, torch.zeros_like(self.hold_steps))
        self.stage_completed_buf |= (self.hold_steps >= int(self.dcfg['success']['hold_steps']))
        self.prev_grasp_verified.copy_(grasp_verified)

        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = self.time_out_buf | collision
        self.extras['time_outs'] = self.time_out_buf


class Z1DoorOpenVecEnvWrapper:
    """Thin VecEnv interface adapter expected by rsl_rl OnPolicyRunner."""

    def __init__(self, env: Z1DoorOpenEnv):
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

    def step(self, actions: torch.Tensor, override_q_grip: torch.Tensor = None, override_fsm_state: torch.Tensor = None):
        obs, priv, rew, dones, extras = self.env.step(actions)
        self.obs_buf = obs
        self.rew_buf = rew
        self.reset_buf = dones
        self.episode_length_buf = self.env.episode_length_buf
        self.extras = extras
        return obs, priv, rew, dones, extras
