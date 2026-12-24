"""
Stage E.2 — Hierarchical Full-Body Unitree A1 + Z1 Door Opening & Traversal Env (Isaac Gym).

Architecture (industry-standard hierarchical loco-manipulation):
  - Frozen low-level A1 balance policy (Stage E.1, 50 Hz, 12 leg DOFs, 235-dim obs)
  - Frozen manipulation policy (Stage D, 25 Hz, 7 arm+gripper DOFs, 40-dim obs)
  - Trainable high-level traversal policy (25 Hz, 3-dim [vx, vy, yaw_rate] commands)

All Stage E.2 reward weights, soft-gate sharpness, and tolerances come from
config/push.yaml -> rewards.stage_e2_traversal.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import math
import re
from typing import Any, Dict, Tuple

from isaacgym import gymapi, gymtorch
import numpy as np
import torch
import xacro

from arm_control.gripper_controller import VectorizedGripperController
from manipulation_rl.envs.z1_handle_env import (
    DOOR_URDF_DIR,
    DOOR_URDF_FILE,
    ensure_push_door_isaac_urdf,
)
from manipulation_rl.envs.z1_reach_env import _quat_rotate_vec
from manipulation_rl.rewards.base import load_training_config


A1_XACRO_PATH = REPO_ROOT + '/src/a1_description/urdf/a1_z1_composite.xacro'
A1_SHARE_DIR = REPO_ROOT + '/install/a1_description/share/a1_description'
Z1_SHARE_DIR = REPO_ROOT + '/install/z1_description/share/z1_description'
COMPOSITE_URDF_DIR = '/tmp/a1_z1_isaac'
COMPOSITE_URDF_FILE = 'a1_z1_composite_isaac.urdf'

A1_LEG_JOINT_NAMES = [
    'FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint',
    'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint',
    'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint',
    'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint',
]
A1_DEFAULT_ANGLES = [
    0.1, 0.8, -1.5,
    -0.1, 0.8, -1.5,
    0.1, 1.0, -1.5,
    -0.1, 1.0, -1.5,
]
Z1_ARM_JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'jointGripper']


def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 3:4]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.bmm(q_vec.view(q.shape[0], 1, 3), v.view(q.shape[0], 3, 1)).squeeze(-1) * 2.0
    return a - b + c


def ensure_composite_isaac_urdf() -> str:
    os.makedirs(COMPOSITE_URDF_DIR, exist_ok=True)
    out_path = os.path.join(COMPOSITE_URDF_DIR, COMPOSITE_URDF_FILE)
    doc = xacro.process_file(A1_XACRO_PATH, mappings={'use_gripper': 'true'})
    xml = doc.toxml()
    xml = xml.replace('package://a1_description/', A1_SHARE_DIR + '/')
    xml = xml.replace('package://z1_description/', Z1_SHARE_DIR + '/')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(xml)
    return out_path


class _FrozenMLP(torch.nn.Module):
    """Minimal ELU MLP loader for frozen Stage E.1 / Stage D actor checkpoints."""

    def __init__(self, weights: Dict[str, torch.Tensor]):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        idx = 0
        while f'actor.{idx}.weight' in weights:
            w = weights[f'actor.{idx}.weight']
            b = weights[f'actor.{idx}.bias']
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            self.layers.append(lin)
            idx += 2
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, lin in enumerate(self.layers):
            x = lin(x)
            if i < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def _load_frozen_actor(ckpt_path: str, device: str) -> _FrozenMLP:
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt['model_state_dict']
    return _FrozenMLP({k: v.to(device) for k, v in sd.items() if k.startswith('actor.')}).to(device)


def ensure_left_door_urdf() -> str:
    """Left-right mirror image of the door asset (handle on the robot's left, same joint limits and signs)."""
    f = lambda v: ' '.join(f'{x + 0.0:g}' for x in v)
    xyz = lambda m: (lambda x, y, z: f'<origin xyz="{f((x, -y, z))}"')(*map(float, m[1].split()))
    rpy = lambda m: (lambda r, p, y: f'rpy="{f((-r, p, -y))}"')(*map(float, m[1].split()))
    axis = lambda m: (lambda x, y, z: f'<axis xyz="{f((-x, y, -z))}"')(*map(float, m[1].split()))
    with open(os.path.join(DOOR_URDF_DIR, DOOR_URDF_FILE), encoding='utf-8') as fh:
        s = fh.read()
    s = re.sub(r'<origin xyz="([^"]+)"', xyz, s)
    s = re.sub(r'rpy="([^"]+)"', rpy, s)
    s = re.sub(r'<axis xyz="([^"]+)"', axis, s)
    out = DOOR_URDF_FILE.replace('.urdf', '_left.urdf')
    with open(os.path.join(DOOR_URDF_DIR, out), 'w', encoding='utf-8') as fh:
        fh.write(s)
    return out


class A1Z1DoorTraversalEnv:
    """GPU-accelerated hierarchical A1 + Z1 door opening & traversal environment."""

    def __init__(
        self,
        num_envs: int = 512,
        cfg_path: str = REPO_ROOT + '/config/push.yaml',
        a1_ckpt: str = REPO_ROOT + '/runs/phase3_manipulation_balance/20261221_123449/model_200.pt',
        arm_ckpt: str = REPO_ROOT + '/runs/v2_learn/stage_d_door/20261221_231340/model_150.pt',
        device: str = 'cuda:0',
        headless: bool = True,
    ):
        self.num_envs = int(num_envs)
        self.device = device
        self.headless = headless
        self.cfg = load_training_config(cfg_path)
        self.acfg = self.cfg['arm_control']
        self.ecfg = self.cfg['rewards']['stage_e2_traversal']

        self.sim_dt = 0.005
        self.a1_decim = 4   # 50 Hz
        self.hl_decim = 8   # 25 Hz (high-level + arm policy)
        self.max_episode_length = int(self.ecfg.get('max_episode_length', 325))  # 13 s @ 25 Hz

        self.enable_arm_residual = bool(self.ecfg.get('enable_arm_residual', False))
        self.arm_residual_scale = float(self.ecfg.get('arm_residual_scale', 0.35))
        self.num_actions = 9 if self.enable_arm_residual else 3
        self.num_obs = (19 + 3 + self.num_actions) if self.enable_arm_residual else 22
        self.num_privileged_obs = None

        self.arm_lower = torch.tensor(self.acfg['lower_limits'], device=device, dtype=torch.float32)
        self.arm_upper = torch.tensor(self.acfg['upper_limits'], device=device, dtype=torch.float32)
        self.arm_max_delta = torch.tensor(self.acfg['max_delta_rad'], device=device, dtype=torch.float32)
        self.a1_default_q = torch.tensor(A1_DEFAULT_ANGLES, device=device, dtype=torch.float32)

        self.a1_policy = _load_frozen_actor(a1_ckpt, device)
        self.arm_policy = _load_frozen_actor(arm_ckpt, device) if arm_ckpt else None     # None: the arm is what is being trained

        self.door_x = float(self.ecfg.get('door_pose_x', 0.60))
        self.unlatch_rad = float(self.ecfg.get('unlatch_handle_rad', 0.42))
        self.target_open_rad = float(self.ecfg.get('target_open_rad', 1.05))
        self.pass_offset_x = float(self.ecfg.get('pass_offset_x', 0.45))
        self.pass_min_open_rad = float(self.ecfg.get('pass_min_open_rad', 0.55))

        ensure_composite_isaac_urdf()
        ensure_push_door_isaac_urdf()
        self._create_sim()
        self._init_buffers()
        self.reset_idx(torch.arange(self.num_envs, device=self.device))

    def _env_is_left(self, i: int) -> bool:
        """Which envs get the door with the handle on the left (needs a mirror layer, see z1_arm_on_robot_env)."""
        return False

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
        sim_params.physx.contact_offset = 0.01
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.max_gpu_contact_pairs = 2**21
        sim_params.physx.default_buffer_size_multiplier = 5

        self.sim = self.gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
        self.viewer = None
        if not self.headless:
            cam_props = gymapi.CameraProperties()
            self.viewer = self.gym.create_viewer(self.sim, cam_props)
            self.gym.viewer_camera_look_at(
                self.viewer, None, gymapi.Vec3(1.5, -2.0, 1.5), gymapi.Vec3(0.5, 0.0, 0.45)
            )
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane.static_friction = 1.0
        plane.dynamic_friction = 1.0
        self.gym.add_ground(self.sim, plane)

        r_opts = gymapi.AssetOptions()
        r_opts.fix_base_link = False
        r_opts.collapse_fixed_joints = False
        r_opts.flip_visual_attachments = True
        r_opts.disable_gravity = False
        r_opts.default_dof_drive_mode = gymapi.DOF_MODE_POS
        r_opts.armature = 0.01
        r_opts.angular_damping = 0.01
        self.robot_asset = self.gym.load_asset(self.sim, COMPOSITE_URDF_DIR, COMPOSITE_URDF_FILE, r_opts)

        self.a1_dof_idx = [self.gym.find_asset_dof_index(self.robot_asset, n) for n in A1_LEG_JOINT_NAMES]
        self.arm_dof_idx = [self.gym.find_asset_dof_index(self.robot_asset, n) for n in Z1_ARM_JOINT_NAMES]
        self.num_robot_dofs = self.gym.get_asset_dof_count(self.robot_asset)
        self.num_robot_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)
        self.trunk_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'trunk')
        self.ee_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'z1_ee_link')
        self.stator_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperStator')
        self.mover_body_idx = self.gym.find_asset_rigid_body_index(self.robot_asset, 'gripperMover')

        if any(i < 0 for i in [self.trunk_body_idx, self.ee_body_idx, self.stator_body_idx, self.mover_body_idx]):
            raise RuntimeError(f'Missing rigid body in composite URDF: trunk={self.trunk_body_idx}, ee={self.ee_body_idx}, stator={self.stator_body_idx}, mover={self.mover_body_idx}')

        if any(i < 0 for i in self.a1_dof_idx + self.arm_dof_idx):
            raise RuntimeError(f'Missing DOF in composite URDF: a1={self.a1_dof_idx}, arm={self.arm_dof_idx}')

        robot_dof_props = self.gym.get_asset_dof_properties(self.robot_asset)
        for idx in self.a1_dof_idx:
            robot_dof_props['driveMode'][idx] = gymapi.DOF_MODE_POS
            robot_dof_props['stiffness'][idx] = 40.0
            robot_dof_props['damping'][idx] = 0.8
        arm_kp_scale = float(self.ecfg.get('arm_kp_scale', 1.0))
        arm_kps = [kp * arm_kp_scale for kp in [30.0, 120.0, 120.0, 15.0, 8.0, 5.0, 10.0]]
        arm_kds = [0.5, 1.5, 1.2, 0.2, 0.08, 0.04, 0.05]
        for idx, kp, kd in zip(self.arm_dof_idx, arm_kps, arm_kds):
            robot_dof_props['driveMode'][idx] = gymapi.DOF_MODE_POS
            robot_dof_props['stiffness'][idx] = kp
            robot_dof_props['damping'][idx] = kd

        d_opts = gymapi.AssetOptions()
        d_opts.fix_base_link = True
        d_opts.collapse_fixed_joints = False
        self.door_asset = self.gym.load_asset(self.sim, DOOR_URDF_DIR, DOOR_URDF_FILE, d_opts)
        left_asset = None
        if any(self._env_is_left(i) for i in range(self.num_envs)):
            left_asset = self.gym.load_asset(self.sim, DOOR_URDF_DIR, ensure_left_door_urdf(), d_opts)
        self.num_door_dofs = self.gym.get_asset_dof_count(self.door_asset)
        self.num_door_bodies = self.gym.get_asset_rigid_body_count(self.door_asset)
        self.hinge_local_idx = self.gym.find_asset_dof_index(self.door_asset, 'door_hinge_joint')
        self.handle_local_idx = self.gym.find_asset_dof_index(self.door_asset, 'door_handle_joint')
        self.leaf_body_idx = self.num_robot_bodies + self.gym.find_asset_rigid_body_index(self.door_asset, 'door_leaf_link')
        self.handle_body_idx = self.num_robot_bodies + self.gym.find_asset_rigid_body_index(self.door_asset, 'door_handle_link')

        door_dof_props = self.gym.get_asset_dof_properties(self.door_asset)
        door_dof_props['driveMode'][self.hinge_local_idx] = gymapi.DOF_MODE_EFFORT
        door_dof_props['effort'][self.hinge_local_idx] = 500.0
        door_dof_props['stiffness'][self.hinge_local_idx] = 0.0
        door_dof_props['damping'][self.hinge_local_idx] = 0.8
        door_dof_props['friction'][self.hinge_local_idx] = 0.0
        door_dof_props['driveMode'][self.handle_local_idx] = gymapi.DOF_MODE_POS
        door_dof_props['stiffness'][self.handle_local_idx] = 1.5
        door_dof_props['damping'][self.handle_local_idx] = 0.3

        self.total_dofs_per_env = self.num_robot_dofs + self.num_door_dofs
        self.total_bodies_per_env = self.num_robot_bodies + self.num_door_bodies

        spacing = 2.5
        per_row = int(math.sqrt(self.num_envs))
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)
        robot_pose = gymapi.Transform()
        robot_pose.p = gymapi.Vec3(0.0, 0.0, 0.34)
        door_pose = gymapi.Transform()
        door_pose.p = gymapi.Vec3(self.door_x, 0.275, 0.0)
        left_pose = gymapi.Transform()
        left_pose.p = gymapi.Vec3(self.door_x, -0.275, 0.0)

        self.envs = []
        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, lower, upper, per_row)
            r_h = self.gym.create_actor(env, self.robot_asset, robot_pose, f'a1_z1_{i}', i, 0)
            self.gym.set_actor_dof_properties(env, r_h, robot_dof_props)
            rs = self.gym.get_actor_rigid_shape_properties(env, r_h)
            for p in rs:
                p.friction = 1.2
            self.gym.set_actor_rigid_shape_properties(env, r_h, rs)

            left = self._env_is_left(i)
            d_h = self.gym.create_actor(env, left_asset if left else self.door_asset, left_pose if left else door_pose, f'door_{i}', i, 0)
            self.gym.set_actor_dof_properties(env, d_h, door_dof_props)
            ds = self.gym.get_actor_rigid_shape_properties(env, d_h)
            for p in ds:
                p.friction = 1.4
            self.gym.set_actor_rigid_shape_properties(env, d_h, ds)
            self.envs.append(env)

        self.gym.prepare_sim(self.sim)

    def _init_buffers(self):
        self._root_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        self._dof_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        self._rb_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self._cf_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self.root_states = gymtorch.wrap_tensor(self._root_tensor).view(self.num_envs, 2, 13)
        self.dof_state = gymtorch.wrap_tensor(self._dof_tensor).view(self.num_envs, self.total_dofs_per_env, 2)
        self.dof_pos = self.dof_state[..., 0]
        self.dof_vel = self.dof_state[..., 1]
        self.rb_state = gymtorch.wrap_tensor(self._rb_tensor).view(self.num_envs, self.total_bodies_per_env, 13)
        self.net_cf = gymtorch.wrap_tensor(self._cf_tensor).view(self.num_envs, self.total_bodies_per_env, 3)

        self.all_dof_targets = torch.zeros((self.num_envs, self.total_dofs_per_env), device=self.device)
        self.all_dof_efforts = torch.zeros((self.num_envs, self.total_dofs_per_env), device=self.device)
        self.a1_idx_t = torch.tensor(self.a1_dof_idx, device=self.device, dtype=torch.long)
        self.arm_idx_t = torch.tensor(self.arm_dof_idx, device=self.device, dtype=torch.long)
        self.hinge_idx = self.num_robot_dofs + self.hinge_local_idx
        self.handle_idx = self.num_robot_dofs + self.handle_local_idx

        self.unit_x = torch.tensor([1.0, 0.0, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_y = torch.tensor([0.0, 1.0, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        self.unit_z = torch.tensor([0.0, 0.0, 1.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        self.gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        self.local_bar_center = torch.tensor([-0.065, 0.065, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.reset_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.prev_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.commands = torch.zeros((self.num_envs, 3), device=self.device)
        self.a1_actions = torch.zeros((self.num_envs, 12), device=self.device)
        self.arm_actions = torch.zeros((self.num_envs, 7), device=self.device)
        self.arm_targets = torch.zeros((self.num_envs, 7), device=self.device)

        self.door_dir = torch.ones(self.num_envs, device=self.device)
        self.unlatched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.ever_unlatched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.ever_hooked = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.ever_stowed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.stow_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.ever_phase3 = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.stow_pose_t = torch.tensor([0.0, 0.05, -0.10, 0.05, 0.0, 0.0, -1.05], device=self.device)
        self.hook_base_t = torch.tensor([0.0, 1.05, -0.35, -0.15, 0.0, 0.0, -1.05], device=self.device)
        # Sim-to-sim randomization buffers (latency, velocity scale, spawn jitter)
        self.sim2sim_latency = int(self.ecfg.get('sim2sim_latency_steps', 0))
        self.sim2sim_vel_noise = float(self.ecfg.get('sim2sim_vel_noise', 0.0))
        self.cmd_delay_buf = torch.zeros((self.num_envs, max(1, self.sim2sim_latency + 1), 3), device=self.device)
        self.cmd_vel_scale = torch.ones((self.num_envs, 3), device=self.device)
        self.z_offset = torch.zeros(self.num_envs, device=self.device)
        self.target_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_fwd = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_fwd[:, 0] = 1.0
        self.prev_grasp_verified = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.best_open_rad = torch.zeros(self.num_envs, device=self.device)
        self.best_robot_x = torch.zeros(self.num_envs, device=self.device)
        self.best_retreat_x = torch.zeros(self.num_envs, device=self.device)
        self.best_retreat_y = torch.zeros(self.num_envs, device=self.device)
        self.escape_y_dir = -torch.ones(self.num_envs, device=self.device)  # dynamic: sign(handle_y - hinge_y)
        self.max_open_ep = torch.zeros(self.num_envs, device=self.device)
        self.max_x_ep = torch.zeros(self.num_envs, device=self.device)
        self.passed_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.fallen_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.comp_names = (
            'unlatch_bonus', 'open_angle_progress', 'retreat_progress', 'retreat_y_progress',
            'pass_progress', 'passed_bonus', 'base_tilt', 'door_body_collision', 'action_rate',
            'yaw_align', 'doorway_y', 'sweep_zone',
        )
        self.ep_comp_sums = {k: torch.zeros(self.num_envs, device=self.device) for k in self.comp_names}
        self.gripper_fsm = VectorizedGripperController(self.num_envs, device=self.device)
        # Contact-free passing: any trunk/leg touch (door leaf or frame) voids the pass bonus
        names = self.gym.get_asset_rigid_body_names(self.robot_asset)
        self.body_touch_idx = torch.tensor([i for i, n in enumerate(names) if n == 'trunk' or any(
            k in n for k in ('hip', 'thigh', 'calf'))], device=self.device)
        self.foot_touch_idx = torch.tensor([i for i, n in enumerate(names) if 'foot' in n], device=self.device, dtype=torch.long)
        self.touch_now = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.touched_ep = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.touch_steps = torch.zeros(self.num_envs, device=self.device)
        self.half_open_start = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._last_rates: Dict[str, float] = {}
        self.extras: Dict[str, Any] = {}

    def _apply_latch_and_stop_torques(self):
        door_q = self.dof_pos[:, self.hinge_idx]
        door_dq = self.dof_vel[:, self.hinge_idx]
        handle_q = self.dof_pos[:, self.handle_idx]
        self.unlatched = (handle_q >= self.unlatch_rad) | (torch.abs(door_q) > 0.05)
        lock_mask = (~self.unlatched) | ((self.door_dir * door_q) < -0.002)
        tau_lock = torch.clamp(-6000.0 * door_q - 120.0 * door_dq, -500.0, 500.0)
        self.all_dof_efforts.zero_()
        self.all_dof_efforts[:, self.hinge_idx] = torch.where(lock_mask, tau_lock, torch.zeros_like(tau_lock))
        self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.all_dof_efforts))

    def _trunk_frames(self):
        base_pos = self.root_states[:, 0, 0:3]
        base_quat = self.root_states[:, 0, 3:7]
        lin_vel = _quat_rotate_inverse(base_quat, self.root_states[:, 0, 7:10])
        ang_vel = _quat_rotate_inverse(base_quat, self.root_states[:, 0, 10:13])
        proj_g = _quat_rotate_inverse(base_quat, self.gravity_vec)
        return base_pos, base_quat, lin_vel, ang_vel, proj_g

    def _update_arm_target(self):
        base_pos, base_quat, _, _, _ = self._trunk_frames()
        h_pos = self.rb_state[:, self.handle_body_idx, 0:3]
        h_quat = self.rb_state[:, self.handle_body_idx, 3:7]
        bar_world = h_pos + _quat_rotate_vec(h_quat, self.local_bar_center)
        bar_trunk = _quat_rotate_inverse(base_quat, bar_world - base_pos)
        h_fwd = _quat_rotate_inverse(base_quat, _quat_rotate_vec(h_quat, self.unit_x))
        h_up = _quat_rotate_inverse(base_quat, _quat_rotate_vec(h_quat, self.unit_z))

        door_q = self.dof_pos[:, self.hinge_idx]
        open_angle = torch.clamp(self.door_dir * door_q, min=0.0)
        taper = torch.clamp(1.0 - open_angle / max(self.target_open_rad, 1e-4), 0.0, 1.0)
        lead_x = torch.where(self.unlatched, 0.025 * self.door_dir * taper, torch.zeros_like(self.door_dir))
        self.target_pos = bar_trunk + (lead_x - 0.030).unsqueeze(-1) * h_fwd + self.z_offset.unsqueeze(-1) * h_up
        self.target_fwd = h_fwd

    def _compute_a1_obs(self) -> torch.Tensor:
        base_pos, _, lin_vel, ang_vel, proj_g = self._trunk_frames()
        cmd_scale = torch.tensor([2.0, 2.0, 0.25], device=self.device)
        a1_q = self.dof_pos[:, self.a1_idx_t]
        a1_dq = self.dof_vel[:, self.a1_idx_t]
        h_val = torch.clamp(base_pos[:, 2:3] - 0.5, -1.0, 1.0) * 5.0
        heights = h_val.expand(-1, 187)
        obs = torch.cat([
            lin_vel * 2.0,
            ang_vel * 0.25,
            proj_g,
            self.commands * cmd_scale,
            a1_q - self.a1_default_q,
            a1_dq * 0.05,
            self.a1_actions,
            heights,
        ], dim=-1)
        return torch.clamp(obs, -100.0, 100.0)

    def _compute_arm_obs(self) -> torch.Tensor:
        base_pos, base_quat, _, _, _ = self._trunk_frames()
        ee_world = self.rb_state[:, self.ee_body_idx, 0:3]
        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        ee_pos = _quat_rotate_inverse(base_quat, ee_world - base_pos)
        ee_fwd = _quat_rotate_inverse(base_quat, _quat_rotate_vec(ee_quat, self.unit_x))

        arm_q = self.dof_pos[:, self.arm_idx_t]
        arm_dq = self.dof_vel[:, self.arm_idx_t]
        mid = 0.5 * (self.arm_lower + self.arm_upper)
        half = 0.5 * (self.arm_upper - self.arm_lower) + 1e-6
        q_norm = (arm_q - mid) / half
        pos_err = self.target_pos - ee_pos
        handle_norm = (self.dof_pos[:, self.handle_idx] / 0.7854).unsqueeze(-1)
        door_norm = (self.dof_pos[:, self.hinge_idx] / 1.8326).unsqueeze(-1)
        fsm_norm = (self.gripper_fsm.state.float() * 0.5).unsqueeze(-1)
        dir_obs = self.door_dir.unsqueeze(-1)
        return torch.cat([
            q_norm, arm_dq * 0.2, ee_pos, self.target_pos, pos_err,
            ee_fwd, self.target_fwd, self.arm_actions,
            handle_norm, door_norm, fsm_norm, dir_obs,
        ], dim=-1)

    def _compute_hl_obs(self):
        base_pos, base_quat, lin_vel, ang_vel, proj_g = self._trunk_frames()
        door_q = self.dof_pos[:, self.hinge_idx]
        handle_q = self.dof_pos[:, self.handle_idx]
        open_angle = torch.clamp(self.door_dir * door_q, min=0.0)
        passed_frac = torch.clamp((base_pos[:, 0] + 0.0) / max(self.door_x + self.pass_offset_x, 1e-4), -0.5, 1.5)
        parts = [
            (base_pos[:, 0] - self.door_x).unsqueeze(-1),
            base_pos[:, 1:2],
            base_pos[:, 2:3],
            lin_vel + (torch.randn_like(lin_vel) * self.sim2sim_vel_noise if self.sim2sim_vel_noise > 0 else 0.0),
            ang_vel + (torch.randn_like(ang_vel) * self.sim2sim_vel_noise if self.sim2sim_vel_noise > 0 else 0.0),
            proj_g,
            (open_angle / 1.8326).unsqueeze(-1),
            (handle_q / 0.7854).unsqueeze(-1),
            self.unlatched.float().unsqueeze(-1),
            self.door_dir.unsqueeze(-1),
            passed_frac.unsqueeze(-1),
            self.prev_grasp_verified.float().unsqueeze(-1),
            self.ever_stowed.float().unsqueeze(-1),
        ]
        if self.enable_arm_residual:
            ee_world = self.rb_state[:, self.ee_body_idx, 0:3]
            ee_pos = _quat_rotate_inverse(base_quat, ee_world - base_pos)
            parts.append(self.target_pos - ee_pos)
        parts.append(self.actions)
        self.obs_buf = torch.cat(parts, dim=-1)

    def reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        if hasattr(self, '_has_stepped') and self._has_stepped:
            push_m = self.door_dir[env_ids] > 0
            pull_m = ~push_m
            push_pr = float(self.passed_buf[env_ids][push_m].float().mean().item()) if push_m.any() else 0.0
            pull_pr = float(self.passed_buf[env_ids][pull_m].float().mean().item()) if pull_m.any() else 0.0
            self.extras['episode'] = {
                'pass_rate': float(self.passed_buf[env_ids].float().mean().item()),
                'push_pass_rate': push_pr,
                'pull_pass_rate': pull_pr,
                'unlatch_rate': float(self.ever_unlatched[env_ids].float().mean().item()),
                'fall_rate': float(self.fallen_buf[env_ids].float().mean().item()),
                'mean_max_door_rad': float(self.max_open_ep[env_ids].mean().item()),
                'mean_max_robot_x': float(self.max_x_ep[env_ids].mean().item()),
            }
            clean = self.passed_buf[env_ids] & (~self.touched_ep[env_ids])
            half = self.half_open_start[env_ids]
            # a class can be absent from one reset batch: keep showing its last value instead of a false 0
            for name, vals, mask in (
                ('clean_pass_closed_start', clean, ~half), ('clean_pass_half_open', clean, half),
                ('any_pass_closed_start', self.passed_buf[env_ids], ~half), ('any_pass_half_open', self.passed_buf[env_ids], half),
            ):
                if mask.any():
                    self._last_rates[name] = float(vals[mask].float().mean().item())
                self.extras['episode'][name] = self._last_rates.get(name, 0.0)
            self.extras['episode']['touch_rate'] = float(self.touched_ep[env_ids].float().mean().item())
            self.extras['episode']['touch_steps'] = float(self.touch_steps[env_ids].mean().item())
            for k in self.comp_names:
                self.extras['episode'][f'rew_{k}'] = float(self.ep_comp_sums[k][env_ids].mean().item())

        pull_prob = float(self.ecfg.get('pull_prob', 0.50))
        self.door_dir[env_ids] = torch.where(torch.rand(n, device=self.device) < pull_prob, -1.0, 1.0)
        self.unlatched[env_ids] = False
        self.ever_unlatched[env_ids] = False
        self.ever_hooked[env_ids] = False
        self.ever_stowed[env_ids] = False
        self.stow_steps[env_ids] = 0
        self.ever_phase3[env_ids] = False
        # Compute hinge-opposite lateral direction dynamically from door geometry (never hardcode "right"!)
        h_y = self.rb_state[env_ids, self.handle_body_idx, 1]
        hinge_y = self.rb_state[env_ids, self.leaf_body_idx, 1]
        diff_y = h_y - hinge_y
        self.escape_y_dir[env_ids] = torch.where(diff_y >= 0.0, torch.ones_like(diff_y), -torch.ones_like(diff_y))
        spawn_y_off = float(self.ecfg.get('spawn_y_offset_hinge_opp', 0.0))
        spawn_yaw_mag = float(self.ecfg.get('spawn_yaw_toward_handle', 0.0))
        x_jit = float(self.ecfg.get('sim2sim_spawn_x_noise', 0.04))
        self.root_states[env_ids, 0, 0] = torch.empty(n, device=self.device).uniform_(-x_jit, x_jit)
        self.root_states[env_ids, 0, 1] = self.escape_y_dir[env_ids] * spawn_y_off + torch.empty(n, device=self.device).uniform_(-0.04, 0.04)
        self.cmd_delay_buf[env_ids] = 0.0
        vscale_lo = float(self.ecfg.get('sim2sim_vel_scale_min', 1.0))
        vscale_hi = float(self.ecfg.get('sim2sim_vel_scale_max', 1.0))
        self.cmd_vel_scale[env_ids] = torch.empty((n, 3), device=self.device).uniform_(vscale_lo, vscale_hi)
        self.root_states[env_ids, 0, 2] = 0.34
        self.root_states[env_ids, 0, 3:5] = 0.0
        if spawn_yaw_mag != 0.0:
            syaw = -self.escape_y_dir[env_ids] * spawn_yaw_mag
            self.root_states[env_ids, 0, 5] = torch.sin(0.5 * syaw)
            self.root_states[env_ids, 0, 6] = torch.cos(0.5 * syaw)
        else:
            self.root_states[env_ids, 0, 5] = 0.0
            self.root_states[env_ids, 0, 6] = 1.0
        self.root_states[env_ids, 0, 7:13] = 0.0

        self.dof_pos[env_ids, :] = 0.0
        self.dof_vel[env_ids, :] = 0.0
        for i, idx in enumerate(self.a1_dof_idx):
            self.dof_pos[env_ids, idx] = self.a1_default_q[i]
            self.all_dof_targets[env_ids, idx] = self.a1_default_q[i]
        init_arm = torch.tensor([0.0, 0.65, -0.62, 0.0, 0.0, 0.0, -1.00], device=self.device)
        for i, idx in enumerate(self.arm_dof_idx):
            self.dof_pos[env_ids, idx] = init_arm[i]
            self.all_dof_targets[env_ids, idx] = init_arm[i]
        self.arm_targets[env_ids] = init_arm
        self.dof_pos[env_ids, self.hinge_idx] = 0.0
        self.dof_pos[env_ids, self.handle_idx] = 0.0
        # Part of the PULL episodes start with the door ajar and nothing gripped (hand near the latch edge)
        half = (torch.rand(n, device=self.device) < float(self.ecfg.get('half_open_prob', 0.0))) & (self.door_dir[env_ids] < 0)
        self.half_open_start[env_ids] = half
        if half.any():
            h_ids = env_ids[half]
            nh = len(h_ids)
            th = torch.empty(nh, device=self.device).uniform_(
                float(self.ecfg.get('half_open_min_rad', 0.50)), float(self.ecfg.get('half_open_max_rad', 0.90)))
            self.dof_pos[h_ids, self.hinge_idx] = -th
            hook = self.hook_base_t.clone()
            for i, idx in enumerate(self.arm_dof_idx):
                self.dof_pos[h_ids, idx] = hook[i]
                self.all_dof_targets[h_ids, idx] = hook[i]
            self.arm_targets[h_ids] = hook
            # latch edge of the leaf in env frame; hand (hook pose) is placed just past it
            leaf_w = 0.88
            tip_x = self.door_x - leaf_w * torch.sin(th)
            tip_y = 0.275 + 0.44 - leaf_w * torch.cos(th)
            jit = torch.empty((nh, 2), device=self.device).uniform_(-1.0, 1.0) * float(self.ecfg.get('half_open_pos_jitter', 0.05))
            self.root_states[h_ids, 0, 0] = tip_x - float(self.ecfg.get('half_open_hand_dx', 0.50)) + jit[:, 0]
            self.root_states[h_ids, 0, 1] = tip_y - float(self.ecfg.get('half_open_hand_dy', 0.10)) + jit[:, 1]
        self.all_dof_targets[env_ids, self.handle_idx] = 0.0

        r_ids = (env_ids * 2).to(torch.int32)
        d_ids = torch.cat([env_ids * 2, env_ids * 2 + 1]).to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states.view(-1, 13)), gymtorch.unwrap_tensor(r_ids), n
        )
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state.view(-1, 2)), gymtorch.unwrap_tensor(d_ids), 2 * n
        )
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.all_dof_targets.view(-1)), gymtorch.unwrap_tensor(d_ids), 2 * n
        )
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.gripper_fsm.reset_idx(env_ids)
        self.z_offset[env_ids] = float(self.gripper_fsm.cfg.approach_z_offset)
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.commands[env_ids] = 0.0
        self.a1_actions[env_ids] = 0.0
        self.arm_actions[env_ids] = 0.0
        self.prev_grasp_verified[env_ids] = False
        self.best_open_rad[env_ids] = 0.0
        self.best_robot_x[env_ids] = self.root_states[env_ids, 0, 0]
        self.best_retreat_x[env_ids] = self.root_states[env_ids, 0, 0]
        # Compute hinge-opposite lateral direction dynamically from door geometry (never hardcode "right"!)
        h_y = self.rb_state[env_ids, self.handle_body_idx, 1]
        hinge_y = self.rb_state[env_ids, self.leaf_body_idx, 1]
        diff_y = h_y - hinge_y
        self.escape_y_dir[env_ids] = torch.where(diff_y >= 0.0, torch.ones_like(diff_y), -torch.ones_like(diff_y))
        self.best_retreat_y[env_ids] = self.escape_y_dir[env_ids] * self.root_states[env_ids, 0, 1]
        self.max_open_ep[env_ids] = 0.0
        self.max_x_ep[env_ids] = self.root_states[env_ids, 0, 0]
        self.passed_buf[env_ids] = False
        self.touch_now[env_ids] = False
        self.touched_ep[env_ids] = False
        self.touch_steps[env_ids] = 0.0
        self.ever_unlatched[env_ids] = self.half_open_start[env_ids]  # already open: no unlatch bonus, base not locked
        self.best_open_rad[env_ids] = torch.clamp(-self.dof_pos[env_ids, self.hinge_idx], min=0.0) * self.half_open_start[env_ids].float()
        self.fallen_buf[env_ids] = False
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        for k in self.comp_names:
            self.ep_comp_sums[k][env_ids] = 0.0
        self._update_arm_target()
        self._compute_hl_obs()

    def step(self, actions: torch.Tensor):
        self._has_stepped = True
        self.prev_actions.copy_(self.actions)
        self.actions = torch.clamp(actions.to(self.device), -1.0, 1.0)
        raw_cmd = torch.empty((self.num_envs, 3), device=self.device)
        raw_cmd[:, 0] = self.actions[:, 0] * 0.55
        raw_cmd[:, 1] = self.actions[:, 1] * 0.30
        raw_cmd[:, 2] = self.actions[:, 2] * 0.50
        # Apply per-env velocity scale + optional latency ring buffer (PhysX -> ODE sim-to-sim gap)
        raw_cmd = raw_cmd * self.cmd_vel_scale
        if self.sim2sim_latency > 0:
            self.cmd_delay_buf[:, :-1, :] = self.cmd_delay_buf[:, 1:, :].clone()
            self.cmd_delay_buf[:, -1, :] = raw_cmd
            self.commands.copy_(self.cmd_delay_buf[:, 0, :])
        else:
            self.commands.copy_(raw_cmd)
        lock_base = bool(self.ecfg.get('lock_base_until_unlatched', False))
        locked_mask = (~self.ever_unlatched) if lock_base else torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        if lock_base:
            self.commands[locked_mask] = 0.0

        # Auto-stow once door is opened past auto_stow_open_rad (brings arm smoothly home & centers CoM)
        stow_rad = float(self.ecfg.get('auto_stow_open_rad', 99.0))
        hook_rel_rad = float(self.ecfg.get('pull_hook_release_rad', 0.0))
        hook_done_rad = float(self.ecfg.get('pull_hook_done_rad', 1.20))
        open_angle_now = torch.clamp(self.door_dir * self.dof_pos[:, self.hinge_idx], min=0.0)
        if hook_rel_rad > 0.0:
            is_pull_env = self.door_dir < 0
            self.ever_hooked |= (is_pull_env & (open_angle_now >= hook_rel_rad))
            stow_thresh = torch.where(
                is_pull_env,
                torch.full_like(open_angle_now, hook_done_rad),
                torch.full_like(open_angle_now, stow_rad),
            )
            newly_stowed = (~self.ever_stowed) & (open_angle_now >= stow_thresh)
        else:
            newly_stowed = (~self.ever_stowed) & (open_angle_now >= stow_rad)
        self.ever_stowed |= newly_stowed
        self.stow_steps += self.ever_stowed.long()

        # Optional 3-phase PULL assist (dynamic escape_y_dir = sign(handle_y - hinge_y), never hardcoded left/right)
        use_p2 = bool(self.ecfg.get('use_pull_phase2_script', False))
        p2_vx = float(self.ecfg.get('pull_phase2_vx', -0.50))
        p2_clear_steps = int(self.ecfg.get('pull_phase2_clear_steps', 30))
        p2_lane_mag = float(self.ecfg.get('pull_phase2_lane_offset', 0.05))
        if use_p2:
            bp, bq, _, _, _ = self._trunk_frames()
            qx, qy, qz, qw = bq[:, 0], bq[:, 1], bq[:, 2], bq[:, 3]
            yaw_now = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            is_pull = self.door_dir < 0
            # Phase 2a: after unlatch, pull straight back to let door swing open cleanly with momentum
            m_p2a = is_pull & self.ever_unlatched & (~self.ever_stowed)
            if m_p2a.any():
                self.commands[m_p2a, 0] = p2_vx
                self.commands[m_p2a, 1] = 0.0
                self.commands[m_p2a, 2] = 0.0
            # Phase 2b: after stow, sidestep toward latch side (escape_y_dir) and align yaw->0 to clear swinging leaf
            m_p2b = is_pull & self.ever_stowed & (~self.ever_phase3)
            if m_p2b.any():
                target_y = self.escape_y_dir[m_p2b] * p2_lane_mag
                self.commands[m_p2b, 0] = torch.clamp((-0.45 - bp[m_p2b, 0]) * 1.5, -0.55, 0.05)
                self.commands[m_p2b, 1] = torch.clamp((target_y - bp[m_p2b, 1]) * 1.5, -0.30, 0.30)
                self.commands[m_p2b, 2] = torch.clamp(-1.5 * yaw_now[m_p2b], -0.50, 0.50)
            cleared_y = (self.escape_y_dir * bp[:, 1]) >= -0.08
            enter_p3 = is_pull & self.ever_stowed & (
                (self.stow_steps >= p2_clear_steps) | ((self.stow_steps >= 15) & cleared_y & (torch.abs(yaw_now) < 0.25))
            )
            newly_p3 = (~self.ever_phase3) & enter_p3
            self.ever_phase3 |= newly_p3
            # For PUSH envs, Phase 3 starts immediately once stowed (or unlatched)
            push_p3 = (~is_pull) & newly_stowed
            newly_p3 = newly_p3 | push_p3
            self.ever_phase3 |= push_p3
            if newly_p3.any():
                self.best_robot_x = torch.where(newly_p3, bp[:, 0], self.best_robot_x)
        else:
            # One-time anchor reset when traversal phase starts so retreated PULL robot gets immediate forward progress
            if newly_stowed.any():
                cur_rx = self.root_states[:, 0, 0]
                self.best_robot_x = torch.where(newly_stowed, cur_rx, self.best_robot_x)

        # Prevent walking forward into a still-closed PULL door (eliminates slam-shut loop)
        pull_no_fwd_rad = float(self.ecfg.get('pull_no_fwd_open_rad', 0.0))
        if pull_no_fwd_rad > 0.0:
            block_fwd = (self.door_dir < 0) & (open_angle_now < pull_no_fwd_rad)
            self.commands[block_fwd, 0] = torch.clamp(self.commands[block_fwd, 0], max=0.0)

        # Frozen Stage D arm inference @ 25 Hz (+ optional trainable residual on joints 1-6)
        with torch.no_grad():
            self._update_arm_target()
            arm_obs = self._compute_arm_obs()
            self.arm_actions = torch.clamp(self.arm_policy(arm_obs), -1.0, 1.0)
        if self.enable_arm_residual:
            self.arm_actions = self.arm_actions.clone()
            res_active = (~locked_mask) & (~self.ever_stowed)
            res_scale = torch.where(res_active, torch.full_like(self.door_dir, self.arm_residual_scale), torch.zeros_like(self.door_dir)).unsqueeze(-1)
            self.arm_actions[:, :6] = torch.clamp(
                self.arm_actions[:, :6] + res_scale * self.actions[:, 3:9], -1.0, 1.0
            )
        cur_arm = self.dof_pos[:, self.arm_idx_t]
        in_hold_turning = (self.gripper_fsm.state == 2) & (~self.unlatched)
        arm_scale = torch.where(
            in_hold_turning.unsqueeze(-1),
            torch.full((self.num_envs, 1), 0.75, device=self.device),
            torch.ones((self.num_envs, 1), device=self.device),
        )
        self.arm_targets[:, :6] = torch.clamp(
            self.arm_targets[:, :6] + self.arm_actions[:, :6] * (self.arm_max_delta[:6] * arm_scale),
            self.arm_lower[:6], self.arm_upper[:6],
        )
        j6_lim = torch.where(
            self.gripper_fsm.state >= 1,
            torch.full((self.num_envs,), 0.90, device=self.device),
            torch.full((self.num_envs,), 0.20, device=self.device),
        )
        self.arm_targets[:, 5] = torch.clamp(self.arm_targets[:, 5], -j6_lim, j6_lim)
        # Anti-windup matching Stage D (allows gravity compensation without sag!)
        self.arm_targets[:, :6] = torch.clamp(
            self.arm_targets[:, :6],
            cur_arm[:, :6] - 2.0 * self.arm_max_delta[:6],
            cur_arm[:, :6] + 2.0 * self.arm_max_delta[:6],
        )
        # Smooth rate-limited hook-sweep (open gripper) or compact stow override
        hook_active = self.ever_hooked & (~self.ever_stowed)
        if hook_active.any():
            hook_j1_mag = float(self.ecfg.get('pull_hook_j1_rad', 0.45))
            hook_goal = self.hook_base_t.unsqueeze(0).repeat(self.num_envs, 1)
            hook_goal[:, 0] = -self.escape_y_dir * hook_j1_mag
            # The scripted sweep is only a default: the policy may shift each joint goal by up to this many radians
            hook_res = float(self.ecfg.get('pull_hook_residual_rad', 0.0))
            if hook_res > 0.0 and self.enable_arm_residual:
                hook_goal[:, :6] = torch.clamp(hook_goal[:, :6] + hook_res * self.actions[:, 3:9], self.arm_lower[:6], self.arm_upper[:6])
            hook_err = hook_goal - cur_arm
            hook_step = torch.clamp(hook_err, -self.arm_max_delta.unsqueeze(0), self.arm_max_delta.unsqueeze(0))
            hook_tgt = cur_arm + hook_step
            mh = hook_active.unsqueeze(-1)
            self.arm_targets = torch.where(mh, hook_tgt, self.arm_targets)
        if self.ever_stowed.any():
            stow_err = self.stow_pose_t.unsqueeze(0) - cur_arm
            stow_step = torch.clamp(stow_err, -self.arm_max_delta.unsqueeze(0), self.arm_max_delta.unsqueeze(0))
            stow_tgt = cur_arm + stow_step
            m = self.ever_stowed.unsqueeze(-1)
            self.arm_targets = torch.where(m, stow_tgt, self.arm_targets)
        des_arm = self.arm_targets.clone()
        # Keep gripper driven by closed-loop FSM in the live handle frame
        base_pos, base_quat, _, _, _ = self._trunk_frames()
        ee_pos = _quat_rotate_inverse(base_quat, self.rb_state[:, self.ee_body_idx, 0:3] - base_pos)
        ee_quat = self.rb_state[:, self.ee_body_idx, 3:7]
        ee_fwd = _quat_rotate_inverse(base_quat, _quat_rotate_vec(ee_quat, self.unit_x))
        ee_up = _quat_rotate_inverse(base_quat, _quat_rotate_vec(ee_quat, self.unit_z))
        h_pos = self.rb_state[:, self.handle_body_idx, 0:3]
        h_quat = self.rb_state[:, self.handle_body_idx, 3:7]
        bar_world = h_pos + _quat_rotate_vec(h_quat, self.local_bar_center)
        bar_trunk = _quat_rotate_inverse(base_quat, bar_world - base_pos)
        h_fwd = _quat_rotate_inverse(base_quat, _quat_rotate_vec(h_quat, self.unit_x))
        h_left = _quat_rotate_inverse(base_quat, _quat_rotate_vec(h_quat, self.unit_y))
        h_up = _quat_rotate_inverse(base_quat, _quat_rotate_vec(h_quat, self.unit_z))
        err_vec = ee_pos - (bar_trunk - 0.030 * h_fwd + self.z_offset.unsqueeze(-1) * h_up)
        dx = torch.sum(err_vec * h_fwd, dim=-1)
        dy = torch.sum(err_vec * h_left, dim=-1)
        dz = torch.sum(err_vec * h_up, dim=-1)
        cos_fwd = torch.clamp(torch.sum(ee_fwd * h_fwd, dim=-1), -1.0, 1.0)
        cos_up = torch.clamp(torch.sum(ee_up * h_up, dim=-1), -1.0, 1.0)
        ori_err = 0.5 * (torch.acos(cos_fwd) + torch.acos(cos_up))
        cur_dq_arm = self.dof_vel[:, self.arm_idx_t]
        q_grip_cmd, _ = self.gripper_fsm.step(dx, dy, dz, ori_err, cur_arm[:, 6], cur_dq_arm[:, 6])
        des_arm[:, 6] = torch.where(self.ever_stowed | self.ever_hooked, torch.full_like(q_grip_cmd, -1.05), q_grip_cmd)
        self.all_dof_targets[:, self.arm_idx_t] = des_arm
        des_z_off = torch.where(
            self.gripper_fsm.state >= 1,
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.grasp_z_offset), device=self.device),
            torch.full((self.num_envs,), float(self.gripper_fsm.cfg.approach_z_offset), device=self.device),
        )
        step_z = float(self.gripper_fsm.cfg.z_ramp_step_m)
        self.z_offset += torch.clamp(des_z_off - self.z_offset, -step_z, step_z)

        # 2 x A1 control steps (50 Hz) = 8 sim steps (25 Hz high-level)
        self.touch_now.zero_()
        for sub in range(self.hl_decim):
            if sub % self.a1_decim == 0:
                with torch.no_grad():
                    a1_obs = self._compute_a1_obs()
                    self.a1_actions = self.a1_policy(a1_obs)
                self.all_dof_targets[:, self.a1_idx_t] = self.a1_default_q + 0.25 * self.a1_actions
            self._apply_latch_and_stop_torques()
            self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.all_dof_targets))
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_actor_root_state_tensor(self.sim)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            self.gym.refresh_net_contact_force_tensor(self.sim)
            self.touch_now |= self._body_touch()

        if self.viewer is not None:
            self.gym.step_graphics(self.sim)
            self.gym.draw_viewer(self.viewer, self.sim, True)
            self.gym.sync_frame_time(self.sim)

        self.episode_length_buf += 1
        self._compute_reward_and_termination()

        dones_out = self.reset_buf.clone()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self.reset_idx(env_ids)
        else:
            self._compute_hl_obs()

        return self.obs_buf, None, self.rew_buf, dones_out, self.extras

    def _body_touch(self) -> torch.Tensor:
        """Trunk/leg contact with door or frame. Feet always load the floor, so a foot only counts when its
        horizontal force leaves the friction cone, which the floor cannot produce but a vertical panel can."""
        thr = float(self.ecfg.get('touch_force_n', 5.0))
        hit = (self.net_cf[:, self.body_touch_idx].norm(dim=-1) > thr).any(dim=1)
        if len(self.foot_touch_idx) > 0:
            f = self.net_cf[:, self.foot_touch_idx]
            hit |= (f[..., :2].norm(dim=-1) > 1.3 * f[..., 2].abs() + thr).any(dim=1)
        return hit & self.ever_unlatched

    def _compute_reward_and_termination(self):
        base_pos, base_quat, _, _, proj_g = self._trunk_frames()
        door_q = self.dof_pos[:, self.hinge_idx]
        open_angle = torch.clamp(self.door_dir * door_q, min=0.0)
        robot_x = base_pos[:, 0]
        robot_y = base_pos[:, 1]
        qx, qy, qz, qw = base_quat[:, 0], base_quat[:, 1], base_quat[:, 2], base_quat[:, 3]
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        yaw_sq = yaw ** 2
        self.max_open_ep = torch.maximum(self.max_open_ep, open_angle)
        self.max_x_ep = torch.maximum(self.max_x_ep, robot_x)

        w = self.ecfg['weights']
        # 0. one-time unlatch bonus (prevents standing still without trying the handle)
        newly_unlatched = self.unlatched & (~self.ever_unlatched)
        self.ever_unlatched |= self.unlatched
        c_unlatch = float(w.get('unlatch_bonus', 0.0)) * newly_unlatched.float()

        # 1. open_angle progress (monotonic, capped at target_open_rad)
        capped_open = torch.clamp(open_angle, max=self.target_open_rad)
        new_best_open = torch.maximum(self.best_open_rad, capped_open)
        delta_open = new_best_open - self.best_open_rad
        self.best_open_rad.copy_(new_best_open)
        c_open = float(w['open_angle_progress']) * delta_open

        # 1b. pull-only arc retreat progress: back up (-dx) + sidestep away from hinge (escape_y_dir * dy)
        retreat_target_x = float(self.ecfg.get('retreat_target_x', -0.45))
        retreat_target_y = float(self.ecfg.get('retreat_target_y', 0.35))
        retreat_gate_rad = float(self.ecfg.get('retreat_gate_rad', 0.40))
        clamped_ret_x = torch.clamp(robot_x, min=retreat_target_x)
        new_best_ret = torch.minimum(self.best_retreat_x, clamped_ret_x)
        delta_ret = self.best_retreat_x - new_best_ret
        self.best_retreat_x.copy_(new_best_ret)

        lat_prog_pos = torch.clamp(self.escape_y_dir * robot_y, max=retreat_target_y)
        new_best_ret_y = torch.maximum(self.best_retreat_y, lat_prog_pos)
        delta_ret_y = new_best_ret_y - self.best_retreat_y
        self.best_retreat_y.copy_(new_best_ret_y)

        retreat_active = (self.door_dir < 0) & self.unlatched & (open_angle < retreat_gate_rad)
        c_retreat = float(w.get('retreat_progress', 0.0)) * delta_ret * retreat_active.float()
        c_retreat_y = float(w.get('retreat_y_progress', 0.0)) * delta_ret_y * retreat_active.float()

        # 2. pass progress (TRUE monotonic robot_x * door-open, doorway-y, and forward-yaw gates)
        gate_k = float(self.ecfg.get('pass_gate_k', 4.0))
        open_gap = torch.clamp(self.target_open_rad - open_angle, min=0.0)
        soft_gate = torch.exp(-gate_k * open_gap)
        y_center = float(self.ecfg.get('doorway_center_y', 0.20))
        y_gate = torch.exp(-2.5 * torch.clamp(torch.abs(robot_y - y_center) - 0.25, min=0.0))
        yaw_gate = torch.exp(-1.0 * yaw_sq)
        new_best_x = torch.maximum(self.best_robot_x, torch.clamp(robot_x, max=self.door_x + self.pass_offset_x + 0.1))
        delta_x = new_best_x - self.best_robot_x
        self.best_robot_x.copy_(new_best_x)
        c_pass_p = float(w['pass_progress']) * delta_x * soft_gate * y_gate * yaw_gate

        # 3. passed bonus (must pass THROUGH the doorway facing forward, never around the frame!)
        pass_y_min = float(self.ecfg.get('pass_y_min', -0.20))
        pass_y_max = float(self.ecfg.get('pass_y_max', 0.65))
        in_doorway_y = (robot_y >= pass_y_min) & (robot_y <= pass_y_max)
        facing_forward = torch.abs(yaw) < float(self.ecfg.get('pass_max_yaw_rad', 0.75))
        passed = (robot_x >= (self.door_x + self.pass_offset_x)) & (open_angle >= self.pass_min_open_rad) & in_doorway_y & facing_forward
        newly_passed = passed & (~self.passed_buf)
        self.passed_buf |= passed
        self.touched_ep |= self.touch_now
        self.touch_steps += self.touch_now.float()
        c_passed = float(w['passed_bonus']) * newly_passed.float()
        clean_only = bool(self.ecfg.get('clean_pass_only', False))
        if clean_only:
            c_passed = c_passed * (~self.touched_ep).float()

        # 4. penalties
        tilt_sq = proj_g[:, 0] ** 2 + proj_g[:, 1] ** 2
        c_tilt = float(w['base_tilt']) * tilt_sq

        cf_mag = torch.norm(self.net_cf, dim=-1)
        trunk_cf = cf_mag[:, self.trunk_body_idx]
        door_body_col = (trunk_cf > 15.0) & (open_angle < self.pass_min_open_rad)
        if clean_only:
            door_body_col = self.touch_now
        c_col = float(w['door_body_collision']) * door_body_col.float()

        # PULL: penalise the robot's front (0.25 m ahead of the base) for being inside the circle the leaf sweeps,
        # scaled 0..1 by depth, until the door is fully open
        fx, fy = robot_x + 0.25 * torch.cos(yaw), robot_y + 0.25 * torch.sin(yaw)
        hinge_d = torch.sqrt((fx - self.door_x) ** 2 + (fy - 0.715) ** 2)
        depth = torch.clamp((0.88 - hinge_d) / 0.30, 0.0, 1.0)
        sweeping = (self.door_dir < 0) & self.ever_unlatched & (open_angle < float(self.ecfg.get('pull_hook_done_rad', 1.20))) & (~self.ever_stowed)
        c_sweep = float(w.get('sweep_zone', 0.0)) * depth * sweeping.float()

        act_rate = torch.sum((self.actions - self.prev_actions) ** 2, dim=-1)
        c_ar = float(w['action_rate']) * act_rate

        c_yaw = float(w.get('yaw_align', -0.05)) * yaw_sq
        c_dy = float(w.get('doorway_y', -0.05)) * ((robot_y - y_center) ** 2) * self.ever_stowed.float()

        # Virtual corridor walls prevent walking around the outside of the door frame
        corr_y_min = float(self.ecfg.get('corridor_y_min', -0.60))
        corr_y_max = float(self.ecfg.get('corridor_y_max', 0.85))
        out_of_corridor = (robot_y < corr_y_min) | (robot_y > corr_y_max)
        c_corr_fail = float(w.get('corridor_fail_penalty', -10.0)) * out_of_corridor.float()

        self.rew_buf = c_unlatch + c_open + c_retreat + c_retreat_y + c_pass_p + c_passed + c_tilt + c_col + c_ar + c_yaw + c_dy + c_sweep + c_corr_fail
        for k, v in zip(self.comp_names, (c_unlatch, c_open, c_retreat, c_retreat_y, c_pass_p, c_passed, c_tilt, c_col, c_ar, c_yaw, c_dy, c_sweep)):
            self.ep_comp_sums[k] += v

        fallen = (base_pos[:, 2] < 0.18) | (proj_g[:, 2] > -0.5)
        self.fallen_buf |= fallen
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = self.time_out_buf | passed | fallen | out_of_corridor
        self.extras['time_outs'] = self.time_out_buf


class A1Z1DoorVecEnvWrapper:
    def __init__(self, env: A1Z1DoorTraversalEnv):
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
