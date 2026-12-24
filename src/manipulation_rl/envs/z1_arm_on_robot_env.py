"""Stage D arm training on the standing / walking A1 instead of a bolted base.

Legs (e17) and the traversal policy are frozen; only the 40 -> 7 arm policy learns. The arm observation, action path and
gripper logic are those of A1Z1DoorTraversalEnv (= Gazebo), the reward is the unchanged one of Z1DoorOpenEnv.
Episodes start from recorded settled states (legs loaded, arm and lever sagged, robot anywhere inside the Gazebo stand-off
tolerance), because that is where Gazebo hands over to the arm policy.
"""
import math

from isaacgym import gymapi, gymtorch
import torch

from .a1_z1_door_env import A1Z1DoorTraversalEnv, _load_frozen_actor
from .z1_door_open_env import Z1DoorOpenEnv

INIT_ARM = [0.0, 0.65, -0.62, 0.0, 0.0, 0.0, -1.00]


class _ArmReward(Z1DoorOpenEnv):
    """Reward and metrics of the bolted-base env, reading the state of the walking-robot simulation."""

    def __init__(self, sim_env: 'A1Z1ArmTrainSim', cfg: dict):
        e = self.e = sim_env
        self.cfg, self.dcfg = cfg, cfg['rewards']['door_opening']
        self.num_envs, self.device, self.gym, self.sim = e.num_envs, e.device, e.gym, e.sim
        self.num_obs, self.num_actions, self.num_privileged_obs = 40, 7, None
        self.max_episode_length = e.max_episode_length
        self.robot_asset, self.num_robot_dofs = e.robot_asset, e.num_robot_dofs
        self.total_dofs_per_env, self.total_bodies_per_env = e.total_dofs_per_env, e.total_bodies_per_env
        self.hinge_dof_local_idx, self.handle_dof_local_idx = e.hinge_local_idx, e.handle_local_idx
        self.ee_body_idx, self.stator_body_idx, self.mover_body_idx = e.ee_body_idx, e.stator_body_idx, e.mover_body_idx
        self.leaf_body_idx, self.handle_body_idx = e.leaf_body_idx, e.handle_body_idx
        self.dof_lower, self.dof_upper = e.arm_lower, e.arm_upper
        self._init_buffers()
        self.root_state, self.rb_state, self.net_cf = e.root_states, e.rb_state, e.net_cf
        self.door_dof_pos = e.dof_state[:, e.num_robot_dofs:, 0]
        self.door_dof_vel = e.dof_state[:, e.num_robot_dofs:, 1]
        self.gripper_fsm.cfg.approach_z_offset = e.gripper_fsm.cfg.approach_z_offset
        for k in ('dz_tol', 'ori_tol'):
            setattr(e.gripper_fsm.cfg, k, getattr(self.gripper_fsm.cfg, k))
        self.gripper_fsm = e.gripper_fsm
        self.fresh = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self._has_stepped = True

    def _trunk_pos(self):
        return self.root_state[:, 0, 0:3]

    def compute(self):
        e = self.e
        self.dof_pos, self.dof_vel = e.dof_pos[:, e.arm_idx_t], e.dof_vel[:, e.arm_idx_t]
        self.door_dir, self.unlatched, self.z_offset = e.door_dir, e.unlatched, e.z_offset
        self.episode_length_buf = e.episode_length_buf
        e._update_arm_target()
        self.target_pos = e.target_pos
        d = torch.norm(self._ee_frame()[0] - self.target_pos, dim=-1)
        self.prev_dist = torch.where(self.fresh, d, self.prev_dist)
        self.fresh[:] = False
        self._compute_reward_and_termination()


class _MirrorGym:
    """Stands in front of Isaac Gym for the envs with the handle on the left: every state is read in a left-right mirror
    and every arm target is mirrored back, so the rest of the code always sees the handle on the right (as in Gazebo).
    Leg joints are passed through untouched: the leg policy lives in the real, unmirrored world."""

    def __init__(self, env):
        self._e, self._g = env, env.gym
        self._t = torch.zeros_like(env.all_dof_targets)

    def __getattr__(self, name):
        return getattr(self._g, name)

    def refresh_actor_root_state_tensor(self, sim):
        self._g.refresh_actor_root_state_tensor(sim)
        self._e.root_states.copy_(self._e.raw_root * self._e.sgn_body)

    def refresh_dof_state_tensor(self, sim):
        self._g.refresh_dof_state_tensor(sim)
        self._e.dof_state.copy_(self._e.raw_dof * self._e.sgn_dof.unsqueeze(-1))

    def refresh_rigid_body_state_tensor(self, sim):
        self._g.refresh_rigid_body_state_tensor(sim)
        self._e.rb_state.copy_(self._e.raw_rb * self._e.sgn_body)

    def _targets(self):
        self._t.copy_(self._e.all_dof_targets * self._e.sgn_dof)
        return gymtorch.unwrap_tensor(self._t)

    def set_dof_position_target_tensor(self, sim, _):
        return self._g.set_dof_position_target_tensor(sim, self._targets())

    def set_dof_position_target_tensor_indexed(self, sim, _, ids, n):
        return self._g.set_dof_position_target_tensor_indexed(sim, self._targets(), ids, n)

    def set_actor_root_state_tensor_indexed(self, sim, _, ids, n):
        self._e.raw_root.copy_(self._e.root_states * self._e.sgn_body)
        return self._g.set_actor_root_state_tensor_indexed(sim, gymtorch.unwrap_tensor(self._e.raw_root), ids, n)

    def set_dof_state_tensor_indexed(self, sim, _, ids, n):
        self._e.raw_dof.copy_(self._e.dof_state * self._e.sgn_dof.unsqueeze(-1))
        return self._g.set_dof_state_tensor_indexed(sim, gymtorch.unwrap_tensor(self._e.raw_dof), ids, n)


class A1Z1ArmTrainSim(A1Z1DoorTraversalEnv):
    """Walking-robot door simulation whose arm action comes from outside and whose legs / base commands are frozen."""

    def _env_is_left(self, i: int) -> bool:
        return int((i + 1) * self.left_share) > int(i * self.left_share)

    def _init_buffers(self):
        super()._init_buffers()
        N, dev = self.num_envs, self.device
        self.is_left = torch.tensor([self._env_is_left(i) for i in range(N)], device=dev, dtype=torch.bool)
        if not self.is_left.any():
            return
        # position, quaternion (xyzw), linear velocity, angular velocity under a flip of y
        flip = torch.tensor([1, -1, 1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1], device=dev, dtype=torch.float32)
        self.sgn_body = torch.where(self.is_left[:, None, None], flip, torch.ones_like(flip))
        self.sgn_dof = torch.ones((N, self.total_dofs_per_env), device=dev)
        for j in (0, 4, 5):   # yaw, yaw, roll joints of the arm
            self.sgn_dof[self.is_left, self.arm_dof_idx[j]] = -1.0
        self.raw_root, self.raw_dof, self.raw_rb = self.root_states, self.dof_state, self.rb_state
        self.root_states, self.rb_state = self.raw_root * self.sgn_body, self.raw_rb * self.sgn_body
        self.dof_state = self.raw_dof * self.sgn_dof.unsqueeze(-1)
        self.dof_pos, self.dof_vel = self.dof_state[..., 0], self.dof_state[..., 1]
        self.gym = _MirrorGym(self)

    def _compute_a1_obs(self):
        if not self.is_left.any():
            return super()._compute_a1_obs()
        seen, cmd = self.root_states, self.commands
        self.root_states, self.commands = self.raw_root, cmd.clone()
        self.commands[self.is_left, 1:] *= -1.0
        obs = super()._compute_a1_obs()
        self.root_states, self.commands = seen, cmd
        return obs

    def __init__(self, arm_cfg: dict, hl_ckpt: str, **kw):
        self.ready = False
        self.left_share = float(arm_cfg['rewards']['door_opening'].get('on_robot', {}).get('left_share', 0.0))
        super().__init__(**kw)
        self.acfg_on = arm_cfg['rewards']['door_opening'].get('on_robot', {})
        self.max_episode_length = 225
        self.ecfg['pull_prob'], self.ecfg['half_open_prob'] = float(arm_cfg['rewards']['door_opening'].get('pull_prob', 1.0)), 0.0
        self.hl_policy = _load_frozen_actor(hl_ckpt, self.device)
        self.ext_action = torch.zeros((self.num_envs, 7), device=self.device)
        self.arm_policy = lambda obs: self.ext_action
        self.reward = _ArmReward(self, arm_cfg)
        self.fall_ep = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._randomize_arm_gains()
        self._record_start_states()
        self.ready = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.reward._has_stepped = True

    def _randomize_arm_gains(self):
        kp_r, kd_r = self.acfg_on.get('kp_scale', [1.0, 1.0]), self.acfg_on.get('kd_scale', [1.0, 1.0])
        # Gazebo adds the URDF joint damping to the motor's; Isaac's drive damping replaces it, so add it back here
        extra = self.acfg_on.get('joint_damping', [0.0] * 7)
        for env in self.envs:
            a = self.gym.get_actor_handle(env, 0)
            p = self.gym.get_actor_dof_properties(env, a)
            s = torch.rand(2 * len(self.arm_dof_idx)).tolist()
            for i, idx in enumerate(self.arm_dof_idx):
                p['stiffness'][idx] *= kp_r[0] + (kp_r[1] - kp_r[0]) * s[2 * i]
                p['damping'][idx] = (p['damping'][idx] + extra[i]) * (kd_r[0] + (kd_r[1] - kd_r[0]) * s[2 * i + 1])
            self.gym.set_actor_dof_properties(env, a, p)

    def _push_state(self, env_ids):
        n = len(env_ids)
        both = torch.cat([env_ids * 2, env_ids * 2 + 1]).to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states.view(-1, 13)), gymtorch.unwrap_tensor(both), 2 * n)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state.view(-1, 2)), gymtorch.unwrap_tensor(both), 2 * n)
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.all_dof_targets.view(-1)), gymtorch.unwrap_tensor(both), 2 * n)

    def _record_start_states(self):
        """Let the robot stand with the arm raised, as Gazebo does before the grasp, and keep many settled snapshots."""
        N, dev, c = self.num_envs, self.device, self.acfg_on
        u = lambda m, k=1: (torch.rand((N, k), device=dev) * 2 - 1) * m
        snaps = []
        init = torch.tensor(INIT_ARM, device=dev)
        with torch.no_grad():
            for _ in range(int(c.get('bank_rounds', 3))):
                ids = torch.arange(N, device=dev)
                super().reset_idx(ids)
                self.root_states[:, 0, 0] = u(float(c.get('start_x', 0.07)))[:, 0]
                self.root_states[:, 0, 1] = u(float(c.get('start_y', 0.07)))[:, 0]
                yaw = u(float(c.get('start_yaw', 0.10)))[:, 0]
                self.root_states[:, 0, 5], self.root_states[:, 0, 6] = torch.sin(yaw / 2), torch.cos(yaw / 2)
                arm = init.repeat(N, 1)
                arm[:, :6] += u(float(c.get('start_arm', 0.10)), 6)
                # Hard starts: hand already near the handle but misplaced (below, beside, tilted), jaw open
                hard = torch.rand(N, device=dev) < float(c.get('hard_oversample', 0.75))
                lo, hi = (torch.tensor(c.get(k, d), device=dev) for k, d in (
                    ('hard_lo', [-0.35, 1.0, -1.5, -0.9, -0.35, -0.2]), ('hard_hi', [0.35, 2.0, -0.35, 0.9, 0.35, 0.2])))
                arm[hard, :6] = (lo + (hi - lo) * torch.rand((N, 6), device=dev))[hard]
                self.dof_pos[:, self.arm_idx_t] = arm
                self.all_dof_targets[:, self.arm_idx_t] = arm
                self._push_state(ids)
                self.commands[:] = 0.0
                for k in range(120):  # 50 Hz
                    self.a1_actions = self.a1_policy(self._compute_a1_obs())
                    self.all_dof_targets[:, self.a1_idx_t] = self.a1_default_q + 0.25 * self.a1_actions
                    for _s in range(self.a1_decim):
                        self._apply_latch_and_stop_torques()
                        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.all_dof_targets))
                        self.gym.simulate(self.sim)
                        self.gym.fetch_results(self.sim, True)
                        for f in (self.gym.refresh_actor_root_state_tensor, self.gym.refresh_dof_state_tensor,
                                  self.gym.refresh_rigid_body_state_tensor):
                            f(self.sim)
                    if k >= 60 and k % 8 == 0:
                        r = self.root_states[:, 0]
                        ok = (r[:, 2] > 0.25) & (r[:, 0].abs() < 0.09) & (r[:, 1].abs() < 0.09) & ((2 * r[:, 5]).abs() < 0.15)
                        self._update_arm_target()
                        ee = self.reward._ee_frame()[0]
                        rem = self.target_pos - ee
                        near = (rem[:, 0] > 0.0) & (rem[:, 0] < 0.22) & (rem[:, 1].abs() < 0.12) & (rem[:, 2] > -0.10) & (rem[:, 2] < 0.18)
                        ok &= ~hard | (near & (self.dof_pos[:, self.handle_idx] < 0.20))
                        snaps.append([x[ok].clone() for x in (self.root_states, self.dof_state, self.rb_state,
                                                              self.a1_actions, self.all_dof_targets, hard, self.is_left)])
        self.bank = [torch.cat([s[i] for s in snaps]) for i in range(7)]
        self.bank_hard, self.bank_easy = self.bank[5].nonzero().flatten(), (~self.bank[5]).nonzero().flatten()
        # the legs are not mirrored, so a start is only reused on the side it was recorded on: [side][hard]
        self.bank_ids = [[((self.bank[6] == bool(s)) & (self.bank[5] == bool(h))).nonzero().flatten() for h in (0, 1)] for s in (0, 1)]
        self.bank = self.bank[:5]
        self.hard_start = torch.zeros(N, device=dev, dtype=torch.bool)
        r, d = self.bank[0][:, 0], self.bank[1]
        print(f'[START-STATES] {len(self.bank_easy)} normal + {len(self.bank_hard)} hard settled starts | x {r[:, 0].min():.2f}..{r[:, 0].max():.2f} y {r[:, 1].min():.2f}..{r[:, 1].max():.2f} '
              f'height {r[:, 2].mean():.3f} | lever sag {math.degrees(d[:, self.handle_idx, 0].mean()):.1f}deg')

    def reset_idx(self, env_ids):
        if not self.ready:
            return super().reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        rw = self.reward
        rw._log_episode(env_ids)
        ep = rw.extras['episode']
        ep['fall_rate'] = float(self.fall_ep[env_ids].float().mean())
        for name, m in (('hard_grip_open', self.hard_start[env_ids]), ('normal_grip_open', ~self.hard_start[env_ids]),
                        ('right_grip_open', ~self.is_left[env_ids]), ('left_grip_open', self.is_left[env_ids])):
            if m.any():
                rw._last_rates[name] = float(rw.grip_open_ep[env_ids][m].float().mean())
            ep[name] = rw._last_rates.get(name, 0.0)
        super().reset_idx(env_ids)
        n = len(env_ids)
        hard = torch.rand(n, device=self.device) < float(self.acfg_on.get('hard_prob', 0.5))
        self.hard_start[env_ids] = hard
        pick = torch.zeros(n, device=self.device, dtype=torch.long)
        for side in (0, 1):
            for h in (0, 1):
                m = (self.is_left[env_ids] == bool(side)) & (hard == bool(h))
                if m.any():
                    ids = self.bank_ids[side][h]
                    pick[m] = ids[torch.randint(len(ids), (int(m.sum()),), device=self.device)]
        root, dof, rb, a1a, tgt = (b[pick] for b in self.bank)
        self.root_states[env_ids], self.dof_state[env_ids], self.rb_state[env_ids] = root, dof, rb
        self.a1_actions[env_ids], self.all_dof_targets[env_ids] = a1a, tgt
        self.arm_targets[env_ids] = tgt[:, self.arm_idx_t]
        self._push_state(env_ids)
        self.fall_ep[env_ids] = False
        rw._clear_episode(env_ids)
        rw.fresh[env_ids] = True
        self._update_arm_target()
        self._compute_hl_obs()

    def _compute_reward_and_termination(self):
        if not self.ready:
            return super()._compute_reward_and_termination()
        self.ever_unlatched |= self.unlatched  # releases the base, as in the parent's reward step
        rw = self.reward
        rw.compute()
        proj_g = self._trunk_frames()[4]
        fallen = (self.root_states[:, 0, 2] < 0.18) | (proj_g[:, 2] > -0.5)
        self.fall_ep |= fallen
        rw.rew_buf = rw.rew_buf + float(rw.dcfg['weights']['collision']) * fallen.float()
        # From 26 deg on the arm is scripted: nothing left to learn. A time-out, so the value ahead is not lost and
        # holding the door back is never better than letting it swing on.
        rw.time_out_buf = rw.time_out_buf | (self.ever_hooked & ~fallen)
        rw.extras['time_outs'] = rw.time_out_buf
        self.rew_buf = rw.rew_buf
        self.reset_buf = rw.reset_buf.bool() | rw.time_out_buf | fallen


class Z1ArmOnRobotEnv:
    """40 -> 7 interface of Z1DoorOpenEnv (works with Z1DoorOpenVecEnvWrapper) on top of the walking robot."""

    def __init__(self, num_envs: int, cfg: dict, device: str = 'cuda:0', headless: bool = True):
        c = cfg['rewards']['door_opening']['on_robot']
        self.s = A1Z1ArmTrainSim(cfg, c['hl_ckpt'], num_envs=num_envs, cfg_path=c['robot_cfg'], a1_ckpt=c['a1_ckpt'], arm_ckpt='',
                                 device=device, headless=headless)
        self.num_envs, self.num_obs, self.num_actions, self.num_privileged_obs = num_envs, 40, 7, None
        self.max_episode_length, self.device = self.s.max_episode_length, device
        self.obs_noise = float(cfg['rewards']['door_opening'].get('obs_noise', 0.0))
        sigma = torch.zeros(40, device=device)
        sigma[0:7], sigma[7:14], sigma[14:23], sigma[23:29], sigma[36:38] = 0.01, 0.02, 0.004, 0.02, 0.02
        self.sigma = sigma
        self.rew_buf = self.s.rew_buf
        self.reset_buf = self.s.reset_buf
        self._observe()

    @property
    def episode_length_buf(self):
        return self.s.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, v):
        self.s.episode_length_buf = v

    @property
    def extras(self):
        return self.s.reward.extras

    def _observe(self):
        self.s._update_arm_target()
        self.clean_obs = self.s._compute_arm_obs()
        self.obs_buf = self.clean_obs + self.obs_noise * self.sigma * torch.randn_like(self.clean_obs)

    def reset_idx(self, env_ids):
        self.s.reset_idx(env_ids)
        self._observe()

    def step(self, actions):
        s, rw = self.s, self.s.reward
        rw.prev_actions.copy_(rw.actions)
        rw.actions = torch.clamp(actions.to(self.device), -1.0, 1.0)
        s.ext_action = rw.actions.clone()
        with torch.no_grad():
            hl = s.hl_policy(s.obs_buf)
        _, _, rew, dones, _ = s.step(hl)
        self._observe()
        self.rew_buf, self.reset_buf = rew, dones
        return self.obs_buf, None, rew, dones, self.extras
