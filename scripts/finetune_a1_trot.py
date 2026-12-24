#!/usr/bin/env python3
"""
Stage E.1.7, curriculum step 1 — teach a real trot (flat ground, arm payload fixed per episode, no door wrench).

E.1.6 drags its front feet (95% stance, ~1 step/s) while the rear pair steps twice as often.
Reward design (Alex):
  trot_sync     +0.4  one diagonal pair in stance WHILE the other swings. Standing or dragging scores 0.
  feet_slip     -0.6  sum of |v_xy|^2 over feet in contact. Small on purpose: tracking pays only ~0.35 more
                      for walking than for standing at 0.35 m/s, so a big penalty would teach it to stop.
  feet_air_time  8.0  target 0.15 s (was 1.5 / 0.25 s). Paid only on touchdown, hence the large weight.

Resumes from E.1.6 and exports to a NEW file (a1_policy_e17.npz).
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

import finetune_a1_gait_quality as gait  # applies the E.1.6 hip/height terms
from isaacgym import gymtorch
import torch

base = gait.base
Env, Cfg = base.A1ManipulationBalanceEnv, base.A1ManipulationBalanceCfg

R_TROT_SYNC = 0.4
S_FEET_SLIP = -0.6
W_AIR_TIME = 8.0
AIR_TIME_TARGET_S = 0.15
FL, FR, RL, RR = 0, 1, 2, 3  # order of env.feet_indices

_init_buffers = Env._init_buffers


def _init_buffers_with_feet(self):
    _init_buffers(self)
    self.rb_states = gymtorch.wrap_tensor(self.gym.acquire_rigid_body_state_tensor(self.sim)).view(self.num_envs, -1, 13)


def _foot_contact(self):
    return self.contact_forces[:, self.feet_indices, 2] > 1.0


def _moving(self):
    return (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()


def _reward_trot_sync(self):
    c = _foot_contact(self)
    trot = (c[:, FL] == c[:, RR]) & (c[:, FR] == c[:, RL]) & (c[:, FL] != c[:, FR])
    return trot.float() * _moving(self)


def _reward_feet_slip(self):
    self.gym.refresh_rigid_body_state_tensor(self.sim)
    v2 = torch.sum(torch.square(self.rb_states[:, self.feet_indices, 7:9]), dim=-1)
    return torch.sum(v2 * _foot_contact(self).float(), dim=1)


Env._init_buffers = _init_buffers_with_feet
Env._reward_trot_sync = _reward_trot_sync
Env._reward_feet_slip = _reward_feet_slip
Cfg.rewards.scales.trot_sync = R_TROT_SYNC
Cfg.rewards.scales.feet_slip = S_FEET_SLIP
Cfg.rewards.scales.feet_air_time = W_AIR_TIME
Cfg.rewards.feet_air_time_target = AIR_TIME_TARGET_S
Cfg.domain_rand.enable_door_wrench = False  # returns in the last curriculum step
base.DEFAULT_PHASE3_CKPT = REPO_ROOT + '/runs/phase3_manipulation_balance/20261223_175413/model_300.pt'
base.DEFAULT_EXPORT_NPZ = REPO_ROOT + '/src/a1_description/config/a1_policy_e17.npz'

if __name__ == '__main__':
    base.main()
