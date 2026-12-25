#!/usr/bin/env python3
"""
Stage E.1.8 — make the legs really follow the commanded walking speed (flat ground, no door wrench).

E.1.7 (e17) walks sideways at ~60% of the command and keeps ~85% of the speed reward, and the trot rewards
were paid even for stepping on the spot. Reward design (Alex):
  tracking_lin_vel  sigma 0.13 (was 0.25). The turn reward keeps tracking_sigma = 0.25.
  trot_sync, feet_air_time  multiplied by the achieved share of the commanded velocity:
                      gate = clip(v . cmd / |cmd|^2, 0, 1)
                    0 = standing, stepping on the spot or walking the wrong way; 1 = full commanded speed.
Turning on the spot is NOT addressed here: with no walking command the gate stays 0, as in E.1.7.

Resumes from E.1.7 and exports to a NEW file (a1_policy_e18.npz).
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

import finetune_a1_trot as trot  # applies the E.1.6 and E.1.7 terms, imports isaacgym before torch
import torch

base, Env, Cfg = trot.base, trot.Env, trot.Cfg
LIN_SIGMA = 0.13

_trot_sync, _feet_air_time = Env._reward_trot_sync, Env._reward_feet_air_time


def _speed_share(self):
    """Share of the commanded walking velocity reached along the command direction, 0..1."""
    cmd = self.commands[:, :2]
    size = torch.norm(cmd, dim=1).clamp(min=1e-6)
    speed = torch.sum(self.base_lin_vel[:, :2] * cmd, dim=1) / size
    return (speed / size).clamp(0.0, 1.0)


def _reward_tracking_lin_vel(self):
    err2 = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
    return torch.exp(-err2 / LIN_SIGMA)


Env._reward_tracking_lin_vel = _reward_tracking_lin_vel
Env._reward_trot_sync = lambda self: _trot_sync(self) * _speed_share(self)
Env._reward_feet_air_time = lambda self: _feet_air_time(self) * _speed_share(self)
base.DEFAULT_PHASE3_CKPT = REPO_ROOT + '/runs/phase3_manipulation_balance/20261223_185211/model_300.pt'
base.DEFAULT_EXPORT_NPZ = REPO_ROOT + '/src/a1_description/config/a1_policy_e18.npz'

if __name__ == '__main__':
    base.main()
