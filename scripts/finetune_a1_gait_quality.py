#!/usr/bin/env python3
"""
Stage E.1.6 — gait-quality fine-tune of the E.1.5 balance policy.

E.1.5 survives well but walks badly (measured in Isaac Gym at vx=0.35): trunk sagged to 0.266 m
(target 0.32) and rear hips tucked ~0.39 rad inward, so the rear feet cross under the body.
Nothing in its reward penalised that. This keeps the same env, arm payload and door wrenches, and adds:
  - hip_pos: penalty on hip abduction deviating from the default stance
  - a base_height weight strong enough to matter at a 5 cm sag

Exports to a NEW file (a1_policy_e16.npz); E.1.5 is left untouched.
Accepts the same CLI flags as finetune_a1_manipulation_balance.py.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finetune_a1_manipulation_balance as base  # imports isaacgym before torch
import torch

HIP_IDX = [0, 3, 6, 9]


def _reward_hip_pos(self):
    err = self.dof_pos[:, HIP_IDX] - self.default_dof_pos[:, HIP_IDX]
    return torch.sum(torch.square(err), dim=1)


base.A1ManipulationBalanceEnv._reward_hip_pos = _reward_hip_pos
base.A1ManipulationBalanceCfg.rewards.scales.hip_pos = -3.0
base.A1ManipulationBalanceCfg.rewards.scales.base_height = -120.0
base.A1ManipulationBalanceCfgPPO.algorithm.learning_rate = 2e-4
base.DEFAULT_PHASE3_CKPT = REPO_ROOT + '/runs/phase3_manipulation_balance/20261221_123449/model_200.pt'
base.DEFAULT_EXPORT_NPZ = REPO_ROOT + '/src/a1_description/config/a1_policy_e16.npz'

if __name__ == '__main__':
    base.main()
