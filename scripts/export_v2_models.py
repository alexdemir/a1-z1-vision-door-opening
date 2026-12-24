#!/usr/bin/env python3
"""Export all trained v2 RL checkpoints (.pt) to lightweight .npz actors under models/v2_learn/."""
import os
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT_DIR = os.path.join(ROOT, 'models', 'v2_learn')

EXPORTS = [
    (
        'runs/phase3_manipulation_balance/20261221_123449/model_200.pt',
        'a1_policy_e15.npz',
    ),
    (
        'runs/v2_learn/stage_d_door/20261221_231340/model_150.pt',
        'z1_teacher_door_v2.npz',
    ),
    (
        'runs/v2_learn/stage_e2_traversal/20261223_002124/model_150.pt',
        'e2_push.npz',
    ),
    (
        'runs/v2_learn/stage_e2_traversal/20261223_001414/model_150.pt',
        'e2_pull_stow.npz',
    ),
    (
        'runs/v2_learn/stage_e2_traversal/20261223_194608/model_250.pt',
        'e2_pull_arm.npz',
    ),
]


def export_actor_npz(ckpt_path: str, out_npz: str):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt['model_state_dict']
    weights = {}
    i = 0
    layer_idx = 0
    while f'actor.{i}.weight' in sd:
        weights[f'w{layer_idx}'] = sd[f'actor.{i}.weight'].cpu().numpy().astype(np.float32)
        weights[f'b{layer_idx}'] = sd[f'actor.{i}.bias'].cpu().numpy().astype(np.float32)
        i += 2
        layer_idx += 1
    if not weights:
        raise RuntimeError(f'No actor weights found in {ckpt_path}')
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez(out_npz, **weights)
    in_dim = weights['w0'].shape[1]
    out_dim = weights[f'w{layer_idx - 1}'].shape[0]
    print(f'[EXPORT] {os.path.basename(out_npz):24s} ({in_dim}->{out_dim}, {layer_idx} layers) <- {ckpt_path}')


def main():
    for rel_ckpt, out_name in EXPORTS:
        ckpt_path = os.path.join(ROOT, rel_ckpt)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        export_actor_npz(ckpt_path, os.path.join(OUT_DIR, out_name))
    print(f'[DONE] Exported all v2 actors to: {OUT_DIR}')


if __name__ == '__main__':
    main()
