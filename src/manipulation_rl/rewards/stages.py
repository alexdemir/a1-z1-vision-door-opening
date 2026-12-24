"""
Modular, stage-specific reward functions for Z1 door manipulation:
  - reach_reward (Stage A)
  - grasp_reward (Stage B)
  - handle_operation_reward (Stage C)
  - door_opening_reward (Stage D)

All weights, tolerances, and hold durations come from config/training.yaml.
Every term is returned individually so learning curves and reward-hacking tests
can inspect each component independently from total reward and success criteria.
"""
import math
from typing import Any, Dict, Iterable, Optional
import numpy as np

from .base import RewardResult, wrap_angle_diff


def _action_rate_sq(action: Iterable[float], prev_action: Iterable[float]) -> float:
    a = np.asarray(action, dtype=np.float64)
    pa = np.asarray(prev_action, dtype=np.float64)
    return float(np.sum((a - pa) ** 2))


def reach_reward(
    *,
    dist: float,
    prev_dist: float,
    ori_err_rad: float,
    prev_ori_err_rad: float,
    action: Iterable[float],
    prev_action: Iterable[float],
    joint_limit_excess: float,
    collision: bool,
    hold_steps: int,
    cfg: Dict[str, Any],
) -> RewardResult:
    """Stage A — Arm reach toward pre-grasp handle pose."""
    rcfg = cfg['rewards']['reach']
    w = rcfg['weights']
    clip_prog = float(rcfg['max_progress_clip'])

    d_prog = float(np.clip(prev_dist - dist, -clip_prog, clip_prog))
    o_prog = float(np.clip(prev_ori_err_rad - ori_err_rad, -0.25, 0.25))
    near_gate = math.exp(-5.0 * max(dist, 0.0))

    comps = {
        'dist_progress': float(w['dist_progress']) * d_prog,
        'dist_shaping': float(w['dist_shaping']) * math.exp(-float(rcfg['dist_shaping_k']) * max(dist, 0.0)),
        'ori_progress': float(w['ori_progress']) * o_prog * near_gate,
        'ori_shaping': float(w['ori_shaping']) * math.exp(-float(rcfg['ori_shaping_k']) * max(ori_err_rad, 0.0)) * near_gate,
        'action_rate': float(w['action_rate']) * _action_rate_sq(action, prev_action),
        'joint_limit': float(w['joint_limit']) * max(0.0, float(joint_limit_excess)),
        'collision': float(w['collision']) if collision else 0.0,
    }
    total = float(sum(comps.values()))

    scfg = rcfg['success']
    # Distance alone is never sufficient: orientation + zero collision required
    success_step = (
        (dist <= float(scfg['dist_tol_m']))
        and (ori_err_rad <= float(scfg['ori_tol_rad']))
        and (not collision)
    )
    new_hold = (hold_steps + 1) if success_step else 0
    stage_completed = new_hold >= int(scfg['hold_steps'])

    return RewardResult(
        total=total,
        components=comps,
        success_step=success_step,
        stage_completed=stage_completed,
        terminated=bool(collision),
        failure_reason='collision' if collision else '',
        metrics={'dist_m': float(dist), 'ori_err_rad': float(ori_err_rad), 'hold_steps': new_hold},
    )


def grasp_reward(
    *,
    dist: float,
    grasp_verified: bool,
    prev_grasp_verified: bool,
    contact_force_n: float,
    action: Iterable[float],
    prev_action: Iterable[float],
    collision: bool,
    hold_steps: int,
    cfg: Dict[str, Any],
) -> RewardResult:
    """Stage B — Establish and maintain a verified grasp on the handle."""
    gcfg = cfg['rewards']['grasp']
    w = gcfg['weights']

    max_force = float(gcfg['max_safe_force_n'])
    excess_force = max(0.0, (float(contact_force_n) - max_force) / max(max_force, 1.0))
    lost_grasp = bool(prev_grasp_verified and not grasp_verified)

    # Proximity alone gives only small alignment shaping, never grasp credit
    comps = {
        'pregrasp_align': float(w['pregrasp_align']) * math.exp(-float(gcfg['align_k']) * max(dist, 0.0)),
        'grasp_established': float(w['grasp_established']) if (grasp_verified and not prev_grasp_verified) else 0.0,
        'grasp_hold': float(w['grasp_hold']) if grasp_verified else 0.0,
        'slip_or_drop': float(w['slip_or_drop']) if lost_grasp else 0.0,
        'excessive_force': float(w['excessive_force']) * excess_force,
        'action_rate': float(w['action_rate']) * _action_rate_sq(action, prev_action),
        'collision': float(w['collision']) if collision else 0.0,
    }
    total = float(sum(comps.values()))

    scfg = gcfg['success']
    # Proximity alone cannot pass Stage B: verified contact + safe force required
    success_step = bool(grasp_verified and (excess_force == 0.0) and (not collision))
    new_hold = (hold_steps + 1) if success_step else 0
    stage_completed = new_hold >= int(scfg['hold_steps'])

    failure_reason = ''
    if collision:
        failure_reason = 'collision'
    elif excess_force > 0.5:
        failure_reason = 'excessive_force'

    return RewardResult(
        total=total,
        components=comps,
        success_step=success_step,
        stage_completed=stage_completed,
        terminated=bool(collision),
        failure_reason=failure_reason,
        metrics={'grasp_verified': bool(grasp_verified), 'contact_force_n': float(contact_force_n), 'hold_steps': new_hold},
    )


def handle_operation_reward(
    *,
    handle_angle_rad: float,
    prev_handle_angle_rad: float,
    grasp_verified: bool,
    contact_force_n: float,
    action: Iterable[float],
    prev_action: Iterable[float],
    collision: bool,
    hold_steps: int,
    cfg: Dict[str, Any],
) -> RewardResult:
    """Stage C — Operate handle/latch in the correct direction while holding grasp."""
    hcfg = cfg['rewards']['handle_operation']
    w = hcfg['weights']

    d_handle = wrap_angle_diff(handle_angle_rad, prev_handle_angle_rad)
    # Anti-hack gate: handle progress is ONLY rewarded while grasp is verified
    gated_progress = d_handle if grasp_verified else 0.0

    max_force = float(hcfg['max_safe_force_n'])
    excess_force = max(0.0, (float(contact_force_n) - max_force) / max(max_force, 1.0))

    comps = {
        'handle_progress': float(w['handle_progress']) * gated_progress,
        'grasp_maintained': float(w['grasp_maintained']) if grasp_verified else 0.0,
        'lost_grasp': float(w['lost_grasp']) if (not grasp_verified) else 0.0,
        'excessive_force': float(w['excessive_force']) * excess_force,
        'action_rate': float(w['action_rate']) * _action_rate_sq(action, prev_action),
        'collision': float(w['collision']) if collision else 0.0,
    }
    total = float(sum(comps.values()))

    scfg = hcfg['success']
    success_step = bool(
        grasp_verified
        and (handle_angle_rad >= float(scfg['target_handle_rad']))
        and (not collision)
    )
    new_hold = (hold_steps + 1) if success_step else 0
    stage_completed = new_hold >= int(scfg['hold_steps'])

    return RewardResult(
        total=total,
        components=comps,
        success_step=success_step,
        stage_completed=stage_completed,
        terminated=bool(collision),
        failure_reason='collision' if collision else ('' if grasp_verified else 'lost_grasp'),
        metrics={'handle_angle_rad': float(handle_angle_rad), 'd_handle_rad': d_handle, 'hold_steps': new_hold},
    )


def door_opening_reward(
    *,
    door_angle_rad: float,
    prev_door_angle_rad: float,
    latch_unlocked: bool,
    grasp_verified: bool,
    base_tilt_rad: float,
    action: Iterable[float],
    prev_action: Iterable[float],
    joint_limit_excess: float,
    collision: bool,
    hold_steps: int,
    cfg: Dict[str, Any],
) -> RewardResult:
    """Stage D — Push hinged door open after latch is released while keeping base stable."""
    dcfg = cfg['rewards']['door_opening']
    w = dcfg['weights']

    d_door = wrap_angle_diff(door_angle_rad, prev_door_angle_rad)
    # Anti-hack gate: pushing door without unlocking latch yields zero progress + penalty
    valid_push = bool(latch_unlocked and not collision)
    gated_door_progress = d_door if valid_push else 0.0
    unlatched_push = bool((not latch_unlocked) and (d_door > 1e-3))

    max_tilt = float(dcfg['max_safe_tilt_rad'])
    tilt_excess = max(0.0, float(base_tilt_rad) - max_tilt)
    target_door = float(dcfg['success']['target_door_rad'])
    target_reached = bool(valid_push and (door_angle_rad >= target_door))

    comps = {
        'door_progress': float(w['door_progress']) * gated_door_progress,
        'target_reached_bonus': float(w['target_reached_bonus']) if target_reached else 0.0,
        'unlatched_push': float(w['unlatched_push']) if unlatched_push else 0.0,
        'lost_grasp': float(w['lost_grasp']) if (not grasp_verified and not target_reached) else 0.0,
        'base_stability': float(w['base_stability']) * tilt_excess,
        'action_rate': float(w['action_rate']) * _action_rate_sq(action, prev_action),
        'joint_limit': float(w['joint_limit']) * max(0.0, float(joint_limit_excess)),
        'collision': float(w['collision']) if collision else 0.0,
    }
    total = float(sum(comps.values()))

    success_step = bool(
        latch_unlocked
        and (door_angle_rad >= target_door)
        and (tilt_excess == 0.0)
        and (not collision)
    )
    new_hold = (hold_steps + 1) if success_step else 0
    stage_completed = new_hold >= int(dcfg['success']['hold_steps'])

    base_unstable = tilt_excess > 0.20
    failure_reason = ''
    if collision:
        failure_reason = 'collision'
    elif base_unstable:
        failure_reason = 'base_unstable'
    elif unlatched_push:
        failure_reason = 'unlatched_push'

    return RewardResult(
        total=total,
        components=comps,
        success_step=success_step,
        stage_completed=stage_completed,
        terminated=bool(collision or base_unstable),
        failure_reason=failure_reason,
        metrics={'door_angle_rad': float(door_angle_rad), 'latch_unlocked': latch_unlocked, 'hold_steps': new_hold},
    )
