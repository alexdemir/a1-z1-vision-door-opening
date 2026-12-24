"""
Industry-standard closed-loop Grasp Gripper FSM Controller shared between
Isaac Gym (Teacher Stage B/C/D) and Gazebo / Student (Phase 5/6).

Uses ONLY sensor-available quantities (zero privileged simulator ground truth):
- err = ee_pos - target_pos  (FK ee_pos vs. sim handle in Teacher, or RGB-D camera estimate in Student/Gazebo)
- ori_err                    (FK forward/upward alignment)
- q_grip, dq_grip            (real Z1 jointGripper encoder position & velocity)

States:
  0 = OPEN_APPROACH : Hold jaw open (-1.00 rad) while arm aligns inside mouth box.
  1 = CLOSING       : Ramp q_target smoothly toward 0.00 rad once aligned for `align_trigger_steps`.
  2 = GRASPED_HOLD  : Handle physically pinched (q_grip stalled in [-0.45, -0.06] rad) -> hold firm 0.00 rad.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class GripperFSMConfig:
    open_rad: float = -1.00
    closed_rad: float = 0.00
    close_step_rad: float = 0.14
    open_step_rad: float = 0.20
    dx_min: float = -0.022
    dx_max: float = 0.035
    dy_tol: float = 0.050
    dz_tol: float = 0.030
    ori_tol: float = 0.50
    align_trigger_steps: int = 2
    approach_z_offset: float = -0.008   # Clear below handle bottom while sliding in
    grasp_z_offset: float = 0.006       # Gentle lift into handle bottom (ramped smoothly) while pinching
    z_ramp_step_m: float = 0.002        # Smooth 2mm/step Z ramp so arm never yanks off the handle
    empty_shut_rad: float = -0.05
    empty_retry_steps: int = 5
    grasp_min_rad: float = -0.45
    grasp_max_rad: float = -0.06
    pinch_confirm_steps: int = 3        # Position-based hold confirmation (immune to PhysX dq6 jitter)
    reopen_cooldown_steps: int = 8      # Pause after an empty-shut retry so jaw opens cleanly without chatter


class SingleGripperController:
    """Scalar/NumPy closed-loop gripper FSM for Gazebo deployment and unit tests."""

    OPEN_APPROACH = 0
    CLOSING = 1
    GRASPED_HOLD = 2

    def __init__(self, cfg: GripperFSMConfig = None):
        self.cfg = cfg or GripperFSMConfig()
        self.reset()

    def reset(self):
        self.state = self.OPEN_APPROACH
        self.q_target = float(self.cfg.open_rad)
        self.align_count = 0
        self.pinch_count = 0
        self.empty_count = 0
        self.cooldown = 0

    def is_aligned(self, err_xyz, ori_err: float) -> bool:
        dx, dy, dz = float(err_xyz[0]), float(err_xyz[1]), float(err_xyz[2])
        c = self.cfg
        return (
            c.dx_min <= dx <= c.dx_max
            and abs(dy) <= c.dy_tol
            and abs(dz) <= c.dz_tol
            and float(ori_err) <= c.ori_tol
        )

    def step(self, err_xyz, ori_err: float, q_grip: float, dq_grip: float = 0.0):
        c = self.cfg
        aligned = self.is_aligned(err_xyz, ori_err)

        if self.state == self.OPEN_APPROACH:
            self.q_target = max(c.open_rad, min(c.closed_rad, self.q_target - c.open_step_rad))
            if self.cooldown > 0:
                self.cooldown -= 1
                self.align_count = 0
            elif aligned:
                self.align_count += 1
            else:
                self.align_count = 0
            if self.align_count >= c.align_trigger_steps:
                self.state = self.CLOSING
                self.pinch_count = 0
                self.empty_count = 0

        elif self.state == self.CLOSING:
            self.q_target = min(c.closed_rad, self.q_target + c.close_step_rad)
            # Confirm pinch by sustained position in [grasp_min_rad, grasp_max_rad] (immune to solver vel jitter)
            if self.q_target >= -0.02:
                if c.grasp_min_rad <= q_grip <= c.grasp_max_rad:
                    self.pinch_count += 1
                    self.empty_count = 0
                    if self.pinch_count >= c.pinch_confirm_steps:
                        self.state = self.GRASPED_HOLD
                elif q_grip > c.empty_shut_rad:
                    self.pinch_count = 0
                    self.empty_count += 1
                    if self.empty_count >= c.empty_retry_steps:
                        # Missed handle (closed on empty air) -> auto retry with smooth reopen cooldown!
                        self.state = self.OPEN_APPROACH
                        self.align_count = 0
                        self.empty_count = 0
                        self.cooldown = c.reopen_cooldown_steps
                else:
                    self.pinch_count = 0

        elif self.state == self.GRASPED_HOLD:
            self.q_target = c.closed_rad
            # Detect slip/drop (jaw snapped shut onto empty air)
            if q_grip > c.empty_shut_rad:
                self.empty_count += 1
                if self.empty_count >= c.empty_retry_steps:
                    self.state = self.OPEN_APPROACH
                    self.align_count = 0
                    self.empty_count = 0
                    self.cooldown = c.reopen_cooldown_steps
            else:
                self.empty_count = 0

        return self.q_target, self.state


class VectorizedGripperController:
    """GPU PyTorch vectorized closed-loop gripper FSM for Isaac Gym Teacher envs."""

    OPEN_APPROACH = 0
    CLOSING = 1
    GRASPED_HOLD = 2

    def __init__(self, num_envs: int, device: str = 'cuda:0', cfg: GripperFSMConfig = None):
        import torch
        self._torch = torch
        self.num_envs = int(num_envs)
        self.device = device
        self.cfg = cfg or GripperFSMConfig()

        self.state = torch.zeros(self.num_envs, device=device, dtype=torch.long)
        self.q_target = torch.full((self.num_envs,), float(self.cfg.open_rad), device=device, dtype=torch.float32)
        self.align_count = torch.zeros(self.num_envs, device=device, dtype=torch.long)
        self.pinch_count = torch.zeros(self.num_envs, device=device, dtype=torch.long)
        self.empty_count = torch.zeros(self.num_envs, device=device, dtype=torch.long)

    def reset_idx(self, env_ids):
        self.state[env_ids] = self.OPEN_APPROACH
        self.q_target[env_ids] = float(self.cfg.open_rad)
        self.align_count[env_ids] = 0
        self.pinch_count[env_ids] = 0
        self.empty_count[env_ids] = 0

    def step(self, dx, dy, dz, ori_err, q_grip, dq_grip):
        torch = self._torch
        c = self.cfg

        aligned = (
            (dx >= c.dx_min) & (dx <= c.dx_max)
            & (torch.abs(dy) <= c.dy_tol)
            & (torch.abs(dz) <= c.dz_tol)
            & (ori_err <= c.ori_tol)
        )

        is_open = self.state == self.OPEN_APPROACH
        is_closing = self.state == self.CLOSING
        is_hold = self.state == self.GRASPED_HOLD

        # 1. OPEN_APPROACH: keep jaw open; trigger CLOSING after `align_trigger_steps` consecutive aligned steps
        self.align_count = torch.where(is_open & aligned, self.align_count + 1, torch.where(is_open, torch.zeros_like(self.align_count), self.align_count))
        start_close = is_open & (self.align_count >= c.align_trigger_steps)
        open_tgt = torch.clamp(self.q_target - c.open_step_rad, c.open_rad, c.closed_rad)
        self.q_target = torch.where(is_open, open_tgt, self.q_target)

        # 2. CLOSING: ramp toward closed_rad; transition to GRASPED_HOLD if stalled on handle, else RETRY on empty air
        close_tgt = torch.clamp(self.q_target + c.close_step_rad, c.open_rad, c.closed_rad)
        self.q_target = torch.where(is_closing | start_close, close_tgt, self.q_target)

        at_cmd_closed = self.q_target >= -0.02
        in_pinch_band = at_cmd_closed & (q_grip >= c.grasp_min_rad) & (q_grip <= c.grasp_max_rad)
        empty_shut = at_cmd_closed & (q_grip > c.empty_shut_rad)

        self.pinch_count = torch.where(
            is_closing & in_pinch_band,
            self.pinch_count + 1,
            torch.zeros_like(self.pinch_count),
        )
        enter_hold = is_closing & (self.pinch_count >= c.pinch_confirm_steps)
        self.empty_count = torch.where(
            (is_closing | is_hold) & empty_shut,
            self.empty_count + 1,
            torch.zeros_like(self.empty_count),
        )
        do_retry = (is_closing | is_hold) & (self.empty_count >= c.empty_retry_steps)

        # 3. GRASPED_HOLD: hold firm at closed_rad
        self.q_target = torch.where(is_hold & (~do_retry), torch.full_like(self.q_target, c.closed_rad), self.q_target)

        # Update FSM states
        new_state = self.state.clone()
        new_state = torch.where(start_close, torch.full_like(new_state, self.CLOSING), new_state)
        new_state = torch.where(enter_hold, torch.full_like(new_state, self.GRASPED_HOLD), new_state)
        new_state = torch.where(do_retry, torch.full_like(new_state, self.OPEN_APPROACH), new_state)
        self.state = new_state

        self.align_count = torch.where(do_retry, torch.zeros_like(self.align_count), self.align_count)
        self.pinch_count = torch.where(do_retry | enter_hold, torch.zeros_like(self.pinch_count), self.pinch_count)
        self.empty_count = torch.where(do_retry | enter_hold, torch.zeros_like(self.empty_count), self.empty_count)

        return self.q_target, self.state
