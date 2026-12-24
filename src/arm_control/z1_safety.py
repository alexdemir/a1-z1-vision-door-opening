"""Safe Unitree Z1 joint-space controller (ROS-independent core logic)."""
from dataclasses import dataclass
from typing import Iterable, Optional
import numpy as np
import yaml


Z1_JOINT_NAMES = (
    'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'jointGripper'
)

# Official URDF limits from src/z1_description/xacro/const.xacro
DEFAULT_LOWER = np.array([-2.618, 0.000, -2.880, -1.518, -1.344, -2.793, -1.571], dtype=np.float64)
DEFAULT_UPPER = np.array([ 2.618, 2.967,  0.000,  1.518,  1.344,  2.793,  0.000], dtype=np.float64)
DEFAULT_MAX_DELTA = np.array([0.08, 0.08, 0.08, 0.10, 0.10, 0.12, 0.15], dtype=np.float64)
DEFAULT_STOW = np.zeros(7, dtype=np.float64)


@dataclass(frozen=True)
class Z1Limits:
    lower: np.ndarray
    upper: np.ndarray
    max_delta: np.ndarray
    stow_pose: np.ndarray
    soft_margin: float = 0.08

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Z1Limits':
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)['arm_control']
        return cls(
            lower=np.asarray(cfg['lower_limits'], dtype=np.float64),
            upper=np.asarray(cfg['upper_limits'], dtype=np.float64),
            max_delta=np.asarray(cfg['max_delta_rad'], dtype=np.float64),
            stow_pose=np.asarray(cfg['stow_pose'], dtype=np.float64),
            soft_margin=float(cfg.get('soft_limit_margin_rad', 0.08)),
        )

    @classmethod
    def default(cls) -> 'Z1Limits':
        return cls(
            lower=DEFAULT_LOWER.copy(),
            upper=DEFAULT_UPPER.copy(),
            max_delta=DEFAULT_MAX_DELTA.copy(),
            stow_pose=DEFAULT_STOW.copy(),
        )


class Z1SafeController:
    """
    Converts normalized 7-DOF policy actions [-1, 1]^7 or absolute joint targets into
    rate-limited, URDF-clamped commands for the 6 Z1 arm joints + 1 gripper joint.
    """

    def __init__(self, limits: Optional[Z1Limits] = None):
        self.limits = limits or Z1Limits.default()
        self.prev_target: Optional[np.ndarray] = None
        self.estopped: bool = False

    def reset(self, current_q: Optional[Iterable[float]] = None):
        self.estopped = False
        if current_q is not None:
            self.prev_target = np.clip(
                np.asarray(current_q, dtype=np.float64),
                self.limits.lower,
                self.limits.upper,
            )
        else:
            self.prev_target = None

    def trigger_estop(self, current_q: Iterable[float]) -> np.ndarray:
        self.estopped = True
        safe_q = np.clip(np.asarray(current_q, dtype=np.float64), self.limits.lower, self.limits.upper)
        self.prev_target = safe_q.copy()
        return safe_q

    def clear_estop(self):
        self.estopped = False

    def step_delta(self, current_q: Iterable[float], normalized_action: Iterable[float]) -> np.ndarray:
        """Compute safe target from normalized action in [-1, 1]^7."""
        q_cur = np.asarray(current_q, dtype=np.float64)
        if q_cur.shape != (7,):
            raise ValueError(f'Expected 7 joint positions, got {q_cur.shape}')
        act = np.asarray(normalized_action, dtype=np.float64)
        if act.shape != (7,):
            raise ValueError(f'Expected 7 actions, got {act.shape}')

        if self.estopped:
            return self.trigger_estop(q_cur)

        act_clipped = np.clip(act, -1.0, 1.0)
        desired = q_cur + act_clipped * self.limits.max_delta
        return self._apply_guards(q_cur, desired)

    def step_target(self, current_q: Iterable[float], desired_q: Iterable[float]) -> np.ndarray:
        """Move safely toward an absolute 7-DOF target respecting max_delta and URDF limits."""
        q_cur = np.asarray(current_q, dtype=np.float64)
        q_des = np.asarray(desired_q, dtype=np.float64)
        if q_cur.shape != (7,) or q_des.shape != (7,):
            raise ValueError('Expected 7-element joint arrays')
        if self.estopped:
            return self.trigger_estop(q_cur)
        return self._apply_guards(q_cur, q_des)

    def _apply_guards(self, q_cur: np.ndarray, desired: np.ndarray) -> np.ndarray:
        ref = q_cur if self.prev_target is None else self.prev_target
        delta = np.clip(desired - ref, -self.limits.max_delta, self.limits.max_delta)
        target = ref + delta
        # Anti-windup guard: never let target run > max_delta ahead of actual joint position
        target = np.clip(target, q_cur - self.limits.max_delta, q_cur + self.limits.max_delta)
        target = np.clip(target, self.limits.lower, self.limits.upper)
        self.prev_target = target.copy()
        return target

    def soft_limit_violation(self, q: Iterable[float]) -> float:
        """Sum of excess penetration into the soft limit margin (rad)."""
        q_arr = np.asarray(q, dtype=np.float64)
        low_viol = np.maximum(0.0, (self.limits.lower + self.limits.soft_margin) - q_arr)
        high_viol = np.maximum(0.0, q_arr - (self.limits.upper - self.limits.soft_margin))
        return float(np.sum(low_viol + high_viol))
