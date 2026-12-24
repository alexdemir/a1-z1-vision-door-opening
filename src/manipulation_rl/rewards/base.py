"""Shared reward utilities, config loading, and quaternion/angle helpers."""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from dataclasses import dataclass, field
import math
from typing import Any, Dict
import numpy as np
import yaml


DEFAULT_CONFIG_PATH = REPO_ROOT + '/config/training.yaml'


@dataclass
class RewardResult:
    """Structured output returned by every modular stage reward."""
    total: float
    components: Dict[str, float]
    success_step: bool
    stage_completed: bool
    terminated: bool
    failure_reason: str = ''
    metrics: Dict[str, Any] = field(default_factory=dict)


def load_training_config(path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def wrap_angle_diff(curr_rad: float, prev_rad: float) -> float:
    """Signed shortest angular change (curr - prev) wrapped into [-pi, pi]."""
    diff = float(curr_rad) - float(prev_rad)
    return math.atan2(math.sin(diff), math.cos(diff))


def quat_angle_error(q1, q2) -> float:
    """Shortest rotation angle (rad in [0, pi]) between two xyzw quaternions."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    dot = min(1.0, abs(float(np.dot(a, b))))
    return 2.0 * math.acos(dot)
