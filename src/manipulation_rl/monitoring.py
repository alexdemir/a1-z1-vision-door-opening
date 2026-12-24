"""
Lightweight training monitor for RTX 3050 (4 GB VRAM) / 16 GB RAM.

- Always-on batched CSV episode logging (no per-step disk flushes).
- Optional scalar-only TensorBoard logging (gracefully disabled if unavailable or off).
- Never streams camera frames, depth maps, point clouds, or 3D renders.
- Saves resolved configuration into a unique timestamped run directory.
"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

from collections import deque
import csv
from datetime import datetime
from typing import Any, Dict, Optional
import yaml


class TrainingMonitor:
    """Episode-level CSV + optional TensorBoard scalar logger."""

    def __init__(self, stage_name: str, cfg: Dict[str, Any], run_dir: Optional[str] = None):
        mcfg = cfg.get('monitoring', {})
        self.stage_name = stage_name
        self.enable_csv = bool(mcfg.get('enable_csv', True))
        self.csv_flush_interval = max(1, int(mcfg.get('csv_flush_interval_episodes', 10)))
        self.enable_tb = bool(mcfg.get('enable_tensorboard', True))
        self.tb_interval = max(1, int(mcfg.get('tb_log_interval_episodes', 5)))
        self.rolling_win = deque(maxlen=max(1, int(mcfg.get('rolling_window_episodes', 50))))

        if run_dir is None:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            root = mcfg.get('root_dir', REPO_ROOT + '/runs/manipulation')
            run_dir = os.path.join(root, stage_name, stamp)
        self.run_dir = run_dir
        os.makedirs(self.run_dir, exist_ok=True)

        # Save resolved config snapshot for full reproducibility
        with open(os.path.join(self.run_dir, 'resolved_config.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        self.csv_path = os.path.join(self.run_dir, 'episodes.csv')
        self._csv_file = None
        self._csv_writer = None
        self._csv_headers = None
        self._episodes_since_flush = 0

        self._tb_writer = None
        if self.enable_tb:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb_writer = SummaryWriter(log_dir=os.path.join(self.run_dir, 'tb'))
            except Exception:
                # Training must continue normally if TensorBoard is unavailable
                self._tb_writer = None

    def log_episode(
        self,
        *,
        episode: int,
        iteration: int,
        ep_return: float,
        ep_length: int,
        success: bool,
        failure_reason: str = '',
        collisions: int = 0,
        reward_components: Optional[Dict[str, float]] = None,
        extra_metrics: Optional[Dict[str, float]] = None,
    ):
        self.rolling_win.append(1.0 if success else 0.0)
        rolling_sr = sum(self.rolling_win) / len(self.rolling_win)

        row: Dict[str, Any] = {
            'stage': self.stage_name,
            'episode': int(episode),
            'iteration': int(iteration),
            'return': round(float(ep_return), 6),
            'length': int(ep_length),
            'success': int(bool(success)),
            'rolling_success_rate': round(rolling_sr, 4),
            'failure_reason': failure_reason,
            'collisions': int(collisions),
        }
        if reward_components:
            for k, v in reward_components.items():
                row[f'rew_{k}'] = round(float(v), 6)
        if extra_metrics:
            for k, v in extra_metrics.items():
                row[k] = round(float(v), 6)

        if self.enable_csv:
            self._write_csv_row(row)

        if self._tb_writer is not None and (episode % self.tb_interval == 0):
            self._tb_writer.add_scalar(f'{self.stage_name}/return', ep_return, episode)
            self._tb_writer.add_scalar(f'{self.stage_name}/length', ep_length, episode)
            self._tb_writer.add_scalar(f'{self.stage_name}/rolling_success_rate', rolling_sr, episode)
            self._tb_writer.add_scalar(f'{self.stage_name}/collisions', collisions, episode)
            if reward_components:
                for k, v in reward_components.items():
                    self._tb_writer.add_scalar(f'{self.stage_name}_rew/{k}', v, episode)
            if extra_metrics:
                for k, v in extra_metrics.items():
                    self._tb_writer.add_scalar(f'{self.stage_name}_metrics/{k}', v, episode)
            self._tb_writer.flush()

    def _write_csv_row(self, row: Dict[str, Any]):
        if self._csv_writer is None:
            self._csv_headers = list(row.keys())
            self._csv_file = open(self.csv_path, 'w', newline='', encoding='utf-8')
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_headers, extrasaction='ignore')
            self._csv_writer.writeheader()
        self._csv_writer.writerow(row)
        self._episodes_since_flush += 1
        if self._episodes_since_flush >= self.csv_flush_interval:
            self._csv_file.flush()
            self._episodes_since_flush = 0

    def close(self):
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
