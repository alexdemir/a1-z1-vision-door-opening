import csv
import os
import sys
import tempfile
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from arm_control import Z1Limits, Z1SafeController
from manipulation_rl import (
    TrainingMonitor,
    door_opening_reward,
    grasp_reward,
    handle_operation_reward,
    load_training_config,
    reach_reward,
)

CFG_PATH = os.path.join(PROJECT_ROOT, 'config', 'training.yaml')


def test_z1_safe_controller_clamping_rate_limit_and_estop():
    limits = Z1Limits.from_yaml(CFG_PATH)
    ctrl = Z1SafeController(limits)
    q = np.zeros(7)
    ctrl.reset(q)

    # Full +1 normalized action must respect per-step max_delta and URDF upper limits
    tgt = ctrl.step_delta(q, np.ones(7))
    assert np.all(np.abs(tgt - q) <= limits.max_delta + 1e-9)
    # joint3 upper limit is 0.0, jointGripper upper limit is 0.0 -> clamped to 0.0!
    assert tgt[2] == 0.0
    assert tgt[6] == 0.0

    # Large absolute target must be rate-limited per step
    far_target = np.array([2.0, 2.0, -2.0, 1.0, 1.0, 2.0, -1.0])
    step1 = ctrl.step_target(q, far_target)
    assert np.all(np.abs(step1 - q) <= limits.max_delta + 1e-9)

    # E-stop freezes at current joint position
    frozen = ctrl.trigger_estop(step1)
    assert np.allclose(frozen, step1)
    after_estop = ctrl.step_delta(step1, np.ones(7))
    assert np.allclose(after_estop, step1)


def test_reach_reward_components_and_hold_gate():
    cfg = load_training_config(CFG_PATH)
    z = np.zeros(7)
    # Moving closer with good orientation gives positive progress
    res = reach_reward(
        dist=0.10, prev_dist=0.14, ori_err_rad=0.15, prev_ori_err_rad=0.25,
        action=z, prev_action=z, joint_limit_excess=0.0, collision=False, hold_steps=0, cfg=cfg,
    )
    assert res.components['dist_progress'] > 0.0
    assert res.components['ori_progress'] > 0.0
    assert not res.success_step

    # Distance alone (0.02m) with bad orientation (0.8 rad) MUST NOT count as success
    res_bad_ori = reach_reward(
        dist=0.02, prev_dist=0.02, ori_err_rad=0.80, prev_ori_err_rad=0.80,
        action=z, prev_action=z, joint_limit_excess=0.0, collision=False, hold_steps=9, cfg=cfg,
    )
    assert not res_bad_ori.success_step
    assert not res_bad_ori.stage_completed

    # Good distance + good orientation for configured hold_steps completes Stage A
    hold_req = int(cfg['rewards']['reach']['success']['hold_steps'])
    res_ok = reach_reward(
        dist=0.02, prev_dist=0.02, ori_err_rad=0.10, prev_ori_err_rad=0.10,
        action=z, prev_action=z, joint_limit_excess=0.0, collision=False, hold_steps=hold_req - 1, cfg=cfg,
    )
    assert res_ok.success_step
    assert res_ok.stage_completed


def test_anti_hack_1_reaching_without_grasping():
    cfg = load_training_config(CFG_PATH)
    z = np.zeros(7)
    res = grasp_reward(
        dist=0.005, grasp_verified=False, prev_grasp_verified=False,
        contact_force_n=0.0, action=z, prev_action=z, collision=False, hold_steps=20, cfg=cfg,
    )
    assert res.components['grasp_established'] == 0.0
    assert res.components['grasp_hold'] == 0.0
    assert not res.success_step
    assert not res.stage_completed


def test_anti_hack_2_pushing_door_without_operating_handle():
    cfg = load_training_config(CFG_PATH)
    z = np.zeros(7)
    res = door_opening_reward(
        door_angle_rad=0.50, prev_door_angle_rad=0.40,
        latch_unlocked=False, grasp_verified=False, base_tilt_rad=0.02,
        action=z, prev_action=z, joint_limit_excess=0.0, collision=False, hold_steps=0, cfg=cfg,
    )
    assert res.components['door_progress'] == 0.0
    assert res.components['unlatched_push'] < 0.0
    assert res.total < 0.0
    assert not res.success_step
    assert res.failure_reason == 'unlatched_push'


def test_anti_hack_3_wrong_handle_direction():
    cfg = load_training_config(CFG_PATH)
    z = np.zeros(7)
    res = handle_operation_reward(
        handle_angle_rad=-0.10, prev_handle_angle_rad=0.05,
        grasp_verified=True, contact_force_n=10.0,
        action=z, prev_action=z, collision=False, hold_steps=0, cfg=cfg,
    )
    assert res.components['handle_progress'] < 0.0
    assert not res.success_step


def test_anti_hack_4_lost_grasp_gates_handle_progress():
    cfg = load_training_config(CFG_PATH)
    z = np.zeros(7)
    res = handle_operation_reward(
        handle_angle_rad=0.60, prev_handle_angle_rad=0.40,
        grasp_verified=False, contact_force_n=0.0,
        action=z, prev_action=z, collision=False, hold_steps=10, cfg=cfg,
    )
    assert res.components['handle_progress'] == 0.0
    assert res.components['lost_grasp'] < 0.0
    assert not res.success_step
    assert not res.stage_completed


def test_anti_hack_5_collision_exploit_blocked():
    cfg = load_training_config(CFG_PATH)
    z = np.zeros(7)
    res = door_opening_reward(
        door_angle_rad=1.40, prev_door_angle_rad=1.10,
        latch_unlocked=True, grasp_verified=True, base_tilt_rad=0.02,
        action=z, prev_action=z, joint_limit_excess=0.0, collision=True, hold_steps=9, cfg=cfg,
    )
    assert res.components['door_progress'] == 0.0
    assert res.components['collision'] < 0.0
    assert res.terminated
    assert not res.success_step
    assert not res.stage_completed


def test_monitoring_csv_and_optional_tensorboard():
    cfg = load_training_config(CFG_PATH)
    for tb_enabled in (False, True):
        cfg_copy = dict(cfg)
        cfg_copy['monitoring'] = dict(cfg['monitoring'], enable_tensorboard=tb_enabled)
        with tempfile.TemporaryDirectory() as tmp:
            mon = TrainingMonitor('stage_a_reach', cfg_copy, run_dir=tmp)
            for ep in range(1, 6):
                mon.log_episode(
                    episode=ep,
                    iteration=1,
                    ep_return=float(ep),
                    ep_length=50,
                    success=(ep >= 4),
                    reward_components={'dist_progress': 0.5 * ep, 'collision': 0.0},
                )
            mon.close()
            assert os.path.exists(os.path.join(tmp, 'resolved_config.yaml'))
            with open(os.path.join(tmp, 'episodes.csv'), 'r', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 5
            assert rows[-1]['rolling_success_rate'] == '0.4'


def test_closed_loop_gripper_fsm_grasp_and_retry():
    from arm_control import SingleGripperController

    fsm = SingleGripperController()
    # Far from handle -> stays open
    for _ in range(5):
        q_tgt, st = fsm.step([-0.10, 0.0, 0.0], 0.1, q_grip=-1.0, dq_grip=0.0)
        assert st == fsm.OPEN_APPROACH
        assert q_tgt == fsm.cfg.open_rad

    # Aligned inside box for 3 steps -> triggers CLOSING
    for _ in range(3):
        q_tgt, st = fsm.step([0.0, 0.0, 0.0], 0.1, q_grip=-1.0, dq_grip=0.0)
    assert st == fsm.CLOSING

    # Ramp closed until stalled on 3cm handle (-0.20 rad) -> enters GRASPED_HOLD
    for _ in range(10):
        q_tgt, st = fsm.step([0.0, 0.0, 0.0], 0.1, q_grip=-0.20, dq_grip=0.0)
    assert st == fsm.GRASPED_HOLD and q_tgt == fsm.cfg.closed_rad

    # If handle slips and jaw snaps shut onto empty air (-0.01 rad) -> auto RETRY to OPEN_APPROACH
    for _ in range(6):
        q_tgt, st = fsm.step([0.0, 0.0, 0.0], 0.1, q_grip=-0.01, dq_grip=0.0)
    assert st == fsm.OPEN_APPROACH

