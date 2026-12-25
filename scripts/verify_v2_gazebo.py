#!/usr/bin/env python3
"""
Sim-to-Sim Gazebo Verification for User-Designed v2 RL Models:
  - A1 Balance:   a1_policy_e15.npz (launched via policy_file:=a1_policy_e15.npz)
  - Z1 Arm:       models/v2_learn/z1_arm_path.npz (40->7, trained on the walking robot with the path reward, exp53 it. 150)
  - High-level:   models/v2_learn/e2_push.npz | e2_pull_stow.npz (31->9, exp45/exp44 sim-to-sim DR)
  - Safety rules: lock_base_until_unlatched + hook sweep (PULL 26->69 deg) + pull_no_fwd @ 60 deg

Launch Gazebo first:
  Terminal 1:
    source /opt/ros/humble/setup.bash && source ~/a1-z1-vision-door-opening/install/setup.bash
    ros2 launch door_simulation a1_z1_door.launch.py gui:=true policy_file:=a1_policy_e15.npz x_pose:=1.00 y_pose:=-0.28
  Terminal 2:
    source /opt/ros/humble/setup.bash && source ~/a1-z1-vision-door-opening/install/setup.bash
    python3 ~/a1-z1-vision-door-opening/scripts/verify_v2_gazebo.py --door_type push   # or pull

Where the door information comes from (--door_source):
  gazebo  handle pose and door angle from the simulator (default)
  camera  handle from the wrist RGB-D camera (/handle_estimate, src/perception/shadow.py) and door angle from the body depth
          camera (/door_angle, src/perception/angle_node.py). Easiest start: scripts/watch_camera_door.sh
  The robot's own position and velocity come from Gazebo in both cases.
"""
import argparse
import math
import os
import sys
import time
import numpy as np
import rclpy
import tf2_ros
import yaml
from gazebo_msgs.msg import LinkStates, ModelStates
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64MultiArray

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src', 'perception'))

from arm_control import SingleGripperController
from arm_control.z1_ros_bridge import Z1RosBridge

CFG_PATH = os.path.join(PROJECT_ROOT, 'config', 'push.yaml')
ARM_POLICY_PATH = os.path.join(PROJECT_ROOT, 'models', 'v2_learn', 'z1_arm_path.npz')
PUSH_POLICY_PATH = os.path.join(PROJECT_ROOT, 'models', 'v2_learn', 'e2_push.npz')
PULL_POLICY_PATH = os.environ.get('E2_PULL_NPZ', os.path.join(PROJECT_ROOT, 'models', 'v2_learn', 'e2_pull_arm.npz'))
PULL_CFG_PATH = os.path.join(PROJECT_ROOT, 'config', 'pull.yaml')  # config the pull policy was trained with
GRIP_SHIFT_M = 0.015          # grip 1.5 cm nearer the free tip: at the middle the hand slid off at the pivot end (left pull 4 of 55 -> 0 of 40)
HANDLE_GATE_M = 0.15          # camera, door open: a handle detection further than this from where the leaf carries it is wrong
LEVER_MIDDLE = np.array([-0.065, 0.065, 0.0], dtype=np.float64)   # middle between the two points the camera finds
LOCAL_BAR_CENTER = np.array([-0.065, 0.065 + GRIP_SHIFT_M, 0.0], dtype=np.float64)
STOW_POSE = np.array([0.0, 0.05, -0.10, 0.05, 0.0, 0.0, -1.05], dtype=np.float64)
HOOK_BASE_POSE = np.array([0.0, 1.05, -0.35, -0.15, 0.0, 0.0, -1.05], dtype=np.float64)
# Door-angle thresholds come from the training config so Gazebo can never drift away from Isaac again.
with open(CFG_PATH, 'r', encoding='utf-8') as _f:
    _E2 = yaml.safe_load(_f)['rewards']['stage_e2_traversal']
with open(PULL_CFG_PATH, 'r', encoding='utf-8') as _f:
    _E2P = yaml.safe_load(_f)['rewards']['stage_e2_traversal']
PULL_HOOK_RELEASE_RAD = float(_E2P['pull_hook_release_rad'])
PULL_HOOK_DONE_RAD = float(_E2P['pull_hook_done_rad'])
PULL_HOOK_J1_RAD = float(_E2P['pull_hook_j1_rad'])
PULL_HOOK_RESIDUAL_RAD = float(_E2P['pull_hook_residual_rad'])  # policy may shift each joint of the scripted sweep
PULL_NO_FWD_OPEN_RAD = float(_E2P['pull_no_fwd_open_rad'])
PUSH_STOW_RAD = float(_E2['auto_stow_open_rad'])
PASS_Y_MIN, PASS_Y_MAX = float(_E2['pass_y_min']), float(_E2['pass_y_max'])   # doorway, measured from the closed-door handle
PASS_OFFSET_X = float(_E2['pass_offset_x'])
NOMINAL_STANDOFF_M = 0.60    # Isaac spawn distance to the door leaf; the HL policy's x/y frame is anchored to it
# Grasp retry: back out of the handle, reset the arm, re-align, then hand control back to the arm policy
# The arm settles 4-7 cm low / ~29 deg nose-down here; with the stock 3 cm / 28.6 deg window the jaw never closes on
# a lever that is already inside the mouth and presses it down instead (first grips 3/9 -> 6/9).
JAW_CLOSE_DZ_M = 0.055
# Back-off target for a misplaced open jaw
LINE_UP_FIRST = False   # the arm learned to line up by itself; the old arm (z1_teacher_door_v2.npz) needs True
DETOUR_BACK_M = 0.10
DETOUR_NEAR_M = 0.08
DETOUR_START_Z_M, DETOUR_START_Y_M = 0.045, 0.05
DETOUR_DONE_Z_M, DETOUR_DONE_Y_M = 0.03, 0.04
JAW_CLOSE_ORI_RAD = 0.70
GRASP_TIMEOUT_STEPS = 85     # 3.4 s; lining up takes ~1 s, a good grasp then closes in 0.5-1.0 s
PRESS_NO_GRASP_STEPS = 6     # open jaw pushing the lever down with the door still shut (0.24 s: longer can topple the base)
GRASP_MAX_TILT_DEG = 14.0    # arm is levering the trunk off its feet
LOST_GRASP_STEPS = 10
BACKOFF_M = 0.25
BACKOFF_CLEAR_M = 0.12       # arm stays frozen until the base has backed this far (jaw clears the lever)
MAX_GRASP_RETRIES = 6
REALIGN_TIMEOUT_STEPS = 150
ROUTE_TOL_M = 0.20            # a route point counts as reached
ROUTE_HANDLE_M = 1.9          # at the last route point: a handle seen closer than this is the door to open
STANDOFF_TOL_M = 0.07       # close enough to grasp; leg policy treats the tiny commands needed below this as 'stand'
PULL_STALL_STEPS = 75        # 3 s hooked/stowed with a pull door still too narrow to walk through
CLOSE_TIMEOUT_STEPS = 200
FALLEN_TILT_DEG = 60.0
# Push or pull? Pull first: a pull door comes along at once. Pushing first makes the arm shove the robot 11-15 cm back from
# a shut pull door, and the hand then slides along the lever to its free end. If it does not come: push, then pull with the base.
PULL_PROBE_STEPS = 20        # arm and base together, exactly as the pull policy was trained
PROBE_CYCLE_STEPS = 25       # still shut after both: pull and push in turn, now with the base, until it moves
DIR_DETECT_RAD = 0.02        # a latched door has only 0.005 rad of play
PUSH_PROBE_STEPS = 15        # arm only; a push door already swings from that


def _elu(x):
    return np.where(x > 0, x, np.exp(np.clip(x, -20.0, 20.0)) - 1.0)


def _quat_to_rot(qx, qy, qz, qw):
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz),       2.0 * (qx * qz + qw * qy)],
        [2.0 * (qx * qy + qw * qz),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
        [2.0 * (qx * qz - qw * qy),       2.0 * (qy * qz + qw * qx),       1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


class MLPActor:
    def __init__(self, path: str):
        d = np.load(path)
        self.layers = []
        i = 0
        while f'w{i}' in d:
            self.layers.append((d[f'w{i}'], d[f'b{i}']))
            i += 1

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = obs.astype(np.float64)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = _elu(x)
        return np.clip(x, -1.0, 1.0)


# Everything was trained with the handle on the robot's right. A door with the handle on the left is shown to the
# policies in a left-right mirror, and what they command is mirrored back.
MIRROR = np.diag([1.0, -1.0, 1.0])
MIRROR_JOINTS = np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0])   # yaw / roll joints change sign, pitch joints and jaw do not


class MirrorBridge(Z1RosBridge):
    mirrored = False

    @property
    def q(self):
        return self.cur_q * MIRROR_JOINTS if self.mirrored else self.cur_q

    @property
    def dq(self):
        return self.cur_dq * MIRROR_JOINTS if self.mirrored else self.cur_dq

    def _publish(self, target_7):
        super()._publish(np.asarray(target_7) * MIRROR_JOINTS if self.mirrored else target_7)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Verify v2 Stage D + E.1.5 + E.2 models in Gazebo.')
    parser.add_argument('--door_type', choices=['push', 'pull', 'auto'], default='auto')
    parser.add_argument('--duration', type=float, default=45.0)
    parser.add_argument('--door_name', default='', help='Gazebo model name, for worlds with several doors')
    parser.add_argument('--door_source', choices=['gazebo', 'camera'], default='gazebo', help='where handle pose and door angle come from')
    parser.add_argument('--route', default='', help='camera only: rough points "x,y;x,y" to walk to until the cameras find the handle')
    parser.add_argument('--walk_out', action='store_true', help='keep walking forward after passing, clear of the doorway')
    args = parser.parse_args(argv)
    use_camera = args.door_source == 'camera'

    door_model = None if args.door_type == 'auto' else ('push_door' if args.door_type == 'push' else 'pull_door')
    if args.door_name:
        door_model = args.door_name
    dir_detected = args.door_type != 'auto'
    door_dir = 1.0 if args.door_type == 'push' else -1.0

    rclpy.init()
    bridge = MirrorBridge(CFG_PATH)
    tf_buffer = tf2_ros.Buffer()
    tf_listener = tf2_ros.TransformListener(tf_buffer, bridge)
    pub_stance = bridge.create_publisher(Bool, '/a1/manipulation_stance', 10)
    twist_pub = bridge.create_publisher(Twist, '/cmd_vel', 10)

    class pub_cmd:
        @staticmethod
        def publish(c):
            out = Twist()
            k = -1.0 if bridge.mirrored else 1.0
            out.linear.x, out.linear.y, out.angular.z = c.linear.x, k * c.linear.y, k * c.angular.z
            twist_pub.publish(out)

    def seen(p, R):
        return (MIRROR @ p, MIRROR @ R @ MIRROR) if bridge.mirrored else (p, R)

    state = {
        'pos': None, 'rot': None, 'lin_vel': np.zeros(3), 'ang_vel': np.zeros(3),
        'handle_pos': None, 'handle_rot': None, 'leaf_pos': None, 'leaf_rot': None,
        'sim_t': 0.0, 'max_tilt_deg': 0.0, 'tilt_deg': 0.0,
    }

    # ---- door from the cameras (--door_source camera) ----
    if use_camera:
        from handle_tracker import History
        yaw_hist = History()
    cam = {'pts': None, 'yaw': 0.0, 'hinge': None}

    def leaf_yaw():
        return math.atan2(float(state['leaf_rot'][1, 0]), float(state['leaf_rot'][0, 0]))

    def _handle_cb(m):
        """Lever root and tip from the wrist camera (world frame, image time)"""
        if state['leaf_rot'] is None:
            return
        pts = np.array(m.data[1:7]).reshape(2, 3)
        pts = pts @ MIRROR if bridge.mirrored else pts
        y = yaw_hist.at(m.data[0])
        y = leaf_yaw() if y is None else float(y[0])
        if cam.get('hinge0') is not None and (abs(y) > 0.10 or cam.get('released')):
            # The handle is fixed to the leaf: with the door open it can only be where the door angle puts it. Without this
            # check a wrong detection after the release (80 cm off) made the robot weave and get stuck in the doorway.
            c, si = math.cos(y), math.sin(y)
            root = cam['root0'] @ np.array([[c, -si, 0], [si, c, 0], [0, 0, 1.0]]).T + cam['hinge0']
            if float(np.linalg.norm(pts[0] - root)) > HANDLE_GATE_M:
                return
        cam['pts'], cam['yaw'] = pts, y
        place_handle()

    def _angle_cb(m):
        """Door angle from the body depth camera (image time, yaw); between answers the last one is kept"""
        y = -m.data[1] if bridge.mirrored else m.data[1]
        state['leaf_rot'] = _quat_to_rot(0.0, 0.0, math.sin(y / 2), math.cos(y / 2))
        yaw_hist.add(m.data[0], [y])
        place_handle()

    def place_handle():
        """Handle pose now: last camera estimate, carried along with the door leaf since that image"""
        if cam['pts'] is None or state['leaf_rot'] is None:
            return
        pts = cam['pts']
        if cam['hinge'] is None and abs(cam['yaw']) < 0.02:      # door shut: hinge line 78 cm beside the lever root, on the tip side
            cam['hinge0'] = pts[0] + np.array([0.085, math.copysign(0.78, pts[1, 1] - pts[0, 1]), 0.0])
            cam['root0'] = pts[0] - cam['hinge0']
        d = leaf_yaw() - cam['yaw']
        if cam.get('hinge0') is not None and abs(d) > 1e-4:
            Rz = np.array([[math.cos(d), -math.sin(d), 0], [math.sin(d), math.cos(d), 0], [0, 0, 1.0]])
            pts = (pts - cam['hinge0']) @ Rz.T + cam['hinge0']
        if cam.get('released'):                    # let go: the spring turns the lever level again
            pts = np.stack([pts[0], pts[0] + state['leaf_rot'] @ np.array([0.0, 0.13, 0.0])])
        v = state['leaf_rot'].T @ (pts[1] - pts[0])
        a = float(np.clip(math.atan2(-v[2], abs(v[1])), 0.0, 0.7854))
        if not bridge.mirrored and v[1] < 0:       # left door before the mirror is switched on
            a = -a
        R = state['leaf_rot'] @ np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
        state['handle_rot'], state['handle_pos'] = R, pts.mean(0) - R @ LEVER_MIDDLE

    def _imu_cb(m):
        q = m.orientation
        R = _quat_to_rot(q.x, q.y, q.z, q.w)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
        state['tilt_deg'] = tilt
        state['max_tilt_deg'] = max(state['max_tilt_deg'], tilt)

    def _model_cb(m: ModelStates):
        if 'a1_quadruped' in m.name:
            idx = m.name.index('a1_quadruped')
            p, q = m.pose[idx].position, m.pose[idx].orientation
            tv, tw = m.twist[idx].linear, m.twist[idx].angular
            pos, rot = np.array([p.x, p.y, p.z], dtype=np.float64), _quat_to_rot(q.x, q.y, q.z, q.w)
            lin, ang = rot.T @ np.array([tv.x, tv.y, tv.z], dtype=np.float64), rot.T @ np.array([tw.x, tw.y, tw.z], dtype=np.float64)
            if bridge.mirrored:
                lin, ang = MIRROR @ lin, -MIRROR @ ang   # a rotation rate is a pseudo-vector
            state['pos'], state['rot'] = seen(pos, rot)
            state['lin_vel'], state['ang_vel'] = lin, ang

    def _link_cb(m: LinkStates):
        hn, ln = None, None
        if door_model is not None:
            hn_t, ln_t = f'{door_model}::door_handle_link', f'{door_model}::door_leaf_link'
            if hn_t in m.name:
                hn = hn_t
            if ln_t in m.name:
                ln = ln_t
        else:
            for name in m.name:
                if name.endswith('::door_handle_link'):
                    hn = name
                elif name.endswith('::door_leaf_link'):
                    ln = name
        if hn is not None:
            idx = m.name.index(hn)
            p, q = m.pose[idx].position, m.pose[idx].orientation
            state['handle_pos'], state['handle_rot'] = seen(np.array([p.x, p.y, p.z], dtype=np.float64), _quat_to_rot(q.x, q.y, q.z, q.w))
        if ln is not None:
            idx = m.name.index(ln)
            p, q = m.pose[idx].position, m.pose[idx].orientation
            state['leaf_pos'], state['leaf_rot'] = seen(np.array([p.x, p.y, p.z], dtype=np.float64), _quat_to_rot(q.x, q.y, q.z, q.w))

    bridge.create_subscription(Imu, '/imu/data', _imu_cb, 10)
    bridge.create_subscription(ModelStates, '/gazebo/model_states', _model_cb, 10)
    if use_camera:       # the simulator's door poses are not even subscribed to
        bridge.create_subscription(Float64MultiArray, '/handle_estimate', _handle_cb, 10)
        bridge.create_subscription(Float64MultiArray, '/door_angle', _angle_cb, 10)
    else:
        bridge.create_subscription(LinkStates, '/gazebo/link_states', _link_cb, 10)
    bridge.create_subscription(
        JointState, '/joint_states',
        lambda m: state.__setitem__('sim_t', m.header.stamp.sec + m.header.stamp.nanosec * 1e-9),
        10,
    )

    def wait_sim(dt_s: float):
        t0 = state['sim_t']
        w0 = time.monotonic()
        while (state['sim_t'] - t0) < dt_s and (time.monotonic() - w0) < 2.0:
            rclpy.spin_once(bridge, timeout_sec=0.005)

    def base_cmd_to(goal_xy, goal_yaw=0.0, deadband=0.0):
        """P-control Twist toward a world pose. Returns (cmd, position error [m], yaw error [rad])."""
        err_w = np.asarray(goal_xy) - state['pos'][:2]
        eb = state['rot'].T[:2, :2] @ err_w
        yaw = math.atan2(float(state['rot'][1, 0]), float(state['rot'][0, 0]))
        yaw_err = math.atan2(math.sin(goal_yaw - yaw), math.cos(goal_yaw - yaw))
        c = Twist()
        if float(np.linalg.norm(eb)) > deadband:
            c.linear.x = float(np.clip(1.8 * eb[0], -0.30, 0.35))
            c.linear.y = float(np.clip(1.8 * eb[1], -0.22, 0.22))
        if abs(yaw_err) > deadband:
            c.angular.z = float(np.clip(2.0 * yaw_err, -0.35, 0.35))
        return c, float(np.linalg.norm(eb)), abs(yaw_err)

    def grasp_anchor():
        """Base pose that puts the live handle where Isaac training spawned it (works on an ajar door too)."""
        fwd = state['handle_rot'][:2, 0] / max(float(np.linalg.norm(state['handle_rot'][:2, 0])), 1e-6)
        bar = (state['handle_pos'] + state['handle_rot'] @ LOCAL_BAR_CENTER)[:2]
        return bar - (NOMINAL_STANDOFF_M - 0.085) * fwd, math.atan2(float(fwd[1]), float(fwd[0]))

    arm_actor = MLPActor(ARM_POLICY_PATH)
    push_actor = MLPActor(PUSH_POLICY_PATH)
    pull_actor = MLPActor(PULL_POLICY_PATH)
    hl_actor = push_actor if door_dir > 0 else pull_actor
    fsm = SingleGripperController()
    fsm.cfg.dz_tol, fsm.cfg.ori_tol = JAW_CLOSE_DZ_M, JAW_CLOSE_ORI_RAD
    lim = bridge.controller.limits
    mid = 0.5 * (lim.lower + lim.upper)
    half = 0.5 * (lim.upper - lim.lower) + 1e-6

    print(f'[1/4] Waiting for Gazebo ({door_model or "auto_door"}) & TF...')
    route = [np.array([float(v) for v in p.split(',')]) for p in args.route.split(';') if p]
    if route and not use_camera:
        parser.error('--route needs --door_source camera')
    walk_arm = None
    t0 = time.monotonic()
    while (time.monotonic() - t0) < (90.0 if args.route else 35.0):
        rclpy.spin_once(bridge, timeout_sec=0.05)
        if route and bridge.has_state and state['pos'] is not None and state['tilt_deg'] < FALLEN_TILT_DEG:
            # Between doors: follow the rough route with the arm folded; the cameras take over near its last point
            if walk_arm is None:
                walk_arm = np.asarray(bridge.q, dtype=np.float64).copy()
                pub_stance.publish(Bool(data=True))
            walk_arm = walk_arm + np.clip(STOW_POSE - walk_arm, -lim.max_delta, lim.max_delta)
            walk_arm = np.clip(walk_arm, bridge.q - 2.0 * lim.max_delta, bridge.q + 2.0 * lim.max_delta)
            bridge._publish(walk_arm)
            cmd, dist, _ = base_cmd_to(route[0], 0.0, deadband=0.05)
            pub_cmd.publish(cmd)
            wait_sim(0.04)
            if dist < ROUTE_TOL_M and len(route) > 1:
                route.pop(0)
            near = cam['pts'] is not None and 0.5 < float(cam['pts'][0, 0] - state['pos'][0]) < ROUTE_HANDLE_M
            if len(route) > 1 or dist > 2 * ROUTE_TOL_M or not near:
                continue
        if bridge.has_state and state['pos'] is not None and state['handle_pos'] is not None and state['leaf_rot'] is not None:
            try:
                tf_buffer.lookup_transform('trunk', 'z1_ee_link', rclpy.time.Time())
                break
            except Exception:
                pass
    else:
        raise RuntimeError('Timed out waiting for Gazebo topics/TF' + (' or the camera programs (/handle_estimate, /door_angle).' if use_camera else '.'))

    if state['tilt_deg'] > FALLEN_TILT_DEG:
        bridge.destroy_node()
        rclpy.shutdown()
        raise SystemExit(f'[ABORT] Robot is already on its side (tilt={state["tilt_deg"]:.0f}deg) after spawning; relaunch Gazebo.')

    if use_camera:
        bridge.mirrored = float(cam['pts'][1, 1] - cam['pts'][0, 1]) < 0.0       # lever tip on the right of its root
        print(f'[CAMERA] handle found at {np.round(cam["pts"].mean(0), 3)}')
    else:
        bridge.mirrored = float(state['handle_pos'][1] - state['leaf_pos'][1]) > 0.0
    if bridge.mirrored:
        print('[MIRROR] handle on the left -> policies see the mirrored door')
        state['pos'], state['rot'] = seen(state['pos'], state['rot'])
        if use_camera:
            state['leaf_rot'] = seen(np.zeros(3), state['leaf_rot'])[1]
            cam['pts'], cam['yaw'] = cam['pts'] @ MIRROR, -cam['yaw']
            cam.pop('hinge0', None)
            cam.pop('root0', None)
            yaw_hist.t, yaw_hist.v = [], []
            place_handle()
        else:
            for k in ('handle_', 'leaf_'):
                state[k + 'pos'], state[k + 'rot'] = seen(state[k + 'pos'], state[k + 'rot'])

    spawn_x = float(state['pos'][0])
    spawn_y = float(state['pos'][1])
    door_x = float(cam['pts'][0, 0]) + 0.085 if use_camera else float(state['leaf_pos'][0])
    bar_init = state['handle_pos'] + state['handle_rot'] @ LOCAL_BAR_CENTER
    standoff_xy = np.array([door_x - 0.60, float(bar_init[1])], dtype=np.float64)
    print(f'[2/4] Auto-APPROACH from ({spawn_x:.2f},{spawn_y:.2f}) -> standoff ({standoff_xy[0]:.2f},{standoff_xy[1]:.2f}) | door_type={args.door_type}')

    # Phase 0: Automatic closed-loop navigation to standoff pose with arm stowed safely
    init_arm = np.array([0.0, 0.65, -0.62, 0.0, 0.0, 0.0, -1.00], dtype=np.float64)
    pub_stance.publish(Bool(data=True))
    arm_targets = np.asarray(bridge.q, dtype=np.float64).copy()
    max_d = lim.max_delta
    # 12 s, or longer when the door is far away
    approach_steps = max(300, int(float(np.linalg.norm(standoff_xy - state['pos'][:2])) / 0.20 / 0.04))
    for step_a in range(approach_steps):
        rclpy.spin_once(bridge, timeout_sec=0.0)
        arm_targets = arm_targets + np.clip(STOW_POSE - arm_targets, -max_d, max_d)
        arm_targets = np.clip(arm_targets, bridge.q - 2.0 * max_d, bridge.q + 2.0 * max_d)
        bridge._publish(arm_targets)
        err_w = standoff_xy - state['pos'][:2]
        eb = state['rot'].T[:2, :2] @ err_w
        yaw_cur = math.atan2(float(state['rot'][1, 0]), float(state['rot'][0, 0]))
        if float(np.linalg.norm(err_w)) < STANDOFF_TOL_M and abs(yaw_cur) < 0.10:
            print(f'[2/4] Reached standoff ({state["pos"][0]:.2f},{state["pos"][1]:.2f}) in {step_a*0.04:.1f}s!')
            break
        c = Twist()
        c.linear.x = float(np.clip(1.6 * eb[0], -0.25, 0.35))
        c.linear.y = float(np.clip(1.8 * eb[1], -0.22, 0.22))
        c.angular.z = float(np.clip(-2.0 * yaw_cur, -0.35, 0.35))
        pub_cmd.publish(c)
        wait_sim(0.04)

    bridge.controller.reset(arm_targets)
    spawn_x = float(state['pos'][0])
    spawn_y = float(state['pos'][1])
    escape_y_dir = -1.0        # after mirroring the handle is always on the right of the hinge
    # 'realign' (raise arm, settle at the standoff) -> 'grasp' (arm policy) -> on a miss 'backoff' -> 'realign' ...
    phase = 'realign'
    phase_steps = 0
    settle_steps = 0
    press_steps = 0
    lost_steps = 0
    detour = False
    first_leg = True   # every attempt lines up in front of the lever first
    detour_steps = 0
    min_err = 1.0              # closest the jaw got to the lever in this attempt
    grasp_retries = 0
    backoff_from = np.zeros(2)
    backoff_goal = np.zeros(2)
    backoff_yaw = 0.0
    ever_grasped = False
    ever_unlatched = False
    ever_hooked = False
    ever_stowed = False
    hook_stall_steps = 0
    hook_retries = 0
    probe_steps = 0
    grasp_wait_steps = 0
    arm_actions = np.zeros(7, dtype=np.float64)
    hl_actions = np.zeros(9, dtype=np.float64)
    z_offset = float(fsm.cfg.approach_z_offset)
    max_handle_rad = 0.0
    max_door_rad = 0.0
    max_x = spawn_x
    anchor_xy, anchor_yaw = standoff_xy.copy(), 0.0
    dt = 0.04
    steps = int(args.duration / dt)
    print(f'[3/4] Running v2 loop ({steps} steps @ 25 Hz, escape_y_dir={escape_y_dir:+.0f}, dir_detected={dir_detected})...')

    passed = fell = False
    s = 0
    try:
        for s in range(steps):
            rclpy.spin_once(bridge, timeout_sec=0.0)
            if state['tilt_deg'] > FALLEN_TILT_DEG:
                print(f'[FAIL] robot fell (tilt={state["tilt_deg"]:.0f}deg)')
                fell = True
                break
            try:
                tf_ee = tf_buffer.lookup_transform('trunk', 'z1_ee_link', rclpy.time.Time())
                p_ee = tf_ee.transform.translation
                q_ee = tf_ee.transform.rotation
                ee_pos = np.array([p_ee.x, p_ee.y, p_ee.z], dtype=np.float64)
                ee_pos, ee_rot = seen(ee_pos, _quat_to_rot(q_ee.x, q_ee.y, q_ee.z, q_ee.w))
            except Exception:
                wait_sim(dt)
                continue

            base_pos, base_rot = state['pos'], state['rot']
            h_pos, h_rot, l_rot = state['handle_pos'], state['handle_rot'], state['leaf_rot']
            R_rel = l_rot.T @ h_rot
            handle_q = max(0.0, math.atan2(-float(R_rel[2, 1]), float(R_rel[1, 1])))
            door_q = math.atan2(float(l_rot[1, 0]), float(l_rot[0, 0]))
            # Automatic PUSH/PULL detection after unlatching when --door_type auto
            if not dir_detected:
                if door_q > DIR_DETECT_RAD:
                    dir_detected, door_dir, hl_actor = True, 1.0, push_actor
                    print(f'[AUTO] Detected PUSH door (door_q={math.degrees(door_q):+.1f}deg) -> e2_push.npz')
                elif door_q < -DIR_DETECT_RAD:
                    dir_detected, door_dir, hl_actor = True, -1.0, pull_actor
                    print(f'[AUTO] Detected PULL door (door_q={math.degrees(door_q):+.1f}deg) -> e2_pull_stow.npz')
            open_angle = max(0.0, door_dir * door_q) if dir_detected else abs(door_q)
            unlatched = (handle_q >= 0.42) or (abs(door_q) > 0.05)
            # Releasing the base needs the handle actually in the jaw (or a push door already swinging).
            # Handle angle alone is not enough: an open jaw resting on the lever also turns it past 24 deg.
            grasped = fsm.state == fsm.GRASPED_HOLD
            ever_grasped = ever_grasped or grasped
            push_moving = dir_detected and door_dir > 0 and open_angle > 0.05
            if (not unlatched) and (open_angle < 0.05) and (not ever_hooked):
                ever_unlatched = False
            elif unlatched and (grasped or push_moving):
                ever_unlatched = True
            if (door_dir < 0) and phase != 'close' and (not ever_hooked) and (open_angle >= PULL_HOOK_RELEASE_RAD):
                ever_hooked = True
                hook_stall_steps = 0
                cam['released'] = True
                print(f'[FSM] HOOK_SWEEP start (door={math.degrees(open_angle):.1f}deg, x={base_pos[0]:.2f})')
            stow_thresh = PULL_HOOK_DONE_RAD if (door_dir < 0) else PUSH_STOW_RAD
            if phase != 'close' and (not ever_stowed) and (open_angle >= stow_thresh):
                ever_stowed = True
                hook_stall_steps = 0
                cam['released'] = True
                print(f'[FSM] STOW (door={math.degrees(open_angle):.1f}deg, x={base_pos[0]:.2f})')
            max_handle_rad = max(max_handle_rad, handle_q)
            max_door_rad = max(max_door_rad, open_angle)
            max_x = max(max_x, float(base_pos[0]))
            # Recovery: detect a missed / lost grasp, then back out, reset the arm, re-align and try again
            if phase == 'grasp' and (not ever_hooked) and (not ever_stowed) and (not push_moving):
                err_now = float(np.linalg.norm(ee_pos - base_rot.T @ (h_pos + h_rot @ LOCAL_BAR_CENTER - base_pos)))
                min_err = min(min_err, err_now)
                grasp_wait_steps = 0 if ever_unlatched else grasp_wait_steps + 1
                press_steps = press_steps + 1 if (fsm.state == 0 and handle_q > 0.35 and open_angle < 0.05) else 0
                lost_steps = lost_steps + 1 if (ever_grasped and fsm.state == 0 and err_now > 0.09) else 0
                reason = None
                # Do not abort a jaw that is mid-close on the lever
                if grasp_wait_steps > GRASP_TIMEOUT_STEPS * (1 if fsm.state == 0 else 2):
                    reason = 'grasp timeout'
                elif press_steps > PRESS_NO_GRASP_STEPS:
                    reason = 'open jaw pressing on lever'
                elif lost_steps > LOST_GRASP_STEPS:
                    reason = 'grasp lost'
                elif fsm.state == 0 and not ever_unlatched and min_err < 0.08 and err_now > 0.16:
                    reason = 'jaw slid off the lever'
                elif fsm.state == 0 and not ever_unlatched and state['tilt_deg'] > GRASP_MAX_TILT_DEG:
                    reason = 'arm is tipping the base'
                if reason is not None:
                    if grasp_retries >= MAX_GRASP_RETRIES:
                        print(f'[FAIL] {reason}; {MAX_GRASP_RETRIES} retries used up')
                        break
                    grasp_retries += 1
                    phase, phase_steps = 'backoff', 0
                    a_xy, backoff_yaw = grasp_anchor()
                    backoff_from = base_pos[:2].copy()
                    backoff_goal = a_xy - BACKOFF_M * np.array([math.cos(backoff_yaw), math.sin(backoff_yaw)])
                    print(f'[RETRY {grasp_retries}/{MAX_GRASP_RETRIES}] {reason} (h={math.degrees(handle_q):.0f}deg, '
                          f'door={math.degrees(open_angle):.1f}deg, dist={err_now:.2f}m) -> backing off')
            if phase in ('backoff', 'realign') and (ever_hooked or ever_stowed or push_moving):
                # The jaw dragged the door open while backing out: carry on with the sweep / push instead
                phase = 'grasp'
                ever_unlatched = True
                print(f'[RETRY] door already open ({math.degrees(open_angle):.1f}deg) -> continuing')
            if phase != 'grasp':
                phase_steps += 1
                max_d = lim.max_delta
                q_cur = np.asarray(bridge.q, dtype=np.float64)
                arm_ready = bool(np.all(np.abs(q_cur[:6] - init_arm[:6]) < 0.25))
                if phase == 'backoff':
                    cmd, pos_err, _ = base_cmd_to(backoff_goal, backoff_yaw)
                    arm_free = float(np.linalg.norm(base_pos[:2] - backoff_from)) > BACKOFF_CLEAR_M or phase_steps > 40
                    if arm_free and arm_ready and pos_err < 0.08:
                        phase, phase_steps, settle_steps = 'realign', 0, 0
                elif phase == 'close':
                    cmd, _, _ = base_cmd_to([door_x - 0.36, standoff_xy[1]])
                    if open_angle < 0.10 or phase_steps > CLOSE_TIMEOUT_STEPS:
                        phase, phase_steps, backoff_yaw = 'backoff', 0, 0.0
                        backoff_from = base_pos[:2].copy()
                        backoff_goal = standoff_xy - np.array([BACKOFF_M, 0.0])
                else:
                    arm_free = True
                    a_xy, a_yaw = grasp_anchor()
                    cmd, pos_err, yaw_err = base_cmd_to(a_xy, a_yaw, deadband=STANDOFF_TOL_M)
                    settle_steps = settle_steps + 1 if (pos_err < STANDOFF_TOL_M and yaw_err < 0.10) else 0
                if phase == 'close':
                    arm_goal = STOW_POSE
                else:
                    arm_goal = init_arm if arm_free else np.append(q_cur[:6], init_arm[6])
                arm_targets = arm_targets + np.clip(arm_goal - arm_targets, -max_d, max_d)
                arm_targets = np.clip(arm_targets, q_cur - 2.0 * max_d, q_cur + 2.0 * max_d)
                if phase == 'realign' and arm_ready and (settle_steps >= 8 or phase_steps > REALIGN_TIMEOUT_STEPS):
                    # Hand back to the arm policy from the same clean state an Isaac episode starts in
                    phase = 'grasp'
                    anchor_xy, anchor_yaw = grasp_anchor()
                    fsm.reset()
                    arm_actions = np.zeros(7, dtype=np.float64)
                    hl_actions = np.zeros(9, dtype=np.float64)
                    z_offset = float(fsm.cfg.approach_z_offset)
                    ever_grasped = ever_unlatched = False
                    detour, first_leg = False, True
                    grasp_wait_steps = press_steps = lost_steps = probe_steps = 0
                    if not dir_detected:
                        door_dir, hl_actor = -1.0, pull_actor
                    min_err = 1.0
                    print(f'[GRASP] attempt {grasp_retries + 1}: aligned (x={base_pos[0]:.2f}, y={base_pos[1]:.2f}) -> arm policy on')
                pub_cmd.publish(cmd)
                bridge._publish(arm_targets)
                if s % 25 == 0:
                    print(f't={s*dt:4.1f}s | x={base_pos[0]:+.2f} y={base_pos[1]:+.2f} | {phase} | vx={cmd.linear.x:+.2f}')
                wait_sim(dt)
                continue
            # Recovery: a pull door that stalled or swung back too narrow leaves nothing to grip or push against.
            # Shut it with the trunk and start over from a clean grasp.
            if (phase == 'grasp' and door_dir < 0 and (ever_hooked or ever_stowed)
                    and open_angle < PULL_NO_FWD_OPEN_RAD and base_pos[0] < door_x - 0.30):
                hook_stall_steps += 1
                if hook_stall_steps > PULL_STALL_STEPS:
                    if hook_retries >= 3:
                        print(f'[FAIL] door stalled at {math.degrees(open_angle):.1f}deg; 3 restarts used up')
                        break
                    hook_retries += 1
                    hook_stall_steps = 0
                    ever_hooked = ever_stowed = ever_grasped = ever_unlatched = False
                    cam['released'] = False
                    phase, phase_steps = 'close', 0
                    print(f'[RESTART {hook_retries}/3] door stalled at {math.degrees(open_angle):.1f}deg -> closing it and regrasping')
            else:
                hook_stall_steps = 0

            bar_world = h_pos + h_rot @ LOCAL_BAR_CENTER
            bar_trunk = base_rot.T @ (bar_world - base_pos)
            h_fwd = base_rot.T @ h_rot[:, 0]
            h_left = base_rot.T @ h_rot[:, 1]
            h_up = base_rot.T @ h_rot[:, 2]
            taper = max(0.0, min(1.0, 1.0 - open_angle / 1.05))
            lead_x = (0.025 * door_dir * taper) if unlatched else 0.0
            target_pos = bar_trunk + (lead_x - 0.030) * h_fwd + z_offset * h_up

            ee_fwd, ee_up = ee_rot[:, 0], ee_rot[:, 2]
            err_vec = ee_pos - (bar_trunk - 0.030 * h_fwd + z_offset * h_up)
            dx, dy, dz = float(err_vec @ h_fwd), float(err_vec @ h_left), float(err_vec @ h_up)
            cos_fwd = max(-1.0, min(1.0, float(ee_fwd @ h_fwd)))
            cos_up = max(-1.0, min(1.0, float(ee_up @ h_up)))
            ori_err = 0.5 * (math.acos(cos_fwd) + math.acos(cos_up))

            q_cur = np.asarray(bridge.q, dtype=np.float64)
            dq_cur = np.asarray(bridge.dq, dtype=np.float64)
            proj_g = base_rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            passed_frac = max(-0.5, min(1.5, (base_pos[0] - standoff_xy[0]) / (NOMINAL_STANDOFF_M + 0.45)))

            # High-level E.2 (31 -> 9); Isaac's frame has y=0 on the closed-door handle, not on wherever the base stopped
            hl_obs = np.concatenate([
                [base_pos[0] - door_x, base_pos[1] - standoff_xy[1], base_pos[2]],
                state['lin_vel'], state['ang_vel'], proj_g,
                [open_angle / 1.8326, handle_q / 0.7854, float(unlatched), door_dir, passed_frac, 0.0, float(ever_stowed)],
                target_pos - ee_pos,
                hl_actions,
            ])
            hl_actions = hl_actor.act(hl_obs)

            cmd = Twist()
            yaw_cur = math.atan2(float(base_rot[1, 0]), float(base_rot[0, 0]))
            if not ever_unlatched:
                # Training keeps the base command at zero while grasping: only correct real drift
                cmd, _, _ = base_cmd_to(anchor_xy, anchor_yaw, deadband=STANDOFF_TOL_M)
                if fsm.state == 0 and handle_q > 0.35:
                    cmd = Twist()  # never walk into an arm that is already braced on the lever
            elif not dir_detected:
                probe_steps += 1
                later = probe_steps - PULL_PROBE_STEPS - PUSH_PROBE_STEPS - 1      # >= 0 once both first tries are over
                if later >= 0:
                    pulling = (later // PROBE_CYCLE_STEPS) % 2 == 0
                    cmd.linear.x = -0.28 if pulling else 0.28
                else:
                    pulling = probe_steps <= PULL_PROBE_STEPS
                    if pulling:
                        cmd.linear.x = min(float(hl_actions[0] * 0.55), 0.0)
                        cmd.linear.y = float(hl_actions[1] * 0.30)
                door_dir, hl_actor = (-1.0, pull_actor) if pulling else (1.0, push_actor)
                cmd.angular.z = float(np.clip(-2.0 * yaw_cur, -0.30, 0.30))
            else:
                vx = float(np.clip(hl_actions[0] * 0.55, -0.55, 0.45))
                vy = float(np.clip(hl_actions[1] * 0.30, -0.25, 0.25))
                wz = float(np.clip(hl_actions[2] * 0.50, -0.40, 0.40))
                if door_dir < 0:  # pull policy: exactly the command range it was trained with
                    vx, vy, wz = float(hl_actions[0] * 0.55), float(hl_actions[1] * 0.30), float(hl_actions[2] * 0.50)
                if (door_dir < 0) and (open_angle < PULL_NO_FWD_OPEN_RAD):
                    vx = min(vx, 0.0)
                # Keep robot within arm reach of door during HOOK_SWEEP so open forearm contacts door
                if (door_dir < 0) and ever_hooked and (not ever_stowed) and (base_pos[0] <= (door_x - 1.25)):
                    vx = max(vx, 0.0)
                cmd.linear.x = vx
                cmd.linear.y = vy
                cmd.angular.z = wz
            pub_cmd.publish(cmd)

            # Stage D arm (40 -> 7) + residual + hook-sweep / auto-stow
            q_norm = (q_cur - mid) / half
            # Line up first, then grip: every attempt aims the arm policy at a point in front of the lever until the jaw
            # is there and level. A jaw that slips later (typically jammed under the lever) is sent back to that point.
            rem = target_pos - ee_pos
            ahead = float(rem @ h_fwd)
            side = abs(float(rem[1] - ahead * h_fwd[1]))
            lined_up = abs(rem[2]) < DETOUR_DONE_Z_M and side < DETOUR_DONE_Y_M
            tilt_fwd = math.acos(max(-1.0, min(1.0, float(ee_fwd @ h_fwd))))
            if first_leg and ((lined_up and tilt_fwd < 0.35 and ahead < DETOUR_BACK_M + 0.025) or grasp_wait_steps > 50):
                first_leg = False
            if fsm.state != 0 or ever_unlatched:
                detour = first_leg = False
            elif first_leg:
                detour = True
            elif detour:
                detour = not lined_up
            else:
                detour = ahead < DETOUR_NEAR_M and (abs(rem[2]) > DETOUR_START_Z_M or side > DETOUR_START_Y_M)
            if not LINE_UP_FIRST:
                detour = first_leg = False
            detour_steps += int(detour)
            arm_goal_pos = target_pos - DETOUR_BACK_M * h_fwd if detour else target_pos
            arm_obs = np.concatenate([
                q_norm, dq_cur * 0.2, ee_pos, arm_goal_pos, arm_goal_pos - ee_pos,
                ee_fwd, h_fwd, arm_actions,
                [handle_q / 0.7854, door_q / 1.8326, float(fsm.state) * 0.5, door_dir],
            ])
            arm_actions = arm_actor.act(arm_obs)
            if ever_unlatched and not ever_stowed and not ever_hooked:
                arm_actions[:6] = np.clip(arm_actions[:6] + 0.15 * hl_actions[3:9], -1.0, 1.0)

            max_d = lim.max_delta
            if ever_stowed:
                arm_targets = arm_targets + np.clip(STOW_POSE - arm_targets, -max_d, max_d)
                arm_targets = np.clip(arm_targets, q_cur - 2.0 * max_d, q_cur + 2.0 * max_d)
            elif ever_hooked:
                hook_goal = HOOK_BASE_POSE.copy()
                hook_goal[0] = -escape_y_dir * PULL_HOOK_J1_RAD
                hook_goal[:6] = np.clip(hook_goal[:6] + PULL_HOOK_RESIDUAL_RAD * hl_actions[3:9], lim.lower[:6], lim.upper[:6])
                arm_targets = arm_targets + np.clip(hook_goal - arm_targets, -max_d, max_d)
                arm_targets = np.clip(arm_targets, q_cur - 2.0 * max_d, q_cur + 2.0 * max_d)
                # Full motor strength: a rate-limited jaw stays jammed on the lever and the hand never gets behind the leaf
                arm_targets[6] = HOOK_BASE_POSE[6]
            else:
                arm_scale = 0.75 if (fsm.state == 2 and not unlatched) else 1.0
                arm_targets[:6] = np.clip(arm_targets[:6] + arm_actions[:6] * (max_d[:6] * arm_scale), lim.lower[:6], lim.upper[:6])
                j6_lim = 0.90 if fsm.state >= 1 else 0.20
                arm_targets[5] = float(np.clip(arm_targets[5], -j6_lim, j6_lim))
                arm_targets[:6] = np.clip(arm_targets[:6], q_cur[:6] - 2.0 * max_d[:6], q_cur[:6] + 2.0 * max_d[:6])
                q_grip_cmd, _ = fsm.step([dx, dy, dz], ori_err, float(q_cur[6]), float(dq_cur[6]))
                arm_targets[6] = float(q_grip_cmd)
                des_z = float(fsm.cfg.grasp_z_offset if fsm.state >= 1 else fsm.cfg.approach_z_offset)
                z_offset += float(np.clip(des_z - z_offset, -fsm.cfg.z_ramp_step_m, fsm.cfg.z_ramp_step_m))

            bridge._publish(arm_targets)
            if s % 25 == 0:
                fsm_dbg = f' | err=({dx:+.3f},{dy:+.3f},{dz:+.3f}) ori={ori_err:.2f}' if (not ever_unlatched) else ''
                print(
                    f't={s*dt:4.1f}s | x={base_pos[0]:+.2f} y={base_pos[1]:+.2f} | h={math.degrees(handle_q):4.1f}deg | '
                    f'door={math.degrees(open_angle):4.1f}deg | fsm={fsm.state} unl={int(ever_unlatched)} '
                    f'hook={int(ever_hooked)} stow={int(ever_stowed)} | vx={cmd.linear.x:+.2f} | tilt={state["max_tilt_deg"]:4.1f}deg{fsm_dbg}'
                )
            # Through the doorway counts, whatever the final door angle: a door left at 52 deg used to be reported as not passed
            if ever_unlatched and base_pos[0] >= (door_x + PASS_OFFSET_X) and PASS_Y_MIN <= base_pos[1] - standoff_xy[1] <= PASS_Y_MAX:
                print('[SUCCESS] Robot opened door and traversed through!')
                passed = True
                break
            wait_sim(dt)
    finally:
        pub_cmd.publish(Twist())
        for _ in range(45 if (passed and args.walk_out) else 25):
            bridge._publish(STOW_POSE)
            if passed and args.walk_out:
                c = Twist()
                c.linear.x = 0.35
                c.angular.z = float(np.clip(-2.0 * math.atan2(float(state['rot'][1, 0]), float(state['rot'][0, 0])), -0.35, 0.35))
                pub_cmd.publish(c)
            wait_sim(0.04)
        pub_cmd.publish(Twist())
        print(
            f'[SUMMARY] door={args.door_type} | unlatched={ever_unlatched} | '
            f'max_handle={math.degrees(max_handle_rad):.1f}deg | max_door={math.degrees(max_door_rad):.1f}deg | '
            f'max_dx={max_x - spawn_x:.2f}m | max_tilt={state["max_tilt_deg"]:.1f}deg | stowed={ever_stowed} | '
            f'detour={detour_steps * dt:.1f}s | grasp_retries={grasp_retries} | restarts={hook_retries}'
        )
        bridge.destroy_node()
        rclpy.shutdown()
    return {
        'passed': passed, 'fell': fell, 'seen_as': ('push' if door_dir > 0 else 'pull') if dir_detected else '?',
        'retries': grasp_retries, 'restarts': hook_retries, 'time_s': step_a * 0.04 + s * dt, 'max_tilt': state['max_tilt_deg'],
    }


if __name__ == '__main__':
    main()
