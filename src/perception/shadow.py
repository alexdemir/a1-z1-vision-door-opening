"""Live handle detector node: publishes /handle_estimate and writes a log that compares it with the truth. arg: out.npz
The truth only goes into the log. Shadow mode = nobody listens to the topic."""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

import signal
import sys
import time
import numpy as np
import rclpy
from gazebo_msgs.msg import LinkStates
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray
sys.path.insert(0, REPO_ROOT + '/src/perception')
from handle_tracker import Detector, History, Tracker, camera_in_trunk  # noqa: E402
from door_angle import BODY_P, BODY_R  # noqa: E402
from labels import LEVER_LEN, LEVER_X, rot  # noqa: E402

rclpy.init()
n = rclpy.create_node('handle_shadow')
pub = n.create_publisher(Float64MultiArray, '/handle_estimate', 5)
det, trk = Detector(), Tracker()
det(np.zeros((240, 320, 3), np.uint8), np.ones((240, 320), np.float32))
sec = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
vec = lambda p: np.array([p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
S, depth, log = {}, {}, []


ARM_NAMES = [f'joint{i}' for i in range(1, 7)]
joints, body, truth, camh, front = History(), History(), History(), History(), History()


def links(m):
    for k, p in zip(m.name, m.pose):
        k = k.split('::')[-1]
        if k in ('door_leaf_link', 'door_handle_link', 'trunk', 'base'):
            S[k] = vec(p)
    if joints.t and 'door_handle_link' in S:       # link_states carries no time: use the newest joint time
        body.add(joints.t[-1], S.get('trunk', S.get('base')))
        truth.add(joints.t[-1], np.r_[S['door_handle_link'], S['door_leaf_link']])


def on_joints(m):
    joints.add(sec(m.header), [m.position[m.name.index(k)] for k in ARM_NAMES])


def on_rgb(m):
    S['rgb'] = m


def step(m):
    """one image; False while its joint angles have not arrived yet"""
    t = sec(m.header)
    d, q, bd, tr, c = depth.get(t), joints.at(t), body.at(t), truth.at(t), camh.at(t)
    if any(x is None for x in (d, q, bd, tr, c)):
        return False
    Rc, pc = camera_in_trunk(q)
    Rt, pt = rot(bd[3:]), bd[:3]
    if front.t:                         # body camera on: trunk pose with its own time stamp (link_states has none and came 20-120 ms wrong)
        b = front.at(t)
        if b is None:
            return False
        Rt = rot(b[3:]) @ BODY_R.T
        pt = b[:3] - Rt @ BODY_P
    t0 = time.perf_counter()
    p, f = det(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3), np.frombuffer(d.data, np.float32).reshape(d.height, d.width))
    ms = 1000 * (time.perf_counter() - t0)
    world = (p @ Rc.T + pc) @ Rt.T + pt
    used = trk.update(world, f)
    if used:
        pub.publish(Float64MultiArray(data=[t, *trk.x.ravel()]))     # image time, lever root, lever tip (world)
    h, leaf = tr[:7], tr[7:]
    s = -1 if h[1] > leaf[1] else 1
    true = h[:3] + np.array([[LEVER_X, 0, 0], [LEVER_X, s * LEVER_LEN, 0]]) @ rot(h[3:]).T
    raw = p @ rot(c[3:]).T + c[:3]
    door = rot(leaf[3:])
    fk = Rt @ pc + pt
    log.append(dict(t=t, raw=raw, world=world, est=trk.x if trk.x is not None else np.full((2, 3), np.nan), true=true, flag=f, used=used, why=trk.why, age=trk.age, ms=ms,
                    door=abs(np.arctan2(door[1, 0], door[0, 0])), body=bd, cam=c, fk=100 * np.linalg.norm(fk - c[:3]), lag=joints.t[-1] - t))
    return True


n.create_subscription(LinkStates, '/gazebo/link_states', links, 5)
n.create_subscription(Odometry, '/wrist_cam/true_pose', lambda m: camh.add(sec(m.header), vec(m.pose.pose)), 50)
n.create_subscription(Odometry, '/body_cam/true_pose', lambda m: front.add(sec(m.header), vec(m.pose.pose)), 50)
n.create_subscription(JointState, '/joint_states', on_joints, 50)
n.create_subscription(Image, '/wrist_cam/depth/image_raw', lambda m: depth.__setitem__(sec(m.header), m), 3)
n.create_subscription(Image, '/wrist_cam/image_raw', on_rgb, 3)


def stop(*_):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
try:
    while True:
        rclpy.spin_once(n, timeout_sec=.02)
        if 'rgb' in S and step(S['rgb']):
            S.pop('rgb')
        for k in sorted(depth)[:-5]:
            depth.pop(k)
except BaseException as e:
    print(type(e).__name__, e)
np.savez(sys.argv[1], **{k: np.array([x[k] for x in log]) for k in log[0]}) if log else None
print(len(log), 'images on', det.dev)
