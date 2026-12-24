"""Live door angle from the body depth camera: publishes /door_angle [image time, yaw rad]. arg: log.npz
Own process on purpose: next to the handle network (70 ms per image) its messages waited and poses were matched 20-120 ms wrong.
The hinge line comes from /handle_estimate while the door is shut. The true angle only goes into the log."""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

import signal
import sys
import time
import numpy as np
import rclpy
from gazebo_msgs.msg import LinkStates
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray
sys.path.insert(0, REPO_ROOT + '/src/perception')
from door_angle import BODY_RAY, STEP, door_angle, world_points  # noqa: E402
from handle_tracker import History  # noqa: E402
from labels import rot  # noqa: E402

rclpy.init()
n = rclpy.create_node('door_angle')
pub = n.create_publisher(Float64MultiArray, '/door_angle', 5)
sec = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
cam, truth, log = History(), History(), []
S = {'hinge': None, 'k': 1, 'yaw': 0., 't': None, 'img': None}


def on_cam(m):
    p = m.pose.pose
    cam.add(sec(m.header), [p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])


def on_links(m):
    for k, p in zip(m.name, m.pose):
        if k.endswith('::door_leaf_link') and cam.t:            # no time in this message: newest pose time
            q = p.orientation
            truth.add(cam.t[-1], [p.position.x, p.position.y, p.position.z, q.x, q.y, q.z, q.w])


def on_handle(m):
    x = np.array(m.data[1:]).reshape(2, 3)
    if abs(S['yaw']) < .02:
        k = 1 if x[1, 1] > x[0, 1] else -1
        h = x[0, :2] + np.array([.085, k * .78])
        S['hinge'], S['k'] = h if S['hinge'] is None or k != S['k'] else .9 * S['hinge'] + .1 * h, k


def step(m):
    """one depth image; False while the poses of its time have not arrived yet"""
    t = sec(m.header)
    c, tr = cam.at(t), truth.at(t)
    if c is None or tr is None:
        return False
    if S['hinge'] is None:
        return True
    d = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)[STEP // 2::STEP, STEP // 2::STEP]
    t0 = time.perf_counter()
    gap = .1 if S['t'] is None else t - S['t']
    a, cnt = door_angle(world_points(d, rot(c[3:]), c[:3], .15, BODY_RAY), S['hinge'], S['k'], S['yaw'], np.radians(min(15 + 100 * gap, 60)))
    ms = 1000 * (time.perf_counter() - t0)
    if a is not None:
        S['yaw'], S['t'] = a, t
        pub.publish(Float64MultiArray(data=[t, a]))
    leaf = rot(tr[3:])
    log.append(dict(t=t, body_cam=True, angle=np.nan if a is None else a, count=cnt, true=np.arctan2(leaf[1, 0], leaf[0, 0]), hinge=S['hinge'], k=S['k'],
                    hinge_true=(tr[:3] + leaf @ np.array([0, .44 * S['k'], 0]))[:2], body=c, ms=ms, lag=cam.t[-1] - t,
                    depth_mm=np.nan_to_num(1000 * d, posinf=0, neginf=0).clip(0, 65000).astype(np.uint16)))
    return True


n.create_subscription(Odometry, '/body_cam/true_pose', on_cam, 50)
n.create_subscription(LinkStates, '/gazebo/link_states', on_links, 1)
n.create_subscription(Float64MultiArray, '/handle_estimate', on_handle, 5)
n.create_subscription(Image, '/body_cam/depth/image_raw', lambda m: S.__setitem__('img', m), 2)


def stop(*_):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
try:
    while True:
        rclpy.spin_once(n, timeout_sec=.02)
        if S['img'] is not None and step(S['img']):
            S['img'] = None
except BaseException as e:
    print(type(e).__name__, e)
if log:
    np.savez_compressed(sys.argv[1], **{k: np.array([x[k] for x in log]) for k in log[0]})
print(len(log), 'images')
