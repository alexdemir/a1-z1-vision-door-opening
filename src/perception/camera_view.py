"""Live pictures for RViz: what both cameras see and what the robot reads from them. Display only, nothing here steers the robot.
/view/wrist_rgb: handle estimate, lever root red, free tip green   /view/wrist_depth, /view/body_depth: red = near, blue = far"""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

import sys
import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray
sys.path.insert(0, REPO_ROOT + '/src/perception')
from labels import project, rot  # noqa: E402

rclpy.init()
n = rclpy.create_node('camera_view')
S = {'pose': None, 'handle': None, 'angle': None}
sec = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
pubs = {k: n.create_publisher(Image, '/view/' + k, 2) for k in ('wrist_rgb', 'wrist_depth', 'body_depth')}


def send(name, im, header):
    m = Image(height=im.shape[0], width=im.shape[1], encoding='rgb8', step=3 * im.shape[1], data=im.tobytes())
    m.header = header
    pubs[name].publish(m)


def text(im, s, colour):
    cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(im, s, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .75, colour, 2)


def fresh(k, t):
    return S[k] is not None and 0 <= t - S[k][0] < .35


def on_rgb(m):
    im = cv2.resize(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3), None, fx=2, fy=2)
    t = sec(m.header)
    p = (S['handle'][1] - S['pose'][:3]) @ rot(S['pose'][3:]) if fresh('handle', t) and S['pose'] is not None else None
    ends = [] if p is None or (p[:, 0] <= .05).any() else [tuple(int(np.clip(v, -2000, 2000)) for v in 2 * u) for u in project(p)]
    if any(0 <= u < im.shape[1] and 0 <= v < im.shape[0] for u, v in ends):
        cv2.line(im, *ends, (255, 255, 0), 2)
        cv2.circle(im, ends[0], 7, (255, 0, 0), -1)
        cv2.circle(im, ends[1], 7, (0, 255, 0), -1)
        text(im, f'WRIST  handle found, {np.linalg.norm(p.mean(0)):.2f} m away', (0, 255, 0))
    else:
        text(im, 'WRIST  handle not visible', (255, 160, 0))
    send('wrist_rgb', im, m.header)


def on_depth(m, name, title):
    d = np.nan_to_num(np.frombuffer(m.data, np.float32).reshape(m.height, m.width), posinf=0, neginf=0)
    im = cv2.cvtColor(cv2.applyColorMap((255 - np.clip(d / 2.5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    im[d <= 0] = 0
    im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    if name == 'body_depth':
        ok = fresh('angle', sec(m.header))
        text(im, f"BODY  door angle {abs(np.degrees(S['angle'][1])):.1f} deg" if ok else 'BODY  door not measured', (0, 255, 0) if ok else (255, 160, 0))
    else:
        text(im, title, (255, 255, 255))
    send(name, im, m.header)


def on_pose(m):
    p = m.pose.pose
    S['pose'] = np.array([p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])


n.create_subscription(Odometry, '/wrist_cam/true_pose', on_pose, 5)
n.create_subscription(Float64MultiArray, '/handle_estimate', lambda m: S.__setitem__('handle', (m.data[0], np.array(m.data[1:7]).reshape(2, 3))), 5)
n.create_subscription(Float64MultiArray, '/door_angle', lambda m: S.__setitem__('angle', (m.data[0], m.data[1])), 5)
n.create_subscription(Image, '/wrist_cam/image_raw', on_rgb, 2)
n.create_subscription(Image, '/wrist_cam/depth/image_raw', lambda m: on_depth(m, 'wrist_depth', 'WRIST  depth'), 2)
n.create_subscription(Image, '/body_cam/depth/image_raw', lambda m: on_depth(m, 'body_depth', ''), 2)
try:
    rclpy.spin(n)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
