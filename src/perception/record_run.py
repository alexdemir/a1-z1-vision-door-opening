"""Record one robot run for the handle detector: wrist RGB-D frames with exact camera, lever, door and jaw state. arg: out.npz"""
import signal
import sys
import numpy as np
import rclpy
from gazebo_msgs.msg import LinkStates
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, JointState

rclpy.init()
n = rclpy.create_node('record_run')
sec = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
vec = lambda p: [p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
rgb, depth, cam, jaw, door = [], [], [], [], []


def links(m):
    P = {k.split('::')[-1]: vec(p) for k, p in zip(m.name, m.pose) if 'door' in k}
    if 'door_handle_link' in P and cam:
        door.append([cam[-1][0]] + P['door_leaf_link'] + P['door_handle_link'])   # link_states has no stamp: take the newest camera pose's


def joints(m):
    if 'jointGripper' in m.name:
        jaw.append([sec(m.header), m.position[m.name.index('jointGripper')]])


n.create_subscription(Image, '/wrist_cam/image_raw', lambda m: rgb.append((sec(m.header), np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3))), 10)
n.create_subscription(Image, '/wrist_cam/depth/image_raw', lambda m: depth.append((sec(m.header), np.frombuffer(m.data, np.float32).reshape(m.height, m.width))), 10)
n.create_subscription(Odometry, '/wrist_cam/true_pose', lambda m: cam.append([sec(m.header)] + vec(m.pose.pose)), 50)
n.create_subscription(LinkStates, '/gazebo/link_states', links, 10)
n.create_subscription(JointState, '/joint_states', joints, 50)


def stop(*_):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
try:
    rclpy.spin(n)
except BaseException:
    pass
cam, jaw, door = map(np.array, (cam, jaw, door))
D = dict(depth)
near = lambda A, t: A[np.argmin(np.abs(A[:, 0] - t)), 1:]
keep = [(t, im) for t, im in rgb if t in D and cam[0, 0] <= t <= cam[-1, 0]]
if keep:
    z = np.nan_to_num(np.stack([D[t] for t, _ in keep]), nan=0., posinf=0., neginf=0.)
    np.savez_compressed(sys.argv[1], t=np.array([t for t, _ in keep]), rgb=np.stack([im for _, im in keep]), depth_mm=(z * 1000).astype(np.uint16),
                        cam=np.stack([near(cam, t) for t, _ in keep]), door=np.stack([near(door, t) for t, _ in keep]), jaw=np.stack([near(jaw, t) for t, _ in keep])[:, 0])
print(len(keep), 'frames', len(cam), 'camera poses')
