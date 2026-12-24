"""Labelled wrist-camera images of randomised doors. collect.py <slot> <first door> <doors> <images per door> [out dir]
Five doors share one Gazebo world; camera + gripper are teleported to poses seen in real runs, plus noise. No robot, no physics."""
import glob
import math
import os
import signal
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT + '/src/perception')
from labels import FOV, H, W, label, rot  # noqa: E402

MESH = 'file://' + ROOT + '/src/z1_description/meshes/visual/'
SPACING = 12.0      # camera sees 5 m, so neighbours stay invisible
KIN = '<gravity>false</gravity><kinematic>true</kinematic>'
WOOD, WALL, FLOOR = ('Gazebo/Wood', 'Gazebo/WoodPallet', 'Gazebo/WoodFloor'), ('Gazebo/Bricks', 'Gazebo/CeilingTiled', 'Gazebo/Residential'), \
    ('Gazebo/WoodFloor', 'Gazebo/Road', 'Gazebo/CeilingTiled', 'Gazebo/Grass')


def qmul(a, b):
    x, y, z, w = a
    X, Y, Z, V = b
    return np.array([w * X + x * V + y * Z - z * Y, w * Y - x * Z + y * V + z * X, w * Z + x * Y - y * X + z * V, w * V - x * X - y * Y - z * Z])


def qrpy(r, p, y):
    qx, qy, qz = (np.array([*(math.sin(a / 2) * np.eye(3)[i]), math.cos(a / 2)]) for i, a in enumerate((r, p, y)))
    return qmul(qz, qmul(qy, qx))


def color(c):
    c = ' '.join(f'{v:.3f}' for v in np.clip(c, 0, 1))
    return f'<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse><specular>.2 .2 .2 1</specular></material>'


def texture(n):
    return f'<material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>{n}</name></script></material>'


def vis(name, pose, geom, mat):
    return f'<visual name="{name}"><pose>{pose}</pose><geometry>{geom}</geometry>{mat}</visual>'


box = lambda x, y, z: f'<box><size>{x} {y} {z}</size></box>'
cyl = lambda r, l: f'<cylinder><radius>{r}</radius><length>{l}</length></cylinder>'


def model(name, body, extra=''):
    return f'<model name="{name}"><link name="l">{KIN}{body}{extra}</link></model>'


def make_door(i, k, r):
    """SDF of door k at slot i of the world, and its parameters"""
    left, pull, h = bool(k % 2), bool(r.random() < .5), r.uniform(.50, .70)
    s = -1 if left else 1
    leaf_c = r.uniform(.05, 1, 3)
    leaf = texture(r.choice(WOOD)) if r.random() < .35 else color(leaf_c)
    kind = r.choice(['brass', 'metal', 'same', 'random'], p=[.3, .25, .2, .25])
    lever_c = {'brass': np.array([.95, .75, .1]) * r.uniform(.6, 1), 'metal': np.full(3, r.uniform(.25, .9)) + r.uniform(-.03, .03, 3),
               'same': leaf_c * r.uniform(.85, 1.15), 'random': r.uniform(0, 1, 3)}[kind]
    lev, post = color(lever_c), color(r.uniform(.05, .95, 3))
    x0 = i * SPACING
    frame = vis('a', f'0 {s*.52} 1 0 0 0', box(.12, .10, 2.0), post) + vis('b', f'0 {-s*.515} 1 0 0 0', box(.12, .10, 2.0), post) \
        + vis('c', '0 0 2.05 0 0 0', box(.12, 1.1, .1), post) + vis('d', f'{-.044 if pull else .044} {-s*.455} {h} 0 0 0', box(.02, .02, .04), color([.22] * 3))
    if r.random() < .7:
        m = texture(r.choice(WALL)) if r.random() < .4 else color(r.uniform(.1, 1, 3))
        frame += vis('w1', '0 2.07 1.25 0 0 0', box(.1, 3, 2.5), m) + vis('w2', '0 -2.065 1.25 0 0 0', box(.1, 3, 2.5), m)
    for j in range(r.integers(0, 4)):     # clutter beside and behind the door
        side = r.choice([-1, 1]) * r.uniform(.8, 1.8)
        frame += vis(f'k{j}', f'{r.uniform(-.5, 1.6)} {side} {r.uniform(.1, 1.2)} 0 0 {r.uniform(0, 3)}', box(*r.uniform(.05, .5, 3)), color(r.uniform(0, 1, 3)))
    handle = vis('stem', '-0.03 0 0 0 1.5707963 0', cyl(.014, .06), lev) + vis('lever', f'-0.065 {s*.065} 0 1.5707963 0 0', cyl(.015, .13), lev) \
        + vis('bolt', f'0.002 {-s*.114} 0 0 0 0', box(.024, .016, .016), lev)
    c, sn = math.cos(-.2), math.sin(-.2)     # wrist seen from the camera (inverse of the camera mount)
    at = lambda x: f'{c*x + sn*-.12} 0 {-sn*x + c*-.12} 0 -0.2 0'
    rig = vis('l6', at(.03), f'<mesh><uri>{MESH}z1_Link06.dae</uri></mesh>', '') + vis('st', at(.081), f'<mesh><uri>{MESH}z1_GripperStator.dae</uri></mesh>', '')
    cam = f'''<sensor name="c" type="depth"><always_on>true</always_on><update_rate>30</update_rate><camera><horizontal_fov>{FOV}</horizontal_fov>
<image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image><clip><near>0.05</near><far>5.0</far></clip></camera>
<plugin name="p{i}" filename="libgazebo_ros_camera.so"><ros><namespace>/</namespace></ros><camera_name>c{i}</camera_name><frame_name>c{i}</frame_name>
<min_depth>0.07</min_depth><max_depth>4.0</max_depth></plugin></sensor>'''
    sdf = f'<model name="frame{i}"><static>true</static><pose>{x0} 0 0 0 0 0</pose><link name="l">{frame}</link></model>' \
        + model(f'leaf{i}', vis('v', '0 0 0 0 0 0', box(.04, .88, 1.98), leaf)) + model(f'handle{i}', handle) + model(f'rig{i}', rig, cam) \
        + model(f'jaw{i}', vis('v', '0 0 0 0 0 0', f'<mesh><uri>{MESH}z1_GripperMover.dae</uri></mesh>', ''))
    if r.random() < .6:
        L = r.uniform(.2, .8, 3) * r.uniform(.4, 1)
        sdf += f'<light type="point" name="pt{i}"><cast_shadows>true</cast_shadows><pose>{x0 - r.uniform(.4, 2)} {r.uniform(-1.5, 1.5)} {r.uniform(.8, 2.4)} 0 0 0</pose>' \
               f'<diffuse>{L[0]} {L[1]} {L[2]} 1</diffuse><specular>.2 .2 .2 1</specular><attenuation><range>5</range><constant>.4</constant><linear>.3</linear><quadratic>.1</quadratic></attenuation></light>'
    return sdf, dict(left=left, pull=pull, h=h, x0=x0, kind=kind)


def world(doors, r):
    b = r.uniform(.25, 1.)
    sun = b * np.array([1, r.uniform(.85, 1), r.uniform(.7, 1)])
    d = [r.uniform(-.2, 1), r.uniform(-.8, .8), -r.uniform(.3, 1)]
    ground = texture(r.choice(FLOOR)) if r.random() < .5 else color(r.uniform(.1, .9, 3))
    bg, am = r.uniform(.2, .95, 3), r.uniform(.25, .7)
    return f'''<?xml version="1.0"?><sdf version="1.6"><world name="w"><scene><ambient>{am} {am} {am} 1</ambient><background>{bg[0]} {bg[1]} {bg[2]} 1</background><shadows>true</shadows></scene>
<light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 10 0 0 0</pose><diffuse>{sun[0]} {sun[1]} {sun[2]} 1</diffuse><specular>.2 .2 .2 1</specular><direction>{d[0]} {d[1]} {d[2]}</direction></light>
<model name="ground"><static>true</static><link name="l"><visual name="v"><cast_shadows>false</cast_shadows><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>{ground}</visual></link></model>
{''.join(doors)}
<physics type="ode"><max_step_size>0.005</max_step_size><real_time_update_rate>200</real_time_update_rate></physics>
<plugin name="st" filename="libgazebo_ros_state.so"><ros><namespace>/gazebo</namespace></ros><update_rate>1</update_rate></plugin></world></sdf>'''


def pose_bank():
    """Camera poses of recorded runs relative to the closed lever pivot, turned into right-handle doors: pos, quat, lever, door angle, jaw"""
    B = []
    for f in sorted(glob.glob(ROOT + '/data/perception/real/RR_*.npz')):
        z = np.load(f)
        left = 'left' in f
        s = -1 if left else 1
        door0 = z['door'][0]
        pivot = np.array([door0[0] - .02, door0[1] - s * .34, door0[9]])
        for c, dr, j in zip(z['cam'], z['door'], z['jaw']):
            if not label(c, dr[7:], left)[2].any():
                continue
            Rl, Rh = rot(dr[3:7]), rot(dr[10:14])
            rel = Rl.T @ Rh
            p, q = (c[:3] - pivot), c[3:].copy()
            if left:
                p, q = p * [1, -1, 1], q * [-1, 1, -1, 1]
            B.append([*p, *q, max(0., math.atan2(-s * rel[2, 1], rel[1, 1])), s * math.atan2(Rl[1, 0], Rl[0, 0]), j])
    return np.array(B)


def sample(bank, door, r):
    """one random scene of this door: world poses of leaf, handle, camera, jaw"""
    b = bank[r.integers(len(bank))]
    far = np.linalg.norm(b[:3]) > .45
    wide = far and r.random() < .5
    p = b[:3] + r.normal(0, .08 if wide else .025, 3)
    q = qmul(b[3:7], qrpy(*np.radians(r.normal(0, 9 if wide else 4, 3))))
    lever = r.uniform(0, .785) if far and r.random() < .3 else np.clip(b[7] + r.normal(0, .05), 0, .785)
    psi = b[8]
    if far and r.random() < .3:
        psi = r.uniform(0, .52) * (-1 if door['pull'] else 1)
    jaw = np.clip(b[9] + r.normal(0, .08), -1.45, 0)
    s = 1
    if door['left']:
        s, p, q, psi = -1, p * [1, -1, 1], q * [-1, 1, -1, 1], -psi
    o = np.array([door['x0'], 0, 0])
    Rz = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1]])
    hinge = np.array([0, s * .44, 0])
    ql = qrpy(0, 0, psi)
    leaf = np.r_[o + hinge + Rz @ (np.array([0, 0, 1.]) - hinge), ql]
    handle = np.r_[o + hinge + Rz @ (np.array([-.02, -s * .34, door['h']]) - hinge), qmul(ql, qrpy(-s * lever, 0, 0))]
    cam = np.r_[o + [-.02, -s * .34, door['h']] + p, q]
    Rw = rot(q) @ rot(qrpy(0, -.2, 0))
    link6 = cam[:3] - Rw @ np.array([-.03, 0, .12])
    jawp = np.r_[link6 + Rw @ np.array([.100, 0, 0]), qmul(q, qmul(qrpy(0, -.2, 0), qrpy(0, jaw, 0)))]
    return leaf, handle, cam, jawp, abs(psi), lever


def main():
    slot, first, count, per = map(int, sys.argv[1:5])
    out = sys.argv[5] if len(sys.argv) > 5 else ROOT + '/data/perception/synth'
    os.makedirs(out, exist_ok=True)
    os.environ.update(ROS_DOMAIN_ID=str(80 + slot), ROS_LOCALHOST_ONLY='1', GAZEBO_MASTER_URI=f'http://127.0.0.1:{11420 + slot}', GAZEBO_MODEL_DATABASE_URI='')
    import rclpy
    from gazebo_msgs.srv import SetEntityState
    from sensor_msgs.msg import Image
    rclpy.init()
    n = rclpy.create_node('collect')
    bank = pose_bank()
    for start in range(first, first + count, 5):
        ids = list(range(start, min(start + 5, first + count)))
        made = [make_door(i, k, np.random.default_rng(1000 + k)) for i, k in enumerate(ids)]
        path = f'/dev/shm/collect_{slot}.world'
        open(path, 'w').write(world([m[0] for m in made], np.random.default_rng(5000 + start)))
        gz = subprocess.Popen(['gzserver', path, '-s', 'libgazebo_ros_init.so', '-s', 'libgazebo_ros_factory.so'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        subs, buf = [], [dict() for _ in ids]
        try:
            stamp = lambda m: m.header.stamp.sec * 10**9 + m.header.stamp.nanosec

            def put(i, key):
                def f(m):
                    buf[i].setdefault(stamp(m), {})[key] = m
                return f
            for i in range(len(ids)):
                subs += [n.create_subscription(Image, f'/c{i}/image_raw', put(i, 'rgb'), 5), n.create_subscription(Image, f'/c{i}/depth/image_raw', put(i, 'd'), 5)]
            cli = n.create_client(SetEntityState, '/gazebo/set_entity_state')
            assert cli.wait_for_service(30), 'Gazebo did not start'
            t0 = time.time()
            while any(not b for b in buf):
                rclpy.spin_once(n, timeout_sec=.05)
                assert time.time() - t0 < 30, 'no images'

            def place(name, p):
                q = SetEntityState.Request()
                q.state.name, q.state.reference_frame = name, 'world'
                P = q.state.pose
                P.position.x, P.position.y, P.position.z, P.orientation.x, P.orientation.y, P.orientation.z, P.orientation.w = map(float, p)
                return cli.call_async(q)
            rng = np.random.default_rng(9000 + start)
            data = [[] for _ in ids]
            for _ in range(per):
                S = [sample(bank, m[1], rng) for m in made]
                todo = [(f'{nm}{i}', p) for i, sc in enumerate(S) for nm, p in zip(('leaf', 'handle', 'rig', 'jaw'), sc[:4])]
                for g in range(0, len(todo), 5):     # the service queue holds 10 requests and silently drops the rest
                    fut, t0 = [place(*x) for x in todo[g:g + 5]], time.time()
                    while not all(f.done() for f in fut):
                        rclpy.spin_once(n, timeout_sec=.02)
                        assert time.time() - t0 < 10, 'Gazebo did not answer'
                    assert all(f.result().success for f in fut), 'could not move a model'
                s0 = [max(b) if b else 0 for b in buf]
                t0 = time.time()

                def ready(i):   # skip the frame that may have been under way while things moved
                    c = sorted(t for t, v in buf[i].items() if t > s0[i] and len(v) == 2)
                    return c[1] if len(c) > 1 else None
                while any(ready(i) is None for i in range(len(ids))):
                    rclpy.spin_once(n, timeout_sec=.02)
                    assert time.time() - t0 < 10, 'camera stopped'
                for i, (leaf, handle, cam, jaw, psi, lever) in enumerate(S):
                    v = buf[i][ready(i)]
                    rgb = np.frombuffer(v['rgb'].data, np.uint8).reshape(H, W, 3)
                    d = np.nan_to_num(np.frombuffer(v['d'].data, np.float32).reshape(H, W), nan=0., posinf=0., neginf=0.)
                    data[i].append((rgb, (d * 1000).astype(np.uint16), cam, handle, psi, lever))
                for b in buf:
                    b.clear()
            for k, m, D in zip(ids, made, data):
                np.savez_compressed(f'{out}/door_{k:03d}.npz', rgb=np.stack([x[0] for x in D]), depth_mm=np.stack([x[1] for x in D]), cam=np.stack([x[2] for x in D]),
                                    handle=np.stack([x[3] for x in D]), door_rad=np.array([x[4] for x in D]), lever_rad=np.array([x[5] for x in D]), left=m[1]['left'], pull=m[1]['pull'], h=m[1]['h'], kind=m[1]['kind'])
        finally:
            for sb in subs:
                n.destroy_subscription(sb)
            os.killpg(gz.pid, signal.SIGINT)
            try:
                gz.wait(8)
            except subprocess.TimeoutExpired:
                os.killpg(gz.pid, signal.SIGKILL)
                gz.wait()
        print('doors', ids[0], '-', ids[-1], 'done', flush=True)


if __name__ == '__main__':
    main()
