#!/usr/bin/env python3
"""Walk through every door of the course world, one after the other. The robot is not told which door is push or pull.
Worlds from make_course_world.py: door information from Gazebo. Worlds from make_random_course.py: from the robot's cameras, and the
robot only gets a rough route between the doors."""
import json
import os
import signal
import subprocess
import sys

import verify_v2_gazebo as single

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def start_cameras(log_dir):
    """Handle and door-angle programs, fresh for every door so nothing is remembered from the last one"""
    os.makedirs(log_dir, exist_ok=True)
    out = []
    for name in ('shadow', 'angle_node'):
        with open(f'{log_dir}/{name}.log', 'w', encoding='utf-8') as f:
            out.append(subprocess.Popen([sys.executable, f'{ROOT}/src/perception/{name}.py', f'{log_dir}/{name}.npz'], stdout=f, stderr=f, start_new_session=True))
    return out


def stop_cameras(procs):
    for p in procs:
        p.send_signal(signal.SIGTERM)
    for p in procs:
        try:
            p.wait(8)
        except subprocess.TimeoutExpired:
            p.kill()


def camera_course(world, truth):
    rows, doors = [], truth['doors']
    for i, d in enumerate(doors):
        print(f'\n========== DOOR {i + 1}/{len(doors)} ==========', flush=True)
        route = ';'.join(f'{x},{y}' for x, y in d['route'])
        procs = start_cameras(f'{os.path.dirname(world)}/cameras/door_{i + 1}')
        try:
            r = single.main(['--door_type', 'auto', '--door_source', 'camera', '--route', route, '--walk_out', '--duration', '70'])
        except (SystemExit, RuntimeError) as e:
            print(e)
            r = None
        finally:
            stop_cameras(procs)
        rows.append(r)
        if r is None or not r['passed']:
            print(f'[COURSE] stopped at door {i + 1}')
            break
    print(f'\n[COURSE] seed={truth["seed"]}, door information from the cameras')
    print('door  type  handle  height  sideways  seen_as  result      retries  restarts  time')
    for i, (d, r) in enumerate(zip(doors, rows)):
        res = 'ERROR' if r is None else 'FELL' if r['fell'] else 'NOT PASSED' if not r['passed'] else 'clean' if r['retries'] + r['restarts'] == 0 else 'passed'
        tail = '' if r is None else f'{r["retries"]:7d}  {r["restarts"]:8d}  {r["time_s"]:3.0f}s'
        print(f'{i + 1:4d}  {d["type"]:4s}  {d["side"]:6s}  {100 * d["handle_z"]:3.0f} cm  {d["y"]:+6.2f} m  {r["seen_as"] if r else "-":7s}  {res:10s}  {tail}')
    ok = [r for r in rows if r and r['passed']]
    print(f'[COURSE] passed {len(ok)}/{len(doors)} doors, {sum(r["retries"] + r["restarts"] == 0 for r in ok)} on the first try', flush=True)


def main():
    world = os.environ.get('COURSE_WORLD', os.path.join(ROOT, 'runs/course/course.world'))
    with open(world + '.json', encoding='utf-8') as f:
        truth = json.load(f)
    if 'doors' in truth:
        camera_course(world, truth)
        return
    rows = []
    for i, kind in enumerate(f'{t} {s}' for t, s in zip(truth['types'], truth['sides'])):
        print(f'\n========== DOOR {i + 1}/{len(truth["types"])} ==========', flush=True)
        try:
            r = single.main(['--door_type', 'auto', '--door_name', f'door_{i + 1}', '--walk_out', '--duration', '70'])
        except (SystemExit, RuntimeError) as e:
            print(e)
            r = None
        rows.append((kind, r))
        if r is None or not r['passed']:
            print(f'[COURSE] stopped at door {i + 1}')
            break
    print(f'\n[COURSE] seed={truth["seed"]}')
    print('door  type        seen_as  result      retries  restarts  time   max_tilt')
    for i, (kind, r) in enumerate(rows):
        if r is None:
            print(f'{i + 1:4d}  {kind:10s}  -        ERROR')
            continue
        res = 'FELL' if r['fell'] else 'NOT PASSED' if not r['passed'] else 'clean' if r['retries'] + r['restarts'] == 0 else 'passed'
        print(f'{i + 1:4d}  {kind:10s}  {r["seen_as"]:7s}  {res:10s}  {r["retries"]:7d}  {r["restarts"]:8d}  {r["time_s"]:4.0f}s  {r["max_tilt"]:5.1f}deg')
    ok = [r for _, r in rows if r and r['passed']]
    print(f'[COURSE] passed {len(ok)}/{len(truth["types"])} doors, {sum(r["retries"] + r["restarts"] == 0 for r in ok)} on the first try, '
          f'{sum(r["time_s"] for r in ok):.0f}s in total', flush=True)


if __name__ == '__main__':
    main()
