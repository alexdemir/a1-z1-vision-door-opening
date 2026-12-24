#!/usr/bin/env python3
"""Course of random doors for the camera robot: type, handle side, handle height, sideways offset and colours differ per door.
make_random_course.py <n_doors> <seed> <out_dir>  -> <out_dir>/course.world, course.world.json, models/
Door size, weight and latch stay as in training."""
import json
import os
import re
import sys
import numpy as np

P = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIRST_X_M, SPACING_M = 3.0, 5.0
OFFSET_M = 1.0                 # doors stand up to this far left or right of the middle line
HANDLE_Z_M = (0.55, 0.70)      # arm policy and handle network were trained on 0.50-0.70
STOP_BEFORE_M = 1.5            # the route point in front of a door
ROUTE_ERR_M = 0.15             # the route is only roughly right on purpose; the cameras have to find the handle
CLEAR_M = 1.7                  # walk this far straight past a door before turning to the next (a push door stands open 0.9 m)
TYPES = ['pull', 'pull_left', 'push', 'push_left']


def make_door(kind, name, h, r, out):
    side = '_left' if kind.endswith('_left') else ''
    src = f'{P}/src/door_simulation/models/{kind.replace("_left", "")}_door{side}'
    s = open(src + '/model.sdf', encoding='utf-8').read()
    s, k = re.subn(r'(<pose>-?0\.\d+ -?0\.\d+ )0\.65( 0 0 0</pose>)', rf'\g<1>{h:.3f}\g<2>', s)
    assert k == 3, f'{src}: expected latch collision, latch visual and handle at 0.65 m, found {k}'
    frame, leaf = r.uniform(.1, .9, 3), r.uniform(.1, 1, 3)
    lever = [np.array([.95, .75, .1]), np.full(3, r.uniform(.3, .85)), r.uniform(0, 1, 3)][r.integers(3)]
    for vis, c in {'left_post_vis': frame, 'right_post_vis': frame, 'header_vis': frame, 'leaf_vis': leaf,
                   'handle_stem_vis': lever, 'handle_lever_vis': lever, 'latch_bolt_vis': lever}.items():
        c = ' '.join(f'{v:.2f}' for v in c)
        s, k = re.subn(rf'(<visual name="{vis}">.*?<material>).*?(</material>)', rf'\g<1><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse>\g<2>', s, count=1, flags=re.S)
        assert k == 1, vis
    d = f'{out}/models/{name}'
    os.makedirs(d, exist_ok=True)
    open(d + '/model.sdf', 'w', encoding='utf-8').write(s)
    open(d + '/model.config', 'w', encoding='utf-8').write(open(src + '/model.config', encoding='utf-8').read())


def main():
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    r = np.random.default_rng(seed)
    kinds = [TYPES[j] for _ in range((n + 3) // 4) for j in r.permutation(4)][:n]      # each block of four holds every type once
    include, info, last = [], [], None
    for i, kind in enumerate(kinds):
        x, y, h = FIRST_X_M + i * SPACING_M, float(r.uniform(-OFFSET_M, OFFSET_M)), float(r.uniform(*HANDLE_Z_M))
        name = f'course_door_{i + 1}'
        make_door(kind, name, h, r, out)
        include.append(f'    <include>\n      <uri>model://{name}</uri>\n      <name>door_{i + 1}</name>\n      <pose>{x:.2f} {y:.3f} 0 0 0 0</pose>\n    </include>')
        stop = np.array([x - STOP_BEFORE_M, y]) + r.uniform(-ROUTE_ERR_M, ROUTE_ERR_M, 2)
        route = ([] if last is None else [[last[0] + CLEAR_M, last[1]]]) + [stop.round(3).tolist()]
        info.append({'type': kind.split('_')[0], 'side': 'left' if kind.endswith('_left') else 'right', 'x': x, 'y': round(y, 3), 'handle_z': round(h, 3), 'route': route})
        last = (x, round(y, 3))
    base = open(f'{P}/src/door_simulation/worlds/door_arena.world', encoding='utf-8').read()
    world, k = re.subn(r'    <include>.*?</include>', lambda _: '\n'.join(include), base, count=1, flags=re.S)
    assert k == 1, 'door include not found in door_arena.world'
    world = world.replace('</world>', '<gui><camera name="user_camera"><pose>-2.2 -2.8 2.0 0 0.38 0.75</pose></camera></gui></world>')
    open(out + '/course.world', 'w', encoding='utf-8').write(world)
    json.dump({'seed': seed, 'doors': info}, open(out + '/course.world.json', 'w', encoding='utf-8'), indent=1)
    for i, d in enumerate(info):
        print(f'door {i + 1:2d}: {d["type"]:4s} handle {d["side"]:5s} {100 * d["handle_z"]:.0f} cm high, {abs(d["y"]):.2f} m to the {"left" if d["y"] > 0 else "right"}')


if __name__ == '__main__':
    main()
