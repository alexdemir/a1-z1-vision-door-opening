#!/usr/bin/env python3
"""Write pull_door_left / push_door_left: exact left-right mirror images of the two door models (handle on the robot's left)."""
import os
import re

M = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src/door_simulation/models'))


def fmt(v):
    return f'{v + 0.0:g}'


def pose(m):
    x, y, z, r, p, w = map(float, m[1].split())
    return '<pose>' + ' '.join(map(fmt, (x, -y, z, -r, p, -w))) + '</pose>'


def axis(m):  # a joint axis is a pseudo-vector: the mirror flips its x and z, so the joint limits stay the same
    x, y, z = map(float, m[1].split())
    return '<xyz>' + ' '.join(map(fmt, (-x, y, -z))) + '</xyz>'


for d in ('pull_door', 'push_door'):
    out = os.path.join(M, d + '_left')
    os.makedirs(out, exist_ok=True)
    s = open(os.path.join(M, d, 'model.sdf'), encoding='utf-8').read()
    s = re.sub(r'<pose>([^<]+)</pose>', pose, s)
    s = re.sub(r'<xyz>([^<]+)</xyz>', axis, s)
    s = s.replace(f'<model name="{d}"', f'<model name="{d}_left"')
    open(os.path.join(out, 'model.sdf'), 'w', encoding='utf-8').write(s)
    c = open(os.path.join(M, d, 'model.config'), encoding='utf-8').read()
    open(os.path.join(out, 'model.config'), 'w', encoding='utf-8').write(c.replace(f'<name>{d}</name>', f'<name>{d}_left</name>'))
    print(out)
