"""Door with a random type and random colours; size, weight and latch stay as in training. args: seed index out_dir -> prints the type"""
import os
import re
import sys
import numpy as np

P = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
seed, i, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
TYPES = ['pull', 'pull_left', 'push', 'push_left']
kind = TYPES[np.random.default_rng([seed, i // 4]).permutation(4)[i % 4]]      # each block of four doors holds every type once
r = np.random.default_rng([seed, i, 7])
side = '_left' if kind.endswith('_left') else ''
name = kind.replace('_left', '') + '_door'
frame, leaf = r.uniform(.1, .9, 3), r.uniform(.1, 1, 3)
lever = [np.array([.95, .75, .1]), np.full(3, r.uniform(.3, .85)), r.uniform(0, 1, 3)][r.integers(3)]
colour = {'left_post_vis': frame, 'right_post_vis': frame, 'header_vis': frame, 'leaf_vis': leaf,
          'handle_stem_vis': lever, 'handle_lever_vis': lever, 'latch_bolt_vis': lever}
s = open(f'{P}/src/door_simulation/models/{name}{side}/model.sdf').read()
for k, c in colour.items():
    c = ' '.join(f'{v:.2f}' for v in c)
    s, n = re.subn(rf'(<visual name="{k}">.*?<material>).*?(</material>)', rf'\g<1><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse>\g<2>', s, count=1, flags=re.S)
    assert n == 1, k
d = f'{out}/models/{name}{side}'
os.makedirs(d, exist_ok=True)
open(d + '/model.sdf', 'w').write(s)
open(d + '/model.config', 'w').write(open(f'{P}/src/door_simulation/models/{name}{side}/model.config').read())
w = open(f"{P}/install/door_simulation/share/door_simulation/worlds/{'pull_door_arena' if 'pull' in kind else 'door_arena'}.world").read()
if side:
    w = w.replace(f'model://{name}<', f'model://{name}_left<').replace(f'<name>{name}</name>', f'<name>{name}_left</name>')
open(out + '/random.world', 'w').write(w)
print(kind)
