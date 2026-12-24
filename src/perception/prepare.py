"""Labels + half-size images of all doors in two files (synthetic, real test), and a sanity check. Hold-out = whole worlds of 5 doors."""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

import glob
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
sys.path.insert(0, REPO_ROOT + '/src/perception')
from labels import label  # noqa: E402

D = REPO_ROOT + '/data/perception/'


def one(f):
    z = np.load(f)
    real = '/real/' in f
    left = 'left' in f if real else bool(z['left'])
    H = z['door'][:, 7:] if real else z['handle']
    L = [label(c, h, left, m) for c, h, m in zip(z['cam'], H, z['depth_mm'])]
    rgb = np.stack([cv2.resize(i, (160, 120), interpolation=cv2.INTER_AREA) for i in z['rgb']])
    n = len(L)
    run = int(f[-7:-4]) if not real else 0
    mid = []
    for (p, uv, st), m in zip(L, z['depth_mm']):
        if (st == 2).all() and p.mean(0)[0] > .35:
            u, v = np.round(uv.mean(0)).astype(int)
            mid.append(1000 * p.mean(0)[0] - float(m[v, u]))
    return dict(rgb=rgb, depth=z['depth_mm'][:, ::2, ::2], p=np.stack([l[0] for l in L]).astype(np.float32), uv=np.stack([l[1] for l in L]).astype(np.float32),
                state=np.stack([l[2] for l in L]).astype(np.int8), door=np.full(n, run), left=np.full(n, left), kind=np.full(n, 'real' if real else str(z['kind'])), cam=z['cam'],
                handle=H, mid=np.array(mid), t=z['t'] if real else np.zeros(n))


for name, files in (('synth', sorted(glob.glob(D + 'synth/door_*.npz'))), ('real', sorted(glob.glob(D + 'real/RT_*.npz')))):
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, files))
    if name == 'real':
        for i, r in enumerate(R):
            r['door'][:] = i
    A = {k: np.concatenate([r[k] for r in R]) for k in R[0]}
    mid, st = A.pop('mid'), A['state']
    np.savez(D + name + '_160.npz', **A)
    dist = np.linalg.norm(A['p'].mean(1), axis=1)
    print(f"{name}: {len(files)} files {len(st)} images | left {A['left'].mean():.2f} | both visible {(st==2).all(1).mean():.2f} one {((st==2).sum(1)==1).mean():.2f} no point visible {(st!=2).all(1).mean():.2f} | "
          f"distance {np.percentile(dist,[5,50,95]).round(2)} | label fits image: median {np.median(mid):.0f} mm, 8..22 mm in {100*np.mean((mid>8)&(mid<22)):.1f}% of {len(mid)}")
    if name == 'synth':
        k, c = np.unique(A['kind'][::100], return_counts=True)
        print('  lever colours', dict(zip(k, c)), '| hold-out kinds', dict(zip(*np.unique(A['kind'][(A['door'] // 5) % 5 == 4][::100], return_counts=True))))
        worst = [f[-7:-4] for f, r in zip(files, R) if len(r['mid']) and not 8 < np.median(r['mid']) < 22]
        print('  doors with a bad label fit:', worst, '| black images', int((A['rgb'].reshape(len(st), -1).mean(1) < 8).sum()))
