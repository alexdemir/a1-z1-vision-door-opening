"""Live handle detector: network + filter. Everything downstream of the camera, no ground truth in here."""
import os
import sys
import numpy as np
import cv2
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT + '/src/perception')
from labels import F, H, W  # noqa: E402

HW, HH = 80, 60
LEVER = .13
GATE, CONFIRM = .10, 3        # m a lever may seem to jump between images; a bigger jump needs this many agreeing images


ARM = (('z', (.075, 0, .117)), ('y', (0, 0, .045)), ('y', (-.35, 0, 0)), ('y', (.218, 0, .057)), ('z', (.07, 0, 0)), ('x', (.0492, 0, 0)))


def camera_in_trunk(q):
    """Arm joints 1-6 -> rotation and position of the wrist camera in the trunk frame"""
    R, p = np.eye(3), np.zeros(3)
    for (ax, off), a in zip(ARM + (('y', (-.03, 0, .12)),), list(q[:6]) + [.2]):     # last row: camera mount
        p = p + R @ np.array(off)
        c, s = np.cos(a), np.sin(a)
        R = R @ {'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), 'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), 'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]
    return R, p


class History:
    """Recent time-stamped vectors; at(t) interpolates, None while t is newer than the last one."""

    def __init__(self, keep=1.):
        self.t, self.v, self.keep = [], [], keep

    def add(self, t, v):
        if self.t and t <= self.t[-1]:
            return
        self.t.append(t)
        self.v.append(np.asarray(v, float))
        while self.t[-1] - self.t[0] > self.keep:
            self.t.pop(0)
            self.v.pop(0)

    def at(self, t):
        if not self.t or t > self.t[-1]:
            return None
        i = int(np.searchsorted(self.t, t))
        if i == 0:
            return self.v[0]
        a = (t - self.t[i - 1]) / (self.t[i] - self.t[i - 1])
        x, y = self.v[i - 1], self.v[i]
        if len(x) == 7 and x[3:] @ y[3:] < 0:      # pose: same quaternion sign
            y = np.r_[y[:3], -y[3:]]
        return (1 - a) * x + a * y


class Detector:
    """Runs handle_net.HandleNet without torch: convolutions in OpenCV, the small head in numpy."""

    def __init__(self, path=ROOT + '/models/perception/handle_rgbd'):
        cv2.setNumThreads(3)
        self.net, self.dev = cv2.dnn.readNetFromONNX(path + '.onnx'), 'cpu (opencv)'
        self.w = np.load(path + '_head.npz')
        self.w = {k: self.w[k] for k in ('w0', 'b0', 'w1', 'b1')}
        self.gx, self.gy = (np.arange(HW) + .5) * W / HW, (np.arange(HH) + .5) * H / HH

    def __call__(self, rgb, depth_m):
        """320x240 images -> lever root and tip in the camera frame (2,3), per point: probability in the image, probability visible"""
        return self.small(cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA), np.nan_to_num(depth_m[::2, ::2], nan=0., posinf=0., neginf=0.))

    def small(self, rgb, d):
        ok = (d > 0).astype(np.float32)
        x = np.concatenate([rgb.transpose(2, 0, 1) / 255. - .5, np.stack([d / 2, ok * .3 / np.maximum(d, .1), ok])]).astype(np.float32)
        self.net.setInput(x[None])
        heat, res, f, deep = (o[0].astype(np.float64) for o in self.net.forward(['heat', 'res', 'feat', 'deep']))
        w = np.exp(heat - heat.max((1, 2), keepdims=True))
        w /= w.sum((1, 2), keepdims=True)
        u, v = (w.sum(1) * self.gx).sum(1), (w.sum(2) * self.gy).sum(1)
        z = (w * d[::2, ::2]).sum((1, 2)) / np.maximum((w * ok[::2, ::2]).sum((1, 2)), 1e-3) + (w * res).sum((1, 2))
        p = np.stack([z, (W / 2 - u) * z / F, (H / 2 - v) * z / F], 1)
        g = np.concatenate([deep.mean((1, 2)), np.einsum('pyx,fyx->pf', w, f).ravel()])
        g = self.w['w0'] @ g + self.w['b0']
        g = self.w['w1'] @ (g / (1 + np.exp(-g))) + self.w['b1']
        return p, 1 / (1 + np.exp(-g.reshape(2, 2)))


class Tracker:
    """Keeps root and tip in the world frame; ignores views without the lever and single wild guesses."""

    def __init__(self):
        self.x, self.odd, self.age, self.why = None, [], 0, ''

    def update(self, pts, flag):
        self.why = ''
        if flag[:, 0].min() < .5 or flag[:, 1].max() < .5:
            self.why = 'not seen'
        elif abs(np.linalg.norm(pts[1] - pts[0]) - LEVER) > .04:
            self.why = 'wrong length'
        if self.why:
            self.age += 1
            return False
        if self.x is None:
            self.x, self.age = None, self.age + 1
            self.why = 'starting'
        elif np.linalg.norm(pts.mean(0) - self.x.mean(0)) > GATE:
            self.why = 'jump'
        if self.why:
            if self.odd and np.linalg.norm(pts.mean(0) - self.odd[-1].mean(0)) > .05:
                self.odd = []
            self.odd.append(pts)
            if len(self.odd) >= CONFIRM:
                self.x, self.odd, self.age = np.mean(self.odd, 0), [], 0
                return True
            self.age += self.x is not None
            return False
        step = np.linalg.norm(pts.mean(0) - self.x.mean(0))
        self.x = self.x + np.clip(.3 + 20 * (step - .01), .3, .9) * (pts - self.x)     # calm when still, quick when the lever moves
        self.odd, self.age = [], 0
        return True
