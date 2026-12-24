"""Door angle from one depth image, no learning: points on the leaf all lie in one vertical plane through the hinge line."""
import numpy as np
from labels import F, H, W, rot

STEP = 4                                      # every 4th pixel is plenty
U, V = np.meshgrid(np.arange(STEP // 2, W, STEP), np.arange(STEP // 2, H, STEP))


def rays(f):
    return np.stack([np.ones(U.shape), (W / 2 - U) / f, (H / 2 - V) / f], -1).reshape(-1, 3)


RAY = rays(F)                                 # wrist camera
BODY_RAY = rays((W / 2) / np.tan(1.92 / 2))   # body camera
BODY_R = np.array([[np.cos(.611), 0, -np.sin(.611)], [0, 1, 0], [np.sin(.611), 0, np.cos(.611)]])     # mount on the trunk, 35 deg up
BODY_P = np.array([.28, 0, .03])
MIN_POINTS, MIN_SPAN = 60, .15                # leaf points and width [m] needed for an answer
OFF, NB = .12, 12                             # the plane may miss the assumed hinge line by this much [m]; 2 cm bins
SEARCH = np.radians(25)                       # the door cannot turn further than this between two images


def world_points(depth_m, R, p, near=.30, ray=RAY):
    """depth image and camera pose (world) -> points; closer than `near` is the robot's own gripper"""
    d = (depth_m if depth_m.shape == U.shape else depth_m[STEP // 2::STEP, STEP // 2::STEP]).reshape(-1)
    k = np.isfinite(d) & (d > near) & (d < 3.5)
    return (ray[k] * d[k, None]) @ R.T + p


def door_angle(pts, hinge, k, prev=None, search=SEARCH):
    """yaw of the leaf [rad, 0 = shut], number of leaf points; None if it is not visible enough.
    hinge: x, y of the hinge line; k: +1 handle on the right of the hinge, -1 on the left"""
    q = pts[(pts[:, 2] > .12) & (pts[:, 2] < 1.95)][:, :2] - hinge
    r = np.hypot(q[:, 0], q[:, 1])
    q, r = q[(r > .10) & (r < .84)], r[(r > .10) & (r < .84)]
    if len(q) < MIN_POINTS:
        return None, len(q)
    # try every angle the door can have now; the leaf is the one whose plane holds the most points. It may miss the hinge line by OFF.
    lo, hi = (-1.95, 1.95) if prev is None else (prev - search, prev + search)
    T = np.arange(lo, hi + .02, .02)
    off = q[::2, :1] * np.cos(T) + q[::2, 1:] * np.sin(T)                          # distance to the plane, points x angles
    side = k * (q[::2, :1] * np.sin(T) - q[::2, 1:] * np.cos(T)) > .05             # on the handle side of the hinge, not behind it
    j = np.floor((off + OFF) / .02).astype(int)
    ok = side & (j >= 0) & (j < NB)
    c = np.bincount((j + NB * np.arange(len(T)))[ok], minlength=NB * len(T)).reshape(len(T), NB)
    c2 = c[:, :-1] + c[:, 1:]
    i, b = np.unravel_index(c2.argmax(), c2.shape)
    t, o = T[i], -OFF + .02 * (b + 1)
    for tol in (.03, .02, .012):                                                  # line fit, tighter each time
        n = np.array([np.cos(t), np.sin(t)])
        along = k * (q @ np.array([n[1], -n[0]]))
        g = q[(np.abs(q @ n - o) < tol) & (along > .05)]
        if len(g) < MIN_POINTS or np.ptp(g @ np.array([-n[1], n[0]])) < MIN_SPAN:
            return None, len(g)
        d = g - g.mean(0)
        w = np.linalg.eigh(d.T @ d)[1][:, 1]
        w = w * np.sign(w @ np.array([np.sin(t), -np.cos(t)]))
        t = float(np.arctan2(w[0], -w[1]))
        o = float(np.median(g @ np.array([np.cos(t), np.sin(t)])))
    return t, len(g)
