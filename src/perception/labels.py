"""Exact labels for the handle detector, from Gazebo poses (x y z qx qy qz qw). Camera frame: x forward, y left, z up."""
import numpy as np

W, H, FOV = 320, 240, 1.52
F = (W / 2) / np.tan(FOV / 2)
LEVER_X, LEVER_LEN = -0.065, 0.13      # lever axis in the handle frame; it points to -y on doors with the handle on the left


def rot(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(p):
    """camera-frame points (n, 3) -> pixels (n, 2)"""
    p = np.atleast_2d(p)
    return np.stack([W / 2 - F * p[:, 1] / p[:, 0], H / 2 - F * p[:, 2] / p[:, 0]], 1)


def label(cam, handle, left, depth_mm=None):
    """Lever root and tip: 3D in the camera frame, pixels, and state per point: 0 not in the image, 1 hidden, 2 visible."""
    s = -1. if left else 1.
    world = np.asarray(handle[:3]) + np.array([[LEVER_X, 0, 0], [LEVER_X, s * LEVER_LEN, 0]]) @ rot(handle[3:]).T
    p = (world - np.asarray(cam[:3])) @ rot(cam[3:])
    uv, state = np.full((2, 2), -1.), np.zeros(2, int)
    for i in range(2):
        if p[i, 0] < 0.05:
            continue
        uv[i] = project(p[i])[0]
        u, v = np.round(uv[i]).astype(int)
        if not (0 <= u < W and 0 <= v < H):
            continue
        state[i] = 2
        if depth_mm is not None:
            patch = depth_mm[max(0, v - 2):v + 3, max(0, u - 2):u + 3] / 1000.
            patch = patch[patch > 0]
            if len(patch) and np.median(patch) < p[i, 0] - 0.035:     # something at least 3.5 cm in front (lever radius is 1.5 cm)
                state[i] = 1
    return p, uv, state


def draw(img, uv, state, scale=2):
    import cv2
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for (u, v), s, c in zip(uv, state, ((255, 0, 0), (0, 255, 0))):   # root red, tip green; hollow = hidden
        if s:
            cv2.circle(im, (int((u + .5) * scale), int((v + .5) * scale)), 5, c, -1 if s == 2 else 1)
    return im
