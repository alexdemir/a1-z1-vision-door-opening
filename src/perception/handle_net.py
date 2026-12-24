"""Handle detector: wrist RGB-D (160x120) -> lever root and tip: pixel, 3D position in the camera frame, visible or not."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as fn

FOV, W, H = 1.52, 320, 240
F = (W / 2) / math.tan(FOV / 2)
HW, HH = 80, 60          # heat map size, 4 full-resolution pixels per cell


def block(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class HandleNet(nn.Module):
    def __init__(self, use_rgb=True, c=(24, 48, 96, 160, 224)):
        super().__init__()
        self.use_rgb = use_rgb
        self.e0, self.e1, self.e2 = block(6 if use_rgb else 3, c[0]), block(c[0], c[1], 2), block(c[1], c[2], 2)
        self.e3, self.e4 = block(c[2], c[3], 2), block(c[3], c[4], 2)
        self.d3, self.d2, self.d1 = block(c[4] + c[3], c[3]), block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1])
        self.heat, self.res = nn.Conv2d(c[1], 2, 1), nn.Conv2d(c[1], 2, 1)
        self.flag = nn.Sequential(nn.Linear(c[4] + 2 * c[1], 64), nn.SiLU(), nn.Linear(64, 4))
        self.register_buffer('gx', (torch.arange(HW) + .5) * W / HW)
        self.register_buffer('gy', (torch.arange(HH) + .5) * H / HH)

    def forward(self, rgb, d):
        """rgb (n,3,120,160) 0..1, d (n,1,120,160) metres with 0 = no reading"""
        ok = (d > 0).float()
        x = torch.cat([d / 2, ok * (.3 / d.clamp(min=.1)), ok], 1)
        if self.use_rgb:
            x = torch.cat([rgb - .5, x], 1)
        e1 = self.e1(self.e0(x))
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        up = lambda a, b: torch.cat([fn.interpolate(a, size=b.shape[2:], mode='bilinear', align_corners=False), b], 1)
        f = self.d1(up(self.d2(up(self.d3(up(e4, e3)), e2)), e1))
        logit = self.heat(f).flatten(2).float()
        w = logit.softmax(-1)                                                      # n, 2, cells
        m = w.view(-1, 2, HH, HW)
        u, v = (m.sum(2) * self.gx).sum(-1), (m.sum(3) * self.gy).sum(-1)
        dc, oc = d[:, :, ::2, ::2].flatten(2), ok[:, :, ::2, ::2].flatten(2)
        z = (w * dc).sum(-1) / (w * oc).sum(-1).clamp(min=1e-3) + (w * self.res(f).flatten(2).float()).sum(-1)   # surface depth + learned offset to the axis
        p = torch.stack([z, (W / 2 - u) * z / F, (H / 2 - v) * z / F], -1)
        at = torch.einsum('npc,nfc->npf', w, f.flatten(2).float()).flatten(1)
        flag = self.flag(torch.cat([e4.mean((2, 3)).float(), at], 1)).view(-1, 2, 2)   # per point: in the image, visible
        return logit, torch.stack([u, v], -1), p, flag
