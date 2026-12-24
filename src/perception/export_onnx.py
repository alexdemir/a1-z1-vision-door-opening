"""Convolution part of the detector -> ONNX for OpenCV (the ROS python has no torch), its small head -> npz, plus test vectors. Run in the legged_rl env."""
import os
import sys
import numpy as np
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT + '/src/perception')
from handle_net import HandleNet  # noqa: E402

c = torch.load(ROOT + '/models/perception/handle_rgbd.pt', map_location='cpu')
net = HandleNet(c['use_rgb']).eval()
net.load_state_dict(c['model'])


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.n = net

    def forward(self, x):
        n = self.n
        e1 = n.e1(n.e0(x)); e2 = n.e2(e1); e3 = n.e3(e2); e4 = n.e4(e3)
        up = lambda a, b, s: torch.cat([torch.nn.functional.interpolate(a, size=s, mode='bilinear', align_corners=False), b], 1)
        f = n.d1(up(n.d2(up(n.d3(up(e4, e3, (15, 20))), e2, (30, 40))), e1, (60, 80)))
        return n.heat(f), n.res(f), f, e4


from torch.onnx._internal import onnx_proto_utils  # noqa: E402
onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, _: model_bytes     # only for custom operators, and needs the onnx package
torch.onnx.export(Body().eval().requires_grad_(False), torch.zeros(1, 6, 120, 160), ROOT + '/models/perception/handle_rgbd.onnx', opset_version=11, input_names=['x'], output_names=['heat', 'res', 'feat', 'deep'])
z = np.load(ROOT + '/data/perception/real_160.npz')
i = np.arange(0, len(z['t']), 40)
rgb, d = z['rgb'][i], z['depth'][i].astype(np.float32) / 1000
with torch.no_grad():
    _, uv, p, fl = net(torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255, torch.from_numpy(d)[:, None])
w = {f'w{k}': net.flag[j].weight.detach().numpy() for k, j in ((0, 0), (1, 2))}
w.update({f'b{k}': net.flag[j].bias.detach().numpy() for k, j in ((0, 0), (1, 2))})
np.savez(ROOT + '/models/perception/handle_rgbd_head.npz', **w, test_rgb=rgb, test_d=d, test_p=p.numpy(), test_flag=fl.sigmoid().numpy())
print('exported')
