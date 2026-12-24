"""Train the handle detector on the random doors; report on 40 unseen doors and on real robot runs.
usage: train_handle_detector.py [--inputs rgbd depth] [--epochs 40]"""
import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT + '/src/perception')
from handle_net import H, HH, HW, W, HandleNet  # noqa: E402

DEV = 'cuda'


def load(name):
    z = np.load(f'{ROOT}/data/perception/{name}_160.npz')
    t = {k: torch.from_numpy(z[k]) for k in ('rgb', 'p', 'uv', 'state')}
    t['depth'] = torch.from_numpy(z['depth'].astype(np.int16))
    t['state'] = t['state'].long()
    return t, z['door'], z['left'], z['kind']


def batch(t, i):
    g = {k: v[i].to(DEV, non_blocking=True) for k, v in t.items()}
    return g['rgb'].permute(0, 3, 1, 2).float() / 255, g['depth'].float()[:, None] / 1000, g['p'], g['uv'], g['state']


def camera_noise(rgb, d, strong=True, level=1.):
    """what a real RGB-D camera does to a perfect image"""
    n = len(d)
    r = lambda *s: torch.rand(*s, device=DEV)
    # Amount differs per image and is zero for a third of them: with the same noise everywhere the network came to rely on
    # the holes along edges and was lost (39 cm) on the clean depth of the simulator.
    k = (r(n, 1, 1, 1) * 1.5 - .5).clamp(min=0) if strong else torch.full((n, 1, 1, 1), float(level), device=DEV)
    edge = (fn.max_pool2d(d, 3, 1, 1) + fn.max_pool2d(-d, 3, 1, 1)) > .03
    e = d + k * (torch.randn_like(d) * (.0015 + .004 * d ** 2) + d * (r(n, 1, 1, 1) - .5) * .02)
    drop = (edge & (r(*d.shape) < .5 * k)) | (r(*d.shape) < .01 * k)
    blob = fn.interpolate(r(n, 1, 8, 10), size=d.shape[2:], mode='bilinear', align_corners=False) > 1 - .25 * k * r(n, 1, 1, 1)
    d = torch.where(drop | (blob & (r(n, 1, 1, 1) < .4 * (k > 0))) | (d <= 0), torch.zeros_like(d), torch.where(k > 0, e.clamp(min=.05), d))
    if strong:
        rgb = rgb * (.5 + r(n, 1, 1, 1)) * (.85 + .3 * r(n, 3, 1, 1)) + (r(n, 1, 1, 1) - .5) * .2
        grey = rgb.mean(1, keepdim=True)
        rgb = torch.lerp(grey, rgb, (r(n, 1, 1, 1) * 1.4).clamp(max=1.2))
        soft = fn.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False)
        rgb = torch.where(r(n, 1, 1, 1) < .3, soft, rgb)
    rgb = (rgb + torch.randn_like(rgb) * .03 * k * r(n, 1, 1, 1)).clamp(0, 1)
    return rgb, d


def mirror(rgb, d, p, uv, m):
    rgb, d = torch.where(m[:, None, None, None], rgb.flip(3), rgb), torch.where(m[:, None, None, None], d.flip(3), d)
    p, uv = p.clone(), uv.clone()
    p[m, :, 1] *= -1
    uv[m, :, 0] = W - uv[m, :, 0]
    return rgb, d, p, uv


def loss_fn(out, p, uv, st):
    logit, puv, pp, flag = out
    inside = st > 0
    w = torch.where(st == 2, 1., .3) * inside            # hidden points count less
    cx, cy = uv[..., 0] * HW / W - .5, uv[..., 1] * HH / H - .5
    gx = torch.exp(-(torch.arange(HW, device=DEV) - cx[..., None]) ** 2 / 2)
    gy = torch.exp(-(torch.arange(HH, device=DEV) - cy[..., None]) ** 2 / 2)
    tgt = (gy[..., :, None] * gx[..., None, :]).flatten(2)
    tgt = tgt / tgt.sum(-1, keepdim=True).clamp(min=1e-6)
    s = w.sum().clamp(min=1)
    heat = (-(tgt * logit.log_softmax(-1)).sum(-1) * w).sum() / s
    pix = (fn.smooth_l1_loss(puv, uv, reduction='none', beta=2.).sum(-1) * w).sum() / s
    pos = ((pp - p).norm(dim=-1) / p[..., 0].clamp(min=.3) * w).sum() / s       # relative: far points may be less exact
    flags = fn.binary_cross_entropy_with_logits(flag[..., 0], inside.float()) + fn.binary_cross_entropy_with_logits(flag[..., 1], (st == 2).float())
    return heat + .1 * pix + 10 * pos + .5 * flags


@torch.no_grad()
def predict(net, t, idx, level, noise_seed=0):
    net.eval()
    torch.manual_seed(noise_seed)
    P, G = [], []
    for i in torch.as_tensor(idx).split(256):
        rgb, d, *_ = batch(t, i)
        rgb, d = camera_noise(rgb, d, False, level)
        _, _, p, flag = net(rgb, d)
        P.append(p.cpu())
        G.append(flag.sigmoid().cpu())
    return torch.cat(P).numpy(), torch.cat(G).numpy()


def score(net, t, idx, level=1.):
    """grasp point = middle of the lever. Counted: whole lever in the image, at least one end visible, within 1.7 m"""
    P, G = predict(net, t, idx, level)
    p, st = t['p'][idx].numpy(), t['state'][idx].numpy()
    dist = np.linalg.norm(p.mean(1), axis=1)
    use = (st > 0).all(1) & (st == 2).any(1) & (dist < 1.7)
    e = 100 * np.linalg.norm(P.mean(1) - p.mean(1), axis=1)
    side = (P[:, 1, 1] < P[:, 0, 1]) != (p[:, 1, 1] < p[:, 0, 1])
    q = lambda m: f'{np.median(e[m]):.2f} / {np.percentile(e[m], 95):.2f}'
    vis = ((G[..., 1] > .5) == (st == 2)).mean()
    return dict(all=q(use), near=q(use & (dist < .6)), side=100 * side[use].mean(), vis=100 * vis, n=int(use.sum()), e=e, use=use, dist=dist)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--inputs', nargs='+', default=['rgbd'])
    a.add_argument('--epochs', type=int, default=40)
    a.add_argument('--limit', type=int, default=0)
    a.add_argument('--resume', default='')
    a.add_argument('--lr', type=float, default=2e-3)
    a = a.parse_args()
    t, door, left, kind = load('synth')
    r, rdoor, rleft, _ = load('real')
    held = (door // 5) % 5 == 4
    tr, te = np.where(~held)[0], np.where(held)[0]
    if a.limit:
        tr = tr[:a.limit]
    print(f'[DATA] train {len(tr)} images of {len(set(door[tr]))} doors | unseen {len(te)} of {len(set(door[te]))} doors | real robot {len(rdoor)} images of {len(set(rdoor))} runs')
    out = f'{ROOT}/models/perception'
    os.makedirs(out, exist_ok=True)
    for inp in a.inputs:
        torch.manual_seed(1)
        net = HandleNet(inp == 'rgbd').to(DEV)
        if a.resume:
            net.load_state_dict(torch.load(a.resume, map_location=DEV)['model'])
        bs, steps = 96, len(tr) // 96
        opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=.1)
        scaler = torch.cuda.amp.GradScaler()
        print(f'\n[{inp.upper()}] {sum(x.numel() for x in net.parameters())/1e6:.2f} M weights, {a.epochs} epochs\n'
              '  error of the grasp point in cm, typical (median) / 95 % of images; near = closer than 60 cm')
        for ep in range(a.epochs):
            net.train()
            t0, tot = time.time(), 0.
            for i in torch.from_numpy(np.random.default_rng(ep).permutation(tr))[:steps * bs].split(bs):
                rgb, d, p, uv, st = batch(t, i)
                rgb, d, p, uv = mirror(rgb, d, p, uv, torch.rand(len(i), device=DEV) < .5)
                rgb, d = camera_noise(rgb, d)
                with torch.cuda.amp.autocast():
                    o = net(rgb, d)
                loss = loss_fn(o, p, uv, st)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                scaler.step(opt)
                scaler.update()
                sch.step()
                tot += loss.item()
            line = f'[{inp}] epoch {ep+1:2d}/{a.epochs} loss {tot/steps:.3f} {time.time()-t0:.0f} s'
            if ep % 2 == 1 or ep == a.epochs - 1 or a.limit:
                all_r = np.arange(len(rdoor))
                s, q, sn, qn = score(net, t, te, 0.), score(net, r, all_r, 0.), score(net, t, te), score(net, r, all_r)
                line += f" | clean images: unseen doors {s['all']}, robot camera {q['all']}, side wrong {s['side']:.1f}% {q['side']:.1f}% | noisy: unseen {sn['all']}, robot {qn['all']}"
            print(line, flush=True)
        if not a.limit:
            torch.save(dict(model=net.state_dict(), use_rgb=inp == 'rgbd'), f'{out}/handle_{inp}.pt')
        for nm, s, kd in (('unseen doors, clean', s, kind[te]), ('robot camera, clean', q, None), ('unseen doors, noisy', sn, kind[te]), ('robot camera, noisy', qn, None)):
            print(f"[{inp}] FINAL {nm}: {s['n']} images, grasp point {s['all']} cm, near {s['near']} cm, left/right wrong {s['side']:.2f}%, visible flag right {s['vis']:.1f}%")
            for lo, hi in ((0, .3), (.3, .6), (.6, 1.), (1., 1.7)):
                m = s['use'] & (s['dist'] >= lo) & (s['dist'] < hi)
                if m.sum() > 5:
                    print(f"     {lo:.1f}-{hi:.1f} m: {np.median(s['e'][m]):.2f} / {np.percentile(s['e'][m], 95):.2f} cm, worst {s['e'][m].max():.1f} ({m.sum()} images)")
            if kd is not None:
                print('     by lever colour: ' + ', '.join(f"{k} {np.median(s['e'][s['use'] & (kd == k)]):.2f} / {np.percentile(s['e'][s['use'] & (kd == k)], 95):.2f}" for k in np.unique(kd)))


if __name__ == '__main__':
    main()
