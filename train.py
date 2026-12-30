"""Train one network.  python train.py --mode {known,nocal,nominal,leadmm,head} --seed S [--geom crop] [--device cuda]

known   : operator built from theta + jitter (deployed with an estimated theta)
nocal   : operator frozen at the calibrated PSF, trained on drifting data (independent twin)
nominal : operator frozen at the calibrated PSF, trained on drift-free data
leadmm  : compact Le-ADMM-U, calibrated PSF, trained on drifting data
"""
import argparse, json, os, time
import numpy as np, torch
from operators import *; from nets import *; from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--geom", default="crop"); p.add_argument("--fam", default="mask")
p.add_argument("--N", type=int, default=136); p.add_argument("--bs", type=int, default=4)
p.add_argument("--iters", type=int, default=1500); p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--width", type=int, default=32); p.add_argument("--K", type=int, default=4)
p.add_argument("--init", default=""); p.add_argument("--out", default="ckpt"); p.add_argument("--tag", default="")
p.add_argument("--par", type=float, nargs=3, default=[3e-3, 1e-3, 2.5e-2]); p.add_argument("--it", type=int, default=50)
p.add_argument("--no_precond", action="store_true"); p.add_argument("--threads", type=int, default=1); p.add_argument("--device", default="cpu")
a = p.parse_args(); torch.set_num_threads(a.threads); torch.set_default_device(a.device)
JIT = (.08, .30)                      # jitter std of (a, sigma_b), set to the estimator error on validation data
name = f"{a.out}/{a.tag or a.mode}_s{a.seed}"
os.makedirs(a.out, exist_ok=True)
if os.path.exists(name + ".pt"): raise SystemExit
if a.fam == "mask": fam = MaskFamily()
else: fam = MeasuredFamily(np.load(f"{D}/psf_diffuser256.npy"))
torch.manual_seed(a.seed); rng = np.random.default_rng(1000 + a.seed + 500 * bool(a.init))
imgs = [gray(f) for f in bsds("train")]
S = {"crop": a.N + 2 * R, "circ": a.N, "wide": a.N}[a.geom]
def batch():
    o = []
    for _ in range(a.bs):
        im = imgs[rng.integers(len(imgs))]; h, w = im.shape
        i, j = rng.integers(h - S + 1), rng.integers(w - S + 1); q = im[i:i+S, j:j+S]
        if rng.random() < .5: q = q[:, ::-1]
        if rng.random() < .5: q = q[::-1]
        if rng.random() < .5: q = q.T
        o.append(q.copy())
    return torch.from_numpy(np.stack(o))[:, None].to(a.device)
net = {"leadmm": lambda: LeADMMU(c=12), "head": DriftHead}.get(a.mode, lambda: Unroll(a.K, a.width, not a.no_precond, a.par, a.it))()
if a.init: net.load_state_dict(torch.load(a.init, weights_only=True, map_location=a.device))
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i+1)/50) * (.02 + .98 * .5 * (1 + np.cos(np.pi * min(i / a.iters, 1)))))
i0, hist, t0 = 0, [], time.time(); tvl = []
if os.path.exists(name + ".tmp"):
    c = torch.load(name + ".tmp", weights_only=False, map_location=a.device); net.load_state_dict(c["n"]); opt.load_state_dict(c["o"]); sch.load_state_dict(c["s"]); i0 = c["i"]; hist = c["h"]
    rng = np.random.default_rng(1000 + a.seed + 7919 * i0)
ema = {k_: v_.clone() for k_, v_ in net.state_dict().items()} if i0 == 0 else c['e']
acc = []
for i in range(i0, a.iters):
    x = batch()
    th, g = sample_theta(rng, a.bs, "none" if a.mode == "nominal" else "train")
    if a.mode == "nominal": g = torch.tensor(np.exp(rng.uniform(-.15, .15, a.bs)), dtype=torch.float32)
    sn = torch.tensor(np.exp(rng.uniform(np.log(.002), np.log(.02), a.bs)), dtype=torch.float32).view(-1, 1, 1, 1)
    x = g.view(-1, 1, 1, 1) * x       # gain is absorbed in the scene scale (Prop. 2)
    with torch.no_grad(): y = make_op(fam, th, a.N, a.geom).A(x); y = y + sn * torch.randn_like(y)
    if a.mode == "head":
        e = net(y, make_op(fam, nominal(a.bs), a.N, a.geom)); loss = (((e - th) / torch.tensor([.3, .5])) ** 2).mean(); acc.append(loss.item())
    else:
        if a.mode == "known":
            u = th + torch.randn_like(th) * torch.tensor(JIT); u = torch.stack([u[:, 0].clamp(0, 1), u[:, 1].clamp(.35, 3.5)], 1)
        else: u = nominal(a.bs)
        op_ = make_op(fam, u, a.N, a.geom); e = net(y, op_, sn) - x; tvl.append(((center_crop(tv_init(y, op_, sn / .005, a.it, a.par) - x, a.N)) ** 2).mean().item() if i % 5 == 0 else np.nan); e = center_crop(e, a.N)
        loss = (e ** 2).mean(); acc.append(loss.item())
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), .1 if a.mode != "head" else 1.); opt.step(); sch.step()
    with torch.no_grad():
        for k_, v_ in net.state_dict().items(): ema[k_].lerp_(v_, min(.005, 1.) if i > 200 else .1)
    if (i + 1) % 100 == 0:
        v = float(np.mean(acc)); acc = []; hist.append(v)
        print(name, i + 1, f"{v:.5f}", f"{-10*np.log10(v):.2f}dB", f"tv {-10*np.log10(np.nanmean(tvl[-100:] or [1.])):.2f}", f"{time.time()-t0:.0f}s", flush=True)
        torch.save({"n": net.state_dict(), "o": opt.state_dict(), "s": sch.state_dict(), "i": i + 1, "h": hist, "e": ema}, name + ".tmp")
torch.save({k_: v_.cpu() for k_, v_ in ema.items()}, name + ".pt")
json.dump({"args": vars(a), "hist": hist, "params": sum(q.numel() for q in net.parameters()), "seconds": time.time() - t0}, open(name + ".json", "w"))
if os.path.exists(name + ".tmp"): os.remove(name + ".tmp")
