"""All experiments.  python evalall.py {tune,main,est,gate,boundary,misspec,kodak,noise,stages}  -> results/*.json (per-image values)"""
import json, os, sys, time, pickle
import numpy as np, torch
from operators import *; from nets import *; from classical import *; from common import *; from whittle import *
torch.set_num_threads(int(os.environ.get("THREADS", 1)))
os.makedirs("results", exist_ok=True)
N = 256; SN = .005; fam = MaskFamily(); REG = ["none", "mild", "strong"]
def save(n, o): json.dump(o, open(f"results/{n}.json", "w"), default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))
def loadj(n): return json.load(open(f"results/{n}.json"))
def net(name, geom="crop"):
    c = json.load(open(f"ckpt/{name}.json"))["args"]
    m = {"leadmm": lambda: LeADMMU(c=12), "head": DriftHead}.get(c["mode"], lambda: Unroll(c["K"], c["width"], not c.get("no_precond", False), c.get("par", (3e-3, 1e-3, 2.5e-2)), c.get("it", 50)))()
    m.load_state_dict(torch.load(f"ckpt/{name}.pt", weights_only=True)); return m.eval()

def prior():
    """Gaussian prior on (log alpha, beta) from 60 training images; broad priors on the rest."""
    if not os.path.exists("results/prior.json"):
        W = Whittle(fam, N); al, be = [], []
        for f in bsds("train")[:60]:
            I = W.periodogram(load([f], N)[:, 0])[0]
            c = torch.linalg.lstsq(torch.stack([torch.ones_like(W.lf), -W.lf], 1), torch.log(I + 1e-12)[:, None]).solution[:, 0]
            al.append(c[0].item() + .5772); be.append(c[1].item())
        save("prior", {"alpha": al, "beta": be})
    p = loadj("prior"); al, be = np.array(p["alpha"]), np.array(p["beta"])
    m = torch.tensor([.5, .12, al.mean(), be.mean(), np.log(4e-5)], dtype=torch.float32)
    Q = torch.zeros(5, 5); Q[0, 0], Q[1, 1], Q[4, 4] = 1 / .6 ** 2, 1 / .4 ** 2, 1.
    Q[2:4, 2:4] = torch.tensor(np.linalg.inv(np.cov(al, be) + np.diag([.05, .01])), dtype=torch.float32)
    return m, Q
TEMP = float(os.environ.get("RHO", 10))
def estimator(n=N, **k): return Whittle(fam, n, prior=prior(), T=TEMP, **k)

def data(split, regs=REG, sn=SN, n=None, seed=11, size=N, files=None, geom="crop", famd=None):
    files = files or {"test": bsds("test")[::4], "val": bsds("val")}[split]
    files = files[:n]; X = load(files, size + 2 * R if geom == "crop" else size)
    out = {}
    for r in regs:
        rng = np.random.default_rng(seed + REG.index(r)); th, g = sample_theta(rng, len(files), r)
        torch.manual_seed(seed + REG.index(r))
        y = make_op(famd or fam, th, size, geom, g).A(X); y = y + sn * torch.randn_like(y)
        out[r] = (X, y, th, g)
    return out

class _Safe(pickle.Unpickler):
    """legacy checkpoints: allow tensor-rebuilding classes only"""
    def find_class(self, m, n):
        if (m, n) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_tensor")} or (m == "torch" and n.endswith("Storage")) or (m == "torch.cuda" and n.endswith("Storage")):
            return super().find_class(m, n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")
class _SafeMod:
    Unpickler = _Safe
    load = staticmethod(lambda f, **k: _Safe(f, **k).load())


def dncnn():
    sys.path.insert(0, f"{D}/dncnn")
    from models import DnCNN
    o = {}
    for s in (15, 25, 50):
        m = DnCNN(1, 17); sd = torch.load(f"{D}/dncnn/logs/DnCNN-S-{s}/net.pth", map_location="cpu", weights_only=False, pickle_module=_SafeMod)
        m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}); o[s] = m.eval()
    return o
PNP_SCHED = [25, 25, 15, 15, 15, 15]
_dn = None
def pnp(y, op, lam, rho1=1e-3, warm=(1e-2, 1e-3, 5e-2), sn=SN):
    global _dn
    _dn = _dn or dncnn()
    s = torch.tensor([v / 255. for v in PNP_SCHED])
    def den(v, k):
        m = _dn[PNP_SCHED[k]]; return v - m(v)
    x0 = admm(y, op, "tv", 60, *warm)          # warm start from the tuned TV solution
    return admm(y, op, "pnp", len(PNP_SCHED), rho1, lam * sn ** 2 / s ** 2, None, den=den, x0=x0)

def score(xh, x, d=N): return metrics(center_crop(xh, d), center_crop(x, d))
def split(f, y, *a):
    """run image by image to keep memory flat"""
    return torch.cat([f(y[i:i + 1], *[v[i:i + 1] for v in a]) for i in range(len(y))])

def tune():
    d = data("val", ["none", "strong"]); T = {}
    avg = lambda f, n: float(np.mean([score(split(f, d[r][1][:n], *([d[r][2][:n]] if f.__code__.co_argcount > 1 else [])), d[r][0][:n])[0].mean() for r in d]))
    op0 = make_op(fam, nominal(1), N, "crop")
    orc = lambda th: make_op(fam, th, N, "crop")
    T["wiener"] = max((avg(lambda y: op0.wiener(y, m), 20), m) for m in (3e-3, 1e-2, 2e-2, 4e-2, 8e-2))
    T["tv"] = max((avg(lambda y, th: admm(y, orc(th), "tv", 60, a, b, c), 6), a, b, c) for a in (1e-3, 3e-3, 1e-2) for b, c in ((1e-3, 1.2e-2), (1e-3, 2.5e-2), (1e-3, 5e-2), (3e-3, 6e-3), (3e-3, 1.2e-2), (3e-4, 5e-2)))
    T["tv_nom"] = max((avg(lambda y: admm(y, op0, "tv", 60, a, b, c), 6), a, b, c) for a in (1e-3, 3e-3, 1e-2) for b, c in ((1e-3, 1.2e-2), (1e-3, 2.5e-2), (1e-3, 5e-2), (3e-3, 1.2e-2), (3e-3, 2.5e-2), (3e-3, 5e-2)))
    print(T, flush=True)
    print(T, flush=True); save("tune", T)

@torch.no_grad()
def tunepnp():
    T = loadj("tune"); d = data("val", ["none", "strong"], n=4); op0 = make_op(fam, nominal(1), N, "crop"); wn, wt = tuple(T["tv_nom"][1:]), tuple(T["tv"][1:])
    sc = lambda f, r: score(torch.cat([f(d[r][1][i:i+1], d[r][2][i:i+1]) for i in range(4)]), d[r][0])[0].mean()
    av = lambda f: float(np.mean([sc(f, r) for r in d]))
    G = [(l, a) for l in (.1, .5, 2., 8., 30.) for a in (1e-3, 1e-2)]
    T["pnp"] = max((av(lambda y, q: pnp(y, make_op(fam, q, N, "crop"), l, a, wt)), l, a, wt) for l, a in G); print(T["pnp"], flush=True)
    T["pnp_nom"] = max((av(lambda y, q: pnp(y, op0, l, a, wn)), l, a, wn) for l, a in G); print(T["pnp_nom"], flush=True); save("tune", T)

@torch.no_grad()
def gatestats(kn, y, th, n=N, sn=SN):
    """x under both hypotheses, relative residual reduction."""
    o0, o1 = make_op(fam, nominal(len(y)), n, "crop"), make_op(fam, th, n, "crop")
    x0, x1 = kn(y, o0, sn), kn(y, o1, sn)
    r0, r1 = ((o0.A(x0) - y) ** 2).mean((1, 2, 3)).sqrt(), ((o1.A(x1) - y) ** 2).mean((1, 2, 3)).sqrt()
    return x0, x1, ((r0 - r1) / r0).numpy()

@torch.no_grad()
def gate():
    """thresholds of both gates, chosen on validation images only"""
    W = estimator(); out = {}
    acc = {"res": [], "lr": [], "p0": [], "p1": [], "reg": []}
    for k, sn in enumerate((.0025, .005, .01)):
        for r, (X, y, th, g) in data("val", sn=sn, seed=100 + 10 * k).items():
            est, o = W(y, THETA0)
            for s in range(3):
                x0, x1, q = gatestats(net(f"known_s{s}"), y, est, sn=sn)
                acc["res"] += list(q); acc["lr"] += o["stat"].tolist(); acc["reg"] += [r] * len(q)
                acc["p0"] += list(score(x0, X)[0]); acc["p1"] += list(score(x1, X)[0])
    p0, p1 = np.array(acc["p0"]), np.array(acc["p1"])
    for m in ("res", "lr"):
        v = np.array(acc[m]); c = np.quantile(v, np.linspace(0, 1, 201))
        f = [np.where(v > t, p1, p0).mean() for t in c]; out[m] = float(c[int(np.argmax(f))]); print(m, out[m], max(f), p0.mean(), p1.mean(), np.maximum(p0, p1).mean())
    save("gate", {"tau": out, **acc})

@torch.no_grad()
def main():
    T = loadj("tune"); tau = loadj("gate")["tau"]; W = estimator(); d = data("test")
    op0 = make_op(fam, nominal(1), N, "crop"); hd = net("head_s0")
    sup = torch.zeros(300, 300); sup[150 - 24:150 + 25, 150 - 24:150 + 25] = 1; sup = torch.fft.ifftshift(sup)[None, None]
    tv, tvn = T["tv"][1:], T["tv_nom"][1:]; tvk = dict(rho1=tv[0], rho2=tv[1], thr=tv[2])
    res, ex = {}, {}
    for r, (X, y, th, g) in d.items():
        R_ = res[r] = {}; E_ = {}
        def put(n, xh):
            a = score(xh, X); R_[n] = {"psnr": a[0], "ssim": a[1], "raw": a[2]}; E_[n] = center_crop(xh, N)[:, 0].numpy().astype(np.float16)
            print(r, n, f"{a[0].mean():.2f} {a[1].mean():.3f}", flush=True)
        o0 = make_op(fam, nominal(len(y)), N, "crop"); oo = make_op(fam, th, N, "crop")
        t = time.time(); est, o = W(y, THETA0); R_["t_est"] = (time.time() - t) / len(y)
        eh = hd(y, o0); R_["th"], R_["est"], R_["head"], R_["lr"] = th, est, eh, o["stat"]
        oe = make_op(fam, est, N, "crop"); op = lambda q: make_op(fam, q, N, "crop")
        put("wiener_nom", o0.wiener(y, T["wiener"][1]))
        put("tv_nom", split(lambda v: admm(v, op0, "tv", 60, *tvn), y))
        th_alt = []
        def alt(v):
            x, q = alt_param(v, fam, "crop", nominal(1), make_op, tvk); th_alt.append(q); return x
        put("alt_param", split(alt, y)); R_["alt"] = torch.cat(th_alt)
        put("tv_blind", split(lambda v: tv_blind(v, op0, dict(rho1=tvn[0], rho2=tvn[1], thr=tvn[2]), support=sup), y))
        put("tv_est", split(lambda v, q: admm(v, op(q), "tv", 60, *tv), y, est))
        put("tv_oracle", split(lambda v, q: admm(v, op(q), "tv", 60, *tv), y, th))
        put("leadmm", split(lambda v: net("leadmm_s0")(v, op0), y)); put("nominal", net("nominal_s0")(y, o0, SN))
        for s in range(3):
            kn = net(f"known_s{s}"); x0, x1, q = gatestats(kn, y, est); R_[f"res{s}"] = q
            put(f"nocal_s{s}", net(f"nocal_s{s}")(y, o0, SN)); put(f"stale_s{s}", x0); put(f"ours_s{s}", x1)
            put(f"gres_s{s}", torch.where(torch.tensor(q > tau["res"]).view(-1, 1, 1, 1), x1, x0))
            put(f"glr_s{s}", torch.where((o["stat"] > tau["lr"]).view(-1, 1, 1, 1), x1, x0))
            put(f"oracle_s{s}", kn(y, oo, SN)); put(f"headnet_s{s}", kn(y, make_op(fam, eh, N, "crop"), SN))
        put("pnp_nom", split(lambda v: pnp(v, op0, *T["pnp_nom"][1:]), y))
        put("pnp_est", split(lambda v, q: pnp(v, op(q), *T["pnp"][1:]), y, est))
        put("pnp_oracle", split(lambda v, q: pnp(v, op(q), *T["pnp"][1:]), y, th))
        save("main", res); ex[r] = {"x": center_crop(X, N)[:, 0].numpy(), "y": y[:, 0].numpy(), "rec": E_}
        pickle.dump(ex, open("results/main_images.pkl", "wb"))

@torch.no_grad()
def est():
    """drift precision versus sensor size: matched Gaussian fields, natural images, CRB"""
    out = []
    P = loadj("prior"); la, be = np.mean(P["alpha"]), np.mean(P["beta"])
    for n in (48, 96, 128, 192, 256):
        rng = np.random.default_rng(n); m = 40
        th, g = sample_theta(rng, m, "train"); G = n + 2 * R; torch.manual_seed(n)
        X = load(bsds("test")[1::4][:m], G)
        a = (freq2(G).clamp_min((.5 / 300) ** 2)) ** (-be / 4) * np.exp(la / 2); a[0, 0] = 0
        Xg = torch.fft.irfft2(a * torch.fft.rfft2(torch.randn(m, 1, G, G)), s=(G, G))
        op = make_op(fam, th, n, "crop"); nz = SN * torch.randn(m, 1, n, n)
        ml = Whittle(fam, n); mp = estimator(n)
        psi = torch.stack([th[:, 0], th[:, 1].log(), torch.full((m,), float(la)), torch.full((m,), float(be)), torch.full((m,), 2 * float(np.log(SN)))], 1)
        c = ml.crb(psi); eg, _ = ml(op.A(Xg) + nz); en, _ = mp(op.A(X) + nz); em, _ = ml(op.A(X) + nz)
        out.append({"n": n, "th": th, "crb": c, "gauss_ml": eg, "nat_map": en, "nat_ml": em})
        f = lambda e: ((e - th) ** 2).mean(0).sqrt().numpy().round(4); print(n, "crb", (c ** 2).mean(0).sqrt().numpy().round(4), "gauss", f(eg), "nat map", f(en), "ml", f(em), flush=True)
    save("est", out)

@torch.no_grad()
def boundary():
    """finite sensor versus circular model: 2x2 of data and solver geometry, true theta"""
    out = {}; kn = [net(f"known_s{s}") for s in range(3)]
    d = data("test", ["strong"])["strong"]; X, y, th, g = d
    band = lambda xh, x: [score(xh, x, N)[0], score(xh, x, N - 2 * R)[0]]
    Xc = center_crop(X, N); torch.manual_seed(5); oc = make_op(fam, th, N, "circ"); yc = make_op(fam, th, N, "circ", g).A(Xc) + SN * torch.randn_like(Xc)
    ol = make_op(fam, th, N, "crop"); W = estimator()
    for nm, yy, op, xx in (("lin/lin", y, ol, X), ("lin/circ", y, oc, Xc), ("circ/circ", yc, oc, Xc)):
        out[nm] = [band(k(yy, op, SN), xx) for k in kn]; print(nm, [np.mean(q[0]).round(2) for q in out[nm]], [np.mean(q[1]).round(2) for q in out[nm]], flush=True)
    for nm, yy in (("est_lin", y), ("est_circ", yc)):
        e, _ = W(yy); out[nm] = (e - th).abs(); print(nm, (e - th).abs().mean(0))
    save("boundary", out)

@torch.no_grad()
def misspec():
    """drift outside the assumed family and non-Gaussian noise"""
    out = {}; tau = loadj("gate")["tau"]; W = estimator(); n = 50
    X, _, th, g = data("test", ["strong"], n=n)["strong"]
    def run(nm, y, famd=None):
        est, o = W(y, THETA0); row = {"est": est, "th": th, "lr": o["stat"]}; o0 = make_op(fam, nominal(n), N, "crop")
        for s in range(3):
            x0, x1, q = gatestats(net(f"known_s{s}"), y, est)
            row[f"nocal_s{s}"] = score(net(f"nocal_s{s}")(y, o0, SN), X)[0]; row[f"stale_s{s}"] = score(x0, X)[0]; row[f"ours_s{s}"] = score(x1, X)[0]
            row[f"glr_s{s}"] = np.where(o["stat"].numpy() > tau["lr"], row[f"ours_s{s}"], row[f"stale_s{s}"])
            row[f"oracle_s{s}"] = score(net(f"known_s{s}")(y, make_op(famd or fam, th, N, "crop"), SN), X)[0]
        out[nm] = row; m = lambda k: np.mean([row[f"{k}_s{s}"].mean() for s in range(3)]).round(2)
        print(nm, {k: m(k) for k in ("nocal", "ours", "glr", "oracle")}, "MAE", (est - th).abs().mean(0).numpy().round(3), flush=True)
    torch.manual_seed(9)
    for lv in (0., .1, .2, .4):
        f2 = MaskFamily(); e0 = torch.exp(lv * torch.randn(KS, KS)); e1 = torch.exp(lv * torch.randn(KS, KS))
        f2.k0 = f2.k0 * e0; f2.k1 = f2.k1 * e1; f2.k0 = f2.k0 / f2.k0.sum(); f2.k1 = f2.k1 / f2.k1.sum()
        y = make_op(f2, th, N, "crop", g).A(X); run(f"element{lv}", y + SN * torch.randn_like(y), f2)
    f3 = MaskFamily(); f3.k1 = mask_kernel(4242, .5); y = make_op(f3, th, N, "crop", g).A(X); run("unseen_target", y + SN * torch.randn_like(y), f3)
    y = make_op(fam, th, N, "crop", g).A(X).clamp_min(0); run("poisson1e4", torch.poisson(y * 1e4) / 1e4 + .002 * torch.randn_like(y))
    save("misspec", out)

@torch.no_grad()
def kodak():
    """zero-shot transfer to 448x448 Kodak crops"""
    import glob
    files = sorted(glob.glob(f"{D}/kodak/PhotoCD_PCD0992/*.png")); n = 448; out = {}; tau = loadj("gate")["tau"]; W = estimator(n)
    for r, (X, y, th, g) in data(None, files=files, size=n, seed=77).items():
        est, o = W(y, THETA0); row = out[r] = {"est": est, "th": th}
        for s in range(3):
            kn, nc = net(f"known_s{s}"), net(f"nocal_s{s}")
            a = split(lambda v: nc(v, make_op(fam, nominal(1), n, "crop"), SN), y); b = split(lambda v, q: kn(v, make_op(fam, q, n, "crop"), SN), y, est)
            z = split(lambda v: kn(v, make_op(fam, nominal(1), n, "crop"), SN), y); c = split(lambda v, q: kn(v, make_op(fam, q, n, "crop"), SN), y, th)
            gl = torch.where((o["stat"] > tau["lr"]).view(-1, 1, 1, 1), b, z)
            for k, v in (("nocal", a), ("ours", b), ("glr", gl), ("oracle", c)): row[f"{k}_s{s}"] = score(v, X, n)[:2]
        print(r, {k: np.mean([row[f"{k}_s{s}"][0].mean() for s in range(3)]).round(2) for k in ("nocal", "ours", "glr", "oracle")}, "MAE", (est - th).abs().mean(0).numpy().round(3), flush=True)
    save("kodak", out)

@torch.no_grad()
def noise():
    out = {}; tau = loadj("gate")["tau"]; W = estimator()
    for sn in (.001, .0025, .005, .01, .02, .04):
        X, y, th, g = data("test", ["strong"], sn=sn)["strong"]; est, o = W(y, THETA0); row = out[str(sn)] = {"est": est, "th": th}
        for s in range(3):
            kn = net(f"known_s{s}"); x0, x1, q = gatestats(kn, y, est, sn=sn)
            row[f"nocal_s{s}"] = score(net(f"nocal_s{s}")(y, make_op(fam, nominal(len(y)), N, "crop"), sn), X)[0]
            row[f"ours_s{s}"] = score(torch.where((o["stat"] > tau["lr"]).view(-1, 1, 1, 1), x1, x0), X)[0]; row[f"oracle_s{s}"] = score(kn(y, make_op(fam, th, N, "crop"), sn), X)[0]
        print(sn, {k: np.mean([row[f"{k}_s{s}"].mean() for s in range(3)]).round(2) for k in ("nocal", "ours", "oracle")}, (est - th).abs().mean(0).numpy().round(3), flush=True)
    save("noise", out)

if __name__ == "__main__":
    for a in sys.argv[1:]: t = time.time(); globals()[a](); print(a, "done", round(time.time() - t), "s", flush=True)
