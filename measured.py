"""Measured DiffuserCam PSF: semi-synthetic drift (magnification + blur) and real captures.
python measured.py {prep,semi,real}"""
import sys, time, json, pickle
from evalall import *
from marginal import Marginal
from skimage.transform import resize
SM = .002; STEMP = .01            # read noise; tempered noise level inside the likelihood

def window(im): return resize(im[:, 140:1340], (256, 256), anti_aliasing=True, order=1)

def prep():
    p = np.array(Image.open(f"{D}/dct/tutorial/psf_sample.tif")).astype(float)
    bg = np.median(np.r_[p[:40].ravel(), p[-40:].ravel()])
    q = np.clip(window(p - bg), 0, None); q[q < .004 * q.max()] = 0
    np.save(f"{D}/psf_diffuser256.npy", (q / q.sum()).astype(np.float32))

def est_(fm):
    p = loadj("prior")
    return Marginal(fm, 256, "wide", make_op, beta=float(np.mean(p["beta"])), alpha=float(np.exp(np.mean(p["alpha"]))), cg=50)

@torch.no_grad()
def semi():
    fm = MeasuredFamily(np.load(f"{D}/psf_diffuser256.npy")); M = est_(fm); mk = lambda t: make_op(fm, t, 256, "wide")
    dv = data("val", ["none", "strong"], sn=SM, n=20, geom="wide", famd=fm)
    f = lambda k, u: float(np.mean([metrics(split(lambda v, q: admm(v, mk(q), "tv", 60, *k), dv[r][1], dv[r][2] if u else nominal(20)), dv[r][0])[0].mean() for r in dv]))
    grid = [(a, b, c) for a, b in ((3e-3, 1e-3), (3e-4, 3e-4), (1e-4, 3e-5)) for c in (6e-3, 1e-2, 1.5e-2, 2.5e-2)]
    kt, kn_ = max(grid, key=lambda k: f(k, 1)), max(grid, key=lambda k: f(k, 0)); print("tv", kt, kn_, flush=True)
    dn = data("val", ["none"], sn=SM, n=12, geom="wide", famd=fm)["none"]; dm = data("val", ["mild"], sn=SM, n=12, geom="wide", famd=fm)["mild"]
    kn, nc = net("known_meas_s0"), net("nocal_meas_s0"); L, P0, P1 = [], [], []
    for X, y, th, g in (dn, dm):
        e, s = M(y, STEMP); L += s.tolist(); P0 += list(metrics(kn(y, mk(nominal(12)), SM), X)[0]); P1 += list(metrics(kn(y, mk(e), SM), X)[0])
    L, P0, P1 = map(np.array, (L, P0, P1)); tau = float(max(np.r_[0, np.sort(L)], key=lambda t: np.where(L > t, P1, P0).mean())); print("tau", tau, L[:12].round(1), L[12:].round(1), flush=True)
    out = {"tv_nom_par": kn_, "tv_par": kt, "tau": tau}; ex = {}
    for r, (X, y, th, g) in data("test", sn=SM, n=30, geom="wide", famd=fm).items():
        t = time.time(); est, lr = zip(*[M(y[i:i+1], STEMP) for i in range(len(y))]); est, lr = torch.cat(est), torch.cat(lr); dt = (time.time() - t) / len(y)
        R_ = out[r] = {"th": th, "est": est, "lr": lr, "t_est": dt}; E_ = {}
        def put(n, x): R_[n] = dict(zip(("psnr", "ssim", "raw"), metrics(x, X))); E_[n] = x[:, 0].numpy().astype(np.float16); print(r, n, R_[n]["psnr"].mean().round(2), R_[n]["ssim"].mean().round(3), flush=True)
        print(r, "MAE", (est - th).abs().mean(0).numpy().round(3), "s", dt)
        put("tv_nom", split(lambda v: admm(v, mk(nominal(1)), "tv", 60, *kn_), y)); put("tv_est", split(lambda v, q: admm(v, mk(q), "tv", 60, *kt), y, est)); put("tv_oracle", split(lambda v, q: admm(v, mk(q), "tv", 60, *kt), y, th))
        put("nocal", split(lambda v: nc(v, mk(nominal(1)), SM), y)); a = split(lambda v: kn(v, mk(nominal(1)), SM), y); b = split(lambda v, q: kn(v, mk(q), SM), y, est)
        put("stale", a); put("ours", b); put("glr", torch.where((lr > tau).view(-1, 1, 1, 1), b, a)); put("oracle", split(lambda v, q: kn(v, mk(q), SM), y, th))
        ex[r] = {"x": X[:, 0].numpy(), "y": y[:, 0].numpy(), "rec": E_}; save("measured", out); pickle.dump(ex, open("results/measured_images.pkl", "wb"))

@torch.no_grad()
def real():
    """Real capture with an artificially stale calibration: the 'calibrated' PSF is the measured one
    shrunk so that the true state is magnification coordinate a_true of the drift family."""
    p = np.load(f"{D}/psf_diffuser256.npy"); r = np.array(Image.open(f"{D}/dct/tutorial/rawdata_hand_sample.tif")).astype(float)
    raw = np.array(Image.open(f"{D}/dct/tutorial/psf_sample.tif")).astype(float)
    y = window(r - 100.); y = y / y.max() * .6; y = torch.tensor(y, dtype=torch.float32)[None, None]
    out, im = {}, {"y": y[0, 0].numpy()}
    f0 = MeasuredFamily(p); ref = admm(y, make_op(f0, torch.tensor([[0., .35]]), 256, "wide"), "tv", 100, *loadj("measured")["tv_par"]); im["ref"] = ref[0, 0].numpy()
    for at in (0., .25, .5, .75, 1.):
        z = 1 + ZOOM * at
        A = torch.tensor([[[z, 0, 0], [0, z, 0]]], dtype=torch.float32)
        k = F.grid_sample(torch.tensor(p)[None, None], F.affine_grid(A, (1, 1, 256, 256), align_corners=True), align_corners=True)[0, 0]
        fs = MeasuredFamily(k); M = est_(fs); e, lr = M(y, STEMP)
        row = out[str(at)] = {"est": e, "lr": lr}
        for n, t in (("stale", nominal(1)), ("cal", e)):
            for m, x in (("tv", admm(y, make_op(fs, t, 256, "wide"), "tv", 100, *loadj("measured")["tv_par"])), ("net", net("known_meas_s0")(y, make_op(fs, t, 256, "wide"), SM))):
                a, b = x[0, 0].numpy(), im["ref"]; row[f"{n}_{m}"] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]); im[f"{at}_{n}_{m}"] = a
        print(at, e.numpy().round(3), lr.item(), {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    save("real", out); pickle.dump(im, open("results/real_images.pkl", "wb"))

if __name__ == "__main__":
    for a in sys.argv[1:]: globals()[a]()
