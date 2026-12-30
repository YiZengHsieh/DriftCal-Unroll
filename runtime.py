import json, time
from evalall import *
torch.set_num_threads(1)
d = data("test", ["strong"], n=4)["strong"]; X, y, th, g = d; W = estimator(); T = loadj("tune"); y1 = y[:1]; op = make_op(fam, th[:1], N, "crop"); kn = net("known_s0")
def t(f, n=3):
    f(); s = time.time(); [f() for _ in range(n)]; return (time.time() - s) / n
with torch.no_grad():
    o = {"Est": t(lambda: W(y1, THETA0)), "TV": t(lambda: admm(y1, op, "tv", 60, *T["tv"][1:])), "Net": t(lambda: kn(y1, op, SN)), "Alt": t(lambda: alt_param(y1, fam, "crop", nominal(1), make_op, dict(rho1=1e-3, rho2=1e-3, thr=1e-2)), 1), "PnP": t(lambda: pnp(y1, op, *T["pnp"][1:]), 1), "Le": t(lambda: net("leadmm_s0")(y1, op))}
json.dump({k: f"{v:.2f}" for k, v in o.items()}, open("results/runtime.json", "w")); print(o)
