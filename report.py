"""results/*.json -> paper/numbers.tex, paper/tab_*.tex, and a plain-text digest. No number in the paper is typed by hand from memory."""
import json, os, sys
import numpy as np
P = sys.argv[1] if len(sys.argv) > 1 else "paper_out"
os.makedirs(P, exist_ok=True)
J = lambda n: json.load(open(f"results/{n}.json"))
A = np.asarray; REG = ["none", "mild", "strong"]; S3 = (0, 1, 2)
rng = np.random.default_rng(0)
def ci(d, B=10000):
    d = A(d); b = d[rng.integers(len(d), size=(B, len(d)))].mean(1); return d.mean(), *np.quantile(b, [.025, .975])
M = {}
def mac(k, v): M[k] = v
main = J("main"); tau = J("gate")["tau"]
def ps(r, m, k="psnr"):
    d = main[r]
    return A(d[m][k]) if m in d else np.mean([A(d[f"{m}_s{s}"][k]) for s in S3], 0)
def sd(r, m, k="psnr"): return np.std([A(main[r][f"{m}_s{s}"][k]).mean() for s in S3], ddof=1)

rows = [("\\multicolumn{7}{l}{\\emph{Calibrated (stale) PSF}}",), ("Wiener", "wiener_nom"), ("TV-ADMM", "tv_nom"), ("PnP-ADMM (DnCNN)", "pnp_nom"), ("Le-ADMM-U (compact)", "leadmm"),
        ("Unrolled, drift-free training", "nominal"), ("NoCal: unrolled, drift training", "nocal"),
        ("\\multicolumn{7}{l}{\\emph{Blind}}",), ("TV blind deconvolution", "tv_blind"), ("Alternating ($x$, $\\theta$)", "alt_param"), ("Learned drift head + unrolled", "headnet"),
        ("\\multicolumn{7}{l}{\\emph{With the proposed calibration}}",), ("TV-ADMM + ours", "tv_est"), ("PnP-ADMM + ours", "pnp_est"), ("DriftCal-Unroll, no gate", "ours"), ("DriftCal-Unroll, residual gate", "gres"), ("DriftCal-Unroll", "glr"),
        ("\\multicolumn{7}{l}{\\emph{True drift state (upper reference)}}",), ("TV-ADMM", "tv_oracle"), ("PnP-ADMM", "pnp_oracle"), ("Unrolled", "oracle")]
real_m = [r[1] for r in rows if len(r) > 1 and r[1] not in ("tv_oracle", "pnp_oracle", "oracle")]
best = {(r, k): max(round(ps(r, m, k).mean(), 2 if k == "psnr" else 3) for m in real_m) for r in REG for k in ("psnr", "ssim")}
L = []
for i, r in enumerate(rows):
    if len(r) == 1: L.append(("\\midrule\n" if i else "") + r[0] + " \\\\"); continue
    c = []
    for g in REG:
        for k, f in (("psnr", "{:.2f}"), ("ssim", "{:.3f}")):
            v = ps(g, r[1], k).mean(); t = f.format(v)
            c.append(f"\\textbf{{{t}}}" if r[1] in real_m and round(v, 2 if k == "psnr" else 3) == best[g, k] else t)
    L.append(r[0] + " & " + " & ".join(c) + " \\\\")
open(f"{P}/tab_main.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))

nm = {"none": "None", "mild": "Mild", "strong": "Strong"}
for g in REG:
    for a, b, k in (("glr", "nocal", "GainNocal"), ("ours", "nocal", "GainNocalUngated"), ("glr", "stale", "GainStale"), ("tv_est", "tv_nom", "GainTV"), ("pnp_est", "pnp_nom", "GainPnP"), ("oracle", "glr", "GapOracle"), ("glr", "tv_est", "OverTV"), ("glr", "alt_param", "OverAlt"), ("glr", "leadmm", "OverLe"), ("ours", "glr", "GateCost"), ("gres", "nocal", "GainRes"), ("tv_oracle", "tv_est", "GapTV"), ("glr", "headnet", "OverHead"), ("glr","tv_nom","OverTVnom")):
        m, lo, hi = ci(ps(g, a) - ps(g, b)); mac(k + nm[g], f"{m:.2f}"); mac(k + nm[g] + "CI", f"[{lo:.2f}, {hi:.2f}]")
        print(g, a, "-", b, f"{m:+.2f} [{lo:.2f},{hi:.2f}]", "win", (ps(g, a) > ps(g, b)).mean())
    for m_ in ("glr", "nocal", "oracle", "tv_est", "tv_nom", "ours"): mac("P" + m_.replace("_", "") + nm[g], f"{ps(g, m_).mean():.2f}")
    d = main[g]; e, t, h = A(d["est"]), A(d["th"]), A(d["head"]); al = A(d["alt"])
    # constant predictor = mean of the training distribution
    u = np.random.default_rng(1); a_ = 1 / (1 + np.exp(-u.uniform(-4, 2.5, 200000))); s_ = .3 + np.log1p(np.exp(u.uniform(-1, 1.5, 200000))); c0 = A([a_.mean(), s_.mean()])
    for n_, q in (("Est", e), ("Head", h), ("Alt", al), ("Const", np.tile(c0, (len(t), 1)))):
        v = np.abs(q - t).mean(0); mac(f"Mae{n_}A{nm[g]}", f"{v[0]:.3f}"); mac(f"Mae{n_}S{nm[g]}", f"{v[1]:.2f}"); print("MAE", g, n_, v.round(3))
    mac("Open" + nm[g], f"{100 * (A(d['lr']) > tau['lr']).mean():.0f}"); mac("OpenRes" + nm[g], f"{100 * np.mean([(A(d[f'res{s}']) > tau['res']).mean() for s in S3]):.0f}")
    print("gate open", g, M["Open" + nm[g]], M["OpenRes" + nm[g]], "seed sd", {m: round(float(sd(g, m)), 3) for m in ("glr", "nocal", "oracle", "ours")}, "raw", {m: ps(g, m, "raw").mean().round(2) for m in ("glr", "nocal", "tv_nom", "tv_est")})
    mac("Sd" + nm[g], f"{max(sd(g, m) for m in ('glr', 'nocal', 'oracle')):.2f}")
mac("TauLR", f"{tau['lr']:.1f}"); mac("TauRes", f"{tau['res']:.4f}"); mac("NetParams", "{:,}".format(json.load(open("ckpt/known_s0.json"))["params"]).replace(",", "{,}")); mac("LeParams", "{:,}".format(json.load(open("ckpt/leadmm_s0.json"))["params"]).replace(",", "{,}"))
mac("TrainMin", f"{np.mean([json.load(open(f'ckpt/{m}_s{s}.json'))['seconds'] for m in ('known', 'nocal') for s in S3]) / 60:.0f}")

lab = lambda k: k
def rowset(n, f):
    try: return f(J(n))
    except FileNotFoundError: print("missing", n)
def tb(b):
    for k in ("lin/lin", "lin/circ", "circ/circ"):
        v = A(b[k]); f, i = v[:, 0].mean(), v[:, 1].mean(); n = {"lin/lin": "LL", "lin/circ": "LC", "circ/circ": "CC"}[k]; mac("Bd" + n, f"{f:.2f}"); mac("Bdi" + n, f"{i:.2f}"); print("boundary", k, f, i)
    for k in ("est_lin", "est_circ"): v = A(b[k]).mean(0); mac("Bd" + k[4:].capitalize() + "A", f"{v[0]:.3f}"); mac("Bd" + k[4:].capitalize() + "S", f"{v[1]:.2f}"); print(k, v)
rowset("boundary", tb)
def tm(o):
    names = {"element0.0": "In family", "element0.1": "Element error 10\\%", "element0.2": "Element error 20\\%", "element0.4": "Element error 40\\%", "unseen_target": "Unknown drift target", "poisson1e4": "Poisson noise"}
    L = []
    for k, n in names.items():
        r = o[k]; g = lambda m: np.mean([A(r[f"{m}_s{s}"]) for s in S3], 0); d = ci(g("glr") - g("nocal")); e = np.abs(A(r["est"]) - A(r["th"])).mean(0)
        L.append(f"{n} & {g('nocal').mean():.2f} & {g('glr').mean():.2f} & {g('oracle').mean():.2f} & {d[0]:+.2f} & {e[0]:.3f} & {100 * (A(r['lr']) > tau['lr']).mean():.0f} \\\\"); print(L[-1], d)
        mac("Mis" + k.replace("0.", "").replace("1e4", "").replace("_", "").translate(str.maketrans("0124", "ZOTF")) if "element" in k else "Mis" + k.replace("_", "").replace("1e4", ""), f"{d[0]:.2f}")
    open(f"{P}/tab_misspec.tex", "w").write("\n".join(L) + "\n")
rowset("misspec", tm)
def tk(o):
    L = []
    for r in REG:
        q = o[r]; g = lambda m, i=0: np.mean([A(q[f"{m}_s{s}"][i]) for s in S3], 0); d = ci(g("glr") - g("nocal")); e = np.abs(A(q["est"]) - A(q["th"])).mean(0)
        L.append(f"{nm[r]} & " + " & ".join(f"{g(m).mean():.2f} / {g(m, 1).mean():.3f}" for m in ("nocal", "glr", "oracle")) + f" & {d[0]:+.2f} \\\\"); print(L[-1], d, e); mac("Kod" + nm[r], f"{d[0]:.2f}"); mac("KodA" + nm[r], f"{e[0]:.3f}"); mac("KodS" + nm[r], f"{e[1]:.2f}")
    open(f"{P}/tab_kodak.tex", "w").write("\n".join(L) + "\n")
rowset("kodak", tk)
def tq(o):
    nms = [("TV-ADMM, calibrated PSF", "tv_nom"), ("NoCal", "nocal"), ("TV-ADMM + ours", "tv_est"), ("DriftCal-Unroll, no gate", "ours"), ("DriftCal-Unroll", "glr"), ("TV-ADMM, true state", "tv_oracle"), ("Unrolled, true state", "oracle")]
    L = [f"{n} & " + " & ".join(f"{A(o[r][m]['psnr']).mean():.2f} & {A(o[r][m]['ssim']).mean():.3f}" for r in REG) + " \\\\" + ("\n\\midrule" if m == "glr" else "") for n, m in nms]
    open(f"{P}/tab_measured.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
    for r in REG:
        for a, b, k in (("glr", "nocal", "MeasNocal"), ("tv_est", "tv_nom", "MeasTV"), ("oracle", "glr", "MeasGap"), ("tv_oracle", "tv_est", "MeasGapTV"),("glr","tv_est","MeasOverTV")):
            d = ci(A(o[r][a]["psnr"]) - A(o[r][b]["psnr"])); mac(k + nm[r], f"{d[0]:.2f}"); mac(k + nm[r] + "CI", f"[{d[1]:.2f}, {d[2]:.2f}]"); print("meas", r, a, b, d)
        v = np.abs(A(o[r]["est"]) - A(o[r]["th"])).mean(0); mac("MeasMae" + nm[r], f"{v[0]:.2f}"); mac("MeasMag" + nm[r], f"{5 * v[0]:.1f}"); mac("MeasOpen" + nm[r], f"{100 * (A(o[r]['lr']) > o['tau']).mean():.0f}"); print("mae", r, v, "open", M["MeasOpen" + nm[r]])
    mac("MeasTime", f"{np.mean([o[r]['t_est'] for r in REG]):.0f}")
rowset("measured", tq)
def tr(o):
    L = []
    for k, r in o.items():
        L.append(f"{float(k):.2f} & {A(r['est'])[0][0]:.2f} & {r['stale_tv']:.3f} & {r['cal_tv']:.3f} & {r['stale_net']:.3f} & {r['cal_net']:.3f} \\\\"); print(L[-1])
    open(f"{P}/tab_real.tex", "w").write("\n".join(L) + "\n"); e = [abs(A(r["est"])[0][0] - float(k)) for k, r in o.items()]; mac("RealMae", f"{np.mean(e):.2f}"); mac("RealMax", f"{max(e):.2f}"); mac("RealMag", f"{5*max(e):.1f}")
rowset("real", tr)
def te(o):
    for r in o:
        c, t = A(r["crb"]), A(r["th"]); f = lambda q: np.sqrt(((A(q) - t) ** 2).mean(0)); print(r["n"], "crb", np.sqrt((c ** 2).mean(0)).round(3), "gauss", f(r["gauss_ml"]).round(3), "map", f(r["nat_map"]).round(3), "ml", f(r["nat_ml"]).round(3), "gmedratio", (np.median(np.abs(A(r["gauss_ml"]) - t), 0) / .6745 / np.median(c, 0)).round(2))
def te2(o):
    te(o); f = lambda r, q: float(np.sqrt(((A(r[q]) - A(r["th"])) ** 2).mean(0))[0]); mac("RmsNatASmall", f"{f(o[0], 'nat_map'):.2f}"); mac("RmsNatALarge", f"{f(o[-1], 'nat_map'):.3f}")
rowset("est", te2)
def tn(o):
    for k, r in o.items():
        g = lambda m: np.mean([A(r[f"{m}_s{s}"]) for s in S3], 0); print("noise", k, [g(m).mean().round(2) for m in ("nocal", "ours", "oracle")], ci(g("ours") - g("nocal")), np.abs(A(r["est"]) - A(r["th"])).mean(0).round(3)); mac("Noise" + {"0.001": "A", "0.0025": "B", "0.005": "C", "0.01": "D", "0.02": "E", "0.04": "F"}[k], f"{(g('ours') - g('nocal')).mean():.2f}")
rowset("noise", tn)
print("tune", J("tune")); g = J("gate"); p0, p1 = A(g["p0"]), A(g["p1"])
for m in ("res", "lr"): print("gate val", m, tau[m], np.where(A(g[m]) > tau[m], p1, p0).mean(), "always", p1.mean(), "never", p0.mean(), "best", np.maximum(p0, p1).mean())
for k in ("Misunseentarget", "KodNone"):
    if k in M: mac(k + "Abs", M[k].lstrip("-"))
try:
    for k, v in J("runtime").items(): mac("Rt" + k, v); print(k, v)
except FileNotFoundError: pass
import re
neg = lambda t: re.sub(r"(?<![\w}])-(?=\d)", "$-$", t)
open(f"{P}/numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{neg(v)}}}\n" for k, v in M.items()))
for t in ("misspec", "kodak"):
    q = open(f"{P}/tab_{t}.tex").read(); open(f"{P}/tab_{t}.tex", "w").write(re.sub(r"\+(?=\d)", "$+$", neg(q)))
