import json, pickle, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
J = lambda n: json.load(open(f"{RES}/{n}.json")); A = np.asarray; REG = ["none", "mild", "strong"]; S3 = (0, 1, 2)
RES = "results"; OUT = os.environ.get("FIG_OUT", "figs")
TEAL, RUST, GREY, BLUE = "#0F766E", "#B45309", "#6B6B6B", "#3B5B92"
os.makedirs(OUT, exist_ok=True)

def fig_est():
    e, m = J("est"), J("main"); fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.35), layout="constrained"); n = [r["n"] for r in e]
    rm = lambda q, r, j: np.sqrt(np.mean((A(r[q]) - A(r["th"]))[:, j] ** 2))
    for j, (l, u) in enumerate((("morph $a$", ""), ("blur $\\sigma_b$ (pixels)", ""))):
        ax[j].plot(n, [np.sqrt(np.mean(A(r["crb"])[:, j] ** 2)) for r in e], "--", color=GREY, lw=1.2, label="precision bound")
        ax[j].plot(n, [rm("gauss_ml", r, j) for r in e], "s-", color=BLUE, ms=4, label="Gaussian fields")
        ax[j].plot(n, [rm("nat_map", r, j) for r in e], "o-", color=TEAL, ms=4, label="natural images")
        ax[j].set(xscale="log", yscale="log", xlabel="sensor side $N$ (pixels)", ylabel="RMSE of " + l); ax[j].set_xticks(n, [str(v) for v in n]); ax[j].minorticks_off()
        t = [.02, .05, .1, .2, .5] if j == 0 else [.2, .5, 1, 2]; ax[j].set_yticks(t, [str(v) for v in t])
    ax[0].legend(loc="best")
    for r, c, k in zip(REG, (GREY, RUST, TEAL), "o^s"):
        ax[2].plot(A(m[r]["th"])[:, 0], A(m[r]["est"])[:, 0], k, color=c, ms=3, alpha=.7, label={"none": "no drift", "mild": "mild", "strong": "strong"}[r])
    ax[2].plot([0, 1], [0, 1], "-", color="k", lw=.6); ax[2].set(xlabel="true morph $a$", ylabel="estimated morph $\\hat a$", xlim=(-.05, 1.05), ylim=(-.05, 1.05)); ax[2].legend(loc="upper left")
    for a, l in zip(ax, "abc"): panel_letter(a, l, dx=-.2)
    done(fig, "fig_est", 7.1)

def done(fig, n, w):
    fig.savefig(f"{OUT}/{n}.pdf"); check_figure(fig, f"{OUT}/{n}.pdf", final_width_in=w, min_pt=7); plt.close(fig)

def al(xh, x): xh = xh.astype(float); return np.clip(xh * (xh * x).sum() / (xh ** 2).sum(), 0, 1)
def psn(a, x): return 10 * np.log10(1 / ((a - x) ** 2).mean())
def fig_qual():
    im = pickle.load(open(f"{RES}/main_images.pkl", "rb"))["strong"]; m = J("main")["strong"]
    g = np.mean([A(m[f"glr_s{s}"]["psnr"]) - A(m[f"nocal_s{s}"]["psnr"]) for s in S3], 0); o = np.argsort(g); idx = [o[int(q * (len(o) - 1))] for q in (.25, .5, .75)]
    cols = [("Scene", None), ("Measurement", None), ("TV-ADMM,\nstale PSF", "tv_nom"), ("NoCal", "nocal_s0"), ("Alternating", "alt_param"), ("DriftCal-Unroll", "glr_s0"), ("Unrolled,\ntrue state", "oracle_s0")]
    fig, ax = plt.subplots(3, 7, figsize=(7.16, 3.75)); fig.subplots_adjust(0, .03, 1, .91, .03, .2)
    for i, k in enumerate(idx):
        x = im["x"][k].astype(float)
        for j, (t, n) in enumerate(cols):
            a = ax[i, j]; q = x if j == 0 else (im["y"][k] - im["y"][k].min()) / np.ptp(im["y"][k]) if j == 1 else al(im["rec"][n][k], x)
            a.imshow(q, cmap="gray", vmin=0, vmax=1, interpolation="lanczos"); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
            if i == 0: a.set_title(t, fontsize=7.5, loc="center", pad=3)
            if j > 1: a.set_xlabel(f"{psn(q, x):.2f} dB", fontsize=7, labelpad=3)
    done(fig, "fig_qual", 7.16); print("qual idx", idx, g[idx])

def fig_gain():
    m, n, tau = J("main"), J("noise"), J("gate")["tau"]["lr"]; fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.35), layout="constrained")
    r_ = np.random.default_rng(0)
    for i, r in enumerate(REG):
        d = np.mean([A(m[r][f"glr_s{s}"]["psnr"]) - A(m[r][f"nocal_s{s}"]["psnr"]) for s in S3], 0); b = d[r_.integers(len(d), size=(5000, len(d)))].mean(1)
        ax[0].plot(i - .12 + r_.uniform(-.1, .1, len(d)), d, "o", color=TEAL, ms=2.5, alpha=.45); ax[0].errorbar(i + .2, d.mean(), yerr=[[d.mean() - np.quantile(b, .025)], [np.quantile(b, .975) - d.mean()]], fmt="D", color="k", ms=4, capsize=2)
        v = np.maximum(A(m[r]["lr"]), .1); ax[1].plot(i + r_.uniform(-.2, .2, len(v)), v, "o", color=[GREY, RUST, TEAL][i], ms=2.8, alpha=.6)
    ax[0].axhline(0, color="k", lw=.6); ax[0].set(xticks=range(3), ylabel="PSNR gain over NoCal (dB)"); ax[1].axhline(tau, color="k", ls="--", lw=.8); ax[1].set(yscale="log", xticks=range(3), ylabel="gate statistic $\\Lambda$"); ax[1].text(2.45, tau * 1.15, "threshold", ha="right", va="bottom", fontsize=7.5)
    for a in ax[:2]: a.set_xticklabels(["no drift", "mild", "strong"]); a.set_xlim(-.5, 2.5)
    x = [float(k) for k in n]; f = lambda q: [np.mean([A(v[f"{q}_s{s}"]).mean() for s in S3]) for v in n.values()]
    for q, l, c, k in (("oracle", "true state", GREY, "s--"), ("ours", "DriftCal-Unroll", TEAL, "o-"), ("nocal", "NoCal", RUST, "^-")): ax[2].plot(x, f(q), k, color=c, ms=4, label=l)
    ax[2].set(xscale="log", xlabel="read noise $\\sigma_n$", ylabel="PSNR (dB), strong drift"); ax[2].set_xticks(x, [k for k in n]); ax[2].tick_params(axis="x", rotation=35); ax[2].minorticks_off(); ax[2].legend(loc="upper right", bbox_to_anchor=(1.04, 1.04)); ax[2].set_ylim(19.4, 25.4)
    for a, l in zip(ax, "abc"): panel_letter(a, l, dx=-.2)
    done(fig, "fig_gain", 7.1)

def fig_real():
    im = pickle.load(open(f"{RES}/real_images.pkl", "rb")); p = np.load(os.path.join(os.environ.get("DRIFTCAL_DATA", "data"), "psf_diffuser256.npy")); s = pickle.load(open(f"{RES}/measured_images.pkl", "rb"))["strong"]; m = J("measured")["strong"]
    g = A(m["glr"]["psnr"]) - A(m["nocal"]["psnr"]); k = np.argsort(g)[len(g) // 2]; x = s["x"][k].astype(float)
    n = lambda q: (q - np.quantile(q, .005)) / (np.quantile(q, .998) - np.quantile(q, .005))
    top = [("Scene", x), ("Measurement", n(s["y"][k])), ("TV-ADMM, stale", al(s["rec"]["tv_nom"][k], x)), ("NoCal", al(s["rec"]["nocal"][k], x)), ("DriftCal-Unroll", al(s["rec"]["glr"][k], x)), ("True state", al(s["rec"]["oracle"][k], x))]
    bot = [("Measured PSF", np.clip(n(p), 0, 1) ** .6), ("Raw capture", n(im["y"])), ("TV-ADMM, stale", n(im["1.0_stale_tv"])), ("TV-ADMM + ours", n(im["1.0_cal_tv"])), ("DriftCal-Unroll", n(im["1.0_cal_net"])), ("Reference PSF", n(im["ref"]))]
    fig, ax = plt.subplots(2, 6, figsize=(7.16, 2.9)); fig.subplots_adjust(.02, .01, 1, .93, .04, .3)
    for i, row in enumerate((top, bot)):
        for j, (t, q) in enumerate(row):
            a = ax[i, j]; a.imshow(np.clip(q, 0, 1), cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([]); [v.set_visible(False) for v in a.spines.values()]; a.set_title(t, fontsize=7.5, loc="center", pad=2)
            if i == 0 and j > 1: a.set_xlabel(f"{psn(q, x):.2f} dB", fontsize=7, labelpad=3)
        panel_letter(ax[i, 0], "ab"[i], dx=-.13, dy=1.0)
    done(fig, "fig_real", 7.16); print("semi idx", k, g[k])

if "apply_figure_style" not in globals():        # stand-alone use
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    panel_letter = lambda ax, l, dx=-.18, dy=1.02: ax.text(dx, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    check_figure = lambda *a, **k: None
if __name__ == "__main__":
    fig_est(); fig_qual(); fig_gain(); fig_real()
