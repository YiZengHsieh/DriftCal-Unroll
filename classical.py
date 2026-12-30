"""Model-based baselines: TV-ADMM, PnP-ADMM (DnCNN), parametric and non-parametric blind deconvolution."""
import torch
from operators import Op, center_crop, center_pad, KS


def _g(x):
    return torch.roll(x, -1, 3) - x, torch.roll(x, -1, 2) - x


def _gt(a, b):
    return torch.roll(a, 1, 3) - a + torch.roll(b, 1, 2) - b


def _at(v, k):
    return v[k] if torch.is_tensor(v) and v.dim() == 1 else v


def admm(y, op: Op, reg="tv", iters=60, rho1=1e-3, rho2=1e-4, thr=3e-3, den=None, x0=None):
    """min 1/2||C u - y||^2 + R(z),  u = Hx, z = Dx (TV) or z = x (PnP).
    The crop C is split off so that every sub-problem is diagonal (cf. DiffuserCam)."""
    G, N = op.G, op.N
    M = center_pad(torch.ones(1, 1, N, N), G)
    Sup = center_pad(torch.ones(1, 1, op.X, op.X), G)
    Y = center_pad(y, G)
    x = center_pad(op.wiener(y, 3e-3) if x0 is None else x0, G)
    P2 = op.P.abs() ** 2
    Hx = op.H(x)
    d1 = torch.zeros_like(x)
    if reg == "tv":
        e = torch.zeros(1, 1, G, G); e[0, 0, 0, 0] = 1
        gx, gy = _g(e)
        L = torch.fft.rfft2(gx).abs() ** 2 + torch.fft.rfft2(gy).abs() ** 2
        dx, dy = torch.zeros_like(x), torch.zeros_like(x)
        zx, zy = _g(x)
    else:
        L = 1.
        z, dz = x, torch.zeros_like(x)
    for k in range(iters):
        r1, r2, t = _at(rho1, k), _at(rho2, k), _at(thr, k)
        u = (M * Y + r1 * (Hx + d1)) / (M + r1)
        b = r1 * op.H(u - d1, True)
        b = b + r2 * (_gt(zx - dx, zy - dy) if reg == "tv" else (z - dz))
        x = torch.fft.irfft2(torch.fft.rfft2(b) / (r1 * P2 + r2 * L + 1e-12), s=op.s)
        Hx = op.H(x)
        d1 = d1 + Hx - u
        if reg == "tv":
            ax, ay = _g(x)
            ax, ay = ax + dx, ay + dy
            m = (ax ** 2 + ay ** 2 + 1e-12).sqrt()
            s = (m - t).clamp_min(0) / m
            zx, zy = ax * s, ay * s
            dx, dy = ax - zx, ay - zy
        else:
            v = x + dz
            z = den(v * Sup, k) * Sup
            dz = v - z
    out = z if reg != "tv" else x
    return center_crop(out, op.X)


def alt_param(y, fam, geom, th0, make_op, tv, outer=8):
    """Parametric alternation: TV image step / Gauss-Newton step on (a, sigma_b)."""
    th = th0.clone()
    x = None
    for _ in range(outer):
        op = make_op(fam, th, y.shape[-1], geom)
        x = admm(y, op, "tv", 25, x0=x, **tv)
        for _ in range(3):
            r0 = make_op(fam, th, y.shape[-1], geom).A(x) - y
            J = []
            for j in range(2):
                d = torch.zeros_like(th); d[:, j] = 1e-2
                J.append((make_op(fam, th + d, y.shape[-1], geom).A(x) - y - r0).flatten(1) / 1e-2)
            J = torch.stack(J, 2)
            H = J.transpose(1, 2) @ J
            g = J.transpose(1, 2) @ r0.flatten(1).unsqueeze(2)
            st = torch.linalg.solve(H + 1e-3 * torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2)) + 1e-9 * torch.eye(2), g).squeeze(2)
            th = th - st.clamp(-.2, .2)
            th = torch.stack([th[:, 0].clamp(0, 1), th[:, 1].clamp(.35, 3.5)], 1)
    op = make_op(fam, th, y.shape[-1], geom)
    return admm(y, op, "tv", 60, **tv), th


def tv_blind(y, op0: Op, tv, outer=8, gamma=1e-2, support=None):
    """Non-parametric TV blind deconvolution (Chan-Wong alternation) started at the nominal PSF."""
    P = op0.P.clone()
    P0 = op0.P
    x = None
    for _ in range(outer):
        op = Op(P, op0.N, op0.geom)
        x = admm(y, op, "tv", 25, x0=x, **tv)
        X = torch.fft.rfft2(center_pad(x, op0.G))
        full = op.H(center_pad(x, op0.G))
        l = (op0.G - op0.N) // 2
        full = full.clone(); full[..., l:l + op0.N, l:l + op0.N] = y          # fill unseen margin with the model
        e = X.abs() ** 2
        P = (X.conj() * torch.fft.rfft2(full) + gamma * e.mean((2, 3), keepdim=True) * P0) / (e + gamma * e.mean((2, 3), keepdim=True))
        k = torch.fft.irfft2(P, s=op0.s).clamp_min(0)
        if support is not None:
            k = k * support
        P = torch.fft.rfft2(k / k.sum((2, 3), keepdim=True))
    return admm(y, Op(P, op0.N, op0.geom), "tv", 60, **tv)
