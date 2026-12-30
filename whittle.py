"""Spectral-likelihood (Whittle) drift estimation, Fisher information and gate statistic."""
import math
import torch


def _bands(N, fmin):
    fy = torch.fft.fftfreq(N)[:, None].expand(N, N // 2 + 1)
    fx = torch.fft.rfftfreq(N)[None].expand(N, N // 2 + 1)
    f2 = fy ** 2 + fx ** 2
    keep = (f2 > fmin ** 2) & (fx > 1.5 / N) & (fx < .5) & (fy.abs() > 1.5 / N)
    return f2, keep


class Whittle:
    """psi = (a, log sigma_b, log alpha, beta, log sigma_n^2); scene spectrum alpha |f|^-beta."""

    def __init__(self, fam, N, fmin=.02, starts=None, iters=14, prior=None, T=1.):
        self.fam, self.N, self.iters, self.T = fam, N, iters, T
        # prior = (mean, precision) of psi: Gaussian, learned from training images; likelihood tempered by T
        self.m0, self.Q = prior if prior is not None else (torch.zeros(5), torch.zeros(5, 5))
        self.f2, self.keep = _bands(N, fmin)
        w = torch.hann_window(N, periodic=False)
        self.w = w[:, None] * w[None]
        self.lf = .5 * torch.log(self.f2[self.keep])
        self.starts = starts or [(a, s) for a in (.05, .5, .9) for s in (.7, 1.5)]

    def periodogram(self, y):
        w = self.w
        m = (y * w).sum((-2, -1), keepdim=True) / w.sum()
        Y = torch.fft.rfft2((y - m) * w)
        return ((Y.abs() ** 2) / (w ** 2).sum())[..., self.keep].reshape(y.shape[0], -1)

    def logC(self, psi):
        th = torch.stack([psi[:, 0], psi[:, 1].exp()], 1)
        p2 = (self.fam.otf(th, self.N).abs() ** 2)[:, 0][:, self.keep]
        return torch.log(p2 * torch.exp(psi[:, 2:3] - psi[:, 3:4] * self.lf) + psi[:, 4:5].exp() + 1e-14)

    def nll(self, psi, I):
        lc = self.logC(psi)
        d = psi - self.m0
        return (lc + I * torch.exp(-lc)).sum(1) / self.T + .5 * ((d @ self.Q) * d).sum(1)

    def jac(self, psi, free):
        eps = 1e-3
        J = []
        for j in free:
            d = torch.zeros_like(psi)
            d[:, j] = eps
            J.append((self.logC(psi + d) - self.logC(psi - d)) / (2 * eps))
        return torch.stack(J, 2)

    @staticmethod
    def _clamp(psi):
        lo = torch.tensor([0., math.log(.35), -30., 0.5, -20.])
        hi = torch.tensor([1., math.log(3.5), 5., 4.5, 0.])
        return torch.minimum(torch.maximum(psi, lo), hi)

    def _fit(self, psi, I, free):
        n = self.nll(psi, I)
        lam = torch.full((psi.shape[0],), 1e-2)
        for _ in range(self.iters):
            lc = self.logC(psi)
            J = self.jac(psi, free)
            g = (J * (1 - I * torch.exp(-lc)).unsqueeze(2)).sum(1)
            g = g / self.T + ((psi - self.m0) @ self.Q)[:, free]
            H = J.transpose(1, 2) @ J / self.T + self.Q[free][:, free]
            D = torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2) + 1e-6)
            step = torch.linalg.solve(H + lam.view(-1, 1, 1) * D, g.unsqueeze(2)).squeeze(2)
            new = psi.clone()
            new[:, free] = new[:, free] - step.clamp(-1.5, 1.5)
            new = self._clamp(new)
            nn = self.nll(new, I)
            ok = nn < n
            psi = torch.where(ok[:, None], new, psi)
            n = torch.where(ok, nn, n)
            lam = torch.where(ok, lam * .3, lam * 6).clamp(1e-5, 1e4)
        return psi, n

    def init(self, I, a, s):
        lo = I.shape[0]
        psi = torch.zeros(lo, 5)
        psi[:, 0], psi[:, 1], psi[:, 3], psi[:, 4] = a, math.log(s), 2.2, math.log(3e-5)
        p2 = (self.fam.otf(torch.tensor([[a, s]]), self.N).abs() ** 2)[:, 0][:, self.keep]
        low = self.lf < math.log(.08)
        psi[:, 2] = torch.log((I[:, low].mean(1) / (p2 * torch.exp(-2.2 * self.lf))[:, low].mean()).clamp_min(1e-12))
        return psi

    @torch.no_grad()
    def __call__(self, y, theta0=None):
        """y: (B,1,N,N) -> theta_hat (B,2), dict(stat, psi)."""
        I = self.periodogram(y[:, 0])
        best, bn = None, None
        for a, s in self.starts:
            p, n = self._fit(self.init(I, a, s), I, [0, 1, 2, 3, 4])
            if best is None:
                best, bn = p, n
            else:
                k = n < bn
                best, bn = torch.where(k[:, None], p, best), torch.where(k, n, bn)
        out = {"psi": best, "nll": bn}
        if theta0 is not None:
            p0, n0 = self._fit(self.init(I, *theta0), I, [2, 3, 4])
            out["stat"] = 2 * (n0 - bn)
        return torch.stack([best[:, 0], best[:, 1].exp()], 1), out

    @torch.no_grad()
    def crb(self, psi, taper=True):
        """Cramer-Rao std of (a, sigma_b) with (alpha, beta, sigma_n) as nuisances."""
        J = self.jac(psi.double().float(), [0, 1, 2, 3, 4]).double()
        FI = J.transpose(1, 2) @ J           # half-plane, complex bins: sum of dlogC dlogC
        if taper:                             # variance inflation of a tapered periodogram
            w = self.w.double()
            FI = FI / (self.N ** 2 * (w ** 4).sum() / (w ** 2).sum() ** 2)
        C = torch.linalg.inv(FI)
        sa = C[:, 0, 0].sqrt()
        return torch.stack([sa, psi[:, 1].exp() * C[:, 1, 1].sqrt()], 1)
