"""Boundary-exact spectral likelihood for sensor-sized PSFs.

y ~ N(A_theta m, A_theta S A_theta^T + s2 I),  S = stationary scene covariance, A = C H Z.
The quadratic form is evaluated exactly by preconditioned CG on the cropped operator;
only the log-determinant uses the circulant approximation sum log(alpha S|p|^2 + s2)."""
import math
import torch
from operators import *


class Marginal:
    def __init__(self, fam, N, geom, make_op, beta=2.4, alpha=3e-3, cg=40):
        self.fam, self.N, self.geom, self.make_op, self.cg = fam, N, geom, make_op, cg
        f2 = freq2(N).clamp_min((.5 / N) ** 2)
        self.S = alpha * f2 ** (-beta / 2) 
        self.S[0, 0] *= 25.                  # nearly free DC
        self.h = self.S.sqrt()

    def Sh(self, w):
        return torch.fft.irfft2(self.h * torch.fft.rfft2(w), s=(self.N, self.N))

    def quad(self, y, th, s2):
        """y^T (A S A^T + s2 I)^{-1} y via CG in the whitened scene domain, and the MAP scene."""
        op = self.make_op(self.fam, th, self.N, self.geom)
        F = lambda w: op.A(self.Sh(w))
        Ft = lambda r: self.Sh(op.At(r))
        dot = lambda a, b: (a * b).sum((1, 2, 3), keepdim=True)
        w = torch.zeros_like(y)
        r = Ft(y); p = r.clone(); rs = dot(r, r)
        for _ in range(self.cg):
            q = Ft(F(p)) + s2 * p
            al = rs / dot(p, q)
            w = w + al * p; r = r - al * q
            rn = dot(r, r); p = r + rn / rs * p; rs = rn
        res = y - F(w)
        return (dot(res, res) / s2 + dot(w, w)).flatten(), self.Sh(w)

    def nll(self, y, th, s2):
        q, _ = self.quad(y, th, s2)
        P2 = self.fam.otf(th, 2 * self.N if self.geom == "wide" else self.N).abs() ** 2
        f2 = freq2(P2.shape[-2]).clamp_min((.5 / self.N) ** 2)
        S = self.S[1, 1] * (f2 / freq2(self.N)[1, 1]) ** (math.log(self.S[1, 1] / self.S[2, 2]) / math.log(.25))
        ld = torch.log(P2 * S + s2)
        W = torch.full_like(f2, 2.); W[:, 0] = 1.
        ld = (ld * W).sum((1, 2, 3)) * (self.N ** 2 / P2.shape[-2] ** 2)
        return .5 * (q + ld)

    @torch.no_grad()
    def __call__(self, y, sigma, grid=11, refine=3):
        """Magnification only. Blur stays at its calibrated value: with a sensor-sized PSF and the
        tempered noise level the likelihood carries no usable information about it."""
        B = y.shape[0]; s2 = sigma ** 2; sb = THETA0[1]
        best = torch.full((B,), float("inf")); a = torch.zeros(B)
        def tr(v):
            nonlocal best, a
            n = self.nll(y, torch.stack([v, torch.full((B,), sb)], 1), s2); k = n < best
            best = torch.where(k, n, best); a = torch.where(k, v, a)
            return n
        n0 = tr(torch.full((B,), THETA0[0]))
        for v in torch.linspace(0, 1, grid): tr(torch.full((B,), float(v)))
        d = 1 / (grid - 1)
        for _ in range(refine):
            d /= 2; c = a.clone()
            tr((c + d).clamp(0, 1)); tr((c - d).clamp(0, 1))
        return torch.stack([a, torch.full((B,), sb)], 1), 2 * (n0 - best)
