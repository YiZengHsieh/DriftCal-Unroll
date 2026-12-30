"""Unrolled reconstructor, learned drift head and a compact Le-ADMM-U baseline."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from operators import Op, center_crop, center_pad


class Prox(nn.Module):
    """Two-scale residual denoiser on 2x pixel-unshuffled features, conditioned on a level map."""

    def __init__(self, w=32):
        super().__init__()
        c = lambda i, o, st=1: nn.Conv2d(i, o, 3, st, 1)
        self.a = nn.Sequential(c(5, w), nn.ReLU(True), c(w, w), nn.ReLU(True))
        self.b = nn.Sequential(c(w, 2 * w, 2), nn.ReLU(True), c(2 * w, 2 * w), nn.ReLU(True), c(2 * w, 4 * w), nn.ReLU(True), nn.PixelShuffle(2))
        self.c = nn.Sequential(c(2 * w, w), nn.ReLU(True), c(w, 4))
        nn.init.zeros_(self.c[2].weight); nn.init.zeros_(self.c[2].bias)

    def forward(self, x, lev):
        px, py = x.shape[-1] % 4, x.shape[-2] % 4
        z = F.pad(x, (0, (4 - px) % 4, 0, (4 - py) % 4), mode="replicate")
        z = F.pixel_unshuffle(z, 2)
        f = self.a(torch.cat([z, lev.expand(-1, 1, *z.shape[2:])], 1))
        o = F.pixel_shuffle(self.c(torch.cat([f, self.b(f)], 1)), 2)
        return x + o[..., :x.shape[-2], :x.shape[-1]]


WIDE_TV = (3e-4, 7.5e-4, 1e-2)     # penalties of the sensor-sized-PSF geometry (r2 is given at sn = 0.005)


@torch.no_grad()
def tv_init(y, op, s, iters=50, par=(3e-3, 1e-3, 2.5e-2)):
    """Model-based initialiser: TV-ADMM on the same operator; penalty scales with the noise level."""
    from classical import admm
    r1, r2, thr = par if op.geom != "wide" else WIDE_TV
    return admm(y, op, "tv", iters, r1, r2 * s, thr)


class Unroll(nn.Module):
    """K stages: preconditioned data step + shared learned prox. Both the preconditioner
    and the prox level scale with the read-noise standard deviation sn (known from dark frames)."""

    def __init__(self, K=4, w=32, precond=True, par=(3e-3, 1e-3, 2.5e-2), it=50):
        super().__init__()
        self.par, self.it = tuple(par), it
        self.K, self.precond = K, precond
        self.prox = Prox(w)
        self.step = nn.Parameter(torch.full((K,), -.5))
        self.mu = nn.Parameter(torch.linspace(-4.5, -6.0, K))
        self.q = nn.Parameter(torch.tensor(1.))
        self.lev = nn.Parameter(torch.linspace(1., .2, K))
        self.lq = nn.Parameter(torch.full((K,), .2))

    def forward(self, y, op: Op, sn, trace=False):
        s = torch.as_tensor(sn, dtype=y.dtype).reshape(-1, 1, 1, 1).expand(y.shape[0], 1, 1, 1) / .005
        sq = s ** self.q
        x = tv_init(y, op, s, self.it, self.par)
        T = [x] if trace else []
        for k in range(self.K):
            r = op.A(x) - y
            d = op.pre(r, self.mu[k].exp() * sq) if self.precond else op.At(r)
            x = self.prox(x - self.step[k].exp() * d, self.lev[k] + self.lq[k] * torch.log(s))
            if trace:
                T.append(x)
        return (x, T) if trace else x


class DriftHead(nn.Module):
    """Learned regressor (measurement, nominal Wiener, difference, log-spectrum)."""

    def __init__(self, w=24):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(4, w, 3, padding=1), nn.ReLU(True),
                               nn.Conv2d(w, w, 3, 2, 1), nn.ReLU(True),
                               nn.Conv2d(w, w + 8, 3, 2, 1), nn.ReLU(True), nn.AdaptiveAvgPool2d(1))
        self.m = nn.Sequential(nn.Linear(w + 8, 32), nn.ReLU(True), nn.Linear(32, 2))

    def forward(self, y, op0: Op):
        xw = center_crop(op0.wiener(y, 1e-2), y.shape[-1])
        s = torch.log1p(torch.abs(torch.fft.fft2(y)))
        s = (s - s.mean((2, 3), keepdim=True)) / (s.std((2, 3), keepdim=True) + 1e-6)
        o = self.m(self.f(torch.cat([y, xw, y - xw, s], 1)).flatten(1))
        return torch.stack([torch.sigmoid(o[:, 0]), .3 + F.softplus(o[:, 1])], 1)


class UNet(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        b = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(True))
        self.e1, self.e2, self.e3 = b(1, c), b(c, 2 * c), b(2 * c, 4 * c)
        self.d2, self.d1 = b(6 * c, 2 * c), b(3 * c, c)
        self.o = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        u = lambda z: F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)
        a = self.e1(x); b = self.e2(F.max_pool2d(a, 2)); c = self.e3(F.max_pool2d(b, 2))
        return x + self.o(self.d1(torch.cat([a, u(self.d2(torch.cat([b, u(c)], 1)))], 1)))


class LeADMMU(nn.Module):
    """Unrolled TV-ADMM (5 iterations, learned penalties) followed by a U-Net,
    after Monakhova et al. 2019; compact version trained on our data."""

    def __init__(self, K=5, c=24):
        super().__init__()
        self.K = K
        self.r1 = nn.Parameter(torch.full((K,), -6.0))
        self.r2 = nn.Parameter(torch.full((K,), -9.0))
        self.t = nn.Parameter(torch.full((K,), -5.0))
        self.unet = UNet(c)

    def forward(self, y, op: Op, sn=None):
        from classical import admm
        x = admm(y, op, "tv", self.K, rho1=self.r1.exp(), rho2=self.r2.exp(), thr=self.t.exp())
        p = (-x.shape[-1]) % 4
        return self.unet(F.pad(x, (0, p, 0, p), mode="replicate"))[..., :x.shape[-2], :x.shape[-1]]
