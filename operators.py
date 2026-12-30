"""Forward models and drift families for programmable-mask lensless imaging.

theta = (a, sigma_b): mask-morph coefficient in [0,1] and PSF blur width (pixels).
The global gain g is simulated but never estimated: it is not identifiable (Prop. 2).

Three geometries, all written  y = C F^{-1}( P_theta . F( Z x ) ) + n :
  'circ' : image N, FFT grid N, no crop            (idealised circular model)
  'crop' : image N+2R, FFT grid N+2R, sensor crop N (scene extends past the sensor;
           the crop only keeps pixels unaffected by wrap-around, i.e. exact linear
           convolution seen through a finite sensor)
  'wide' : image N zero-padded to 2N, sensor crop N (PSF as large as the sensor)
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

KS = 31                      # programmable-mask kernel support (pixels)
R = 22                       # margin of the 'crop' geometry
THETA0 = (0.018, 0.613)      # calibrated state: sigmoid(-4), 0.3+softplus(-1)
ZOOM = 0.05                  # magnification span of the measured-PSF family


def mask_kernel(seed, thr):
    g = torch.Generator("cpu").manual_seed(seed)
    k = (torch.rand(KS, KS, generator=g, device="cpu") > thr).float() * (0.5 + torch.rand(KS, KS, generator=g, device="cpu"))
    return (k / k.sum()).to(torch.get_default_device())


def center_pad(x, G):
    p = G - x.shape[-1]
    if p == 0:
        return x
    l = p // 2
    return F.pad(x, (l, p - l, l, p - l))


def center_crop(x, N):
    l = (x.shape[-1] - N) // 2
    return x[..., l:l + N, l:l + N]


def freq2(G, dtype=torch.float32):
    fy = torch.fft.fftfreq(G, dtype=dtype)[:, None]
    fx = torch.fft.rfftfreq(G, dtype=dtype)[None]
    return fy ** 2 + fx ** 2


class MaskFamily:
    """Morph between two coded patterns + Gaussian blur."""
    name = "mask"

    def __init__(self, extra=None):
        self.k0, self.k1 = mask_kernel(1234, .45), mask_kernel(777, .5)
        self._c = {}

    def _hat(self, G):
        if G not in self._c:
            f = lambda k: torch.fft.rfft2(torch.fft.ifftshift(center_pad_odd(k, G)))
            self._c[G] = (f(self.k0), f(self.k1), freq2(G))
        return self._c[G]

    def otf(self, th, G):
        h0, h1, f2 = self._hat(G)
        a, s = th[:, 0].view(-1, 1, 1, 1), th[:, 1].view(-1, 1, 1, 1)
        return ((1 - a) * h0 + a * h1) * torch.exp(-2 * math.pi ** 2 * s ** 2 * f2)


def center_pad_odd(k, G):
    """Place an odd kernel so that its centre lands on index G//2."""
    out = torch.zeros(G, G)
    c, r = G // 2, k.shape[-1] // 2
    out[c - r:c + r + 1, c - r:c + r + 1] = k
    return out


class MeasuredFamily:
    """Measured lensless PSF; a = relative magnification (mask-sensor distance) + blur."""
    name = "measured"

    def __init__(self, psf):
        self.psf = torch.as_tensor(psf, dtype=torch.float32).to(torch.get_default_device())
        self.psf = self.psf / self.psf.sum()
        self._f = {}

    def otf(self, th, G):
        B = th.shape[0]
        z = 1 + ZOOM * th[:, 0]
        A = torch.zeros(B, 2, 3)
        A[:, 0, 0] = 1 / z
        A[:, 1, 1] = 1 / z
        N = self.psf.shape[-1]
        grid = F.affine_grid(A, (B, 1, N, N), align_corners=True)
        k = F.grid_sample(self.psf.expand(B, 1, N, N), grid, align_corners=True)
        k = k / k.sum((2, 3), keepdim=True)
        if G not in self._f:
            self._f[G] = freq2(G)
        k = torch.fft.ifftshift(center_pad(k, G), dim=(2, 3))
        return torch.fft.rfft2(k) * torch.exp(-2 * math.pi ** 2 * th[:, 1].view(-1, 1, 1, 1) ** 2 * self._f[G])


class Op:
    def __init__(self, P, N, geom):
        self.P, self.N, self.geom = P, N, geom
        self.G = {"circ": N, "crop": N + 2 * R, "wide": 2 * N}[geom]
        self.X = {"circ": N, "crop": N + 2 * R, "wide": N}[geom]
        self.s = (self.G, self.G)

    def H(self, v, conj=False):
        P = self.P.conj() if conj else self.P
        return torch.fft.irfft2(P * torch.fft.rfft2(v), s=self.s)

    def A(self, x):
        return center_crop(self.H(center_pad(x, self.G)), self.N)

    def At(self, r):
        return center_crop(self.H(center_pad(r, self.G), True), self.X)

    def pre(self, r, mu):
        """Preconditioned adjoint: regularised inverse applied to a sensor-domain signal."""
        Z = torch.fft.rfft2(center_pad(r, self.G))
        return center_crop(torch.fft.irfft2(self.P.conj() / (self.P.abs() ** 2 + mu) * Z, s=self.s), self.X)

    def wiener(self, y, mu):
        if self.geom == "crop":
            y = F.pad(y, (R,) * 4, mode="replicate")
            Z = torch.fft.rfft2(y)
            return torch.fft.irfft2(self.P.conj() / (self.P.abs() ** 2 + mu) * Z, s=self.s)
        return self.pre(y, mu)


def make_op(fam, th, N, geom, gain=None):
    G = {"circ": N, "crop": N + 2 * R, "wide": 2 * N}[geom]
    P = fam.otf(th, G)
    if gain is not None:
        P = P * gain.view(-1, 1, 1, 1)
    return Op(P, N, geom)


def nominal(B):
    return torch.tensor(THETA0).repeat(B, 1)


def sample_theta(rng, n, regime):
    sg = lambda v: 1 / (1 + np.exp(-v))
    sp = lambda v: .3 + np.log1p(np.exp(v))
    if regime == "none":
        return nominal(n), torch.ones(n)
    lo, hi, sl, sh, gg = {"mild": (-1.5, .5, -.6, .3, .06), "strong": (.5, 2.5, .2, 1.5, .15),
                          "train": (-4, 2.5, -1., 1.5, .15)}[regime]
    a, s, g = rng.uniform(lo, hi, n), rng.uniform(sl, sh, n), np.exp(rng.uniform(-gg, gg, n))
    return torch.tensor(np.stack([sg(a), sp(s)], 1), dtype=torch.float32), torch.tensor(g, dtype=torch.float32)
