import glob, os
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity
D = os.environ.get("DRIFTCAL_DATA", "data")


def gray(p):
    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.


def bsds(split):
    f = lambda s: sorted(glob.glob(f"{D}/bsds/BSDS500/data/images/{s}/*.jpg"))
    return {"train": f("train") + f("val")[:80], "val": f("val")[80:], "test": f("test")}[split]


def ccrop(a, S):
    h, w = a.shape
    return a[(h - S) // 2:(h - S) // 2 + S, (w - S) // 2:(w - S) // 2 + S]


def load(files, S):
    return torch.from_numpy(np.stack([ccrop(gray(p), S) for p in files]))[:, None]


def align(xh, x):
    c = (xh * x).sum((-2, -1), keepdims=True) / (xh ** 2).sum((-2, -1), keepdims=True)
    return c * xh


def metrics(xh, x, gain=None):
    """Per-image gain-invariant PSNR/SSIM and (if gain given) raw PSNR."""
    xh, x = xh.squeeze(1).numpy().astype(np.float64), x.squeeze(1).numpy().astype(np.float64)
    al = np.clip(align(xh, x), 0, 1)
    ps = lambda a: 10 * np.log10(1 / ((a - x) ** 2).mean((1, 2)))
    ss = np.array([structural_similarity(a, b, data_range=1., gaussian_weights=True, sigma=1.5,
                                         use_sample_covariance=False) for a, b in zip(al, x)])
    return ps(al), ss, ps(np.clip(xh, 0, 1))
