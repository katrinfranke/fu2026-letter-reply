"""Ground-truth model neurons for the macaque null-model test: the Letter's Models A, B and C as populations on the
macaque V1 twin's input (93 x 93 px over 2.67 deg, z-scored with mean 124.54, std 70.28).

The response model, the noise calibration and Model C's facilitatory weights are the mouse version's
(``fu2026_letter_reply.mouse.ground_truth``); only the geometry and the sizes differ:

  filters   Gabors with an isotropic Gaussian envelope, sigma 0.15-0.25 deg (the Letter: 0.2 deg), 0.4-0.6 cycles per
            sigma (the Letter: 0.2 deg x 2.5 cyc/deg = 0.5), centres jittered by up to 6 px around the image centre,
            mean subtracted over the whole image as the Letter does, each scaled so its drive has SD 1 over the
            training images.
  A         ELU(drive) + 1.
  B         A divided by 1 + w * mean_j max(<g_j, x>, 0) over 10,000 Gabors of the population's sizes spread over the
            image; w set so the median natural-image modulation ratio (full field / the image in a 1-deg aperture on
            the neuron's centre, over its better-driving half of images) is 0.83, the value Fu et al. report for
            the macaque twin (Suppl. Fig. S8; Coen-Cagli et al. 2015).
  C         B with the drive multiplied by 1 + beta * s, s the pool activity weighted by orientation (orthogonal,
            kappa 2) and a ring at 3.5 sigma (width 1 sigma), as in the Letter's code.
"""
import numpy as np
import torch

from fu2026_letter_reply.common.stimuli import disk
from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.macaque import GEOMETRY, UNITS
from fu2026_letter_reply.mouse.ground_truth import (GroundTruth, NONLINEARITIES, facilitation_weights,  # noqa: F401
                                               gains_for_reliability, reliability_from_snr, scale_to_drive_sd)

H = W = 93
SIGMA_DEG = (0.15, 0.25)
CYCLES_PER_SIGMA = (0.4, 0.6)
JITTER_PX = 6.0
POOL_SIZE, POOL_SEED, TARGET_MR, APERTURE_DEG = 10_000, 2, 0.83, 1.0
SIGMA_PX = tuple(s / GEOMETRY.deg_per_px for s in SIGMA_DEG)


def population(n, seed=0):
    rng = np.random.default_rng(seed)
    return dict(x=(W - 1) / 2 + rng.uniform(-JITTER_PX, JITTER_PX, n), y=(H - 1) / 2 + rng.uniform(-JITTER_PX, JITTER_PX, n),
                theta=rng.uniform(0, np.pi, n), phase=rng.uniform(0, 2 * np.pi, n), sigma=rng.uniform(*SIGMA_PX, n),
                cycles_per_sigma=rng.uniform(*CYCLES_PER_SIGMA, n), k=np.full(n, np.inf))


def pool_population(n=POOL_SIZE, seed=POOL_SEED):
    rng = np.random.default_rng(seed)
    return dict(x=rng.uniform(0, W - 1, n), y=rng.uniform(0, H - 1, n), theta=rng.uniform(0, np.pi, n),
                phase=rng.uniform(0, 2 * np.pi, n), sigma=rng.uniform(*SIGMA_PX, n),
                cycles_per_sigma=rng.uniform(*CYCLES_PER_SIGMA, n), k=np.full(n, np.inf))


def filters(p):
    """(n, H, W) unit-norm, mean-subtracted Gabors."""
    yy, xx = np.mgrid[:H, :W].astype(float)
    n = len(p["x"])
    out = np.empty((n, H, W), dtype=np.float32)
    for i in range(n):
        X, Y = xx - p["x"][i], yy - p["y"][i]
        xr = X * np.cos(p["theta"][i]) + Y * np.sin(p["theta"][i])
        s = p["sigma"][i]
        f = np.exp(-(X ** 2 + Y ** 2) / (2 * s ** 2)) * np.cos(2 * np.pi * p["cycles_per_sigma"][i] / s * xr + p["phase"][i])
        f -= f.mean()
        out[i] = f / np.linalg.norm(f)
    return out


def aperture_modulation_ratio(model, images, centres, batch=256):
    """Per neuron: geometric mean over its better-driving half of ``images`` of response(full) / response(1-deg
    aperture on its own centre). images: (N, 1, H, W) tensor; centres: (n, 2) pixel (x, y)."""
    with torch.no_grad():
        full = torch.cat([model(images[i:i + batch]) for i in range(0, len(images), batch)]).cpu().numpy()
        out = np.empty(len(centres))
        for j, (cx, cy) in enumerate(centres):
            ap = torch.as_tensor(disk(GEOMETRY, *GEOMETRY.px_to_deg(cx, cy, px_origin=0.0), APERTURE_DEG / 2),
                                 dtype=torch.float32, device=images.device)
            ra = torch.cat([model(images[i:i + batch] * ap)[:, j] for i in range(0, len(images), batch)]).cpu().numpy()
            sel = ra >= np.median(ra)
            out[j] = np.exp(np.mean(np.log(np.maximum(full[sel, j], 1e-9) / np.maximum(ra[sel], 1e-9))))
    return out


def calibrate_pool_weight(f, pool, centres, images, target=TARGET_MR, n_check=100, seed=0):
    """Pool weight giving a median aperture modulation ratio of ``target`` (on ``n_check`` random neurons)."""
    sel = np.random.default_rng(seed).choice(len(f), min(n_check, len(f)), replace=False)

    def mr(w):
        m = GroundTruth(f[sel], "elu1", pool, w, 0.0).to(images.device)
        return float(np.median(aperture_modulation_ratio(m, images, centres[sel])))
    lo, hi = 0.0, 1.0
    while mr(hi) > target:
        hi *= 4
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mr(mid) > target else (lo, mid)
    return (lo + hi) / 2, mr((lo + hi) / 2)


class GroundTruthTwin(Twin):
    """The ground truth behind the shared twin interface, macaque geometry and Luca's pixel convention."""
    species = "macaque"
    geometry = GEOMETRY
    units = UNITS
    px_origin = 0.0

    def __init__(self, f, device="cuda", pool=None, w=0.0, fac=None, beta=0.0):
        self.device = device
        self.model = GroundTruth(f, "elu1", pool, w, 0.0, fac, beta).to(device).eval()

    @classmethod
    def from_npz(cls, z, device="cuda"):
        if "fac" in z.files:
            return cls(z["filters"], device, z["pool"], float(z["pool_w"]), z["fac"], float(z["fac_beta"]))
        if "pool" in z.files:
            return cls(z["filters"], device, z["pool"], float(z["pool_w"]))
        return cls(z["filters"], device)

    def responses(self, x, idx):
        return self.model(x)[:, list(idx)]
