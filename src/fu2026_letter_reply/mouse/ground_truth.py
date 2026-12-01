"""Ground-truth model neurons for the null-model test of the MEI and surround pipeline, on the mouse model input.

The test asks whether Fu et al.'s two-step procedure (MEI and mask, then the surround optimised with the MEI fixed)
run on a twin fitted to noisy responses produces surround facilitation that the neuron itself does not have.
Each ground-truth neuron is an LN Gabor without any surround mechanism, r(x) = N(<f, x>), on the 36 x 64 z-scored
model input (1.94 deg per pixel), with one of two static output nonlinearities N (``NONLINEARITIES``):

  elu1        ELU(d) + 1, the Letter's Model A: linear above zero drive, with a baseline; dense responses.
  halfsquare  max(d, 0)^2, half-squaring (Heeger 1992; Priebe & Ferster 2008): sparse and expansive. A scale on the
              drive only rescales the rate, which the noise gain absorbs, so it has no free parameter.

Two families of filters:

  gauss   Gabor with an isotropic Gaussian envelope (Model A). Mean subtracted over the whole image, as the Letter
          does; its weights are non-zero everywhere.
  finite  the same Gabor with the envelope set to zero beyond R = k sigma, k in ``FINITE_K``: a receptive field with
          a hard boundary. Mean subtracted inside the support only, so every weight outside R is exactly zero.

Normalization (the Letter's Model B, ``normalization=True``): the response is divided by
1 + w * mean_j max(<g_j, x> - d0, 0) over a pool of ``POOL_SIZE`` Gabors g_j spread uniformly over the whole image,
with the population's sizes and spatial frequencies and random orientation and phase, each scaled like the filters
(drive SD 1 over the training images); d0 = 0, as Fu et al.'s normalization model. The weight w is calibrated so the
ground truth's surround suppression for natural images matches Fu et al.'s in vivo mouse value: geometric-mean
modulation ratio (response to the full-field image / response to its 48-deg aperture version, over each neuron's
better-driving half of the repeated test images) of ``TARGET_MR`` (Suppl. Fig. S1a).

Genuine facilitation (the Letter's Model C, on top of Model B): the drive is multiplied by 1 + beta * s, with
s = sum_j v_j max(<g_j, x> - d0, 0) / sum_j v_j over the same pool, v_j = orientation weight (von Mises, kappa 2,
orthogonal to the neuron) x ring weight (Gaussian of width 1 sigma around a ring at 3.5 sigma from the neuron's
centre), as in the Letter's code. beta is calibrated (analysis/5_null_models/null_calibrate_c.py) so the ground truth's own
facilitation beyond its summation field has a chosen size.

Per neuron: centre (pixel coordinates, jittered around the image centre), orientation, phase, sigma (px), sigma x SF
(cycles per sigma; the Letter's 0.2 deg x 2.5 cyc/deg = 0.5) and k. Each filter is scaled so the SD of its drive over
the training images is ``DRIVE_SD``.

Noise. Responses are Poisson with mean g * r(x). Each neuron's gain g is set so that its reliability on the repeated
test images (Fu et al.'s leave-one-out measure, ``common.metrics.loo_reliability``) equals a target drawn from the
real neurons of the scan. With signal variance S = g^2 var(r) and noise variance N = g mean(r) over the test images,
a single trial against the mean of the m other repeats correlates as S / sqrt((S + N)(S + N / m)), which fixes g.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import brentq

from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.mouse import GEOMETRY

FAMILIES = ("gauss", "finite")
FINITE_K = (1.5, 2.0, 2.5)
SIGMA_PX = (3.0, 5.0)          # 5.8 to 9.7 deg: masks near the real mouse MEIs (about 26-28 deg equal-area)
CYCLES_PER_SIGMA = (0.4, 0.6)  # the Letter's Model A: 0.5
JITTER_PX = (4.0, 3.0)         # centre jitter (x, y) around the image centre
DRIVE_SD = 1.0
POOL_SIZE, POOL_SEED, TARGET_MR = 10_000, 2, 0.84
FAC_KAPPA, FAC_RING_SIGMA, FAC_WIDTH_SIGMA = 2.0, 3.5, 1.0
NONLINEARITIES = {"elu1": lambda d: F.elu(d) + 1, "halfsquare": lambda d: F.relu(d) ** 2}


def population(family, n, seed=0):
    """Parameters of ``n`` ground-truth neurons of one family (dict of arrays)."""
    if family not in FAMILIES:
        raise ValueError(family)
    rng = np.random.default_rng(seed)
    H, W = GEOMETRY.height, GEOMETRY.width
    p = dict(
        x=(W - 1) / 2 + rng.uniform(-JITTER_PX[0], JITTER_PX[0], n),
        y=(H - 1) / 2 + rng.uniform(-JITTER_PX[1], JITTER_PX[1], n),
        theta=rng.uniform(0, np.pi, n),
        phase=rng.uniform(0, 2 * np.pi, n),
        sigma=rng.uniform(*SIGMA_PX, n),
        cycles_per_sigma=rng.uniform(*CYCLES_PER_SIGMA, n),
    )
    p["k"] = (np.full(n, np.inf) if family == "gauss"
              else np.asarray(FINITE_K)[rng.integers(0, len(FINITE_K), n)])
    return p


def pool_population(n=POOL_SIZE, seed=POOL_SEED):
    """Normalization pool: Gabors of the population's sizes and SFs, uniformly placed over the image."""
    rng = np.random.default_rng(seed)
    H, W = GEOMETRY.height, GEOMETRY.width
    return dict(x=rng.uniform(0, W - 1, n), y=rng.uniform(0, H - 1, n), theta=rng.uniform(0, np.pi, n),
                phase=rng.uniform(0, 2 * np.pi, n), sigma=rng.uniform(*SIGMA_PX, n),
                cycles_per_sigma=rng.uniform(*CYCLES_PER_SIGMA, n), k=np.full(n, np.inf))


# Facilitatory ring orientation profiles: "ortho" = the Letter's Model C (von Mises on the doubled angle, kappa 2,
# centred orthogonal to the neuron); "measured" = Model C': centred on the neuron's own orientation
# with kappa 0.215, which gives ring-weight shares iso / oblique / orthogonal (22.5-deg bins) of 0.30 / 0.50 / 0.20,
# matching the median orientation content of Fu et al.'s optimized facilitatory surrounds (0.30 / 0.45 / 0.21, 1,350
# neurons, orientation_content.json); a flat profile gives 0.25 / 0.50 / 0.25.
FAC_PROFILES = {"ortho": (np.pi / 2, FAC_KAPPA), "measured": (0.0, 0.215)}


# Model C'': the ring is split into FAC_PATCHES sectors of polar angle; each sector pools one
# orientation only (relative to the neuron, kappa FAC_PATCH_KAPPA on the doubled angle), drawn per neuron from the
# measured orientation shares (iso 0.30, oblique 0.45 split +-45 deg, orthogonal 0.21): orientation mixing happens
# across locations, not within one.
FAC_PATCHES, FAC_PATCH_KAPPA = 8, 4.0
FAC_PATCH_ORIS = (0.0, np.pi / 4, -np.pi / 4, np.pi / 2)
FAC_PATCH_PROBS = np.array([0.30, 0.225, 0.225, 0.21]) / 0.96


def facilitation_weights_patches(p, pool_p, seed=0):
    """(n, pool) Model C'' weights, rows summing to 1: ring at 3.5 sigma x the sector's own orientation."""
    rng = np.random.default_rng(seed)
    n = len(p["theta"])
    offs = np.asarray(FAC_PATCH_ORIS)[rng.choice(len(FAC_PATCH_ORIS), size=(n, FAC_PATCHES), p=FAC_PATCH_PROBS)]
    dx, dy = pool_p["x"][None] - p["x"][:, None], pool_p["y"][None] - p["y"][:, None]
    sector = (np.floor((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * FAC_PATCHES).astype(int)) % FAC_PATCHES  # (n, pool)
    pref = p["theta"][:, None] + np.take_along_axis(offs, sector, 1)
    ori = np.exp(FAC_PATCH_KAPPA * (np.cos(2 * (pool_p["theta"][None] - pref)) - 1))
    s = p["sigma"][:, None]
    ring = np.exp(-((np.hypot(dx, dy) - FAC_RING_SIGMA * s) ** 2) / (2 * (FAC_WIDTH_SIGMA * s) ** 2))
    v = ori * ring
    return (v / v.sum(1, keepdims=True)).astype(np.float32)


def facilitation_weights(p, pool_p, profile="ortho"):
    """(n, pool) Model C weights, each row summing to 1: on a ring at 3.5 sigma, with the orientation profile
    ``profile`` (FAC_PROFILES; default the Letter's orthogonal ring; "patches" = Model C'')."""
    if profile == "patches":
        return facilitation_weights_patches(p, pool_p)
    centre, kappa = FAC_PROFILES[profile]
    dth = pool_p["theta"][None] - (p["theta"][:, None] + centre)
    ori = np.exp(kappa * (np.cos(2 * dth) - 1))
    d = np.hypot(pool_p["x"][None] - p["x"][:, None], pool_p["y"][None] - p["y"][:, None])
    s = p["sigma"][:, None]
    ring = np.exp(-((d - FAC_RING_SIGMA * s) ** 2) / (2 * (FAC_WIDTH_SIGMA * s) ** 2))
    v = ori * ring
    return (v / v.sum(1, keepdims=True)).astype(np.float32)


def filters(p):
    """(n, H, W) unit-norm filters and (n, H, W) boolean supports for parameters ``p``."""
    H, W = GEOMETRY.height, GEOMETRY.width
    yy, xx = np.mgrid[:H, :W].astype(float)
    n = len(p["x"])
    out, support = np.empty((n, H, W)), np.empty((n, H, W), dtype=bool)
    for i in range(n):
        X, Y = xx - p["x"][i], yy - p["y"][i]
        xr = X * np.cos(p["theta"][i]) + Y * np.sin(p["theta"][i])
        r = np.hypot(X, Y)
        s = p["sigma"][i]
        f = np.exp(-r ** 2 / (2 * s ** 2)) * np.cos(2 * np.pi * p["cycles_per_sigma"][i] / s * xr + p["phase"][i])
        sup = r <= p["k"][i] * s  # everything for k = inf
        f = np.where(sup, f, 0.0)
        f[sup] -= f[sup].mean()  # the Letter: mean over the whole image; finite: over the support only
        out[i], support[i] = f / np.linalg.norm(f), sup
    return out, support


class GroundTruth(torch.nn.Module):
    """(B, 1, H, W) -> (B, n): N(<f, x>) for every neuron, divided by 1 + w * mean pool activity if ``pool`` is given."""

    def __init__(self, f, nonlinearity="elu1", pool=None, w=0.0, d0=0.0, fac=None, beta=0.0):
        super().__init__()
        self.nonlinearity, self.w, self.d0, self.beta = nonlinearity, float(w), float(d0), float(beta)
        self.register_buffer("fac", None if fac is None else torch.as_tensor(np.asarray(fac), dtype=torch.float32))
        self.register_buffer("f", torch.as_tensor(np.asarray(f), dtype=torch.float32).reshape(len(f), -1))
        self.register_buffer("pool", None if pool is None else torch.as_tensor(np.asarray(pool), dtype=torch.float32).reshape(len(pool), -1))

    def drive(self, x):
        return x.reshape(len(x), -1) @ self.f.T

    def pool_signal(self, x):
        return F.relu(x.reshape(len(x), -1) @ self.pool.T - self.d0).mean(1)

    def forward(self, x):
        d = self.drive(x)
        if self.pool is None:
            return NONLINEARITIES[self.nonlinearity](d)
        p = F.relu(x.reshape(len(x), -1) @ self.pool.T - self.d0)          # (B, pool)
        if self.fac is not None:
            d = d * (1 + self.beta * (p @ self.fac.T))                      # (B, n)
        return NONLINEARITIES[self.nonlinearity](d) / (1 + self.w * p.mean(1))[:, None]


def scale_to_drive_sd(f, images, sd=DRIVE_SD, batch=2048):
    """Rescale filters so their drive over ``images`` (T, 1, H, W) has SD ``sd``."""
    gt = GroundTruth(f).to(images.device)
    with torch.no_grad():
        d = torch.cat([gt.drive(images[i:i + batch]) for i in range(0, len(images), batch)])
    return f * (sd / d.std(0).cpu().numpy())[:, None, None]


def modulation_ratio(model, full, aperture, batch=512):
    """Per neuron: geometric mean over its better-driving half of images of response(full) / response(aperture)."""
    with torch.no_grad():
        rf = torch.cat([model(full[i:i + batch]) for i in range(0, len(full), batch)]).cpu().numpy()
        ra = torch.cat([model(aperture[i:i + batch]) for i in range(0, len(aperture), batch)]).cpu().numpy()
    out = np.empty(rf.shape[1])
    for j in range(rf.shape[1]):
        sel = ra[:, j] >= np.median(ra[:, j])
        out[j] = np.exp(np.mean(np.log(np.maximum(rf[sel, j], 1e-9) / np.maximum(ra[sel, j], 1e-9))))
    return out


def calibrate_pool_weight(f, pool, full, aperture, nonlinearity="elu1", d0=0.0, target=TARGET_MR):
    """Pool weight w giving a population-median modulation ratio of ``target``."""
    def mr(w):
        m = GroundTruth(f, nonlinearity, pool, w, d0).to(full.device)
        return float(np.median(modulation_ratio(m, full, aperture)))
    lo, hi = 0.0, 1.0
    while mr(hi) > target:
        hi *= 4
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mr(mid) > target else (lo, mid)
    return (lo + hi) / 2, mr((lo + hi) / 2)


def reliability_from_snr(a, m):
    """Single trial vs the mean of ``m`` other repeats, at signal-to-noise variance ratio ``a``."""
    return a / np.sqrt((a + 1) * (a + 1 / m))


def gains_for_reliability(rates_test, hashes_test, targets):
    """Poisson gain per neuron so its leave-one-out test reliability is ``targets`` (rates: test trials x neurons)."""
    uniq, inv, counts = np.unique(hashes_test, return_inverse=True, return_counts=True)
    m = float(np.median(counts)) - 1
    per_image = np.stack([rates_test[inv == j].mean(0) for j in range(len(uniq))])
    mean, var = per_image.mean(0), per_image.var(0)
    gains = np.empty(len(targets))
    for i, t in enumerate(targets):
        a = brentq(lambda a: reliability_from_snr(a, m) - t, 1e-8, 1e8)
        gains[i] = a * mean[i] / var[i]
    return gains


class GroundTruthTwin(Twin):
    """The ground truth behind the shared twin interface, so the same protocol functions run on it."""
    species = "mouse"
    geometry = GEOMETRY
    px_origin = 0.5

    def __init__(self, f, units, device="cuda", nonlinearity="elu1", pool=None, w=0.0, d0=0.0, fac=None, beta=0.0):
        self.device, self.units = device, units
        self.model = GroundTruth(f, nonlinearity, pool, w, d0, fac, beta).to(device).eval()

    @classmethod
    def from_npz(cls, z, units, device="cuda"):
        """The ground truth saved by scripts/mouse/null_train.py (ground_truth.npz)."""
        nl = str(z["nonlinearity"]) if "nonlinearity" in z.files else "elu1"
        if "fac" in z.files:
            return cls(z["filters"], units, device, nl, z["pool"], float(z["pool_w"]), float(z["pool_d0"]), z["fac"], float(z["fac_beta"]))
        if "pool" in z.files:
            return cls(z["filters"], units, device, nl, z["pool"], float(z["pool_w"]), float(z["pool_d0"]))
        return cls(z["filters"], units, device, nl)

    def responses(self, x, idx):
        return self.model(x)[:, list(idx)]
