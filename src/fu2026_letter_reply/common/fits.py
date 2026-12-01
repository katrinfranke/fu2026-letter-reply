"""Standard size-tuning models fitted to a size-tuning curve, and the summation field read off them.

x = disk radius in deg; erf integrates a Gaussian over [-x, x]:
  DoG  difference of integrated Gaussians (Sceniak et al. 1999):
       R = R0 + Ke*erf(x/a) - Ki*erf(x/b),                 b >= a
  RoG  ratio of Gaussians (Cavanaugh, Bair & Movshon 2002):
       R = R0 + Kc*erf(x/wc)^2 / (1 + Ks*erf(x/ws)^2),     ws >= wc

Only disks up to ``max_radius`` (the image's ``max_disk_radius_deg``: larger disks are clipped by the
border) are fitted. Read-outs (diameters, deg):
  gsf     peak of the fitted curve (the Letter's "size at which the response is maximal"); if it does not
          peak inside the range, the first size reaching 95% of the fitted maximum (peak_in_range=False)
  gsf95   first size where the fitted, baseline-subtracted curve reaches 95% of its maximum (Fu et al.'s
          criterion, on the fit instead of the grid; Cavanaugh et al. 2002, Nurminen et al. 2018)
  center  diameter holding 95% of the fitted excitatory centre; poorly constrained, not reported
  r2      variance explained over the fitted range
Fit starts and bounds are relative to ``max_radius`` (the macaque values at its 1.335-deg radius).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf, erfinv

MACAQUE_MAX_RADIUS = 2.67 / 2


def dog(p, x):
    r0, ke, a, ki, db = p
    return r0 + ke * erf(x / a) - ki * erf(x / (a + db))


def rog(p, x):
    r0, kc, wc, ks, dw = p
    return r0 + kc * erf(x / wc) ** 2 / (1 + ks * erf(x / (wc + dw)) ** 2)


MODELS = {"dog": dog, "rog": rog}
CENTER95 = {"dog": erfinv(0.95), "rog": erfinv(np.sqrt(0.95))}  # centre-term 95% radius / width


def fit(model, x, y, max_radius=MACAQUE_MAX_RADIUS):
    """Bounded least squares from a small grid of starts; returns the best (params, r2)."""
    f = MODELS[model]
    s = max_radius / MACAQUE_MAX_RADIUS  # widths scale with the image
    span = max(y.max() - y[0], 1e-6)
    lo = [y.min() - span, 0, 0.01 * s, 0, 0]
    hi = [y.max() + span, 20 * span, 3 * s, 50 if model == "rog" else 20 * span, 10 * s]
    best = None
    for w in (0.1 * s, 0.2 * s, 0.4 * s):
        for ratio in (0.5, 2, 5):
            p0 = [y[0], 1.5 * span, w, 1.0 if model == "rog" else 0.5 * span, ratio * w]
            sol = least_squares(lambda p: f(p, x) - y, np.clip(p0, lo, hi), bounds=(lo, hi))
            if best is None or sol.cost < best.cost:
                best = sol
    return best.x, float(1 - 2 * best.cost / np.sum((y - y.mean()) ** 2))


def read_off(model, p, max_radius=MACAQUE_MAX_RADIUS):
    fine = np.linspace(0, max_radius, 2001)
    curve = MODELS[model](p, fine)
    c = curve - curve[0]
    r95 = fine[int(np.argmax(c >= 0.95 * c.max()))]
    i = int(np.argmax(curve))
    peak_in_range = i < len(fine) - 1 - 20  # peak at least 1% of the range inside it
    gsf_r = fine[i] if peak_in_range else r95
    return dict(gsf=float(2 * gsf_r), gsf95=float(2 * r95), center=float(2 * CENTER95[model] * p[2]),
                peak_in_range=bool(peak_in_range))


def fit_curve(radii_deg, curve, max_radius=MACAQUE_MAX_RADIUS):
    """Both models fitted to one curve; {model: params, r2, read-outs}."""
    x = np.asarray(radii_deg, float)
    keep = x <= max_radius + 1e-9
    out = {}
    for model in MODELS:
        p, r2 = fit(model, x[keep], np.asarray(curve)[keep], max_radius)
        out[model] = dict(params=p.tolist(), r2=r2, **read_off(model, p, max_radius))
    return out


def best(fits):
    """The better of the two fits (by R^2) for one neuron and contrast."""
    return fits["dog"] if fits["dog"]["r2"] >= fits["rog"]["r2"] else fits["rog"]
