"""Preferred grating, size-tuning curves and their raw read-outs, for any twin.

Stimuli follow Luca's ``find_preferred_grating_parameters`` and ``size_tuning_all_phases``: a sine grating
of amplitude ``amplitude`` (input units) around grey, either full field or inside a window, and for size
tuning inside hard disks centred on the RF, the response taken as the best of all phases. Everything is in
degrees (``fu2026_letter_reply.common.stimuli``); the macaque twin passes Luca's grids converted to degrees and
his pixel-to-degree convention, so its curves are his (``tests/macaque/test_against_luca.py``).

``read_out`` is Luca's ``assert_size_tuning`` (monotonic rise to the peak, first radius above 95% of the
baseline-subtracted peak, peak radius, suppression index), ported so the mouse needs no imagen.
"""
import numpy as np

from fu2026_letter_reply.common.stimuli import disk, gratings

# The contrast set for both species: Michelson contrasts of the macaque amplitudes 0.2 (the published
# size-tuning contrast), 0.5, 1.0 and 1.7876 (black) at Luca's pixel range.
MICHELSON = {"11": 0.2 / 1.7876, "28": 0.5 / 1.7876, "56": 1.0 / 1.7876, "100": 1.0}
PHASES_36 = np.linspace(0, 2 * np.pi, 37)[:-1]  # Luca's phases


def preferred_grating(twin, idxs, oris, sfs_cpd, phases, amplitude, windows=None, batch=512, keep_responses=False):
    """{idx: dict(ori, sf_cpd, phase, response)}: the best grating on the (ori, sf, phase) grid.
    ``keep_responses`` adds "responses": the neuron's response to every grid point, (n_ori, n_sf, n_phase).

    ``windows``: None for full-field gratings (Luca), or {idx: (H, W) window} to show each neuron its
    gratings only inside its window (e.g. a disk the size of its RF). Neurons with identical windows share
    one pass. Ties go to the first grid point, as in Luca's loop (ori, then sf, then phase; strict
    improvement).
    """
    g = gratings(twin.geometry, oris, sfs_cpd, phases)
    shape = g.shape[:3]
    flat = (amplitude * g).reshape(-1, twin.geometry.height, twin.geometry.width) + twin.units.gray
    idxs = list(idxs)
    if windows is None:
        groups = [(None, idxs)]
    else:
        by_window = {}
        for i in idxs:
            w = np.asarray(windows[i], dtype=float)
            by_window.setdefault(w.tobytes(), (w, []))[1].append(i)
        groups = list(by_window.values())
    best, resp, full = {}, {}, {}
    for w, group in groups:
        x = flat if w is None else (flat - twin.units.gray) * w + twin.units.gray
        R = twin.respond(x, group, batch=batch)  # (n_stim, len(group))
        for k, i in enumerate(group):
            best[i] = int(np.argmax(R[:, k]))
            resp[i] = float(R[best[i], k])
            if keep_responses:
                full[i] = R[:, k].reshape(shape)
    out = {}
    for i in idxs:
        a, b, c = np.unravel_index(best[i], shape)
        out[i] = dict(ori=float(oris[a]), sf_cpd=float(sfs_cpd[b]), phase=float(phases[c]), response=resp[i])
        if keep_responses:
            out[i]["responses"] = full[i]
    return out


def size_tuning_curves(twin, idx, x_px, y_px, ori, sf_cpd, amplitude, radii_deg, phases, batch=512):
    """Responses of neuron ``idx`` to every (radius, phase), shape (len(radii), len(phases)): the grating
    inside a disk of each radius centred on (x_px, y_px), grey outside."""
    geo = twin.geometry
    x0, y0 = geo.px_to_deg(x_px, y_px, px_origin=twin.px_origin)
    g = gratings(geo, [ori], [sf_cpd], phases)[0, 0]                     # (P, H, W)
    d = np.stack([disk(geo, x0, y0, r) for r in radii_deg])              # (R, H, W)
    x = twin.units.gray + amplitude * d[:, None] * g[None]               # (R, P, H, W)
    return twin.respond(x.reshape(-1, geo.height, geo.width), [idx], batch=batch)[:, 0].reshape(len(radii_deg), len(phases))


def read_out(radii, curve):
    """Luca's assert_size_tuning: (monotonic, r95, r_peak, suppression_index); r95 on the grid."""
    radii, c = np.asarray(radii), np.asarray(curve) - curve[0]
    assert radii[0] == 0
    i95 = int(np.argmax(c > 0.95 * c.max()))
    ipk = int(np.argmax(c))
    monotonic = bool(np.all(np.diff(c[:ipk + 1]) >= 0))
    if c.max() <= 0:  # no response above the grey baseline at any size (Luca's code would fail here)
        return False, float(radii[0]), float(radii[0]), None
    si = float(1 - (c[-1] - c[0]) / (c.max() - c[0])) if monotonic else None
    return monotonic, float(radii[i95]), float(radii[ipk]), si


def r95_interp(radii, curve):
    """Radius where the baseline-subtracted curve first exceeds 95% of its max, linearly interpolated
    between grid points (``read_out`` returns the grid point)."""
    radii, c = np.asarray(radii), np.asarray(curve) - curve[0]
    i = int(np.argmax(c > 0.95 * c.max()))
    if i == 0:
        return float(radii[0])
    f = (0.95 * c.max() - c[i - 1]) / (c[i] - c[i - 1])
    return float(radii[i - 1] + f * (radii[i] - radii[i - 1]))



HYBRID_SI = 0.2  # a neuron counts as surround-suppressed when its 100% curve falls by at least this share


def suppression_index(radii_deg, curve, max_radius_deg):
    """SI = 1 - (R_largest - R_0) / (R_max - R_0) on the grid curve, over disks the image does not clip
    (radius <= ``max_radius_deg``). NaN when no size raises the response above the smallest disk."""
    radii, c = np.asarray(radii_deg, float), np.asarray(curve, float)
    keep = radii <= max_radius_deg + 1e-9
    c = (c - c[0])[keep]
    return float(1 - c[-1] / c.max()) if c.max() > 0 else float("nan")


def hybrid_rule(si100, fit95, fitpeak, threshold=HYBRID_SI):
    """The summation-field diameter under the hybrid rule: the fitted peak where the 100% size-tuning curve
    shows clear surround suppression (SI >= threshold), the 95% point otherwise (the classical convention for
    neurons without a peak). Returns (diameter, "peak" | "gsf95")."""
    suppressed = si100 is not None and np.isfinite(si100) and si100 >= threshold
    return (fitpeak, "peak") if suppressed else (fit95, "gsf95")


SLOPE_RATE = 0.001   # 0.1% of the response range per degree of diameter (0.2%/deg matched
SLOPE_SIGMA = 1.0    # the 3-sigma size of the Letter's Gaussian Model A, 0.1 is the conservative choice); smoothing, grid steps
SLOPE_STEP = 0.05    # deg: resolution of the read-out
# Per species: the macaque rate is the one at which the macaque simulated Model A / B neurons
# reach the same field in units of their Gabor sigma as the mouse ones at 0.1%/deg (3.3 / 3.0 sigma;
# scripts/shared/slope_rate_calibration.py, results/slope_rate_calibration.json); the read-out step scales with the
# size-tuning grid (mouse radii 0-35 deg, macaque 0-2.27 deg, both 41 points).
SLOPE_RATES = {"mouse": SLOPE_RATE, "macaque": 0.05}
SLOPE_STEPS = {"mouse": SLOPE_STEP, "macaque": SLOPE_STEP * (2 * 2.67 / 2.35) / 35}


def slope_kwargs(species):
    """rate and step of the slope rule for a species (keyword arguments of slope_field)."""
    return dict(rate=SLOPE_RATES[species], step=SLOPE_STEPS[species])


def slope_field(radii_deg, curve, max_radius_deg, rate=SLOPE_RATE, sigma=SLOPE_SIGMA, step=SLOPE_STEP):
    """The summation field of the reply (main text): on the measured size-tuning curve (no
    parametric fit) over the unclipped disks, smoothed with a Gaussian of ``sigma`` grid steps, normalised to
    (R - R(smallest disk)) / (max R - R(smallest disk)) and interpolated with a shape-preserving cubic (PCHIP), the
    first disk diameter after the steepest rise at which the slope falls below ``rate`` of the range per degree
    (0.1%/deg: enlarging the disk by 10 deg at the current rate would add < 1% of the response). Peaked curves give
    a field just before the peak, plateauing ones where the rise ends.

    Returns dict(diameter, reached, two_hump): reached is False when the slope never falls below the threshold (the
    diameter is then the largest disk); two_hump flags curves with an earlier local maximum followed by a dip of
    >= 10% of the range before the global maximum (the rule then reads the first hump). NaN diameter when the curve
    never rises above the smallest disk. ``step``: interpolation grid of the diameter (deg); scale it with the field
    size (the default suits mouse fields of ~25 deg)."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    radii, y = np.asarray(radii_deg, float), np.asarray(curve, float)
    keep = radii <= max_radius_deg + 1e-9
    radii, y = radii[keep], y[keep]
    if sigma > 0:
        y = gaussian_filter1d(y, sigma, mode="nearest")
    if not y.max() > y[0]:
        return dict(diameter=float("nan"), reached=False, two_hump=False)
    c = (y - y[0]) / (y.max() - y[0])
    D = 2 * radii
    Df = np.arange(0, D[-1] + 1e-9, step)
    cf = PchipInterpolator(D, c)(Df)
    s = np.gradient(cf, Df)
    i0 = int(np.argmax(s))
    below = np.where(s[i0:] < rate)[0]
    g = int(np.argmax(c))
    dip = max([c[i] - c[i:g].min() for i in range(1, g) if c[i] >= c[i - 1] and c[i] >= c[i + 1]], default=0.0)
    if len(below):
        return dict(diameter=float(Df[i0 + below[0]]), reached=True, two_hump=bool(dip >= 0.10))
    return dict(diameter=float(Df[-1]), reached=False, two_hump=bool(dip >= 0.10))
