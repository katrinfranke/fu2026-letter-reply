"""Receptive field: sparse-noise map and 2-D Gaussian fit (Luca's dot_stimulation and gauss fit).

The RF diameter is ``RF_DIAMETER_SD`` (3) standard deviations along the fitted Gaussian's major axis: the
1.5-SD border of Fu et al.'s Methods ("the largest distance between points on the border of the 2D Gaussian
at 1.5 standard deviations"), so sizes line up with the paper. The macaque literature has no single
convention: Cavanaugh et al. (2002, J Neurophysiol 88:2530) take 2 SD as the width of the RF centre's
Gaussian envelope, half-height widths (about 2.35 SD) are also common, and Luca's get_sizes.py uses 4 SD.
Fits store the SD (sigma_major_deg), so scripts/shared/rf_diameters.py can re-derive diameters.
"""
import numpy as np
import torch
from scipy.optimize import curve_fit

from fu2026_letter_reply.common.stimuli import all_dots, sparse_dots

RF_DIAMETER_SD = 3.0


def sparse_noise_maps(twin, idxs, dot_px=4, design="all", n_dots=200000, seed=0, batch=40, amplitude=None):
    """{idx: (H, W) map} as in Luca's dot_stimulation: one square dot per image, bright or dark, on the middle
    of the pixel range; map = sum over images of |dot| x (response - response to the background), so bright
    and dark dots are pooled.

    ``design="all"`` shows every position and polarity once (``stimuli.all_dots``): for a deterministic twin
    this is the expected value of Luca's random map, up to the scale n_dots / n_images, which the fit
    normalises away. ``design="random"`` draws ``n_dots`` dots as Luca does (``stimuli.sparse_dots``), for
    reproducing his published maps.

    ``amplitude`` (input units) is the dots' deviation from the background. The default, half the pixel range,
    takes them to white and black: Luca's published map and 100% Michelson contrast around the background.
    A smaller amplitude gives the map at that contrast (e.g. the MEI's).
    """
    g, u = twin.geometry, twin.units
    dots = all_dots(g, dot_px) if design == "all" else sparse_dots(g, n_dots, dot_px, seed=seed)
    background = u.mid
    a = (u.pixel_max - u.pixel_min) / 2 if amplitude is None else amplitude
    to_input = lambda v: background + a * v  # noqa: E731  (a = half range: Luca's rescale from [-1, 1])
    idxs = list(idxs)
    with torch.no_grad():
        base = twin.responses(torch.full((1, 1, g.height, g.width), background, device=twin.device), idxs)
        acc = torch.zeros(len(idxs), g.height, g.width, device=twin.device)
        for i in range(0, len(dots), batch):
            d = torch.as_tensor(dots[i:i + batch], dtype=torch.float32, device=twin.device)
            r = twin.responses(to_input(d)[:, None], idxs) - base
            acc += torch.einsum("bxy,bn->nxy", d.abs(), r)
    return {i: m for i, m in zip(idxs, acc.cpu().numpy())}


POOLINGS = ("abs", "signed", "on", "off")


def sparse_noise_responses(twin, idxs, dot_px=4, batch=40, amplitude=None):
    """{idx: (2, rows, cols)}: every dot's response minus the background response, bright dots (0) and dark
    dots (1), at each dot position (the dot's top-left pixel), for the exhaustive design (``stimuli.all_dots``).
    Same stimuli and ``amplitude`` as ``sparse_noise_maps``; ``pool_map`` turns them into maps."""
    g, u = twin.geometry, twin.units
    dots = all_dots(g, dot_px)
    rows, cols = g.height - dot_px + 1, g.width - dot_px + 1
    a = (u.pixel_max - u.pixel_min) / 2 if amplitude is None else amplitude
    idxs = list(idxs)
    with torch.no_grad():
        base = twin.responses(torch.full((1, 1, g.height, g.width), u.mid, device=twin.device), idxs)
        R = [(twin.responses((u.mid + a * torch.as_tensor(dots[i:i + batch], dtype=torch.float32,
                                                             device=twin.device))[:, None], idxs) - base).cpu()
             for i in range(0, len(dots), batch)]
    R = torch.cat(R).numpy().reshape(rows, cols, 2, len(idxs)).transpose(3, 2, 0, 1)  # all_dots: position-major
    return {i: R[k] for k, i in enumerate(idxs)}


def pool_map(responses, dot_px, pooling="abs"):
    """(H, W) map from one neuron's dot responses (2, rows, cols): the sum, over the dots covering each pixel, of
    |r| over both polarities ("abs": any change counts, sensitivity rather than selectivity), of r ("signed":
    Luca's map, = ``sparse_noise_maps``, where opposite responses to bright and dark dots cancel), or of r for
    the bright ("on") or dark ("off") dots only (Fu et al.'s in vivo maps)."""
    f = {"abs": np.abs(responses).sum(0), "signed": responses.sum(0), "on": responses[0], "off": responses[1]}[pooling]
    rows, cols = f.shape
    out = np.zeros((rows + dot_px - 1, cols + dot_px - 1))
    for dy in range(dot_px):
        for dx in range(dot_px):
            out[dy:dy + rows, dx:dx + cols] += f
    return out


def gaussian2D_with_correlation(xy, A, x0, y0, sigma_x, sigma_y, rho):
    x, y = xy
    a = 1.0 / (2 * (1 - rho**2))
    b = ((x - x0)**2) / (sigma_x**2)
    c = 2 * rho * (x - x0) * (y - y0) / (sigma_x * sigma_y)
    d = ((y - y0)**2) / (sigma_y**2)
    return A * np.exp(-a * (b - c + d))


def max_sigma(s1, s2, r):
    """SD along the major axis of a correlated 2-D Gaussian (Luca's get_sizes.py)."""
    root = (s1**2 - s2**2)**2 + 4 * (r**2) * (s1**2) * (s2**2)
    return np.sqrt(0.5 * (s1**2 + s2**2 + np.sqrt(root)))


def fit_rf(dot_map, geometry, sigma0_px=10.0):
    """Fit the map (Luca's perform_grating_exps.py: normalise, clip at 0, fit).

    Returns the centre (pixel coordinates), the fit error (MSE against the normalised map; Fu et al. keep
    < 0.2), the major-axis SD and the RF diameter (deg), and the Gaussian's SDs (px) and correlation, for
    drawing its outline. A failed fit gives the image centre and an infinite error.
    """
    H, W = geometry.height, geometry.width
    img = dot_map / dot_map.std()
    data = np.clip(img, a_min=0, a_max=None)
    data = data / data.std()
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    try:
        params, _ = curve_fit(gaussian2D_with_correlation, (x.ravel(), y.ravel()), data.ravel(),
                              p0=[5, W / 2, H / 2, sigma0_px, sigma0_px, 0])
    except Exception:
        return dict(x=W // 2 * 1.0, y=H // 2 * 1.0, fit_err=float("inf"), sigma_major_deg=None, diameter_deg=None,
                    sigma_x_px=None, sigma_y_px=None, rho=None)
    A, x0, y0, sx, sy, rho = params
    fitted = gaussian2D_with_correlation((x.ravel(), y.ravel()), *params).reshape(H, W)
    ms = float(max_sigma(sx, sy, rho) * geometry.deg_per_px)
    return dict(x=float(x0), y=float(y0), fit_err=float(np.mean((fitted - img) ** 2)), sigma_major_deg=ms,
                diameter_deg=RF_DIAMETER_SD * ms, sigma_x_px=float(abs(sx)), sigma_y_px=float(abs(sy)),
                rho=float(rho * np.sign(sx * sy)))  # the fit may return negative SDs; the Gaussian only sees sx * sy
