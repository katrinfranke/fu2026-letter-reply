"""Stimulus sizes defined by contrast energy rather than by a z-score threshold.

Fu et al.'s mask (common.masks.image_mask) z-scores the whole image and keeps pixels above 1.5 SD. For an MEI that
holds 95-97% of its energy, but for an MEI + surround composite the MEI's strong pixels set the SD, so the weaker,
spatially spread surround falls below the threshold: the composite mask holds only 58% (macaque) to 83% (mouse) of the
surround's energy and understates its extent. ``energy_diameter`` depends only on where the energy is: the equal-area
diameter of the smallest set of pixels holding ``frac`` of the image's contrast energy (squared deviation from grey),
after smoothing the energy map with a ``sigma``-px Gaussian so that scattered single pixels do not count as area.
"""
import numpy as np
from scipy import ndimage

ENERGY_FRACTION = 0.95


def energy_region(img, frac=ENERGY_FRACTION, sigma=1.0, gray=0.0):
    """Boolean mask of the smallest set of pixels holding ``frac`` of the smoothed contrast energy."""
    e = ndimage.gaussian_filter((np.asarray(img, float) - gray) ** 2, sigma)
    flat = e.ravel()
    order = np.argsort(flat)[::-1]
    n = int(np.searchsorted(np.cumsum(flat[order]) / flat.sum(), frac)) + 1
    m = np.zeros(flat.shape, bool)
    m[order[:n]] = True
    return m.reshape(e.shape)


def energy_diameter(img, geometry, frac=ENERGY_FRACTION, sigma=1.0, gray=0.0):
    """Equal-area diameter (deg) of ``energy_region``."""
    return float(2 * np.sqrt(energy_region(img, frac, sigma, gray).sum() / np.pi) * geometry.deg_per_px)


HULL_FRACTION = 0.85  # macaque composite sizes: 0.90 took in faint surround structure


def energy_hull(img, mei_mask, frac=HULL_FRACTION, sigma=1.0, gray=0.0):
    """Closed, convex, soft region around an MEI + surround composite: ``energy_region`` at ``frac`` joined with the
    MEI mask, binary closing (2), the connected object that holds the MEI, convex hull, 1-px Gaussian blur (the same
    post-processing as Fu et al.'s masks, common.masks.image_mask). Returns the blurred mask (0-1); threshold at 0.5
    for sizes. Used for macaque composites, where Fu et al.'s z-score mask holds only ~60% of the surround's energy
    (the MEI's strong pixels set the SD). At 0.85 the hull reproduces Fu et al.'s mouse composite masks per neuron
    (median ratio 1.02 / 1.01, 450 neurons)."""
    from skimage import morphology
    mm = np.asarray(mei_mask) > 0.5
    m = ndimage.binary_closing(energy_region(img, frac, sigma, gray) | mm, iterations=2)
    lab = morphology.label(m, connectivity=2)
    keep = lab == np.bincount(lab[mm]).argmax()
    return ndimage.gaussian_filter(morphology.convex_hull_image(keep).astype(np.float32), 1)


def hull_diameter(img, mei_mask, geometry, frac=HULL_FRACTION, sigma=1.0, gray=0.0):
    """Equal-area diameter (deg) of ``energy_hull`` (0.5 level)."""
    return float(2 * np.sqrt((energy_hull(img, mei_mask, frac, sigma, gray) > 0.5).sum() / np.pi) * geometry.deg_per_px)


def srf_hull(img, seed, frac=HULL_FRACTION, sigma=1.0, gray=0.0, connected=True):
    """``energy_hull`` grown from the low-contrast summation field instead of the MEI mask: ``seed``
    (the sRF_low disk, joined with the MEI mask) plus the smallest set of pixels holding ``frac`` of the contrast energy
    *beyond* the seed (the MEI's energy, inside the seed, would otherwise take the whole fraction), binary closing (2), the
    connected object holding the seed (``connected=False``: every object), convex hull, 1-px Gaussian blur (0-1)."""
    from skimage import morphology
    sd = np.asarray(seed) > 0.5
    x = np.where(sd, gray, np.asarray(img, float))
    m = ndimage.binary_closing(energy_region(x, frac, sigma, gray) | sd, iterations=2)
    if connected:
        lab = morphology.label(m, connectivity=2)
        m = lab == np.bincount(lab[sd]).argmax()
    return ndimage.gaussian_filter(morphology.convex_hull_image(m).astype(np.float32), 1)
