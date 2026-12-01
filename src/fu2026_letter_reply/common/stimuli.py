"""Gratings, disks, annuli and sparse dots, specified in degrees, for any ``Geometry``.

The conventions are imagen's, so the macaque stimuli are Luca's exactly (``tests/test_stimuli.py``):

- coordinates are pixel centres in degrees from the image centre, y up;
- a grating of orientation ``ori`` (rad) is sin(2 pi sf y' + phase) with y' = cos(ori) y - sin(ori) x,
  so ``ori = 0`` gives horizontal stripes; its phase is referenced to the image centre;
- a disk of radius r is 1 where the distance from its centre is <= r (no smoothing), else 0.

Luca's code works on a 2.35-unit canvas for a 2.67-deg image; in degrees his radii are r * 2.67/2.35 and
his spatial frequencies f / (2.67/2.35) cycles/deg, and the sampled stimuli are the same.
"""
import numpy as np


def grating(geometry, ori, sf_cpd, phase=0.0):
    """(height, width) sine grating in [-1, 1]."""
    x, y = geometry.pixel_centres_deg
    yr = np.cos(ori) * y - np.sin(ori) * x
    return np.sin(2 * np.pi * sf_cpd * yr + phase)


def gratings(geometry, oris, sfs_cpd, phases):
    """(len(oris), len(sfs), len(phases), height, width) sine gratings in [-1, 1]."""
    x, y = geometry.pixel_centres_deg
    o = np.asarray(oris, float)[:, None, None, None, None]
    f = np.asarray(sfs_cpd, float)[None, :, None, None, None]
    p = np.asarray(phases, float)[None, None, :, None, None]
    yr = np.cos(o) * y - np.sin(o) * x
    return np.sin(2 * np.pi * f * yr + p)


def disk(geometry, x0_deg, y0_deg, radius_deg):
    """(height, width) hard disk, 1 inside (distance <= radius)."""
    x, y = geometry.pixel_centres_deg
    return (np.hypot(x - x0_deg, y - y0_deg) <= radius_deg).astype(float)


def annulus(geometry, x0_deg, y0_deg, inner_deg, outer_deg):
    """(height, width) hard annulus, 1 where inner < distance <= outer."""
    x, y = geometry.pixel_centres_deg
    d = np.hypot(x - x0_deg, y - y0_deg)
    return ((d > inner_deg) & (d <= outer_deg)).astype(float)


def sparse_dots(geometry, n, dot_px, seed=0):
    """(n, height, width) sparse noise in {-1, 0, 1}: one square dot of ``dot_px`` pixels per image.

    Luca's ``dot_stimulation`` generator: ``np.random.seed(seed)``, then per image a row offset, a column
    offset and a polarity drawn in that order, so the macaque stimuli are his exactly.
    """
    np.random.seed(seed)
    out = np.zeros((n, geometry.height, geometry.width), dtype=np.int8)
    for k in range(n):
        r = np.random.randint(0, geometry.height - dot_px + 1)
        c = np.random.randint(0, geometry.width - dot_px + 1)
        out[k, r:r + dot_px, c:c + dot_px] = np.random.choice([-1, 1])
    return out


def all_dots(geometry, dot_px):
    """(2 * n_positions, height, width) sparse noise in {-1, 0, 1}: every dot ``sparse_dots`` can draw, once.

    Each position (row and column offset) bright, then dark. A deterministic twin's map from these is the
    expected value of the map from ``sparse_dots``, up to a scale, with no sampling noise.
    """
    rows, cols = geometry.height - dot_px + 1, geometry.width - dot_px + 1
    out = np.zeros((rows * cols, 2, geometry.height, geometry.width), dtype=np.int8)
    for r in range(rows):
        for c in range(cols):
            out[r * cols + c, :, r:r + dot_px, c:c + dot_px] = np.array([1, -1], dtype=np.int8)[:, None, None]
    return out.reshape(-1, geometry.height, geometry.width)
