"""Image geometry shared by both species: units, distances, disks, summation-field zones, mask sizes.

Positions are in pixel-index coordinates (column x, row y, as returned by the RF fit on ``np.arange``);
sizes are diameters in degrees. Soft edges are a Gaussian blur of ``blur_px`` pixels, as in both published
MEI masks (Luca's ``create_mask_from_mei`` and Fu et al.'s ``compute_mei_mask`` blur with sigma 1 px).
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Geometry:
    height: int
    width: int
    deg_per_px: float
    blur_px: float = 1.0

    @cached_property
    def grid(self):
        """(rows, cols) pixel-index coordinates, each (height, width)."""
        return np.indices((self.height, self.width))

    @property
    def max_disk_radius_deg(self):
        """Largest disk radius not clipped by the image border when centred: half the shorter side."""
        return min(self.height, self.width) * self.deg_per_px / 2

    def dist_deg(self, x0, y0):
        """Distance (deg) of every pixel from (x0, y0) in pixel coordinates."""
        yy, xx = self.grid
        return np.hypot(xx - x0, yy - y0) * self.deg_per_px

    def disk(self, x0, y0, diam):
        """Soft disk of diameter ``diam`` (deg) around (x0, y0)."""
        return gaussian_filter((self.dist_deg(x0, y0) <= diam / 2).astype(float), self.blur_px)

    def beyond(self, x0, y0, diam):
        """Soft complement of ``disk``: pixels farther than diam / 2 from (x0, y0)."""
        return gaussian_filter((self.dist_deg(x0, y0) > diam / 2).astype(float), self.blur_px)

    def zones(self, x0, y0, hi, lo):
        """Soft partition into centre (inside the ``hi`` GSF), near (between ``hi`` and ``lo``) and far
        (beyond ``lo``); the near zone is empty when lo <= hi."""
        b_hi, b_lo = self.beyond(x0, y0, hi), self.beyond(x0, y0, max(lo, hi))
        return {"centre": 1 - b_hi, "near": np.clip(b_hi - b_lo, 0, None), "far": b_lo}

    def coverage(self, mask, x0, y0, diam):
        """Fraction of the disk of diameter ``diam`` around (x0, y0) inside the mask (> 0.5)."""
        inside = self.dist_deg(x0, y0) <= diam / 2
        return float((inside & (mask > 0.5)).sum() / max(inside.sum(), 1))

    def equal_area_diameter(self, mask):
        """The MEI size used throughout: diameter (deg) of the disk with the area of mask > 0.5."""
        return float(2 * np.sqrt((np.asarray(mask) > 0.5).sum() / np.pi) * self.deg_per_px)

    def px_to_deg(self, x_px, y_px, px_origin=0.5):
        """Pixel-index position -> (x, y) in degrees from the image centre, y up.

        ``px_origin=0.5`` maps an index to the pixel centre. Luca's ``get_offset_in_degr`` maps it to the
        pixel's corner (``px_origin=0``); the macaque twin keeps that to reproduce the published stimuli.
        """
        x = (x_px + px_origin - self.width / 2) * self.deg_per_px
        y = (self.height / 2 - y_px - px_origin) * self.deg_per_px
        return x, y

    @cached_property
    def pixel_centres_deg(self):
        """(x, y) of every pixel centre in degrees from the image centre, y up; each (height, width)."""
        yy, xx = self.grid
        return (xx + 0.5 - self.width / 2) * self.deg_per_px, (self.height / 2 - yy - 0.5) * self.deg_per_px
