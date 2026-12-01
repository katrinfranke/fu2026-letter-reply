"""The published macaque pipeline's own size definitions, kept only to check the published numbers.

Luca's get_sizes.py reports the MEI size as the longest chord of the mask > 0.5 and the Methods also use a
minimum width; everywhere else the analyses use the equal-area diameter (Geometry.equal_area_diameter).
"""
import numpy as np

from fu2026_letter_reply.macaque import GEOMETRY


def published_mask_sizes(mask):
    """Longest span, equal-area diameter and minimum width (caliper over 180 directions) of mask > 0.5, deg."""
    yy, xx = GEOMETRY.grid
    m = mask > 0.5
    pts = np.stack([xx[m], yy[m]], 1).astype(float)
    longest = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)).max()
    ang = np.linspace(0, np.pi, 180, endpoint=False)
    proj = pts @ np.stack([np.cos(ang), np.sin(ang)])
    min_width = (proj.max(0) - proj.min(0) + 1).min()
    return dict(longest=float(longest * GEOMETRY.deg_per_px), equal_area=GEOMETRY.equal_area_diameter(mask),
                min_width=float(min_width * GEOMETRY.deg_per_px))
