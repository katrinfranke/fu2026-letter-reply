"""The Letter's Model A (LN Gabor, no surround) as a one-neuron module.

As in CoenCagli-Lab/SurroundFacilitation-MEI-artifact (csartifact/models.py, LNGabor): a
mean-subtracted, vertical, even Gabor (sigma 0.2 deg, 2.5 cyc/deg, isotropic) centred on the
93-px / 2.67-deg image; response = ELU(sum(image * filter)) + 1.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.macaque import GEOMETRY, UNITS

DEG_PER_PX = GEOMETRY.deg_per_px

N, SIGMA_DEG, SF_CPD = 93, 0.2, 2.5
SIGMA_PX = SIGMA_DEG / DEG_PER_PX
CENTER_PX = (N - 1) / 2  # the filter's centre (x, y)


def gabor():
    yy, xx = np.mgrid[:N, :N] - CENTER_PX
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * SIGMA_PX ** 2)) * np.cos(2 * np.pi * SF_CPD * DEG_PER_PX * xx)
    return g - g.mean()


class ModelA(nn.Module):
    """(B, 1, 93, 93) -> (B, 1): ELU(drive) + 1."""

    def __init__(self):
        super().__init__()
        self.register_buffer("f", torch.tensor(gabor(), dtype=torch.float32)[None, None])

    def forward(self, x):
        return (F.elu((x * self.f).sum(dim=(1, 2, 3))) + 1)[:, None]


class Single(nn.Module):
    """Scalar response of neuron ``idx``, the interface of Luca's create_mei / create_surround."""

    def __init__(self, model, idx=0):
        super().__init__()
        self.model, self.idx = model, idx

    def forward(self, x):
        return self.model(x)[:, self.idx].squeeze()


class ModelATwin(Twin):
    """Model A behind the shared interface (one neuron, index 0), on the macaque image."""
    species = "model_a"
    geometry = GEOMETRY
    units = UNITS
    px_origin = 0.0

    def __init__(self, device="cuda"):
        self.device = device
        self.model = ModelA().to(device).eval()

    def responses(self, x, idx):
        return self.model(x)[:, list(idx)]

    def optimize_surrounds(self, idxs, meis, masks, allowed=None, objective="max"):
        from fu2026_letter_reply.macaque import compat  # noqa: F401
        from fu2026_letter_reply.macaque.surround_opt import optimize_surrounds
        return optimize_surrounds(self.model, idxs, meis, masks, allowed=allowed, objective=objective, device=self.device)
