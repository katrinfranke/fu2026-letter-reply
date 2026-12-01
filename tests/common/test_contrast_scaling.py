"""CPU test of the MEI and surrounds scaled together (common.surround.contrast_scaling) on a linear toy twin
without offset, where unclipped modulation does not depend on the scale."""
import numpy as np
import torch

from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.surround import contrast_scaling
from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.common.units import InputUnits

G = Geometry(32, 48, 1.0)


class ProportionalTwin(Twin):
    """One linear neuron: response = sum(image * filter)."""
    species, device = "toy", "cpu"

    def __init__(self, filt):
        self.geometry, self.units = G, InputUnits(pixel_min=-1.0, pixel_max=1.0)
        self.filt = torch.as_tensor(filt, dtype=torch.float32)

    def responses(self, x, idx):
        return (x[:, 0].cpu() * self.filt).sum(dim=(1, 2))[:, None]


def test_scaling_keeps_linear_modulation_and_clipping_kicks_in():
    yy, xx = G.grid
    cx, cy = G.width / 2, G.height / 2
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mei = 0.3 * np.exp(-r2 / 18) * np.cos(2 * np.pi * (xx - cx) / 6)
    mask = (r2 < 16).astype(float)
    grating = 0.1 * np.cos(2 * np.pi * (xx - cx) / 6) * (1 - mask)
    filt = np.exp(-r2 / 200) * np.cos(2 * np.pi * (xx - cx) / 6)
    comps = {"facilitatory": mei * mask + grating, "suppressive": mei * mask - grating}
    disks = {"none": np.zeros_like(mei), "all": np.ones_like(mei)}
    res = contrast_scaling(ProportionalTwin(filt), 0, mei, mask, comps, disks, [1.0, 2.0, 5.0])
    first = res["unclipped"][0]
    assert first["facilitatory"]["full"] > 0 > first["suppressive"]["full"]
    for e in res["unclipped"]:
        for kind in comps:
            assert np.isclose(e[kind]["full"], first[kind]["full"], rtol=1e-4)
            assert np.isclose(e[kind]["none"]["blanked"], e[kind]["full"], rtol=1e-4)
            assert np.isclose(e[kind]["none"]["restored"], e[kind]["full"], rtol=1e-4)
            assert abs(e[kind]["all"]["blanked"]) < 1e-3
    assert res["clipped"][0]["clipped_centre"] == 0 and np.isclose(res["clipped"][0]["facilitatory"]["full"], first["facilitatory"]["full"])
    assert res["clipped"][2]["clipped_centre"] > 0                      # 5 x 0.3 leaves the range [-1, 1]
    assert res["clipped"][2]["base"] < res["unclipped"][2]["base"]
