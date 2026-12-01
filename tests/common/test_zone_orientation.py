"""CPU test of the orientation split within GSF zones (common.surround.zone_orientation) on a linear toy twin,
where every effect adds up exactly."""
import numpy as np
import torch

from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.surround import ZONES, zone_orientation
from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.common.units import InputUnits

G = Geometry(32, 48, 1.0)


class LinearTwin(Twin):
    """One linear neuron: response = 1 + sum(image * filter)."""
    species, device = "toy", "cpu"

    def __init__(self, filt):
        self.geometry, self.units = G, InputUnits(pixel_min=-1.0, pixel_max=1.0)
        self.filt = torch.as_tensor(filt, dtype=torch.float32)

    def responses(self, x, idx):
        return (1 + (x[:, 0].cpu() * self.filt).sum(dim=(1, 2)))[:, None]


def scene():
    yy, xx = G.grid
    cx, cy = G.width / 2, G.height / 2
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mei = np.exp(-r2 / 18) * np.cos(2 * np.pi * (xx - cx) / 6)        # vertical stripes, a Gabor
    mask = (r2 < 16).astype(float)
    grating = 0.3 * np.cos(2 * np.pi * (xx - cx) / 6) * (1 - mask)  # iso-oriented surround
    filt = np.exp(-r2 / 200) * np.cos(2 * np.pi * (xx - cx) / 6) + 0.05 * np.random.default_rng(0).standard_normal(G.grid[0].shape)
    return cx, cy, mei, mask, grating, filt


def test_zone_effects_add_up_for_a_linear_neuron():
    cx, cy, mei, mask, grating, filt = scene()
    noise = 0.3 * np.random.default_rng(1).standard_normal(mei.shape) * (1 - mask)
    comps = {"facilitatory": mei * mask + grating + noise, "suppressive": mei * mask - grating}
    out = zone_orientation(LinearTwin(filt), 0, mei, mask, comps, cx, cy, 14.0, 26.0)
    for kind in comps:
        zs = [out[kind][z] for z in ZONES if out[kind][z] is not None]
        assert len(zs) == 3
        assert np.isclose(sum(z["effect"] for z in zs), 1, atol=1e-4)                      # zones partition s
        for z in zs:
            assert np.isclose(z["effect_iso"] + z["effect_rest"], z["effect"], atol=1e-4)  # iso + rest = zone


def test_an_iso_grating_surround_is_iso_in_every_zone():
    cx, cy, mei, mask, grating, filt = scene()
    out = zone_orientation(LinearTwin(filt), 0, mei, mask, {"facilitatory": mei * mask + grating}, cx, cy, 14.0, 26.0)
    for z in ("near", "far"):
        assert out["facilitatory"][z]["shares"]["iso"] > 0.8
        assert out["facilitatory"][z]["effect_iso"] > 0.8 * out["facilitatory"][z]["effect"]
