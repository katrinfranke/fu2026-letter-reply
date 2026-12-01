"""CPU tests of the hybrid summation-field rule and of surround_alone on a linear toy twin."""
import numpy as np
import torch

from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.size_tuning import HYBRID_SI, hybrid_rule, suppression_index
from fu2026_letter_reply.common.surround import surround_alone
from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.common.units import InputUnits

G = Geometry(32, 48, 1.0)


def test_suppression_index_and_hybrid_rule():
    radii = np.linspace(0, 20, 11)
    rising = 1 + radii / 20                         # never declines: SI 0 -> the 95% point
    peaked = 1 + np.exp(-((radii - 8) ** 2) / 20)   # declines to baseline: SI near 1 -> the peak
    assert suppression_index(radii, rising, 20) == 0
    assert suppression_index(radii, peaked, 20) > 0.9
    assert suppression_index(radii, peaked, 8) < 0.2         # clipped disks beyond 8 deg are ignored
    assert np.isnan(suppression_index(radii, np.ones(11), 20))
    assert hybrid_rule(0.0, 3.0, 5.0) == (3.0, "gsf95")
    assert hybrid_rule(HYBRID_SI, 3.0, 5.0) == (5.0, "peak")
    assert hybrid_rule(float("nan"), 3.0, 5.0) == (3.0, "gsf95")


class LinearTwin(Twin):
    species, device = "toy", "cpu"

    def __init__(self, filt):
        self.geometry, self.units = G, InputUnits(pixel_min=-10.0, pixel_max=10.0)
        self.filt = torch.as_tensor(filt, dtype=torch.float32)

    def responses(self, x, idx):
        return (1 + (x[:, 0].cpu() * self.filt).sum(dim=(1, 2)))[:, None]


def test_surround_alone_adds_up_in_a_linear_neuron():
    yy, xx = G.grid
    cx, cy = G.width / 2, G.height / 2
    filt = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 30) * np.cos(2 * np.pi * (xx - cx) / 6)
    mei = filt / np.abs(filt).max()
    mask = (np.hypot(xx - cx, yy - cy) < 6).astype(float)
    sur = filt * (1 - mask) * 0.5                  # the fringe: completes the MEI
    comps = {"facilitatory": mei * mask + sur, "suppressive": mei * mask - sur}
    twin = LinearTwin(filt)
    res = surround_alone(twin, 0, mei, mask, comps, 0.0, 0.0, {"d10": 10.0, "d60": 60.0}, 0.0, 1 / 6, np.random.default_rng(0), n_draws=3)
    a = res["alone"]
    drive = res["centre"] - res["grey"]
    # linear: the surround alone adds exactly what it adds to the composite
    composite = twin.respond(comps["facilitatory"][None], [0])[0, 0]
    assert np.isclose(a["facilitatory"]["full"]["share"], (composite - res["centre"]) / drive, atol=1e-5)
    assert np.isclose(a["suppressive"]["full"]["share"], -a["facilitatory"]["full"]["share"], atol=1e-5)
    # a disk larger than the image leaves nothing: zero drive
    assert abs(a["facilitatory"]["d60"]["share"]) < 1e-6
    assert len(a["scrambled"]["d10"]) == 3 and len(a["grating_iso"]["d10"]) == 4
    assert "d60" not in a.get("scrambled", {})     # too few pixels beyond it for the content controls
