"""CPU test of the grating centre with iso / ortho grating surrounds (common.surround.grating_surrounds) on a linear
toy neuron whose filter is a vertical grating patch larger than the centre disk."""
import numpy as np
import torch

from fu2026_letter_reply.common import stimuli
from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.surround import SURROUND_PHASES, grating_surrounds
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


def test_iso_continuation_adds_the_filter_beyond_the_disk():
    x, y = G.pixel_centres_deg
    ori, sf = np.pi / 2, 1 / 6                          # vertical stripes
    filt = np.exp(-(x ** 2 + y ** 2) / 60) * stimuli.grating(G, ori, sf, 0.3)
    phases = np.linspace(0, 2 * np.pi, 37)[:-1]
    res = grating_surrounds(LinearTwin(filt), 0, 0.0, 0.0, ori, sf, 0.3, dict(matched=0.15), 6.0,
                            dict(surround=12.0, full=None), phases)
    for outer in ("surround", "full"):
        e = res[outer]["matched"]
        assert len(e["iso"]) == len(e["ortho"]) == len(e["iso_alone"]) == len(SURROUND_PHASES)
        assert e["iso"][0] > 5                              # the continuation adds the filter's tail
        assert e["iso"][0] > max(e["iso"][1:])              # more than any phase-shifted iso surround
        assert abs(np.mean(e["ortho"])) < 0.2 * e["iso"][0]
        assert np.isclose(res["centre"] * e["iso"][0] / 100, e["iso_alone"][0] - res["grey"], rtol=1e-3)  # linear: adds up
