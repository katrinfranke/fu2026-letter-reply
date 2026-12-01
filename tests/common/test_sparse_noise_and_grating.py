"""CPU tests of the exhaustive sparse-noise design and the shared-window grating search, on a toy twin."""
import numpy as np
import torch

from fu2026_letter_reply.common import stimuli
from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.rf import pool_map, sparse_noise_maps, sparse_noise_responses
from fu2026_letter_reply.common.size_tuning import preferred_grating
from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.common.units import InputUnits

SMALL = Geometry(10, 12, 0.1)


class ToyTwin(Twin):
    """Rectified linear neurons with Gaussian filters at different positions; deterministic."""
    species, device = "toy", "cpu"

    def __init__(self, geometry, n=4, seed=0):
        self.geometry, self.units = geometry, InputUnits(pixel_min=-1.0, pixel_max=1.0)
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[:geometry.height, :geometry.width]
        f = []
        for _ in range(n):
            cy, cx = rng.uniform(2, geometry.height - 3), rng.uniform(2, geometry.width - 3)
            g = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 4.0) * np.cos(rng.uniform(0, 1) * (x - cx))
            f.append(g)
        self.filters = torch.as_tensor(np.stack(f), dtype=torch.float32)

    def responses(self, x, idx):
        return torch.relu(torch.einsum("bhw,nhw->bn", x[:, 0].cpu(), self.filters[list(idx)])) + 0.1


def test_all_dots_cover_every_position_and_polarity_once():
    d = stimuli.all_dots(SMALL, 3)
    rows, cols = SMALL.height - 2, SMALL.width - 2
    assert d.shape == (2 * rows * cols, SMALL.height, SMALL.width)
    assert (np.abs(d).sum(axis=(1, 2)) == 9).all()
    keys = {(tuple(np.argwhere(im)[0]), int(im[np.nonzero(im)][0])) for im in d}
    assert len(keys) == len(d)                                    # no stimulus twice
    assert set(np.unique(d[0::2])) == {0, 1} and set(np.unique(d[1::2])) == {-1, 0}


def test_exhaustive_map_is_the_expected_random_map():
    twin = ToyTwin(SMALL)
    exact = sparse_noise_maps(twin, range(4), dot_px=3, design="all")
    rand = sparse_noise_maps(twin, range(4), dot_px=3, design="random", n_dots=40000, seed=3)
    for i in range(4):
        assert np.corrcoef(exact[i].ravel(), rand[i].ravel())[0, 1] > 0.99
        scale = 40000 / len(stimuli.all_dots(SMALL, 3))
        assert np.abs(rand[i] / scale - exact[i]).max() < 0.1 * np.abs(exact[i]).max()


def test_dot_responses_pool_into_the_maps():
    twin = ToyTwin(SMALL)
    signed = sparse_noise_maps(twin, range(4), dot_px=3, design="all")
    resp = sparse_noise_responses(twin, range(4), dot_px=3)
    for i in range(4):
        R = resp[i]
        assert R.shape == (2, SMALL.height - 2, SMALL.width - 2)
        assert np.allclose(pool_map(R, 3, "signed"), signed[i], atol=1e-5)          # Luca's map
        assert np.allclose(pool_map(R, 3, "on") + pool_map(R, 3, "off"), signed[i], atol=1e-5)
        absolute = pool_map(R, 3, "abs")
        assert (absolute >= np.abs(signed[i]) - 1e-5 * absolute.max()).all()        # no cancellation (float32)
        assert np.isclose(absolute.sum(), 9 * np.abs(R).sum())                       # each dot covers 9 pixels


def test_shared_windows_give_the_per_neuron_result():
    twin = ToyTwin(SMALL, n=4)
    oris, sfs, phases = np.linspace(0, np.pi, 7)[:-1], [0.5, 1.0, 2.0], np.linspace(0, 2 * np.pi, 7)[:-1]
    w = [stimuli.disk(SMALL, 0.0, 0.0, 0.3), stimuli.disk(SMALL, 0.2, -0.1, 0.3)]
    windows = {0: w[0], 1: w[1], 2: w[0], 3: w[1]}               # two pairs share a window
    grouped = preferred_grating(twin, range(4), oris, sfs, phases, 0.5, windows=windows)
    for i in range(4):
        alone = preferred_grating(twin, [i], oris, sfs, phases, 0.5, windows={i: windows[i]})[i]
        assert {k: grouped[i][k] for k in ("ori", "sf_cpd", "phase")} == {k: alone[k] for k in ("ori", "sf_cpd", "phase")}
        assert np.isclose(grouped[i]["response"], alone["response"], rtol=1e-6)  # float32 sums over other neurons


def test_kept_responses_hold_the_best_grating():
    twin = ToyTwin(SMALL, n=2)
    oris, sfs, phases = np.linspace(0, np.pi, 7)[:-1], [0.5, 1.0, 2.0], np.linspace(0, 2 * np.pi, 7)[:-1]
    out = preferred_grating(twin, range(2), oris, sfs, phases, 0.5, keep_responses=True)
    for i in range(2):
        R = out[i]["responses"]
        assert R.shape == (6, 3, 6)
        a, b, c = np.unravel_index(np.argmax(R), R.shape)
        assert (oris[a], sfs[b], phases[c]) == (out[i]["ori"], out[i]["sf_cpd"], out[i]["phase"])
        assert np.isclose(R.max(), out[i]["response"])
