"""The shared stimuli and analyses reproduce Luca's published functions on the macaque image.

Run on Model A (a one-neuron LN Gabor), which makes them fast. The model tests need a GPU because Jiakun's
ChangeSurroundStd, used by create_surround, puts its tensors on CUDA. Environment .venv-macaque.
"""
import numpy as np
import pytest
import torch

compat = pytest.importorskip("fu2026_letter_reply.macaque.compat", reason="pipeline submodules not set up", exc_type=ImportError)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.rf import sparse_noise_maps  # noqa: E402
from fu2026_letter_reply.common.size_tuning import preferred_grating, size_tuning_curves  # noqa: E402
from fu2026_letter_reply.macaque import CODE_TO_DEG, GEOMETRY, PHASES, RADII_DEG  # noqa: E402
from fu2026_letter_reply.macaque.model_a import CENTER_PX, ModelATwin, Single, gabor  # noqa: E402
from fu2026_letter_reply.macaque.surround_opt import optimize_surrounds  # noqa: E402


def _sheet():
    from imagen.image import BoundingBox
    return dict(bounds=BoundingBox(points=((-1.175, -1.175), (1.175, 1.175))), xdensity=93 / 2.35, ydensity=93 / 2.35)


@pytest.mark.parametrize("ori, sf, phase", [(0.0, 2.0, 0.0), (np.pi / 3, 3.5, 1.0), (2.5, 6.0, 4.0)])
def test_grating_is_imagen(ori, sf, phase):
    import imagen
    ref = 2 * imagen.SineGrating(orientation=ori, frequency=sf, phase=phase, offset=0, scale=1, **_sheet())() - 1
    new = stimuli.grating(GEOMETRY, ori, sf / CODE_TO_DEG, phase)
    np.testing.assert_allclose(new, ref, atol=1e-6)  # imagen's own float rounding is ~1e-9


@pytest.mark.parametrize("x_px, y_px, r", [(46.0, 46.0, 0.5), (40.3, 51.7, 1.2), (60.0, 30.0, 0.05)])
def test_disk_is_imagen(x_px, y_px, r):
    import imagen
    from surroundmodulation.analyses import get_offset_in_degr
    ref = imagen.Disk(smoothing=0.0, size=2 * r, scale=1.0, x=get_offset_in_degr(x_px, 93, 2.35),
                      y=-get_offset_in_degr(y_px, 93, 2.35), **_sheet())()
    x0, y0 = GEOMETRY.px_to_deg(x_px, y_px, px_origin=0.0)
    np.testing.assert_array_equal(stimuli.disk(GEOMETRY, x0, y0, r * CODE_TO_DEG), ref)


class TwoOutputs(torch.nn.Module):
    """Model A reported twice: Luca's find_preferred_grating_parameters indexes the squeezed output by
    neuron, so it needs a model with more than one output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.cat([self.model(x)] * 2, dim=1)


@pytest.fixture(scope="module")
def twin():
    return ModelATwin(device="cuda")


@cuda
def test_model_a_response(twin):
    f = gabor()
    x = torch.tensor(0.01 * f, dtype=torch.float32).cuda()[None, None]
    assert float(twin.model(x)) == pytest.approx(0.01 * (f ** 2).sum() + 1, rel=1e-5)


@cuda
def test_size_tuning_matches_luca(twin):
    from surroundmodulation.analyses import size_tuning_all_phases
    radii = np.linspace(0.0, 2, 41)[::5]
    ref = np.array(size_tuning_all_phases(Single(twin.model), CENTER_PX, CENTER_PX, np.pi / 2, 2.2, return_all=True,
                                          contrast=0.2, radii=radii, device="cuda")[4])
    new = size_tuning_curves(twin, 0, CENTER_PX, CENTER_PX, np.pi / 2, 2.2 / CODE_TO_DEG, 0.2, RADII_DEG[::5], PHASES)
    np.testing.assert_allclose(new, ref, rtol=1e-5, atol=1e-5)


@cuda
def test_preferred_grating_matches_luca(twin):
    from surroundmodulation.analyses import find_preferred_grating_parameters
    oris, sfs, phases = np.linspace(0, np.pi, 9)[:-1], np.linspace(1, 6, 6), np.linspace(0, 2 * np.pi, 9)[:-1]
    ref = find_preferred_grating_parameters(TwoOutputs(twin.model), [0], orientations=oris, spatial_frequencies=sfs, phases=phases,
                                            contrast=0.2, device="cuda")[0]
    new = preferred_grating(twin, [0], oris, sfs / CODE_TO_DEG, phases, 0.2)[0]
    assert (new["ori"], new["sf_cpd"] * CODE_TO_DEG, new["phase"]) == pytest.approx((ref["max_ori"], ref["max_sf"], ref["max_phase"]))


@cuda
def test_sparse_noise_matches_luca(twin):
    from surroundmodulation.analyses import dot_stimulation
    ref = dot_stimulation(twin.model, [0], num_dots=400, bs=40, device="cuda")[0].cpu().numpy()
    new = sparse_noise_maps(twin, [0], dot_px=4, design="random", n_dots=400, batch=40)[0]
    np.testing.assert_allclose(new, ref, rtol=1e-4, atol=1e-4 * np.abs(ref).max())


@cuda
@pytest.mark.parametrize("objective", ["max", "min"])
def test_surround_matches_luca(twin, objective):
    from surroundmodulation.analyses import create_mask_from_mei, create_mei, create_surround
    mei, _ = create_mei(Single(twin.model), gaussianblur=3., device="cuda", num_steps=100)
    mask, _, _ = create_mask_from_mei(mei, zscore_thresh=1.5)
    ref = create_surround(Single(twin.model), mei, mask, objective=objective, gaussianblur=3., device="cuda",
                          surround_std=.10, num_iterations=200)[0]
    new, _ = optimize_surrounds(twin.model, [0], [mei], [mask], objective=objective, num_iterations=200)
    np.testing.assert_allclose(new[0], ref, atol=1e-5)
