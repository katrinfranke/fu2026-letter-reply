"""CPU tests of the shared units, stimuli and records."""
import numpy as np
import pytest

from fu2026_letter_reply.common import records, stimuli
from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.size_tuning import MICHELSON, read_out
from fu2026_letter_reply.common.units import InputUnits

MACAQUE = Geometry(93, 93, 2.67 / 93)
MOUSE = Geometry(36, 64, 124 / 64)
LUCA = InputUnits(pixel_min=-1.7876, pixel_max=2.1919)


def test_macaque_contrasts_are_lucas_amplitudes():
    assert [LUCA.amplitude(MICHELSON[c]) for c in ("11", "28", "56", "100")] == pytest.approx([0.2, 0.5, 1.0, 1.7876])


def test_units_from_normalisation():
    u = InputUnits.from_normalisation(114.0, 61.0)
    assert u.pixel_min == pytest.approx(-114 / 61) and u.pixel_max == pytest.approx(141 / 61)
    assert u.amplitude(1.0) == pytest.approx(114 / 61)  # 100% reaches black


@pytest.mark.parametrize("g", [MACAQUE, MOUSE])
def test_pixel_centres_and_px_to_deg(g):
    x, y = g.pixel_centres_deg
    assert x[0, 1] - x[0, 0] == pytest.approx(g.deg_per_px) and y[0, 0] > y[1, 0]
    assert g.px_to_deg(3, 5) == pytest.approx((x[5, 3], y[5, 3]))


@pytest.mark.parametrize("g", [MACAQUE, MOUSE])
def test_disk_area(g):
    r = 0.3 * g.max_disk_radius_deg
    area = stimuli.disk(g, 0.0, 0.0, r).sum() * g.deg_per_px ** 2
    assert area == pytest.approx(np.pi * r ** 2, rel=0.1)


def test_grating_orientation():
    g0 = stimuli.grating(MOUSE, 0.0, 0.05)
    assert np.allclose(g0, g0[:, :1])                 # ori 0: constant along a row (horizontal stripes)
    g90 = stimuli.grating(MOUSE, np.pi / 2, 0.05)
    assert np.allclose(g90, g90[:1, :])              # ori 90 deg: constant down a column
    assert np.allclose(stimuli.gratings(MOUSE, [0.3], [0.05], [1.0])[0, 0, 0], stimuli.grating(MOUSE, 0.3, 0.05, 1.0))


def test_sparse_dots():
    d = stimuli.sparse_dots(MOUSE, 50, 3, seed=1)
    assert d.shape == (50, 36, 64)
    assert set(np.unique(d)) <= {-1, 0, 1}
    assert (np.abs(d).sum(axis=(1, 2)) == 9).all()


def test_read_out_of_a_saturating_curve():
    radii = np.linspace(0, 2, 41)
    curve = 1 - np.exp(-radii / 0.3)
    mono, r95, rpk, si = read_out(radii, curve)
    assert mono and si == pytest.approx(0) and rpk == radii[-1] and 0.8 < r95 < 1.0
    assert read_out(radii, np.zeros(41)) == (False, 0.0, 0.0, None)


def test_dataset_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "results", lambda *parts: tmp_path.joinpath(*parts))
    ds = records.Dataset("mouse", "x_step0.1")
    assert ds.root.is_dir()
    ds.save(dict(id="u1", index=3, rf=dict(x=1.0)), dict(mei=np.ones((2, 2))))
    ds.update("u1", dict(grating=dict(ori=0.5)), dict(curve_11=np.arange(3)))
    rec, arr = ds.load("u1")
    assert ds.ids() == ["u1"] and rec["rf"]["x"] == 1.0 and rec["grating"]["ori"] == 0.5
    assert set(arr.files) == {"mei", "curve_11"}


def test_mask_and_mei_contrast_of_a_disk():
    from fu2026_letter_reply.common.masks import image_mask
    from fu2026_letter_reply.common.units import equal_rms_amplitude, mei_rms_contrast
    img = np.zeros((36, 64))
    img[MOUSE.dist_deg(32, 18) <= 15] = 1.0
    m = image_mask(img)
    assert MOUSE.equal_area_diameter(m) == pytest.approx(30, abs=2 * MOUSE.deg_per_px)
    g = np.sin(np.arange(64) / 3)[None].repeat(36, 0)
    assert equal_rms_amplitude(mei_rms_contrast(g, np.ones_like(g))) == pytest.approx(1.0, rel=0.05)
