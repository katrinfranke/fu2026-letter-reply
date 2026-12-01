"""CPU tests of the shared geometry, fit and orientation helpers on stimuli with known answers."""
import numpy as np
import pytest

from fu2026_letter_reply.common.fits import dog, fit_curve, rog
from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.orientation import dominant_angle, split

MACAQUE = Geometry(93, 93, 2.67 / 93)
MOUSE = Geometry(36, 64, 124 / 64)


@pytest.mark.parametrize("g", [MACAQUE, MOUSE])
def test_zones_partition_the_image(g):
    cx, cy, d = g.width / 2, g.height / 2, g.max_disk_radius_deg
    z = g.zones(cx, cy, 0.5 * d, 1.0 * d)
    np.testing.assert_allclose(z["centre"] + z["near"] + z["far"], 1, atol=1e-9)
    assert z["near"].sum() > 0
    assert g.zones(cx, cy, 1.0 * d, 0.5 * d)["near"].max() == 0  # low-contrast GSF smaller: no near zone


@pytest.mark.parametrize("g", [MACAQUE, MOUSE])
def test_disk_and_beyond_are_complements(g):
    np.testing.assert_allclose(g.disk(10, 12, 0.6 * g.max_disk_radius_deg) + g.beyond(10, 12, 0.6 * g.max_disk_radius_deg), 1, atol=1e-9)


@pytest.mark.parametrize("g", [MACAQUE, MOUSE])
def test_equal_area_diameter_of_a_disk(g):
    d = g.max_disk_radius_deg
    m = (g.disk(g.width / 2, g.height / 2, d) > 0.5).astype(float)
    assert g.equal_area_diameter(m) == pytest.approx(d, abs=2 * g.deg_per_px)
    assert g.coverage(m, g.width / 2, g.height / 2, d / 2) == 1.0


@pytest.mark.parametrize("model, params", [("dog", [0.5, 3.0, 0.25, 1.2, 0.5]), ("rog", [0.5, 3.0, 0.25, 2.0, 0.5])])
def test_fit_recovers_a_known_curve(model, params):
    x = np.linspace(0.0, 2, 41) * 2.67 / 2.35
    y = (dog if model == "dog" else rog)(np.array(params), x)
    fit = fit_curve(x, y, MACAQUE.max_disk_radius_deg)[model]
    assert fit["r2"] > 0.999
    fine = np.linspace(0, 2.67 / 2, 2001)
    true_peak = 2 * fine[np.argmax((dog if model == "dog" else rog)(np.array(params), fine))]
    assert fit["gsf"] == pytest.approx(true_peak, abs=0.02)


@pytest.mark.parametrize("theta", [0.0, 30.0, 90.0, 135.0])
@pytest.mark.parametrize("shape", [(93, 93), (36, 64)])
def test_dominant_angle_of_a_grating(theta, shape):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    t = np.radians(theta)
    cy, cx = shape[0] / 2, shape[1] / 2
    g = np.cos(2 * np.pi * 0.12 * (xx * np.cos(t) + yy * np.sin(t))) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (shape[0] ** 2 / 4))
    d = dominant_angle(g)
    assert min(abs(d - theta), 180 - abs(d - theta)) < 4


def test_orientation_split_adds_up():
    rng = np.random.default_rng(0)
    region = MACAQUE.beyond(46, 46, 0.8)
    s = rng.normal(size=(93, 93)) * region
    iso, rest = split(s, 45.0, region)
    np.testing.assert_allclose(iso + rest, s, atol=1e-12)
