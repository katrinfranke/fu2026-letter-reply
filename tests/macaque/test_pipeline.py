import pytest

compat = pytest.importorskip("fu2026_letter_reply.macaque.compat", reason="center-surround / Fu_et_al_2026 checkouts not set up",
                             exc_type=ImportError)


def test_featurevis_has_surround_op():
    import featurevis.ops

    assert hasattr(featurevis.ops, "ChangeSurroundStd")


def test_imagen_grating_matches_sine():
    import numpy as np
    import imagen
    from imagen.image import BoundingBox

    s, n, f = 2.35, 93, 2.0
    g = imagen.SineGrating(orientation=0., frequency=f, phase=0., bounds=BoundingBox(points=((-s / 2, -s / 2), (s / 2, s / 2))),
                           offset=0, scale=1, xdensity=n / s, ydensity=n / s)()
    y = s / 2 - (np.arange(n) + 0.5) * s / n
    np.testing.assert_allclose(g, np.broadcast_to((0.5 + 0.5 * np.sin(2 * np.pi * f * y))[:, None], (n, n)), atol=1e-8)


def test_surroundmodulation_imports():
    from surroundmodulation.analyses import create_mei, create_surround, size_tuning_all_phases  # noqa: F401
