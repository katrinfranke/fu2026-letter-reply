"""The shared image_mask is Luca's create_mask_from_mei (on smooth random images with blob structure)."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

compat = pytest.importorskip("fu2026_letter_reply.macaque.compat", reason="pipeline submodules not set up", exc_type=ImportError)

from fu2026_letter_reply.common.masks import image_mask  # noqa: E402


@pytest.mark.parametrize("seed", range(5))
def test_image_mask_is_lucas(seed):
    from surroundmodulation.analyses import create_mask_from_mei
    img = gaussian_filter(np.random.default_rng(seed).normal(size=(93, 93)), 4) * np.hanning(93)[:, None] * np.hanning(93)
    ref, _, _ = create_mask_from_mei(img, zscore_thresh=1.5)
    np.testing.assert_allclose(image_mask(img), ref, atol=1e-6)
