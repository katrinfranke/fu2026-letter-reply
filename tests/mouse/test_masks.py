"""The shared image_mask is Fu et al.'s generate_surround_mask, and mei_rms_contrast their mei_std."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import fu2026_letter_reply.mouse  # noqa: F401
from fu2026_letter_reply.common.masks import image_mask
from fu2026_letter_reply.common.units import mei_rms_contrast


@pytest.mark.parametrize("seed", range(5))
def test_image_mask_and_rms_are_fus(seed):
    from fu2026_letter_reply.mouse.mei import fu_modules
    base, _ = fu_modules()
    img = gaussian_filter(np.random.default_rng(seed).normal(size=(36, 64)), 2) * np.hanning(36)[:, None] * np.hanning(64)
    np.testing.assert_allclose(image_mask(img), base.generate_surround_mask(img, base.mask_parameters)[0], atol=1e-6)
    mask, _, _, _, mei_std = base.compute_mei_mask(img, base.mask_parameters)
    assert mei_rms_contrast(img, mask) == pytest.approx(mei_std, rel=1e-6)
