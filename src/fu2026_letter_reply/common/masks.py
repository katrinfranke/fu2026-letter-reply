"""The mask of an MEI or of an MEI + surround composite, the same for both species.

Luca's ``create_mask_from_mei`` (macaque) and Fu et al.'s ``compute_mei_mask`` / ``generate_surround_mask``
(mouse) are the same algorithm: z-score the image, threshold |z| > 1.5, binary closing (2 iterations), keep
the largest 8-connected component, take its convex hull, blur with a 1-px Gaussian. ``image_mask`` is that
algorithm (tests/macaque and tests/mouse check it against both). Sizes are its equal-area diameter
(Geometry.equal_area_diameter).
"""
import numpy as np
from scipy import ndimage
from skimage import morphology


def image_mask(img, zscore_thresh=1.5, closing_iters=2, gaussian_sigma=1):
    img = np.asarray(img, float)
    z = (img - img.mean()) / img.std()
    closed = ndimage.binary_closing(np.abs(z) > zscore_thresh, iterations=closing_iters)
    labeled = morphology.label(closed, connectivity=2)
    largest = labeled == np.argmax(np.bincount(labeled.ravel())[1:]) + 1
    hull = morphology.convex_hull_image(largest)
    return ndimage.gaussian_filter(hull.astype(np.float32), sigma=gaussian_sigma)


def extended_mask(mask, gaussian_sigma=1, floor=1e-3):
    """Fu et al.'s extended MEI mask (Suppl. Fig. S5, STAR Methods): the blurred edge of the mask (values between
    ``floor`` and 1) set to 1, then blurred with the same Gaussian. Multiplying a surround image by it keeps the
    MEI and a thin ring next to it and blanks everything farther out ("near" surround only)."""
    return ndimage.gaussian_filter((np.asarray(mask) > floor).astype(np.float32), sigma=gaussian_sigma)
