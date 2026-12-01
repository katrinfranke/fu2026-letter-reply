"""How Fu et al.'s outpaintings are presented in the macaque panels (Fig. 1j, S1f).

``fu_style`` is copied from the original's ``scripts/macaque/fu_outpaint_modulation.py`` (= ``scripts/mouse/diffusion_rsa.fu_style``;
the rest of that script, the comparison of the outpaintings' modulation by set and presentation, is not used by the
letter and not ported): the outpainting masked with the surround mask, centre and surround contrast matched to the optimised
composite (the deposited ``change_sur_std`` of Fu et al.).
"""
import numpy as np


def wsd(x, w):
    m = (x * w).sum() / w.sum()
    return np.sqrt((((x - m) ** 2) * w).sum() / w.sum())


def fu_style(outpaint, sur_mask, mei_mask, composite):
    """Masked with the surround mask, centre and surround contrast matched to the optimised composite."""
    img, std = outpaint * sur_mask, [np.std(composite * mei_mask), wsd(composite, 1 - mei_mask)]
    return (img * mei_mask * std[0] / max(np.std(img * mei_mask), 1e-9)
            + img * (1 - mei_mask) * std[1] / max(wsd(img, 1 - mei_mask), 1e-9))


def presented(outpaints, mei, mask, facilitatory):
    """Fu et al.'s outpaintings of one neuron as Fig. S1f shows them: the MEI inside its mask, the outpainting outside it, masked with
    the facilitatory composite's 85 % energy hull and contrast matched to the composite (``fu_style``). float64."""
    from fu2026_letter_reply.common.energy import energy_hull
    fac = facilitatory.astype(np.float64)
    hull, centre = energy_hull(fac, mask), mei * mask
    return [centre + (1 - mask) * fu_style(o, hull, mask, fac) for o in np.asarray(outpaints).astype(np.float64)]


def wcorr(x, y, w):
    """Weighted Pearson correlation of x and y with weights w."""
    mx, my = (x * w).sum() / w.sum(), (y * w).sum() / w.sum()
    return float(((x - mx) * (y - my) * w).sum() / np.sqrt(((x - mx) ** 2 * w).sum() * ((y - my) ** 2 * w).sum()))


def pixel_r(images, mei, mask, facilitatory):
    """Fig. S1f's similarity of each presented outpainting to the facilitatory surround: ``wcorr`` of image - masked MEI and
    facilitatory composite - masked MEI, weighted by the composite's 85 % energy hull outside the MEI mask."""
    from fu2026_letter_reply.common.energy import energy_hull
    centre = mei * mask
    w = energy_hull(facilitatory.astype(np.float64), mask) * (1 - mask)
    return np.array([wcorr(o - centre, facilitatory - centre, w) for o in images])
