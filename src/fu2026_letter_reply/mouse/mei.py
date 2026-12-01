"""MEIs and facilitatory / suppressive surrounds with Fu et al.'s own code.

The optimisation, masking and surround functions are imported unchanged from ``analysis/base.py`` in
jiakunf/Fu_et_al_2026 (git submodule ``third_party/Fu_et_al_2026``), together with the featurevis vendored
there (the only featurevis with ``ops.ChangeSurroundStd``). Two things make that import work outside their
DataJoint setup: ``base.py`` starts with ``from utils import *``, which pulls DataJoint tables that none of
the functions used here need, so a stub ``utils`` module stands in; featurevis' ``GaussianBlur`` uses
``scipy.signal.gaussian``, which moved to ``scipy.signal.windows``; and ``optimize_mei`` calls
``featurevis.ops.gradient_ascent``, which this featurevis keeps in ``featurevis.core``.

Parameters. Where the paper and the deposited code disagree, the paper's stated values are the defaults:

- MEI RMS contrast 0.05 in z-scored input space (paper; the code lists 0.1, 0.15 and 0.05). Fig. 2A, STAR
  Methods "MEI generation".
- surround RMS contrast 0.1 with the MEI kept at its own contrast (paper: "MEI=0.05, surround=0.1"; the code
  default is ``surround_std=0.15``).
- SGD step size: the paper says 0.1, the code 10. See ``STEP_SIZE_NOTE``.
- 1000 iterations, gradient blur sigma 1, mask threshold 1.5 SD with 2 closing iterations and blur sigma 1,
  seed 1234: paper and code agree.

The model is the seed ensemble of the selected configuration, averaged with ``featurevis.models.Ensemble``
(``use_avg_model=True`` in Fu et al.'s MEI parameters), at the mean training eye position and behaviour.
"""

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from fu2026_letter_reply.mouse import GEOMETRY

FU_DIR = Path(os.environ.get("FU_ET_AL_2026_DIR", Path(__file__).resolve().parents[3] / "third_party" / "Fu_et_al_2026"))

MEI_PARAMS = dict(mei_seed=1234, num_initializations=1, height=36, width=64, contrast=0.05, step_size=10.0,
                  num_iterations=1000, blur_sigma=1)
SURROUND_PARAMS = dict(center_std=0, surround_std=0.1)
# Open choice. Both sets were computed for both scans (results/mouse/<scan>/meis_step10 and meis_step0.1);
# with 0.1 the MEIs reach higher activations (median 2.57 vs 2.25 on 26865-5-17, 1.93 vs 1.64 on 28447-2-12).
STEP_SIZE_NOTE = ("step_size default follows the deposited code (10); the paper states 0.1, which optimises "
                  "the MEIs better on both scans. scripts/mouse/check_mei_step_size.py compares them per neuron.")


def fu_modules():
    """Return (base, featurevis) from jiakunf/Fu_et_al_2026, importing them on first use."""
    import scipy.signal
    import scipy.signal.windows
    if not hasattr(scipy.signal, "gaussian"):
        scipy.signal.gaussian = scipy.signal.windows.gaussian
    for p in (str(FU_DIR), str(FU_DIR / "analysis")):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "utils" not in sys.modules:
        sys.modules["utils"] = types.ModuleType("utils")  # stands in for analysis/utils.py (DataJoint)
    import featurevis  # noqa: E402
    import featurevis.models  # noqa: E402
    import featurevis.ops  # noqa: E402  (base.py uses featurevis.ops / .utils; its utils import loaded them)
    import featurevis.utils  # noqa: E402
    if not hasattr(featurevis.ops, "gradient_ascent"):
        # base.optimize_mei calls featurevis.ops.gradient_ascent, which this featurevis keeps in
        # featurevis.core (base.py's other functions call featurevis.gradient_ascent): same function
        featurevis.ops.gradient_ascent = featurevis.core.gradient_ascent
    import base  # noqa: E402  (analysis/base.py)
    return base, featurevis


def neuron_ensemble(models, data_key, neuron_idx, eye_pos, behavior):
    from .ensemble import StaticnetInterface
    _, featurevis = fu_modules()
    return featurevis.models.Ensemble([StaticnetInterface(m) for m in models], data_key, eye_pos=eye_pos,
                                      behavior=behavior, neuron_idx=neuron_idx, average_batch=True,
                                      device="cuda")


def neuron_images(model, mei_params=MEI_PARAMS, sur_params=SURROUND_PARAMS):
    """Fu et al.'s per-neuron sequence: MEI, MEI mask, facilitatory and suppressive surrounds, their masks,
    and the contrast-matched MEI. Returns a dict of images (36 x 64, z-scored input space) and activations."""
    base, _ = fu_modules()
    mask_params = base.mask_parameters

    def activation(img):
        with torch.no_grad():
            return float(model(torch.tensor(img[None, None], dtype=torch.float32, device="cuda")))

    mei, a_mei = base.optimize_mei(None, model, mei_params)
    mask, mask_x, mask_y, mei_mean, mei_std = base.compute_mei_mask(mei, mask_params)
    fac, a_fac = base.generate_exc_surround(mei, mask, mei_params, sur_params, model)
    sup, a_sup = base.generate_inh_surround(mei, mask, mei_params, sur_params, model)
    fac_mask = base.generate_surround_mask(fac, base.surround_mask_params)[0]
    sup_mask = base.generate_surround_mask(sup, base.surround_mask_params)[0]
    norm_mei, a_norm = base.generate_norm_mei(fac, mei_params, model)
    masked_mei = mei * mask  # the "MEI" stimulus of Fig. 2: centre only, grey surround
    return dict(
        mei=mei, mei_mask=mask, facilitatory=fac, suppressive=sup, facilitatory_mask=fac_mask,
        suppressive_mask=sup_mask, contrast_matched_mei=norm_mei, masked_mei=masked_mei,
        mask_x=mask_x, mask_y=mask_y, mei_mean_in_mask=mei_mean, mei_std_in_mask=mei_std,
        act_mei_optimised=a_mei, act_masked_mei=activation(masked_mei), act_facilitatory=a_fac,
        act_suppressive=a_sup, act_contrast_matched_mei=a_norm,
        mei_equal_area_deg=GEOMETRY.equal_area_diameter(mask),
        facilitatory_equal_area_deg=GEOMETRY.equal_area_diameter(fac_mask),
        suppressive_equal_area_deg=GEOMETRY.equal_area_diameter(sup_mask),
    )
