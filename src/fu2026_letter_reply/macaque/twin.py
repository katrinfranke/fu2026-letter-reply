"""The macaque V1 digital twin of Fu et al. (Figure 4), as shipped in dualneuron.

dualneuron stages it read-only under ``twins/V1GrayTaskDriven``: ConvNeXtV2-atto core, Gaussian
readout, 5-member ensemble, 458 neurons, 93x93 grayscale input (normalized with mean 124.54,
std 70.28). Its ``correlations.npy`` yields exactly the 252 neurons with r > 0.75 analysed in
Fu et al.

Load it through :func:`load_v1`, not through ``dualneuron.twins.registry``: since dualneuron
969b823 the registry resolves ``("v1", "convnext")`` to a retrained twin under
``TRAINED_MODELS_DIR``, not to these shipped weights.

The shipped ``mask.npy`` is dualneuron's population RF mask (mean MEI/LEI alpha over all neurons),
not the per-neuron MEI mask Fu et al. used to split centre from surround.
"""

import os

import numpy as np
import torch

from dualneuron.twins import nets

from fu2026_letter_reply.common.twin import Twin
from fu2026_letter_reply.macaque import GEOMETRY, UNITS


def _shipped_dir():
    """Directory of the shipped weights (``v1_convnext_{1..5}.pth.tar``, ``correlations.npy``, ``mask.npy``).

    ``FU26_V1_SHIPPED_DIR`` (environment or .env) if set, else the copy vendored in ``third_party/fu_v1_twin`` (the files of
    dualneuron 969b823, the commit pinned in pyproject.toml; a pip/uv install from git leaves them out, they are not declared
    as package data), else next to ``dualneuron.twins.nets`` (editable install), else the sibling clone ``<repo>/../dualneuron``.
    """
    from fu2026_letter_reply.paths import REPO
    cands = [os.environ.get("FU26_V1_SHIPPED_DIR"), str(REPO / "third_party" / "fu_v1_twin"),
             os.path.join(os.path.dirname(nets.__file__), "V1GrayTaskDriven"),
             str(REPO.parent / "dualneuron" / "dualneuron" / "twins" / "V1GrayTaskDriven")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "correlations.npy")):
            return c
    raise FileNotFoundError("shipped V1GrayTaskDriven weights not found; set FU26_V1_SHIPPED_DIR (tried: "
                            + ", ".join(str(c) for c in cands if c) + ")")


SHIPPED_DIR = _shipped_dir()
N_NEURONS = 458
INPUT_SIZE = 93
CORR_THRESHOLD = 0.75  # Fu et al.: neurons with r > 0.75 (n = 252)


def load_v1(device="cuda", ensemble=True, centered=False, weights_dir=None):
    """The shipped twin (``weights_dir=None``), in eval mode on ``device``.

    ``centered=False`` keeps each neuron's fitted readout position, i.e. its RF location in the
    image; ``centered=True`` moves every readout to the image centre.
    """
    # the staged files carry the clean names, so passing the shipped directory equals weights_dir=None
    model = nets.V1GrayTaskDriven(ensemble=ensemble, centered=centered, weights_dir=weights_dir or SHIPPED_DIR)
    return model.to(device).eval()


_STAGED = []  # temporary directories of stage_members, kept alive for the process


def stage_members(weights_dir, prefix="v1_convnext", n=5):
    """A directory in which dualneuron 969b823's loader finds the members of ``weights_dir``.

    The loader wants ``<prefix>_{1..n}.pth.tar`` (what ``dualneuron.training`` writes today). Twins trained with the earlier
    training code (the null twins, ``models/null_macaque/<tag>/trained/v1/convnext``) hold ``member_{1..n}.pth.tar``;
    for those a temporary directory of symbolic links with the clean names is returned (the trees under FU26_DATA are read-only).
    """
    import tempfile
    wd = str(weights_dir)
    if all(os.path.isfile(os.path.join(wd, f"{prefix}_{i}.pth.tar")) for i in range(1, n + 1)):
        return wd
    tmp = tempfile.TemporaryDirectory(prefix="fu26_members_")
    _STAGED.append(tmp)
    for i in range(1, n + 1):
        os.symlink(os.path.join(wd, f"member_{i}.pth.tar"), os.path.join(tmp.name, f"{prefix}_{i}.pth.tar"))
    return tmp.name


def correlations():
    """Per-neuron test correlation of the shipped ensemble, shape ``(458,)``."""
    return np.load(os.path.join(SHIPPED_DIR, "correlations.npy"))


def well_predicted(threshold=CORR_THRESHOLD):
    """Indices of the neurons analysed in Fu et al. (r > 0.75)."""
    return np.where(correlations() > threshold)[0]


class MacaqueTwin(Twin):
    """The shipped twin behind the shared interface. Pixel-to-degree positions follow Luca's
    ``get_offset_in_degr`` (``px_origin=0``), so stimuli centred on an RF are his."""
    species = "macaque"
    geometry = GEOMETRY
    units = UNITS
    px_origin = 0.0

    def __init__(self, device="cuda", model=None, role="shipped"):
        """``role='seedsib'``: the seed sibling, the shipped architecture retrained with seeds 11-15
        (FU26_DATA/models/macaque_seedsib/ensemble, analysis/6_macaque/validate_macaque_seeds.py; datasets ending in _seedsib)."""
        self.device, self.role = device, role
        if model is None:
            wd = None
            if role == "seedsib":
                from fu2026_letter_reply.paths import models
                wd = str(models("macaque_seedsib", "ensemble"))
            model = load_v1(device=device, weights_dir=wd)
        self.model = model

    def responses(self, x, idx):
        return self.model(x)[:, torch.as_tensor(list(idx), device=x.device)]

    def optimize_surrounds(self, idxs, meis, masks, allowed=None, objective="max", norm="allowed"):
        from fu2026_letter_reply.macaque import compat  # noqa: F401  (featurevis)
        from fu2026_letter_reply.macaque.surround_opt import optimize_surrounds
        return optimize_surrounds(self.model, idxs, meis, masks, allowed=allowed, objective=objective, device=self.device,
                                  norm=norm)
