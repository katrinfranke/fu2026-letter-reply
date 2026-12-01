"""Make the published macaque pipeline importable here (Python 3.11, torch 2.5, numpy 2).

Import this module before anything from ``surroundmodulation``, ``imagen`` or ``featurevis``.

The pipeline is Luca Baroni's ``lucabaroni/center-surround`` (``surroundmodulation`` package, written
for Python 3.9 / torch 1.13). Its ``create_surround`` needs ``featurevis.ops.ChangeSurroundStd``, which
exists only in the featurevis copy vendored in ``jiakunf/Fu_et_al_2026``. Neither is pip-installed:
both are git submodules under ``third_party/`` (pinned commits) and are put on ``sys.path``.
``CENTER_SURROUND_DIR`` / ``FU_ET_AL_2026_DIR`` (environment or ``.env``) override the locations.

What else is restored, all without changing what the stimulus or optimization code computes:

- ``holoviews.core.BoundingRegionParameter`` (removed from holoviews; imagen 2.1.0 imports it): its
  original definition, a ``param.Parameter`` holding a ``BoundingRegion``.
- imagen's ``PowerSpectrum`` class body calls ``np.linspace`` with a float count at import; imagen is
  imported once with an int-casting linspace (gratings and disks are unaffected).
- ``np.float`` / ``np.int``, aliases of the builtins until numpy 1.24 (imagen.Constant, dot_stimulation).
- ``scipy.signal.gaussian``, moved to ``scipy.signal.windows`` (featurevis GaussianBlur).
- ``wandb``: ``surroundmodulation.utils.misc`` imports it but never uses it; stubbed only during that
  import, since a spec-less module left in ``sys.modules`` breaks accelerate's ``find_spec("wandb")``.
"""
import os
import sys
import types
import warnings
from pathlib import Path

from fu2026_letter_reply.paths import REPO  # also loads <repo>/.env

warnings.filterwarnings("ignore")

CENTER_SURROUND_DIR = Path(os.environ.get("CENTER_SURROUND_DIR", REPO / "third_party" / "center-surround"))
FU_ET_AL_2026_DIR = Path(os.environ.get("FU_ET_AL_2026_DIR", REPO / "third_party" / "Fu_et_al_2026"))
for name, path, marker in (("CENTER_SURROUND_DIR", CENTER_SURROUND_DIR, "surroundmodulation"),
                           ("FU_ET_AL_2026_DIR", FU_ET_AL_2026_DIR, "featurevis")):
    if not (path / marker).is_dir():
        raise ImportError(f"{name}={path} has no {marker}/; run `git submodule update --init`")
    sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import param  # noqa: E402
import scipy.signal  # noqa: E402
import holoviews.core as hvcore  # noqa: E402
from holoviews.core.boundingregion import BoundingBox, BoundingRegion  # noqa: E402


class BoundingRegionParameter(param.Parameter):
    def __init__(self, default=BoundingBox(radius=0.5), **params):
        super().__init__(default=default, instantiate=True, **params)

    def __set__(self, obj, val):
        if not isinstance(val, BoundingRegion):
            raise ValueError("BoundingRegionParameter only takes a BoundingRegion")
        super().__set__(obj, val)


hvcore.BoundingRegionParameter = BoundingRegionParameter

_linspace = np.linspace
np.linspace = lambda start, stop, num=50, *a, **k: _linspace(start, stop, int(num), *a, **k)
import imagen  # noqa: E402,F401
np.linspace = _linspace

np.float = float
np.int = int
scipy.signal.gaussian = scipy.signal.windows.gaussian

sys.modules["wandb"] = types.ModuleType("wandb")
import surroundmodulation.utils.misc  # noqa: E402,F401
del sys.modules["wandb"]

import featurevis  # noqa: E402

assert Path(featurevis.__file__).is_relative_to(FU_ET_AL_2026_DIR), featurevis.__file__
