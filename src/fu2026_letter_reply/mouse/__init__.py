"""Mouse V1: Fu et al.'s (2026) paper models, the Zenodo scans, MEIs and surrounds.

neuralpredictors 0.3.0 (the version Sensorium 2022 pins) still imports abstract base classes such as
``Iterable`` and ``Mapping`` from ``collections``; Python 3.10 removed those aliases. They are restored here,
before any neuralpredictors import.

The original analysis repository also ran a superseded family of retrained twins (``MOUSE_FAMILY=twin``). Only Fu
et al.'s models remain; the ``family_*`` helpers are kept so the ported scripts read unchanged, and always return the
Fu-model values.
"""

import collections
import collections.abc
import os

for _name in ("Iterable", "Mapping", "MutableMapping", "Sequence", "Callable"):
    if not hasattr(collections, _name):
        setattr(collections, _name, getattr(collections.abc, _name))

from fu2026_letter_reply.common.geometry import Geometry  # noqa: E402
from fu2026_letter_reply.config import FU_SCANS  # noqa: E402,F401

# 36 x 64 px model input over the 124-deg-wide monitor (Fu et al.: 2.2 deg/cm on a 56.5 cm screen;
# analysis/utils.py create_grating uses 124 deg); square pixels of 1.94 deg.
GEOMETRY = Geometry(36, 64, 124 / 64)
FU_CAP = 200  # neurons per scan, by Fu's rank_value (Fu et al.'s Suppl. Fig. S5 sets, stage N)

if os.environ.get("MOUSE_FAMILY", "fu") != "fu":
    raise SystemExit("MOUSE_FAMILY: only 'fu' (Fu et al.'s models) is part of this repository")


def fu_dataset_name(scan):
    return f"{scan}_fu"


def mouse_datasets(family=None, suffix="_mrf_gsf"):
    """Dataset names <scan>_fu<suffix> of the nine scans."""
    return [f"{fu_dataset_name(s)}{suffix}" for s in FU_SCANS]


def mouse_family():
    return "fu"


def family_scans(family=None):
    return FU_SCANS


def family_suffix(family=None):
    """Appended to summary file names ('_fu')."""
    return "_fu"


def family_null_root(family=None):
    """results/null_fu/<scan>/<tag>: null twins on Fu et al.'s architecture."""
    return "null_fu"
