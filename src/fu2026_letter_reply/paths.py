"""Where inputs are read and outputs written. Nothing heavy lives in the repository.

Three roots, set in the environment or in ``<repo>/.env`` (see ``.env.example``):

``FU26_ROOT``      everything this repository writes: ``results/``, ``models/`` (retrained networks), ``logs/``.
``FU26_DATA``      read-only inputs: ``data/`` (Fu et al.'s Zenodo scans, their stored tables, in vivo extracts that
                   come from DataJoint) and ``models/`` (converted Fu et al. weights, evaluators, null-model twins).
``FU26_BASELINE``  optional, read-only: the result tree of the original run. A result that ``FU26_ROOT/results`` does
                   not hold yet is read from here (``inputs``), so single stages can be re-run, and the figures and
                   numbers rebuilt, without re-running everything upstream.

Writes go through ``results`` / ``models_out`` / ``logs`` only. An audit hook refuses every write, rename or delete
under ``FU26_DATA`` and ``FU26_BASELINE`` (and any extra path in ``FU26_PROTECTED``, colon-separated), so a script
that passes a read path to a writer fails loudly instead of changing the original results.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[2]
load_dotenv(REPO / ".env")


def _root(name, default=None):
    v = os.environ.get(name, default)
    return Path(v) if v else None


ROOT = _root("FU26_ROOT", str(REPO / "work"))  # defaults inside the repository folder (git-ignored); set the roots in .env
DATA = _root("FU26_DATA", str(REPO / "inputs"))
BASELINE = _root("FU26_BASELINE")
THIRD_PARTY = REPO / "third_party"
MOUSE_DATA = DATA / "data" / "mouse_zenodo_18156776"
# the data release (tables, arrays, source data): written by release/export.py, read by the figure and numbers code
RELEASE = _root("FU26_RELEASE", str(ROOT / "release"))

PROTECTED = tuple(sorted({os.path.realpath(p) for p in
                          [DATA, BASELINE, *filter(None, os.environ.get("FU26_PROTECTED", "").split(":"))] if p}))
for _p in PROTECTED:
    _r = os.path.realpath(ROOT)
    if _r == _p or _r.startswith(_p + os.sep):
        raise RuntimeError(f"FU26_ROOT ({ROOT}) lies inside the read-only tree {_p}; choose a separate folder")


def _mk(p):
    (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
    return p


# ---- writing -----------------------------------------------------------------------------------------------------

def results(*parts):
    """Output path under FU26_ROOT/results (parent folders created). Use ``inputs`` to read a result."""
    return _mk(ROOT.joinpath("results", *parts))


def models_out(*parts):
    """Output path for networks trained by this repository (FU26_ROOT/models)."""
    return _mk(ROOT.joinpath("models", *parts))


def release_out(*parts):
    """Output path under the release folder (FU26_RELEASE, default FU26_ROOT/release; parent folders created)."""
    return _mk(RELEASE.joinpath(*parts))


def logs(*parts):
    return _mk(ROOT.joinpath("logs", *parts))


# ---- reading -----------------------------------------------------------------------------------------------------

def inputs(*parts):
    """Read path of a result: FU26_ROOT/results/... if it exists, else FU26_BASELINE/... if that exists, else the
    FU26_ROOT path (so a missing file is reported where this repository would write it)."""
    new = ROOT.joinpath("results", *parts)
    if new.exists() or BASELINE is None:
        return new
    old = BASELINE.joinpath(*parts)
    return old if old.exists() else new


def release_in(*parts):
    """Read path under the release folder."""
    return RELEASE.joinpath(*parts)


def inputs_glob(pattern, *parts):
    """``inputs(*parts).glob(pattern)`` over both trees; a name in FU26_ROOT hides the same name in FU26_BASELINE."""
    out = {}
    for base in ([BASELINE.joinpath(*parts)] if BASELINE else []) + [ROOT.joinpath("results", *parts)]:
        if base.exists():
            out.update({p.relative_to(base): p for p in base.glob(pattern)})
    return [out[k] for k in sorted(out)]


def models(*parts):
    """Read path of trained weights: FU26_ROOT/models/... if this repository retrained them, else FU26_DATA/models."""
    new = ROOT.joinpath("models", *parts)
    return new if new.exists() else DATA.joinpath("models", *parts)


def data(*parts):
    """Read path under FU26_DATA/data."""
    return DATA.joinpath("data", *parts)


def mouse_scan_file(scan):
    """28447-2-12 -> <data>/mouse_zenodo_18156776/static28447-2-12-preproc0-2.h5"""
    return MOUSE_DATA / f"static{scan}-preproc0-2.h5"


def image_statistics(scan):
    """(mean, SD) of the scan's images, which define the model input units (z-scoring; grey = 0). From the Zenodo file
    when it is there, else from ``image_statistics.json`` next to it (the figure-only data bundle ships that instead
    of the 5 GB of scans; values copied from the same files)."""
    import h5py
    f = mouse_scan_file(scan)
    if f.exists():
        with h5py.File(f, "r") as h:
            return float(h["statistics/images/all/mean"][()]), float(h["statistics/images/all/std"][()])
    import json
    s = json.loads((MOUSE_DATA / "image_statistics.json").read_text())[scan]
    return float(s["mean"]), float(s["std"])


# ---- write guard -------------------------------------------------------------------------------------------------

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _protected(path):
    try:
        p = os.path.realpath(os.fsdecode(path))
    except (TypeError, ValueError):
        return False
    return any(p == r or p.startswith(r + os.sep) for r in PROTECTED)


def _guard(event, args):
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, int) or path is None:
            return
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                  (isinstance(flags, int) and flags & _WRITE_FLAGS and mode is None)
        if writing and _protected(path):
            raise PermissionError(f"refusing to write {path}: read-only tree (fu2026_letter_reply.paths.PROTECTED)")
    elif event in ("os.remove", "os.rename", "os.rmdir", "shutil.rmtree", "shutil.move", "os.truncate"):
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)) and _protected(a):
                raise PermissionError(f"refusing {event} on {a}: read-only tree (fu2026_letter_reply.paths.PROTECTED)")


if PROTECTED and not getattr(sys, "_fu26_guard", False):
    sys.addaudithook(_guard)
    sys._fu26_guard = True
