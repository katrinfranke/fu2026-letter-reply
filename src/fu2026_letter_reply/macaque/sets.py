"""The macaque dataset an analysis reads, and the per-neuron table the examples and candidate searches start from.

Set and tag come from the environment (``MACAQUE_DS`` / ``MACAQUE_TAG``, SF-floor rerun:
``MACAQUE_DS=fu2026_v1_floor_mrf_gsf MACAQUE_TAG=_floor``); the defaults are the slope-rule set of the first reply.
Moved here from the draft-figure script ``reply_figure3_macaque.py`` (``load``, ``ds_path``, ``to_img``, ``PX0``), which the
pipeline scripts imported. Everything is read through ``paths.inputs`` (FU26_ROOT, else the baseline tree).
"""
import json
import os

import numpy as np

from fu2026_letter_reply.macaque import GEOMETRY as G
from fu2026_letter_reply.paths import inputs

DS = os.environ.get("MACAQUE_DS", "fu2026_v1_slope_mrf_gsf")
TAG = os.environ.get("MACAQUE_TAG", "")
DPP = G.deg_per_px
PX0 = 0.0  # the macaque twin maps a pixel index to the pixel's corner (Luca's convention)


def ds_path(*p):
    """Read path inside the current set (``inputs``)."""
    return inputs("macaque", DS, *p)


def load():
    """Per neuron: SI, fields, whole / beyond-sRF_low change for both surrounds (shipped twin), sizes."""
    d = json.loads(inputs("macaque", f"distance_profile_macaque_slope{TAG}.json").read_text())
    assert d["twin"] == "shipped" and d["dataset"] == DS and d["field"] == "slope"
    rb = np.array(d["r_beyond"], float)
    r1 = int(np.argmin(abs(rb - 1)))
    assert abs(rb[r1] - 1) < 1e-9
    E = json.loads(ds_path("energy_sizes.json").read_text())["neurons"]
    out = {}
    for i, u in enumerate(d["neurons"]):
        f, s = (np.asarray(d["per_neuron"][k]["beyond"][i], float) for k in ("facilitatory", "suppressive"))
        out[u] = dict(si=float(d["si100"][i]), lo=float(d["srf_low"][i]), hi=float(d["srf_high"][i]),
                      fac_whole=float(f[0]), fac_beyond=float(f[r1]), sup_whole=float(s[0]), sup_beyond=float(s[r1]),
                      mei=E[u]["mei_z"], fac=E[u]["facilitatory_hull85"], sup=E[u]["suppressive_hull85"])
    return out


def to_img(x_deg, y_deg):
    """Stimulus position (deg, y up) -> imshow coordinates (pixel index, y down)."""
    return x_deg / DPP + G.width / 2 - 0.5, G.height / 2 - y_deg / DPP - 0.5
