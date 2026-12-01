"""Readers of the in vivo part of the data release: the 5-mouse size-tuning dataset, the model on the same noise, the
closed-loop experiments and the cropped-surround criterion (tables/invivo_size_tuning.csv, closed_loop.csv,
insilico_crop.csv, mei_contrast.csv; arrays/invivo_size_tuning.h5, model_matisse.h5). Nothing here reads the working
results. Trial-level responses are not released: the closed-loop rows carry the per-neuron mean over trials."""
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd

from fu2026_letter_reply.paths import release_in


def _table(name):
    """tables/<name>.csv with exact float round trip (the closed-loop means are float32 values written as doubles)."""
    return pd.read_csv(release_in("tables", f"{name}.csv"), float_precision="round_trip")


@lru_cache(maxsize=None)
def srf2x():
    """{(group, key): value} of tables/invivo_srf2x.csv (sRF_high >= 2 x MRF against the size-tuning peak)."""
    t = _table("invivo_srf2x")
    return {(g, k): v for g, k, v in zip(t.group, t.key, t.value)}


@lru_cache(maxsize=None)
def invivo_summary():
    """The 5-mouse size-tuning dataset in the layout of the original matisse_size/summary.json: {'criteria', 'scans': {scan:
    {protocol, aperture_deg, dot_size_deg, units: {unit: {resp_rel, mrf{ok, d25, x, y, border, offset, rel}, size{D, curve,
    peak, pref, responsive, curve_rel}}}}}}. Only the released neurons (the selection of the letter) are in it."""
    df = _table("invivo_size_tuning")
    with h5py.File(release_in("arrays", "invivo_size_tuning.h5"), "r") as h:
        D, curve = h["disk_diameter_deg"][()], h["curve"][()]
        crit = dict(min_resp_rel=float(h.attrs["min_resp_rel"]), min_map_rel=float(h.attrs["min_map_rel"]),
                    max_offset=[float(x) for x in h.attrs["max_offset_deg"]])
    scans = {}
    for i, d in df.iterrows():
        s = scans.setdefault(d.scan, dict(protocol="fast", aperture_deg=[d.aperture_x_deg, d.aperture_y_deg],
                                          dot_size_deg=d.dot_size_deg, units={}))
        s["units"][str(int(d.unit_id))] = dict(
            resp_rel=d.resp_rel,
            mrf=dict(ok=bool(d.mrf_ok), d25=d.mrf_d25_deg, x=d.mrf_x_deg, y=d.mrf_y_deg, border=bool(d.mrf_border), offset=d.mrf_offset_deg,
                     rel=d.mrf_map_rel),
            size=dict(D=D.tolist(), curve=curve[i].tolist(), peak=d.srf_high_deg, pref=[d.pref_direction_half1_deg, d.pref_direction_half2_deg],
                      responsive=bool(d.responsive), curve_rel=d.curve_rel))
    return dict(criteria=crit, scans=scans)


def invivo_sizes_table():
    """tables/invivo_size_tuning.csv (arrays of the same rows: invivo_arrays())."""
    return _table("invivo_size_tuning")


def invivo_arrays():
    with h5py.File(release_in("arrays", "invivo_size_tuning.h5"), "r") as h:
        return {k: h[k][()] for k in h}


def model_matisse():
    """arrays/model_matisse.h5: diameters_deg, noise_curve (n, 71), noise_field, grating_field (axis 0 = neuron_index)."""
    with h5py.File(release_in("arrays", "model_matisse.h5"), "r") as h:
        return {k: h[k][()] for k in h}


@lru_cache(maxsize=None)
def closed_loop_rows():
    """The closed-loop target neurons as rows: src, loop, mouse, unit, stim, the per-class mean response (np.float32, None where
    the neuron was not shown the class: mei, mei_sup, fac, sup, fac_masked, sup_masked), and the geometry ``geo`` (s5 set; None
    where there is no record; for the whole-surround experiments the targets-only set stands in) and ``geo_cl``."""
    df = _table("closed_loop")
    rows = []
    for d in df.itertuples(index=False):
        row = dict(src=d.experiment_set, loop=int(d.loop_group), mouse=d.mouse, unit=int(d.unit_id), stim=d.stim_type if isinstance(d.stim_type, str) else None)
        for k in ("mei", "mei_sup", "fac", "sup", "fac_masked", "sup_masked"):
            row[k] = np.float32(getattr(d, f"{k}_mean")) if getattr(d, f"{k}_n_trials") > 0 else None

        def geo(tag, energy):
            if not getattr(d, f"geo_{tag}_available"):
                return None
            g = dict(lo=getattr(d, f"srf_low_{tag}_deg"), hi=getattr(d, f"srf_high_{tag}_deg"), si=getattr(d, f"si_{tag}"),
                     mei_d=getattr(d, f"mei_diameter_{tag}_deg"))
            if energy:
                for k, nm in (("fac", "facilitatory"), ("sup", "suppressive")):
                    g[f"{nm}_removed_inside"] = getattr(d, f"{k}_removed_inside_srf_low")
                    g[f"{nm}_inside"] = getattr(d, f"{k}_inside_srf_low")
            return g
        g = geo("s5", row["src"] == "crop")
        row["geo"] = g if g is not None or row["src"] == "crop" else geo("cl", False)
        if g is None and row["src"] == "crop":
            row["geo_cl"] = geo("cl", False)
        rows.append(row)
    return rows


def insilico_crop():
    return _table("insilico_crop")


def mei_contrast():
    """{scan: Michelson contrast of the MEIs}."""
    df = _table("mei_contrast")
    return dict(zip(df.scan, df.michelson))
