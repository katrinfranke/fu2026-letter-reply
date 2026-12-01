"""Common per-neuron records (fu2026_letter_reply.common.records) from the published macaque pipeline's outputs.

    python pipeline/macaque/make_records.py [--dataset NAME] [--ids n000 n002 ...]

Reads the front end under results/macaque/fu2026_v1/frontend/ (run_published.py: neurons/nXXX.{json,npz};
posthoc_c1.7876/ for the 100% curves) and writes records/. The RF is refitted from the stored sparse-noise
map with fu2026_letter_reply.common.rf (same fit as before; diameter = 3 SD); the MEI size is the mask's
equal-area diameter. The surround metrics that depend on the GSFs are added by pipeline/shared/surround_metrics.py.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fu2026_letter_reply.common.rf import fit_rf
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.macaque import AMPLITUDES, CODE_TO_DEG, DATASET, GEOMETRY, UNITS

RAW_CONTRAST = {"11": "0.2", "28": "0.5", "56": "1.0"}  # run_published.py keys; 100% from posthoc_c1.7876


def convert(job):
    """One neuron's record from its front-end files (a contrast without a curve is left out); returns its id."""
    f, front, ds_name = job
    ds = Dataset("macaque", ds_name)
    r = json.loads(f.read_text())
    d = np.load(f.with_suffix(".npz"))
    rf = fit_rf(d["dot_map"], GEOMETRY)
    rf.update(good=bool(rf["fit_err"] < 0.2), dot_px=4, n_dots=200000)
    st, curves = {}, {}
    for key, amp in AMPLITUDES.items():
        if key in RAW_CONTRAST:
            g, curve = r[f"gsf_c{RAW_CONTRAST[key]}"], d[f"curve_c{RAW_CONTRAST[key]}"]
            g = dict(gsf95_grid=g["gsf95_grid"], gsf95=g["gsf95"], peak=g["peak"], monotonic=g["monotonic"],
                     suppression_index=g["suppression_index"])
        else:
            p = front / "posthoc_c1.7876" / f.name
            if not p.exists():
                continue
            g = {k: v for k, v in json.loads(p.read_text()).items()
                 if k in ("gsf95_grid", "gsf95", "peak", "monotonic", "suppression_index")}
            curve = np.load(p.with_suffix(".npz"))["curve"]
        st[key] = dict(amplitude=amp, michelson=UNITS.michelson(amp), **g)
        curves[f"curve_{key}"] = curve
    surrounds = {kind: {k: r[raw][k] for k in ("composite", "modulation", "modulation_pct", "surround_alone")}
                 for kind, raw in (("facilitatory", "exc"), ("suppressive", "inh"))}
    rec = dict(
        id=f.stem, species="macaque", dataset=ds_name, index=r["neuron"], model=dict(corr=r["corr"]), rf=rf,
        grating=dict(ori=r["pref_ori"], sf_cpd=r["pref_sf_cpd"], phase=None, amplitude=0.2, window="full_field"),
        size_tuning=st,
        mei=dict(activation=r["mei_act"], equal_area_deg=GEOMETRY.equal_area_diameter(d["mask"]),
                 mask_x=r["mask_center"][0], mask_y=r["mask_center"][1], gray_response=r["gray"],
                 full_response=r["mei_full_resp"], masked_response=r["mei_masked_resp"]),
        surrounds=surrounds)
    ds.save(rec, dict(mei=d["mei"], mask=d["mask"], facilitatory=d["exc"], suppressive=d["inh"], dot_map=d["dot_map"],
                      radii_deg=d["radii"] * CODE_TO_DEG, **curves))
    return f.stem


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DATASET, help="output dataset (e.g. a small check set); front end read from fu2026_v1")
    ap.add_argument("--ids", nargs="*", default=None, help="only these neurons (default: all)")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count()))
    args = ap.parse_args()
    ds = Dataset("macaque", args.dataset)
    front = Dataset("macaque", DATASET).input("frontend")  # baseline overlay
    files = [f for f in sorted((front / "neurons").glob("n*.json")) if not args.ids or f.stem in args.ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(convert, [(f, front, ds.name) for f in files], chunksize=4))
    print(f"{len(done)} records -> {ds.records}")
