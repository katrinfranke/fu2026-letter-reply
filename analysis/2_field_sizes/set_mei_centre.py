"""Centre the grating search and size tuning on the MEI instead of the sparse-noise RF (run_mrf_gsf.sh, RF_CENTRE=mei).

    python analysis/2_field_sizes/set_mei_centre.py --species mouse --dataset <dataset>

Per record: rf x / y set to the centroid of the MEI mask (pixel-index units, as the sparse-noise fit); the
sparse-noise centre is kept as rf_sparse_noise, and rf["centre"] says which one is in use. Only rf moves: the MRF
fits (mrf, used by --good-mrf) stay as mapped. Writes mei_centre.json (shift per neuron).
"""
import argparse

import numpy as np

from fu2026_letter_reply.common.records import Dataset

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--species", default="mouse")
ap.add_argument("--dataset", required=True)
args = ap.parse_args()
ds = Dataset(args.species, args.dataset)
shift = {}
for n in ds.ids():
    r, a = ds.load(n)
    if r["rf"].get("centre") == "mei_mask_centre_of_mass":
        continue
    m = a["mask"].astype(float)
    yy, xx = np.indices(m.shape)
    cx, cy = float((xx * m).sum() / m.sum()), float((yy * m).sum() / m.sum())
    r["rf_sparse_noise"] = dict(r["rf"])
    shift[n] = float(np.hypot(cx - r["rf"]["x"], cy - r["rf"]["y"]))
    r["rf"] = dict(r["rf"], x=cx, y=cy, centre="mei_mask_centre_of_mass")
    ds.save(r)  # json only (the npz is unchanged; one taken over from the baseline is copied along)
s = np.array(list(shift.values()))
ds.write_json("mei_centre.json", dict(shift_px=shift, median_px=float(np.median(s)) if len(s) else None))
if len(s):
    print(f"{ds.name}: {len(s)} records centred on the MEI; shift median {np.median(s):.2f} px, 90th pct {np.percentile(s, 90):.2f}")
