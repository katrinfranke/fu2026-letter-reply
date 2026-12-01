"""DoG and RoG fits (fu2026_letter_reply.common.fits) of every size-tuning curve in a dataset.

    python analysis/2_field_sizes/fit_size_tuning.py --species macaque
    python analysis/2_field_sizes/fit_size_tuning.py --species mouse --dataset 28447-2-12_fu_top75_n150_slope_mrf_gsf

CPU only; one process per core (up to 32). Fits disks up to the image's largest unclipped radius. Writes
size_tuning_fits.json: {id: {contrast: {dog|rog: params, r2, gsf, gsf95, center, peak_in_range}}}.
``--good-mrf``: only neurons whose 100% sparse-noise fit is good.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.fits import fit_curve


def geometry(species):
    if species == "macaque":
        from fu2026_letter_reply.macaque import GEOMETRY
    else:
        from fu2026_letter_reply.mouse import GEOMETRY
    return GEOMETRY


def fit_one(job):
    nid, radii, curves, max_radius = job
    return nid, {c: fit_curve(radii, curve, max_radius) for c, curve in curves.items()}


if __name__ == "__main__":
    ap = cli.parser(__doc__)
    cli.add_good_mrf(ap)
    args = ap.parse_args()
    ds = cli.dataset(args)
    max_radius = geometry(args.species).max_disk_radius_deg
    jobs = []
    for nid in cli.ids(ds, args):
        rec, arr = ds.load(nid)
        curves = {c: arr[f"curve_{c}"] for c in rec.get("size_tuning", {}) if f"curve_{c}" in arr}
        if curves:
            jobs.append((nid, np.asarray(arr["radii_deg"]), curves, max_radius))
    t0, out = time.time(), {}
    with ProcessPoolExecutor(max_workers=min(32, os.cpu_count())) as pool:
        for i, (nid, fits) in enumerate(pool.map(fit_one, jobs, chunksize=4), 1):
            out[nid] = fits
            if i % 25 == 0 or i == len(jobs):
                cli.log(f"{i}/{len(jobs)} neurons fitted ({time.time() - t0:.0f}s)")
    ds.write_json("size_tuning_fits.json", dict(sorted(out.items())))
    cli.log(f"{len(out)} neurons -> {ds.root / 'size_tuning_fits.json'}")
