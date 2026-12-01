"""Sizes of the MEI and of the MEI + surround composites, and the dataset's MEI contrast.

    python analysis/2_field_sizes/sizes.py --species macaque
    python analysis/2_field_sizes/sizes.py --species mouse --dataset 28447-2-12_fu_top75_n150_slope

Per neuron (record "sizes"): the equal-area diameter of the mask (fu2026_letter_reply.common.masks.image_mask) of
the MEI and of each composite (MEI + facilitatory / suppressive surround, as Fu et al.'s Fig. 2B), and the
MEI's RMS contrast inside its mask. Per dataset (mei_contrast.json): the median of the MEIs' RMS contrast over
all its neurons and the equal-RMS sinusoid amplitude, the single "MEI contrast" at which the sparse noise and
the size tuning are also run. CPU only.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.masks import image_mask
from fu2026_letter_reply.common.units import equal_rms_amplitude, mei_rms_contrast



def geometry(species):
    if species == "macaque":
        from fu2026_letter_reply.macaque import GEOMETRY
    else:
        from fu2026_letter_reply.mouse import GEOMETRY
    return GEOMETRY


def one(job):
    species, name, nid = job
    from fu2026_letter_reply.common.records import Dataset
    ds, geo = Dataset(species, name), geometry(species)
    rec, a = ds.load(nid)
    masks = {kind: image_mask(a[kind]) for kind in ("facilitatory", "suppressive")}
    rms = mei_rms_contrast(a["mei"], a["mask"])
    sizes = dict(mei=geo.equal_area_diameter(a["mask"]), **{k: geo.equal_area_diameter(m) for k, m in masks.items()},
                 mei_rms_contrast=rms)
    ds.update(nid, dict(sizes=sizes), {f"{k}_composite_mask": m for k, m in masks.items()})
    return nid, rms


if __name__ == "__main__":
    ap = cli.parser(__doc__)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count()))
    args = ap.parse_args()
    ds = cli.dataset(args)
    if args.species == "macaque":
        from fu2026_letter_reply.macaque import UNITS as units
    else:
        import h5py
        from fu2026_letter_reply.common.units import InputUnits
        from fu2026_letter_reply.paths import mouse_scan_file
        with h5py.File(mouse_scan_file(cli.parse_mouse_dataset(ds.name)[0]), "r") as f:
            units = InputUnits.from_normalisation(float(f["statistics/images/all/mean"][()]),
                                                  float(f["statistics/images/all/std"][()]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rms = dict(pool.map(one, [(args.species, ds.name, nid) for nid in ds.ids()], chunksize=4))
    vals = list(rms.values())
    med = float(np.median(vals))
    amp = equal_rms_amplitude(med)
    ds.write_json("mei_contrast.json", dict(n=len(rms), rms_median=med, rms_q25=float(np.percentile(vals, 25)),
                                            rms_q75=float(np.percentile(vals, 75)), amplitude=amp,
                                            michelson=units.michelson(amp), per_neuron=rms))
    cli.log(f"{ds.name}: {len(rms)} neurons; MEI RMS contrast median {med:.3f} -> amplitude {amp:.3f} "
            f"({100 * units.michelson(amp):.1f}% Michelson around grey)")
