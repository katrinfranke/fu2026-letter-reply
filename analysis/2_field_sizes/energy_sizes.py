"""Sizes of the MEI and of the MEI + surround composites as the 95%-energy diameter (common.energy).

    python analysis/2_field_sizes/energy_sizes.py --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf [--species mouse]
    python analysis/2_field_sizes/energy_sizes.py      # the nine main mouse sets (config.main_set), plus a pooled summary

CPU only. Per dataset writes <dataset>/energy_sizes.json (per neuron: MEI, composites and surround-alone diameters
under the energy and the z-score definitions (*_z: Fu et al.'s masks, the letter's MEI sizes), the closed 85% energy
hulls, the hybrid summation field, and the share of each image's energy beyond that field); without --dataset also
prints mean +- SD pooled over the scans and writes results/mouse/energy_sizes_summary.json (not used by the letter).
The original's default list (``<scan>_fu_mrf_gsf`` and the macaque set, --suffix variants) is cut.
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.common.energy import HULL_FRACTION, energy_diameter, energy_hull
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.config import FU_SCANS, main_set
from fu2026_letter_reply.paths import results

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", default=None, help="one dataset (default: the nine main mouse sets)")
ap.add_argument("--species", default="mouse", choices=("mouse", "macaque"))
args = ap.parse_args()
ONE = args.dataset
SETS = [(args.species, ONE)] if ONE else [("mouse", main_set(s)) for s in FU_SCANS]
pooled = {"macaque": {}, "mouse": {}}
for sp, name in SETS:
    G = __import__(f"fu2026_letter_reply.{sp}", fromlist=["GEOMETRY"]).GEOMETRY
    ds = Dataset(sp, name)
    if not all(ds.input(f).exists() for f in ("summation_rule.json", "size_comparison.json")):
        print(f"skip {sp}/{name}: no summation fields yet")
        continue
    R, C = ds.read_json("summation_rule.json")["neurons"], ds.read_json("size_comparison.json")["neurons"]
    yy, xx = G.grid
    out = {}
    for nid, rule in R.items():
        r, a = ds.load(nid)
        c = a["mei"] * a["mask"]
        d = 2 * np.hypot(xx - r["rf"]["x"], yy - r["rf"]["y"]) * G.deg_per_px
        beyond = lambda img: float((img ** 2 * (d > rule["hybrid"])).sum() / (img ** 2).sum())  # noqa: E731
        o = dict(mei=energy_diameter(a["mei"], G), mei_z=C[nid]["sizes"]["mei"], hybrid=rule["hybrid"],
                 mei_energy_beyond_field=beyond(a["mei"]))
        for kind in ("facilitatory", "suppressive"):
            o[kind] = energy_diameter(a[kind], G)
            o[f"{kind}_z"] = C[nid]["sizes"][kind]
            hm = energy_hull(a[kind], a["mask"]) > 0.5  # closed energy hull (macaque composite size)
            o[f"{kind}_hull85"] = float(2 * np.sqrt(hm.sum() / np.pi) * G.deg_per_px)
            o[f"{kind}_surround_energy_in_hull85"] = float(((a[kind] - c) ** 2 * hm).sum() / ((a[kind] - c) ** 2).sum())
            o[f"{kind}_surround_alone"] = energy_diameter(a[kind] - c, G)
            o[f"{kind}_surround_energy_beyond_field"] = beyond(a[kind] - c)
            o[f"{kind}_surround_energy_in_z_mask"] = float(((a[kind] - c) ** 2 * (a[f"{kind}_composite_mask"] > 0.5)).sum() / ((a[kind] - c) ** 2).sum())
        out[nid] = o
    ds.write_json("energy_sizes.json", dict(definition="equal-area diameter of the smallest pixel set holding 95% of the "
                                                       "contrast energy, energy map smoothed with a 1-px Gaussian; *_z: Fu et al.'s "
                                                       f"masks; *_hull85: common.energy.energy_hull at {HULL_FRACTION}", neurons=out))
    for nid, o in out.items():
        for k, v in o.items():
            pooled[sp].setdefault(k, []).append(v)
    print(f"{name}: {len(out)} neurons")
summary = {}
for sp, v in pooled.items():
    if not v:
        continue
    v = {k: np.array(x) for k, x in v.items()}
    s = {k: dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), median=float(np.median(x))) for k, x in v.items()}
    s["mei_energy_over_z"] = dict(mean=float((v["mei"] / v["mei_z"]).mean()), sd=float((v["mei"] / v["mei_z"]).std(ddof=1)))
    s["facilitatory_over_hybrid"] = dict(mean=float((v["facilitatory"] / v["hybrid"]).mean()), sd=float((v["facilitatory"] / v["hybrid"]).std(ddof=1)))
    s["suppressive_over_hybrid"] = dict(mean=float((v["suppressive"] / v["hybrid"]).mean()), sd=float((v["suppressive"] / v["hybrid"]).std(ddof=1)))
    s["n"] = len(v["mei"])
    summary[sp] = s
    print(f"\n== {sp} (n {s['n']})")
    for k in ("mei", "mei_z", "facilitatory", "facilitatory_z", "suppressive", "suppressive_z", "facilitatory_surround_alone",
              "hybrid", "mei_energy_beyond_field", "facilitatory_surround_energy_beyond_field", "suppressive_surround_energy_beyond_field",
              "facilitatory_surround_energy_in_z_mask", "facilitatory_hull85", "suppressive_hull85",
              "facilitatory_surround_energy_in_hull85", "mei_energy_over_z", "facilitatory_over_hybrid", "suppressive_over_hybrid"):
        print(f"  {k:45s} {s[k]['mean']:.3f} ± {s[k]['sd']:.3f}")
if not ONE:  # a single dataset only gets its own energy_sizes.json
    results("mouse", "energy_sizes_summary.json").write_text(json.dumps(summary, indent=1))
