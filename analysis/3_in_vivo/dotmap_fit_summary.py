"""Summary of dotmap_fits.py: in vivo vs model RF location and size, per scan and pooled.

    python analysis/3_in_vivo/dotmap_fit_summary.py SCAN [SCAN ...] [--min-rel 0.5]

Main measures (thresholds; dotmap_fits.py): d25 and d50, the equal-area diameters of the regions above 25% / 50%
of the peak of the smoothed polarity-pooled amplitude map, connected to the peak; location = response-weighted
centroid of the region. Included per threshold: map reliability (amplitude map, split-half, Spearman-Brown) >
--min-rel; in vivo and model regions do not touch the grid border; in vivo centroid not within one grid step of
the border; bootstrap available. Resolution floor: the d25 / d50 of an RF at a single grid position (same
pipeline); in vivo values below 1.1 x floor are "at floor" (true size not resolved, only bounded above).
Cross-check: the Gaussian fit on the energy map (sigma_geo), with the earlier inclusion rule.

Writes ``invivo_dots/fits/summary.json`` (the original's diagnostic figures invivo_dots/figs/regions_*.png were cut).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dotmap_fits as F  # noqa: E402
from fu2026_letter_reply.paths import inputs, results  # noqa: E402

KEYS = ("d25", "d50")


def floors():
    m = np.zeros((F.N, F.N))
    m[4, 4] = 1.0
    r = F.regions(m)
    F.MAP = "energy"
    return {k: r[k]["diameter"] for k in KEYS}, F.fit(m)["sigma_geo"]


def pct(v):
    return dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))


def describe(rows, key, fl, min_rel):
    inc = [w for w in rows if w["rel"] > min_rel and key in w["CR"] and w["RD"][key]["ok"] and w["RM"][key]["ok"]
           and not w["RD"][key]["touches_border"] and not w["RM"][key]["touches_border"] and not w["RD"][key]["edge"]]
    out = dict(n=len(rows), n_reliable=int(sum(w["rel"] > min_rel for w in rows)), n_included=len(inc))
    if not inc:
        return out, inc
    dd = np.array([w["RD"][key]["diameter"] for w in inc])
    dm = np.array([w["RM"][key]["diameter"] for w in inc])
    c = [w["CR"][key] for w in inc]
    ratio = np.array([x["ratio"] for x in c])
    out.update(
        diameter_data=pct(dd), diameter_model=pct(dm), ratio=dict(**pct(ratio), share_gt1=float(np.mean(ratio > 1))),
        model_larger_beyond_ci=float(np.mean([x["size_off"] and x["ratio"] > 1 for x in c])),
        model_smaller_beyond_ci=float(np.mean([x["size_off"] and x["ratio"] < 1 for x in c])),
        distance=pct([x["distance"] for x in c]), centroid_off=float(np.mean([x["centroid_off"] for x in c])),
        centroid_r95=pct([x["centroid_r95"] for x in c]),
        data_at_floor=float(np.mean(dd < 1.1 * fl[key])), model_at_floor=float(np.mean(dm < 1.1 * fl[key])),
        r_map=pct([w["r_map"] for w in inc]))
    return out, inc


def line(name, q):
    if not q.get("n_included"):
        return f"{name}: {q.get('n_included', 0)}/{q['n']} included"
    return (f"{name}: {q['n_included']}/{q['n']} (reliable {q['n_reliable']}); data {q['diameter_data']['median']:.1f}, "
            f"model {q['diameter_model']['median']:.1f} deg; ratio {q['ratio']['median']:.2f} [{q['ratio']['q25']:.2f}, "
            f"{q['ratio']['q75']:.2f}], >1 {100 * q['ratio']['share_gt1']:.0f}%; beyond CI larger "
            f"{100 * q['model_larger_beyond_ci']:.0f}% smaller {100 * q['model_smaller_beyond_ci']:.0f}%; shift "
            f"{q['distance']['median']:.1f} [{q['distance']['q25']:.1f}, {q['distance']['q75']:.1f}] deg, beyond CI "
            f"{100 * q['centroid_off']:.0f}% (CI radius {q['centroid_r95']['median']:.1f}); at floor data "
            f"{100 * q['data_at_floor']:.0f}% model {100 * q['model_at_floor']:.0f}%; r_map {q['r_map']['median']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scans", nargs="+")
    ap.add_argument("--min-rel", type=float, default=0.5)
    args = ap.parse_args()
    rows = []
    for s in args.scans:
        r = json.loads(inputs("mouse", "invivo_dots", "fits", f"{s}.json").read_text())
        for u, v in r["neurons"].items():
            rows.append(dict(scan=s, unit=int(u), rel=v["reliability"], r_map=v["r_map"], RD=v["regions_data"],
                             RM=v["regions_model"], CR=v["compare_regions"], D=v["data"], M=v["model"],
                             B=v["boot"], C=v.get("compare")))
    fl, fl_gauss = floors()
    summary = dict(min_reliability=args.min_rel, floor_deg=fl, floor_sigma_geo_deg=fl_gauss, step_deg=F.STEP_DEG,
                   thresholds={}, gaussian_crosscheck={})
    print(f"resolution floor: d25 {fl['d25']:.1f}, d50 {fl['d50']:.1f} deg; grid step {F.STEP_DEG:.1f} deg; "
          f"reliability > {args.min_rel}")
    for key in KEYS:
        summary["thresholds"][key] = {}
        print(f"== {key}")
        for s in args.scans + ["pooled"]:
            q, _ = describe([w for w in rows if s == "pooled" or w["scan"] == s], key, fl, args.min_rel)
            summary["thresholds"][key][s] = q
            print("  " + line(s, q))
    # Gaussian cross-check (energy map, earlier rule)
    g = [w for w in rows if w["rel"] > args.min_rel and w["D"]["ok"] and w["M"]["ok"] and w["D"]["inside"]
         and not w["D"]["edge"] and w["C"] is not None]
    if g:
        ratio = np.array([w["C"]["ratio_sigma_geo"] for w in g])
        summary["gaussian_crosscheck"] = dict(n=len(g), ratio_sigma_geo=pct(ratio),
                                              distance=pct([w["C"]["distance"] for w in g]))
        print(f"== Gaussian cross-check: n {len(g)}, sigma_geo ratio {np.median(ratio):.2f}, shift "
              f"{np.median([w['C']['distance'] for w in g]):.1f} deg")
    results("mouse", "invivo_dots", "fits", "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
