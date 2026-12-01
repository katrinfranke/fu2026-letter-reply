"""MEI and surround sizes against the minimum response field and the summation field, per contrast.

    python analysis/2_field_sizes/size_comparison.py --species macaque --dataset D
    python analysis/2_field_sizes/size_comparison.py --species mouse --dataset D

Inputs per neuron: sizes (sizes.py: equal-area diameters of the MEI mask and of the MEI + facilitatory /
suppressive composite masks), mrf[c] (rf_mapping.py at --contrast c: 3-SD diameter of the sparse-noise fit),
and the summation field at contrast c (size_tuning.py + fit_size_tuning.py) by three rules: raw95 (95% of the
baseline-subtracted peak on the curve), fit95 (95% of the better DoG / RoG fit), fitpeak (fitted peak).
Contrasts: "mei" (the dataset's MEI contrast) and "100". Neurons whose sparse-noise fit fails at a contrast
are left out of that contrast's MRF comparisons; ``--good-mrf`` leaves out every neuron whose 100% fit fails
(it centres the grating search and the size tuning). Writes size_comparison.json (per neuron and medians) and prints
the medians.
"""
import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.fits import best

CONTRASTS = ("mei", "100")
RULES = ("raw95", "fit95", "fitpeak")
OBJECTS = ("mei", "facilitatory", "suppressive")

ap = cli.parser(__doc__)
cli.add_good_mrf(ap)
args = ap.parse_args()
ds = cli.dataset(args)
fits = ds.read_json("size_tuning_fits.json", {})
ids = cli.ids(ds, args)
excluded = sorted(set(ds.ids()) - set(ids))
rows = {}
for nid in ids:
    r = ds.load(nid, arrays=False)
    row = dict(index=r["index"], sizes={k: r["sizes"][k] for k in OBJECTS})
    for c in CONTRASTS:
        mrf = r.get("mrf", {}).get(c)
        st = r.get("size_tuning", {}).get(c)
        e = dict(mrf=mrf["diameter_deg"] if mrf and mrf["good"] else None, mrf_good=bool(mrf and mrf["good"]))
        if st and nid in fits and c in fits[nid]:
            b = best(fits[nid][c])
            e["gsf"] = dict(raw95=st["gsf95"], fit95=b["gsf95"], fitpeak=b["gsf"])
        row[c] = e
    rows[nid] = row


def ratio(num, den):
    return None if num is None or den is None or den <= 0 else num / den


def positive(v):
    return v if v is not None and v > 0 else None  # a GSF of 0 (a curve that never rises) is undefined


summary = {}
for c in CONTRASTS:
    S = {}
    vals = lambda f: [v for v in (f(row) for row in rows.values()) if v is not None]  # noqa: E731
    S["mrf"] = vals(lambda row: row[c]["mrf"])
    for rule in RULES:
        S[f"gsf_{rule}"] = vals(lambda row: positive(row[c].get("gsf", {}).get(rule)))
        S[f"gsf_{rule}/mrf"] = vals(lambda row: ratio(row[c].get("gsf", {}).get(rule), row[c]["mrf"]))
    for o in OBJECTS:
        S[f"{o}/mrf"] = vals(lambda row: ratio(row["sizes"][o], row[c]["mrf"]))
        for rule in RULES:
            S[f"{o}/gsf_{rule}"] = vals(lambda row: ratio(row["sizes"][o], row[c].get("gsf", {}).get(rule)))
    summary[c] = {k: dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                          n_above_1=int(sum(x > 1 for x in v)), n=len(v)) if v else None for k, v in S.items()}
sizes = {o: float(np.median([row["sizes"][o] for row in rows.values()])) for o in OBJECTS}
ds.write_json("size_comparison.json", dict(dataset=ds.name, good_mrf_only=args.good_mrf, excluded=excluded,
                                           medians_deg=sizes, summary=summary, neurons=rows))

undefined = {c: sorted(n for n, row in rows.items() if row[c].get("gsf") and not row[c]["gsf"]["fit95"] > 0) for c in CONTRASTS}
if any(undefined.values()):
    print("GSF undefined (curve never rises): " + "; ".join(f"{c}: {' '.join(v)}" for c, v in undefined.items() if v))
print(f"{ds.name}: {len(rows)} neurons" + (f" ({len(excluded)} with a failed 100% sparse-noise fit left out)" if excluded else "")
      + "; median sizes (deg): " + ", ".join(f"{o} {v:.2f}" for o, v in sizes.items()))
for c in CONTRASTS:
    s = summary[c]
    line = lambda k: f"{s[k]['median']:.2f} ({s[k]['n_above_1']}/{s[k]['n']} > 1)" if s.get(k) else "--"  # noqa: E731
    print(f"  contrast {c}: MRF {s['mrf']['median'] if s['mrf'] else float('nan'):.2f} deg (n {s['mrf']['n'] if s['mrf'] else 0}); "
          + ", ".join(f"GSF {rule} {s[f'gsf_{rule}']['median']:.2f}" for rule in RULES if s.get(f'gsf_{rule}')))
    for o in OBJECTS:
        print(f"    {o:<13} / MRF {line(f'{o}/mrf')}   / GSF fit95 {line(f'{o}/gsf_fit95')}   / GSF fitpeak {line(f'{o}/gsf_fitpeak')}")
    print(f"    GSF fit95 / MRF {line('gsf_fit95/mrf')}")
