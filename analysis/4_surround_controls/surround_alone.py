"""The optimised surround presented alone, without the MEI: the Letter's missing control (its Fig. S1h).

    python analysis/4_surround_controls/surround_alone.py --species macaque --dataset fu2026_v1_mrf_gsf [--limit N]
    python analysis/4_surround_controls/surround_alone.py --species mouse --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf_seedsib

Every neuron in size_comparison.json. On grey, each optimised surround alone (whole), and its part beyond a disk on
the size-tuning centre of the MEI-contrast GSF95, the fitted peak, or the hybrid field (common.hybrid). As content
controls the facilitatory surround's part beyond each disk is replaced by 10 phase scrambles and by the preferred
iso-oriented grating of the same RMS, also alone. Read-out: the drive above grey as a share of the masked MEI's
drive above grey (common.surround.surround_alone). Writes surround_alone.json.
"""
import numpy as np

from fu2026_letter_reply.common import cli
from fu2026_letter_reply.common.hybrid import dataset_rule
from fu2026_letter_reply.common.surround import surround_alone

ap = cli.parser(__doc__)
ap.add_argument("--limit", type=int, default=None, help="first N neurons only (a test)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
ds, twin = cli.dataset(args), cli.twin(args)
g = twin.geometry
rules = dataset_rule(ds, g)
ids = list(rules)[: args.limit]
out = {}
for n, nid in enumerate(ids):
    r, a = ds.load(nid)
    x0, y0 = g.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
    st = r["size_tuning"]["mei"]
    ori, sf = (st["ori"], st["sf_cpd"]) if "ori" in st else (r["grating"]["ori"], r["grating"]["sf_cpd"])
    rule = rules[nid]
    disks = dict(gsf95=rule["fit95"], peak=rule["fitpeak"], hybrid=rule["hybrid"], slope=rule.get("slope"))
    disks = {k: v for k, v in disks.items() if v is not None and np.isfinite(v)}  # slope: main-text rule
    res = surround_alone(twin, r["index"], a["mei"], a["mask"], {k: a[k] for k in ("facilitatory", "suppressive")},
                         x0, y0, disks, ori, sf, np.random.default_rng(args.seed + r["index"]))
    res["rule"] = rule["rule"]
    res["facilitation_pct"] = r["surrounds"]["facilitatory"]["modulation_pct"]
    out[nid] = res
    if (n + 1) % 50 == 0:
        cli.log(f"{n + 1}/{len(ids)}")
ds.write_json("surround_alone.json" if args.limit is None else f"surround_alone_test{args.limit}.json", dict(neurons=out))
med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")  # noqa: E731
for kind in ("facilitatory", "suppressive"):
    cli.log(f"{ds.name} {kind} alone, drive as share of the MEI's: " + ", ".join(
        f"{c} {med([o['alone'][kind][c]['share'] for o in out.values() if c in o['alone'][kind]]):.3f}" for c in ("full", "gsf95", "peak", "hybrid", "slope")))
for ctrl in ("scrambled", "grating_iso"):
    cli.log(f"{ds.name} {ctrl} alone: " + ", ".join(
        f"{c} {med([np.median([d['share'] for d in o['alone'][ctrl][c]]) for o in out.values() if c in o['alone'].get(ctrl, {})]):.3f}"
        for c in ("gsf95", "peak", "hybrid", "slope")))
