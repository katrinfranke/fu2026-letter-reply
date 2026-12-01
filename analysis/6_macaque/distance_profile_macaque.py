"""Facilitation and suppression against distance on Fu et al.'s macaque V1 twin, split by SI: the analysis of
analysis/4_surround_controls/distance_profile.py and distance_profile_pooled.py.

    python analysis/6_macaque/distance_profile_macaque.py [--dataset fu2026_v1_mrf_gsf]

Neurons: every neuron of the dataset with a finite SI at 100% (summation_rule.json) and peak-rule fields
(size_comparison.json; sRF_low = fitted peak of the MEI-contrast curve, sRF_high = of the 100% curve). Stimuli: the
stored MEI (x its mask) and the stored facilitatory and suppressive composites (records/<id>.npz), surround = composite
- masked MEI. Distance = diameter of a disk on the sparse-noise RF centre (100%), / sRF_low. Measures, MEI kept in all:
the surround set to grey inside diameter R; only the ring R to R + 0.25 kept, as optimised and rescaled to RMS 0.1
(the surround SD of Fu's recipe) over the ring's pixels inside the image. Rings are clipped by the image (2.67 deg);
their coverage (pixels inside / full annulus area) is stored and median curves are drawn only where the median
coverage is >= 0.5. Responses on the shipped twin (5-member ensemble, the model the stimuli were optimised on; no
held-out evaluator exists for the macaque).

Writes results/macaque/<out>.json (the original's diagnostic figure, which also drew the Letter's models, is cut).
"""
import argparse
import json
import time

import numpy as np

from fu2026_letter_reply.common import stimuli
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.macaque import GEOMETRY as G, UNITS as U
from fu2026_letter_reply.macaque.twin import MacaqueTwin
from fu2026_letter_reply.paths import results

R_BEYOND = np.round(np.arange(0, 2.5001, 0.125), 3)
R_RING = np.round(np.arange(0, 2.2501, 0.25), 3)
RING_WIDTH, MATCHED_RMS = 0.25, 0.1
KINDS = ("facilitatory", "suppressive")
BINS = [(-np.inf, 0.05, "SI < 0.05"), (0.05, 0.1, "0.05-0.1"), (0.1, 0.2, "0.1-0.2"), (0.2, 0.3, "0.2-0.3"),
        (0.3, np.inf, "SI >= 0.3")]
MEASURES = (("beyond", "surround kept beyond R"), ("ring_matched", "ring alone, matched RMS 0.1"),
            ("ring_raw", "ring alone, as optimized"))


def neuron_profile(twin, i, centre, comp, x0, y0, srf_low):
    s = comp - centre
    beyond = [centre + s * (1 - stimuli.disk(G, x0, y0, r * srf_low / 2)) for r in R_BEYOND]
    raw, matched, cover = [], [], []
    px_area = G.deg_per_px ** 2
    for r in R_RING:
        ring = stimuli.annulus(G, x0, y0, r * srf_low / 2, (r + RING_WIDTH) * srf_low / 2)
        part, n = s * ring, ring.sum()
        rms = np.sqrt((part ** 2).sum() / n) if n else 0.0
        raw.append(centre + part)
        matched.append(np.clip(centre + part * (MATCHED_RMS / rms if rms > 1e-9 else 0), U.pixel_min, U.pixel_max))
        full = np.pi * (((r + RING_WIDTH) * srf_low / 2) ** 2 - (r * srf_low / 2) ** 2) / px_area
        cover.append(float(n / full))
    imgs = np.asarray([centre] + beyond + raw + matched, np.float32)
    R = twin.respond(imgs, [i])[:, 0]
    m = 100 * (R[1:] / R[0] - 1)
    nb, nr = len(R_BEYOND), len(R_RING)
    return dict(beyond=m[:nb].tolist(), ring_raw=m[nb:nb + nr].tolist(), ring_matched=m[nb + nr:].tolist()), cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fu2026_v1_mrf_gsf")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--field", choices=("fitpeak", "slope"), default="fitpeak",
                    help="unit of distance: fitted peak (peak rule) or the slope-rule field (5%%/deg for the macaque; "
                         "summation_rule.json 'slope' / 'slope100'; main text)")
    ap.add_argument("--twin", choices=("shipped", "seedsib"), default="shipped",
                    help="model that scores the stimuli: the shipped twin (made them) or the seed sibling (held out)")
    ap.add_argument("--out", default="distance_profile_macaque", help="output stem (results/macaque/<out>.json)")
    args = ap.parse_args()
    if args.field == "slope":
        fields = lambda n: (rule[n]["slope"], rule[n]["slope100"])  # noqa: E731
    else:
        fields = lambda n: (comp[n]["mei"]["gsf"]["fitpeak"], comp[n]["100"]["gsf"]["fitpeak"])  # noqa: E731
    t0 = time.time()
    ds = Dataset("macaque", args.dataset)
    rule, comp = ds.read_json("summation_rule.json")["neurons"], ds.read_json("size_comparison.json")["neurons"]
    ids = sorted(n for n, v in rule.items() if v["si100"] is not None and np.isfinite(v["si100"]) and n in comp
                 and all(np.isfinite(fields(n))))[:args.limit]
    twin = MacaqueTwin(role=args.twin)
    res = dict(dataset=args.dataset, field=args.field, twin=args.twin, neurons=ids, r_beyond=R_BEYOND.tolist(), r_ring=R_RING.tolist(), ring_width=RING_WIDTH,
               si100=[], srf_low=[], srf_high=[], ring_cover=[], per_neuron={k: {m: [] for m, _ in MEASURES} for k in KINDS})
    for j, n in enumerate(ids):
        rec, arr = ds.load(n)
        x0, y0 = G.px_to_deg(rec["rf"]["x"], rec["rf"]["y"], px_origin=twin.px_origin)
        lo, hi = fields(n)
        centre = arr["mei"] * arr["mask"]
        for kind in KINDS:
            prof, cover = neuron_profile(twin, rec["index"], centre, arr[kind], x0, y0, lo)
            for m in prof:
                res["per_neuron"][kind][m].append(prof[m])
        res["si100"].append(rule[n]["si100"]); res["srf_low"].append(lo); res["srf_high"].append(hi)
        res["ring_cover"].append(cover)
        if j % 50 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {j}/{len(ids)}", flush=True)
    si, ratio = np.array(res["si100"]), np.array(res["srf_high"]) / np.array(res["srf_low"])
    cover = np.array(res["ring_cover"])
    res["bins"] = {}
    for lo_, hi_, lab in BINS:
        sel = (si >= lo_) & (si < hi_)
        if not sel.any():
            continue
        q = [float(v) for v in np.nanpercentile(ratio[sel], [25, 50, 75])]
        res["bins"][lab] = dict(n=int(sel.sum()), srf_high_over_low=dict(q25=q[0], median=q[1], q75=q[2]),
                                ring_cover=np.median(cover[sel], 0).tolist(),
                                **{k: {m: np.nanmedian(np.asarray(res["per_neuron"][k][m])[sel], 0).tolist() for m, _ in MEASURES}
                                   for k in KINDS})
    results("macaque", f"{args.out}.json").write_text(json.dumps(res, indent=1))
    rb, rr = R_BEYOND, R_RING + RING_WIDTH / 2

    def at(curve, xs, x):
        return curve[int(np.argmin(np.abs(np.asarray(xs) - x)))]
    for kind in KINDS:
        print(f"\n{len(ids)} neurons, {kind} (%), medians: full | kept beyond R=1 / 1.5 / 2 | matched ring 1.1 / 1.6 / 2.1 | sRF_high/low | ring cover 1.1/1.6/2.1")
        for lab, b in res["bins"].items():
            c = b[kind]
            print(f"{lab:10s} {b['n']:4d} | {c['beyond'][0]:+6.1f} | " + " / ".join(f"{at(c['beyond'], rb, x):+6.1f}" for x in (1, 1.5, 2))
                  + " | " + " / ".join(f"{at(c['ring_matched'], rr, x):+5.2f}" for x in (1.125, 1.625, 2.125))
                  + f" | {b['srf_high_over_low']['median']:.2f} | " + " / ".join(f"{at(b['ring_cover'], rr, x):.2f}" for x in (1.125, 1.625, 2.125)))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
