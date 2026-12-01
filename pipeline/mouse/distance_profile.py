"""Facilitation and suppression against distance from the RF centre, in units of each neuron's summation field.

    CUDA_VISIBLE_DEVICES=0 python pipeline/mouse/distance_profile.py \
        --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf [--n 10] [--si-min 0.1] [--stages 3] [--null gauss gauss_norm]

The letter (Fig. 1d, f; run/mouse_controls.sh): every neuron, stored surrounds, slope-rule fields, Fu's stimuli scored
on the seed sibling: ``--n 0 --si-min -1 --stages 0 --kinds <kind> --null [gauss gauss_norm] --field slope
--sibling seedsib --out distance_profile_top75_slope_seedsib[_sup]_<scan>`` (null twins for 26865-5-17 only).

Neurons: ``--n`` drawn at random (seed 0) among those with SI at 100% >= ``--si-min`` (summation_rule.json); fields by
the peak rule (sRF_low = fitted peak of the MEI-contrast curve). Distance = diameter of the disk on the sparse-noise
RF centre, divided by sRF_low. Per neuron, surround kind (facilitatory, suppressive) and surround version (Fu's stored
surround, and the same grown outward ``--stages`` times as in surround_expansion.py):

- beyond R: the surround set to gray inside the disk of diameter R x sRF_low (R = 0 to 2.5, step 0.125), MEI kept;
- ring: only the annulus between diameters R and R + 0.25 (x sRF_low) kept, as optimized (raw) and with the ring's
  content rescaled to RMS 0.1 over the ring's pixels (matched contrast; clipped to the pixel range), and the ring's
  share of the surround's contrast energy.

Modulation = response / masked-MEI response - 1, on Fu's paper model and the sibling CNN. Null twins (``--null``,
26865-5-17, ``--n`` random neurons each, their own fields from null_pipeline.json): the stored surrounds only, on the
twin and the ground truth (and with ``--null-sibling`` on a held-out sibling twin). Writes results/mouse/distance_profile_<scan>.json and results/figs/distance_profile_<scan>.png.
"""
import argparse
import json
import time

import numpy as np
from scipy import ndimage

from fu2026_letter_reply.common import stimuli
from fu2026_letter_reply.common.energy import energy_region
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.mouse import GEOMETRY as G
from fu2026_letter_reply.mouse.fu_twin import FuTwin
from fu2026_letter_reply.common.size_tuning import slope_field
from fu2026_letter_reply.paths import inputs, models, results

KINDS = {"facilitatory": "max", "suppressive": "min"}
R_BEYOND = np.round(np.arange(0, 2.5001, 0.125), 3)
R_RING = np.round(np.arange(0, 2.2501, 0.25), 3)
RING_WIDTH = 0.25
MATCHED_RMS = 0.1


def own(twin, images, idx):
    R = twin.respond(np.asarray(images, np.float32), list(idx))
    return R[np.arange(len(idx)), np.arange(len(idx))]


def stimuli_for(centre, comp, x0, y0, srf_low, units):
    """Images (beyond R, raw ring, matched ring) for one neuron and one composite, and the ring energy shares."""
    s = comp - centre
    e = float((s ** 2).sum())
    beyond = [centre + s * (1 - stimuli.disk(G, x0, y0, r * srf_low / 2)) for r in R_BEYOND]
    raw, matched, share, npx = [], [], [], []
    for r in R_RING:
        ring = stimuli.annulus(G, x0, y0, r * srf_low / 2, (r + RING_WIDTH) * srf_low / 2)
        part = s * ring
        n = ring.sum()
        rms = np.sqrt((part ** 2).sum() / n) if n else 0.0
        raw.append(centre + part)
        matched.append(np.clip(centre + part * (MATCHED_RMS / rms if rms > 1e-9 else 0), units.pixel_min, units.pixel_max))
        share.append(float((part ** 2).sum() / e))
        npx.append(float(n))
    return beyond, raw, matched, share, npx


def grow(twin, idx, comps, objective, stages):
    """surround_expansion.py's stage-wise growth: fix the composite (95%-energy region, 1-px blur), optimize outside."""
    comps = np.array(comps)
    for _ in range(stages):
        masks = np.stack([np.clip(ndimage.gaussian_filter(energy_region(c).astype(np.float32), 1), 0, 1) for c in comps])
        comps, _ = twin.optimize_surrounds(list(idx), list(comps), list(masks), objective=objective)
    return comps


def profile(models, centres, comps, xy, srfs, idx, units):
    """{model: {measure: (n_neurons, n_R) modulation %}} plus ring energy shares and pixel counts."""
    out, shares, npxs = {m: {"beyond": [], "ring_raw": [], "ring_matched": []} for m in models}, [], []
    base = {m: own(t, centres, idx) for m, t in models.items()}
    for j, i in enumerate(idx):
        beyond, raw, matched, share, npx = stimuli_for(centres[j], comps[j], *xy[j], srfs[j], units)
        shares.append(share)
        npxs.append(npx)
        for m, t in models.items():
            for name, imgs in (("beyond", beyond), ("ring_raw", raw), ("ring_matched", matched)):
                R = t.respond(np.asarray(imgs, np.float32), [i])[:, 0]
                out[m][name].append((100 * (R / base[m][j] - 1)).tolist())
    return out, shares, npxs


def med(rows):
    return np.nanmedian(np.asarray(rows, float), axis=0).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--si-min", type=float, default=0.1)
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--null", nargs="*", default=["gauss", "gauss_norm"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    ap.add_argument("--null-n", type=int, default=None, help="null-twin neurons (default --n; 0 = all)")
    ap.add_argument("--no-fu", action="store_true", help="null twins only")
    ap.add_argument("--null-arch", choices=("fu",), default="fu",
                    help="null twins of Fu's architecture (models/null_fu); the old twins (twin) are cut")
    ap.add_argument("--out", default=None, help="output stem (default distance_profile_<scan>)")
    ap.add_argument("--field", choices=("fitpeak", "slope"), default="fitpeak",
                    help="the unit of distance: the fitted peak (peak rule) or the slope-rule field (main text; "
                         "common.size_tuning.slope_field, every neuron; null neurons from their stored curves)")
    ap.add_argument("--sibling", choices=("seedsib", "sibling"), default="seedsib",
                    help="held-out model for Fu's stimuli (stored under 'sibling'): seedsib = the paper configuration with new "
                         "seeds (main), sibling = Fu's other configuration (gamma_input 50 vs 100)")
    ap.add_argument("--null-sibling", default=None, metavar="SUFFIX",
                    help="also score the null twins' stimuli on the held-out sibling in models/.../<tag>_<SUFFIX> "
                         "(null_train.py --out-suffix), with the twin's RF centre and sRF_low, as the sibling CNN for Fu's model")
    args = ap.parse_args()
    t0 = time.time()
    scan = args.dataset.split("_fu")[0]
    ds = Dataset("mouse", args.dataset)
    rule, comp = ds.read_json("summation_rule.json")["neurons"], ds.read_json("size_comparison.json")["neurons"]
    cand = sorted(n for n, v in rule.items() if np.isfinite(v["si100"]) and v["si100"] >= args.si_min and n in comp)
    ids = cand if args.n == 0 or args.no_fu else \
        sorted(np.random.default_rng(args.seed).choice(cand, min(args.n, len(cand)), replace=False).tolist())
    if args.no_fu:
        ids = []
    recs = [ds.load(n) for n in ids]
    idx = [r["index"] for r, _ in recs]
    centres = np.stack([a["mei"] * a["mask"] for _, a in recs]) if recs else None
    xy = [G.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=0.5) for r, _ in recs]
    if args.field == "slope":
        ids = [n for n in ids if np.isfinite(rule[n]["slope"]) and np.isfinite(rule[n]["slope100"])]
        recs = [ds.load(n) for n in ids]
        idx = [r["index"] for r, _ in recs]
        centres = np.stack([a["mei"] * a["mask"] for _, a in recs]) if recs else None
        xy = [G.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=0.5) for r, _ in recs]
        srf_low = [rule[n]["slope"] for n in ids]
        srf_high = [rule[n]["slope100"] for n in ids]
    else:
        srf_low = [comp[n]["mei"]["gsf"]["fitpeak"] for n in ids]
        srf_high = [comp[n]["100"]["gsf"]["fitpeak"] for n in ids]
    paper, sib = (FuTwin(scan), FuTwin(scan, role=args.sibling)) if ids else (None, None)
    models = {"paper": paper, "sibling": sib}
    res = dict(dataset=args.dataset, field=args.field, sibling_role=args.sibling, neurons=ids, si100=[rule[n]["si100"] for n in ids], srf_low=srf_low, srf_high=srf_high,
               r_beyond=R_BEYOND.tolist(), r_ring=R_RING.tolist(), ring_width=RING_WIDTH, fu={}, null={})
    for kind in (args.kinds if ids else []):
        objective = KINDS[kind]
        stored = np.stack([a[kind] for _, a in recs])
        versions = [("stored", stored)]
        if args.stages > 0:
            versions.append((f"grown{args.stages}", grow(paper, idx, stored, objective, args.stages)))
        for version, comps in versions:
            prof, shares, npx = profile(models, centres, comps, xy, srf_low, idx, paper.units)
            res["fu"][f"{kind}/{version}"] = dict(per_neuron=prof, ring_energy_share=shares, ring_px=npx,
                                                  median={m: {k: med(v) for k, v in p.items()} for m, p in prof.items()},
                                                  ring_energy_share_median=med(shares))
            m = res["fu"][f"{kind}/{version}"]["median"]
            k1 = list(R_BEYOND).index(1.0)
            print(f"[{time.strftime('%H:%M:%S')}] {kind}/{version}: beyond 1 x sRF_low paper {m['paper']['beyond'][k1]:+.1f}%, "
                  f"sibling {m['sibling']['beyond'][k1]:+.1f}%", flush=True)
    for tag in args.null:
        from fu2026_letter_reply.mouse.ground_truth import GroundTruthTwin
        from fu2026_letter_reply.mouse.null import null_twin
        mdir = models("null_fu", "26865-5-17", tag)  # its results are read per file with the overlay (inputs)
        z = np.load(mdir / "ground_truth.npz")
        nt = null_twin("26865-5-17", mdir, len(z["filters"]), args.null_arch)
        truth = GroundTruthTwin.from_npz(z, nt.units)
        sib = None
        if args.null_sibling:
            sdir = models("null_fu", "26865-5-17", f"{tag}_{args.null_sibling}")
            zs = np.load(sdir / "ground_truth.npz")
            assert np.array_equal(zs["responses"], z["responses"]), "sibling trained on other responses"
            sib = null_twin("26865-5-17", sdir, len(z["filters"]), args.null_arch)
        P = json.loads(inputs("null_fu", "26865-5-17", tag, "null_pipeline.json").read_text())["neurons"]
        im = np.load(inputs("null_fu", "26865-5-17", tag, "images.npz"))
        nn = args.n if args.null_n is None else args.null_n
        rows = np.arange(len(im["index"])) if nn == 0 else \
            np.sort(np.random.default_rng(args.seed).choice(len(im["index"]), nn, replace=False))
        nidx = [int(im["index"][j]) for j in rows]
        ncent = np.stack([im["mei"][j] * im["mei_mask"][j] for j in rows])
        nxy = [G.px_to_deg(P[str(i)]["protocol_twin"]["rf"]["x"], P[str(i)]["protocol_twin"]["rf"]["y"], px_origin=0.5) for i in nidx]
        def null_field(prot, i):  # the null pipeline's MEI-contrast curve (best phase, 0-35 deg, 41 radii)
            st = P[str(i)][prot]["size_tuning"]["mei"]
            if args.field == "slope":
                d = slope_field(np.linspace(0, 35, 41), st["curve"], G.max_disk_radius_deg)["diameter"]
                return d if np.isfinite(d) else st["peak"]  # a curve that never rises: fall back to the peak (logged)
            return st["peak"]
        nsrf = [null_field("protocol_twin", i) for i in nidx]
        # the ground truth with its OWN RF centre and sRF_low (null_pipeline protocol_truth), the twin with the twin's
        txy = [G.px_to_deg(P[str(i)]["protocol_truth"]["rf"]["x"], P[str(i)]["protocol_truth"]["rf"]["y"], px_origin=0.5) for i in nidx]
        tsrf = [null_field("protocol_truth", i) for i in nidx]
        for kind in args.kinds:
            comps = np.stack([im[kind][j] for j in rows])
            prof, shares, npx = profile({"twin": nt}, ncent, comps, nxy, nsrf, nidx, nt.units)
            tprof, tshares, _ = profile({"truth": truth}, ncent, comps, txy, tsrf, nidx, nt.units)
            prof.update(tprof)
            if sib is not None:
                sprof, _, _ = profile({"sibling": sib}, ncent, comps, nxy, nsrf, nidx, nt.units)
                prof.update(sprof)
            res["null"][f"{tag}/{kind}"] = dict(neurons=nidx, srf_low=nsrf, srf_low_truth=tsrf, ring_energy_share_truth=tshares,
                                                per_neuron=prof, ring_energy_share=shares,
                                                si100=[P[str(i)].get("si100_twin") for i in nidx],
                                                median={m: {k: med(v) for k, v in p.items()} for m, p in prof.items()},
                                                ring_energy_share_median=med(shares))
        print(f"[{time.strftime('%H:%M:%S')}] null {tag} done", flush=True)
    stem = args.out or f"distance_profile_{scan}"
    results("mouse", f"{stem}.json").write_text(json.dumps(res, indent=1))
    if ids:
        figure(res, scan, args.stages, stem)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def figure(res, scan, stages, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rb, rr = np.array(res["r_beyond"]), np.array(res["r_ring"]) + RING_WIDTH / 2
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    styles = [("fu", "stored", "paper", "k", "-", "Fu model, stored"), ("fu", "stored", "sibling", "0.5", "-", "sibling, stored"),
              ("fu", f"grown{stages}", "paper", "tab:blue", "--", f"Fu model, grown x{stages}"),
              ("fu", f"grown{stages}", "sibling", "tab:cyan", "--", f"sibling, grown x{stages}"),
              ("null", "gauss", "twin", "tab:red", ":", "null A twin"), ("null", "gauss_norm", "twin", "tab:orange", ":", "null B twin")]
    for row, kind in enumerate(("facilitatory", "suppressive")):
        if not any(k.startswith(kind) or k.endswith(kind) for k in list(res["fu"]) + list(res["null"])):
            continue
        for src, ver, model, c, ls, lab in styles:
            key = f"{kind}/{ver}" if src == "fu" else f"{ver}/{kind}"
            if key not in res[src]:
                continue
            m = res[src][key]["median"][model]
            ax[row, 0].plot(rb, m["beyond"], color=c, ls=ls, label=lab)
            ax[row, 1].plot(rr, m["ring_matched"], color=c, ls=ls)
            ax[row, 2].plot(rr, m["ring_raw"], color=c, ls=ls)
        for a, t in zip(ax[row], ("surround kept beyond R", "ring alone, matched RMS 0.1", "ring alone, as optimized")):
            a.axhline(0, color="0.8", lw=0.8)
            a.axvline(1, color="0.8", lw=0.8)
            a.set_xlabel("distance / sRF_low (diameter)")
            a.set_ylabel(f"{kind[:3]}. modulation (%)")
            a.set_title(t, fontsize=9)
    ax[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{scan}: {len(res['neurons'])} neurons with SI >= 0.1 (medians); median sRF_high / sRF_low = "
                 f"{np.median(np.array(res['srf_high']) / np.array(res['srf_low'])):.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(results("figs", f"{stem}.png"), dpi=120)


if __name__ == "__main__":
    main()
