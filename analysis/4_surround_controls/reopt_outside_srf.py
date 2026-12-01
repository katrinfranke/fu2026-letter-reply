"""Surrounds re-optimised outside the low-contrast summation field with Fu et al.'s original norm.

    CUDA_VISIBLE_DEVICES=0 python analysis/4_surround_controls/reopt_outside_srf.py \
        --neurons 26865-5-17:u6572 28543-3-18:u3544 ... [--tag _test]

Per neuron (top-75% slope sets, <scan>_fu_top75_n150_slope_mrf_gsf): Fu et al.'s facilitatory ("max") and suppressive
("min") surround optimised again on the paper model (Fu's recipe, mei_batched.optimize_surrounds), the MEI fixed,
contrast allowed only outside the MEI mask and outside a grey disk of the neuron's sRF_low (slope rule, MEI contrast;
summation_rule.json "slope") on the size-tuning centre (100% sparse-noise RF). Norm: Fu's full-field norm (surround SD
0.1 measured with weights 1 - mask over the whole surround area, so the restricted surround keeps Fu's total contrast;
mei_batched norm="full"). Scored on the paper model and the held-out seed sibling: MEI (masked), MEI + original
surround, the original surround blanked inside sRF_low, and MEI + re-optimised surround; change = R / R_MEI - 1 (%).
Writes results/mouse/reopt_outside_srf<tag>.{json,npz} (the original's preview sheet for <= 12 neurons is cut).
The letter: ``--scans <scan> --scale 1`` and ``--scale 1.25`` per scan -> reopt_outside_srf[_x1.25]_<scan> (analysis/4_surround_controls/run.sh).
"""
import argparse
import json
import time

import numpy as np

import fu2026_letter_reply.mouse  # noqa: F401,E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse.fu_twin import FuTwin  # noqa: E402
from fu2026_letter_reply.paths import results  # noqa: E402

SET = "{scan}_fu_top75_n150_slope_mrf_gsf"
KINDS = {"facilitatory": "max", "suppressive": "min"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neurons", nargs="+", default=None, help="scan:uID")
    ap.add_argument("--scans", nargs="+", default=None, help="every neuron of these scans with a slope field; one output per scan")
    ap.add_argument("--batch", type=int, default=50, help="neurons per optimisation batch (GPU memory is shared)")
    ap.add_argument("--norm", choices=("full", "allowed"), default="full")
    ap.add_argument("--scale", type=float, default=1.0, help="grey disk = scale x sRF_low (e.g. 1.25)")
    ap.add_argument("--set", default=SET, help="dataset name pattern (30746-2-11: '{scan}_fu_n150_slope_mrf_gsf', Fu's own 150 neurons)")
    ap.add_argument("--roles", nargs="+", default=["cnn", "seedsib"], help="twins to score on (30746-2-11 has no seed sibling: cnn)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.scale != 1:
        args.tag += f"_x{args.scale:g}"
    by_scan = {}
    if args.scans:
        for scan in args.scans:
            rule = Dataset("mouse", args.set.format(scan=scan)).read_json("summation_rule.json")["neurons"]
            by_scan[scan] = sorted(u for u, v in rule.items() if v.get("slope") is not None and np.isfinite(v["slope"]))
    for k in args.neurons or []:
        s, u = k.split(":")
        by_scan.setdefault(s, []).append(u)
    for scan, units in by_scan.items():
        tag = args.tag + (f"_{scan}" if (args.scans or len(by_scan) > 1) else "")
        run_scan(scan, units, args, tag)


def run_scan(scan, units, args, tag):
    if True:
        out, arrays = {}, {}
        t0 = time.time()
        ds = Dataset("mouse", args.set.format(scan=scan))
        rule = ds.read_json("summation_rule.json")["neurons"]
        recs = [ds.load(u) for u in units]
        idx = [int(r["index"]) for r, _ in recs]
        meis = [a["mei"] for _, a in recs]
        masks = [a["mask"] for _, a in recs]
        disks = []
        for (r, a), u in zip(recs, units):
            x0, y0 = G.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=0.5)
            # hard disk in deg, as the pipeline's blanking (stimuli.disk; G.disk takes pixel coordinates: the first test used
            # it with degrees, which misplaced the disk)
            disks.append(stimuli.disk(G, x0, y0, args.scale * rule[u]["slope"] / 2))
        allowed = [(1 - m) * (1 - d) for m, d in zip(masks, disks)]
        paper = FuTwin(scan, role="cnn")
        reopt = {k: [] for k in KINDS}
        for b in range(0, len(units), args.batch):
            sl = slice(b, b + args.batch)
            for kind, obj in KINDS.items():
                full, _ = paper.optimize_surrounds(idx[sl], meis[sl], masks[sl], allowed=allowed[sl], objective=obj, norm=args.norm)
                reopt[kind] += list(full)
            log(f"{scan}: {min(b + args.batch, len(units))}/{len(units)} neurons re-optimised ({time.time() - t0:.0f} s)")
        reopt = {k: np.stack(v) for k, v in reopt.items()}
        imgs = []
        for j, ((r, a), d) in enumerate(zip(recs, disks)):
            centre = a["mei"] * a["mask"]
            row = [centre]
            for kind in KINDS:
                orig = a[kind]
                row += [orig, centre + (orig - centre) * (1 - d), reopt[kind][j]]
            imgs.append(np.stack(row))
        scores = {}
        for role in args.roles:
            tw = paper if role == "cnn" else FuTwin(scan, role="seedsib")
            scores[role] = [tw.respond(im, [i])[:, 0] for im, i in zip(imgs, idx)]
        for j, u in enumerate(units):
            key = f"{scan}:{u}"
            e = dict(si=rule[u].get("si100"), srf_low=rule[u]["slope"], mei=float(recs[j][1]["mask"].sum()),
                     allowed_frac=float(allowed[j].sum() / (1 - masks[j]).sum()))
            for role in scores:
                R = scores[role][j]
                pct = 100 * (R[1:] / R[0] - 1)
                e[role] = dict(fac_original=float(pct[0]), fac_blanked=float(pct[1]), fac_reopt=float(pct[2]),
                               sup_original=float(pct[3]), sup_blanked=float(pct[4]), sup_reopt=float(pct[5]))
            # SD of the surround over the whole surround area (Fu's norm) and in the allowed region
            sur = reopt["facilitatory"][j] - meis[j] * masks[j]
            w = 1 - masks[j]
            e["fac_reopt_sd_full"] = float(np.sqrt(((sur - (sur * w).sum() / w.sum()) ** 2 * w).sum() / w.sum()))
            out[key] = e
            arrays[key.replace(":", "_")] = imgs[j]
            arrays[key.replace(":", "_") + "_disk"] = disks[j]
            ev = e.get("seedsib", e[args.roles[0]])
            log(f"  {key} SI {e['si']:.2f} sRF_low {e['srf_low']:.0f} deg (allowed {e['allowed_frac'] * 100:.0f}% of the surround): seed sibling "
                f"fac original {ev['fac_original']:+.1f}%, blanked {ev['fac_blanked']:+.1f}%, re-optimised "
                f"{ev['fac_reopt']:+.1f}% | sup {ev['sup_original']:+.1f} / {ev['sup_blanked']:+.1f} / "
                f"{ev['sup_reopt']:+.1f}% | paper model fac re-opt {e['cnn']['fac_reopt']:+.1f}%, sup {e['cnn']['sup_reopt']:+.1f}%")
        results("mouse", f"reopt_outside_srf{tag}.json").write_text(json.dumps(dict(norm=args.norm, scale=args.scale, neurons=out), indent=1))
        np.savez_compressed(results("mouse", f"reopt_outside_srf{tag}.npz"), **arrays)



if __name__ == "__main__":
    main()
