"""Null models: facilitatory surround re-optimised outside the twin's slope-rule sRF_low (1x), as reopt_outside_srf.py does
for Fu et al.'s neurons (for panel f, full vs re-optimised, Fu's neurons vs Models A and B).

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python analysis/5_null_models/null_reopt_slope.py \
        [--tags gauss gauss_norm] [--batch 40]

Per null model (26865-5-17 geometry, 150 neurons of null_pipeline's images.npz): the twin's MEI and mask fixed; contrast
allowed only outside the MEI mask and outside a grey disk of the twin's sRF_low (slope rule 0.1%/deg on the twin's
MEI-contrast curve, protocol_twin, as distance_profile.py --field slope; peak if the curve never rises) on the twin's RF
centre; Fu's recipe on the twin (FuTwin.optimize_surrounds, objective max, norm "full": surround SD 0.1 over the whole
surround area, as reopt_outside_srf.py). Scored on the null sibling (<tag>_sib, the proxy evaluator, as the seed sibling
for Fu's neurons), the twin (optimised on) and the simulated neuron (ground truth): MEI alone, MEI + stored facilitatory
surround (full), MEI + re-optimised surround; change = R / R_MEI - 1 (%).
Writes results/mouse/null_reopt_slope.json and results/mouse/null_reopt_slope_images.npz.
--objective min (panel g: Models A/B for suppression too): the suppressive surround instead
(Fu's "min", stored = images.npz "suppressive"), written to null_reopt_slope_sup.json / null_reopt_slope_sup_images.npz.
"""
import argparse
import json
import time

import numpy as np

import fu2026_letter_reply.mouse  # noqa: F401
from fu2026_letter_reply.common import stimuli
from fu2026_letter_reply.common.size_tuning import slope_field
from fu2026_letter_reply.mouse import GEOMETRY as G
from fu2026_letter_reply.mouse.ground_truth import GroundTruthTwin
from fu2026_letter_reply.mouse.null import null_dirs, null_input, null_twin
from fu2026_letter_reply.paths import models, results

SCAN = "26865-5-17"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def own(model, images, idx):
    R = model.respond(np.asarray(images, np.float32), list(idx))
    return R[np.arange(len(idx)), np.arange(len(idx))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["gauss", "gauss_norm"])
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--objective", choices=("max", "min"), default="max")
    args = ap.parse_args()
    out, imgs = {}, {}
    sfx = "" if args.objective == "max" else "_sup"
    stored_key = "facilitatory" if args.objective == "max" else "suppressive"
    fp = results("mouse", f"null_reopt_slope{sfx}.json")
    for tag in args.tags:
        t0 = time.time()
        mdir, _ = null_dirs(SCAN, tag, "fu")
        z = np.load(mdir / "ground_truth.npz")
        twin = null_twin(SCAN, mdir, len(z["filters"]), "fu")
        sdir = models("null_fu", SCAN, f"{tag}_sib")
        zs = np.load(sdir / "ground_truth.npz")
        assert np.array_equal(zs["responses"], z["responses"]), "sibling trained on other responses"
        sib = null_twin(SCAN, sdir, len(z["filters"]), "fu")
        truth = GroundTruthTwin.from_npz(z, twin.units)
        P = json.loads(null_input(SCAN, tag, "null_pipeline.json").read_text())["neurons"]
        im = np.load(null_input(SCAN, tag, "images.npz"))
        idx = [int(i) for i in im["index"]]
        srf, fallback, allowed = [], 0, []
        for j, i in enumerate(idx):
            p = P[str(i)]["protocol_twin"]
            st = p["size_tuning"]["mei"]
            d = slope_field(np.linspace(0, 35, 41), st["curve"], G.max_disk_radius_deg)["diameter"]
            if not np.isfinite(d):
                d, fallback = st["peak"], fallback + 1
            srf.append(float(d))
            x0, y0 = G.px_to_deg(p["rf"]["x"], p["rf"]["y"], px_origin=0.5)
            allowed.append((1 - im["mei_mask"][j]) * (1 - stimuli.disk(G, x0, y0, d / 2)))
        log(f"{tag}: {len(idx)} neurons, twin sRF_low (slope) median {np.median(srf):.1f} deg ({fallback} peak fallbacks)")
        reopt = []
        for b in range(0, len(idx), args.batch):
            sl = slice(b, b + args.batch)
            full, _ = twin.optimize_surrounds(idx[sl], list(im["mei"][sl]), list(im["mei_mask"][sl]), allowed=allowed[sl],
                                              objective=args.objective, norm="full")
            reopt += list(full)
            log(f"{tag}: {min(b + args.batch, len(idx))}/{len(idx)} re-optimised ({(time.time() - t0) / 60:.1f} min)")
        reopt = np.stack(reopt)
        centres = np.stack([im["mei"][j] * im["mei_mask"][j] for j in range(len(idx))])
        stored = np.stack([im[stored_key][j] for j in range(len(idx))])
        res = dict(neurons=idx, srf_low=srf, peak_fallbacks=fallback)
        for who, model in (("sibling", sib), ("twin", twin), ("truth", truth)):
            R0 = own(model, centres, idx)
            for name, comp in (("full", stored), ("reopt", reopt)):
                v = 100 * (own(model, comp, idx) - R0) / R0
                res[f"{name}_{who}"] = v.tolist()
                log(f"{tag} {name} on {who}: median {np.median(v):+.2f}%, > 0 in {np.mean(v > 0):.0%}, "
                    f"95th pct {np.percentile(v, 95):+.2f}%")
        out[tag] = res
        imgs[f"{tag}_reopt"] = reopt.astype(np.float16)
        fp.write_text(json.dumps(out, indent=1))
        log(f"{tag}: done ({(time.time() - t0) / 60:.1f} min)")
    np.savez_compressed(results("mouse", f"null_reopt_slope{sfx}_images.npz"), **imgs)
    log(f"RUN DONE -> {fp}")


if __name__ == "__main__":
    main()
