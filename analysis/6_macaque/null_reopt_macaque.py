"""Macaque null models (Models A / B): surrounds re-optimised beyond the twin's sRF_low, scored on the simulated neuron
(Fig. S1d with the null models as in Fig. 1g; the macaque counterpart of
analysis/5_null_models/null_reopt_slope.py).

    python analysis/6_macaque/null_reopt_macaque.py [--tags model_a model_b] [--batch 64]

Per null model (null_pipeline.py's 150 neurons, its MEIs, masks and stored surrounds in images.npz): sRF_low = the slope
rule (slope_kwargs("macaque"), 5%/deg) on the null twin's MEI-contrast size-tuning curve (protocol_twin.curve), centred
on the twin's sparse-noise RF, as reopt_outside_srf_macaque.py does for Fu et al.'s neurons. Facilitatory ("max") and
suppressive ("min") surrounds optimised again on the null twin, MEI fixed, contrast only outside the MEI mask and the
sRF_low disk, norm "full". Scored on the twin and on the ground truth: MEI, stored (Fu et al.'s procedure) and
re-optimised surround; change = R / R_MEI - 1 (%). Neurons whose curve never rises (NaN field) are skipped.
Writes results/null_macaque/<tag>/reopt_slope.{json,npz}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import null_pipeline as NP  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.size_tuning import slope_field, slope_kwargs  # noqa: E402
from fu2026_letter_reply.macaque import GEOMETRY as G, RADII_DEG  # noqa: E402

KINDS = {"facilitatory": "max", "suppressive": "min"}
FIELDS = ["fac_original", "fac_reopt", "sup_original", "sup_reopt"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["model_a", "model_b"])
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    for tag in args.tags:
        t0 = time.time()
        _, out_dir, _, twin, truth, _ = NP.setup(argparse.Namespace(model=tag))
        rows = json.loads(NP.prior(tag, "null_pipeline.json").read_text())["neurons"]
        im = np.load(NP.prior(tag, "images.npz"))
        keep, srf, disks = [], [], []
        for j, i in enumerate(int(x) for x in im["index"]):
            p = rows[str(i)]["protocol_twin"]
            d = slope_field(RADII_DEG, p["curve"], G.max_disk_radius_deg, **slope_kwargs("macaque"))["diameter"]
            if not np.isfinite(d):
                continue
            x0, y0 = G.px_to_deg(p["rf"]["x"], p["rf"]["y"], px_origin=twin.px_origin)
            keep.append(j), srf.append(float(d)), disks.append(stimuli.disk(G, x0, y0, d / 2))
        idx = [int(im["index"][j]) for j in keep]
        meis, masks = [im["mei"][j] for j in keep], [im["mask"][j] for j in keep]
        allowed = [(1 - m) * (1 - d) for m, d in zip(masks, disks)]
        log(f"{tag}: {len(keep)} of {len(im['index'])} neurons with a field; sRF_low median {np.median(srf):.2f} deg")
        reopt = {k: [] for k in KINDS}
        for b in range(0, len(idx), args.batch):
            sl = slice(b, b + args.batch)
            for kind, obj in KINDS.items():
                full, _ = twin.optimize_surrounds(idx[sl], meis[sl], masks[sl], allowed=allowed[sl], objective=obj, norm="full")
                reopt[kind] += list(full)
            log(f"{tag}: {min(b + args.batch, len(idx))}/{len(idx)} re-optimised ({time.time() - t0:.0f} s)")
        stacks = []
        for n, j in enumerate(keep):
            centre = im["mei"][j] * im["mask"][j]
            stacks.append(np.stack([centre, im["facilitatory"][j], reopt["facilitatory"][n], im["suppressive"][j],
                                    reopt["suppressive"][n]]))
        S = np.stack(stacks)  # neurons x 5 x H x W
        owner = np.repeat(np.arange(len(idx)), S.shape[1])
        res = {}
        for who, model in (("twin", twin), ("truth", truth)):
            R = NP.own(model, S.reshape(-1, *S.shape[2:]).astype(np.float32), owner, idx).reshape(len(idx), -1)
            res[who] = 100 * (R[:, 1:] / R[:, :1] - 1)
        out = {str(i): dict(srf_low=srf[n], **{f"{f}_{who}": float(res[who][n, k]) for who in res for k, f in enumerate(FIELDS)})
               for n, i in enumerate(idx)}
        (out_dir / "reopt_slope.json").write_text(json.dumps(dict(model=tag, rule="slope macaque", n=len(out), neurons=out), indent=1))
        np.savez_compressed(out_dir / "reopt_slope.npz", index=np.array(idx), images=S.astype(np.float32),
                            disks=np.stack(disks).astype(np.float32))
        md = {f"{f}_{w}": np.median(res[w][:, k]) for w in res for k, f in enumerate(FIELDS)}
        log(f"{tag} medians, truth: fac {md['fac_original_truth']:+.1f} -> {md['fac_reopt_truth']:+.1f}%, sup "
            f"{md['sup_original_truth']:+.1f} -> {md['sup_reopt_truth']:+.1f}%; twin: fac {md['fac_original_twin']:+.1f} -> "
            f"{md['fac_reopt_twin']:+.1f}%, sup {md['sup_original_twin']:+.1f} -> {md['sup_reopt_twin']:+.1f}% "
            f"({(time.time() - t0) / 60:.1f} min)")
    print("RUN DONE", flush=True)


if __name__ == "__main__":
    main()
