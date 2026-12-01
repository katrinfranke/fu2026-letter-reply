"""Facilitatory surrounds optimized directly on the simulated neurons (no twin), with Fu et al.'s recipe: what the
optimized surround of a Model A, Model C and Model C' neuron looks like.

    .venv/bin/python analysis/5_null_models/null_gt_surrounds.py [--n 6] [--betas 5 1]

Centre: the MEI and mask of the Model C null pipeline (images.npz of gauss_fac5; the twin's MEI of the same Gabor
filter, so identical across A, C and C'). Surround: mei_batched's recipe (ChangeSurroundStd, Fu's surround SD,
blur, step size, iterations) with the simulated neuron as the objective. Models: A (filter + ELU), C (the Letter's
orthogonal ring, beta 5), C' (ring with the orientation profile measured in Fu et al.'s surrounds, ground_truth
FAC_PROFILES["measured"]) at each beta in --betas, and Model C'' (patchy ring) at each of --patch-betas. Writes
results/mouse/null_gt_surrounds<tag>.json (response change of MEI + surround over the masked MEI). GPU.
GTObjective (the simulated neuron as the optimisation objective) is used by the other C'' scripts.
The original's image sheet results/figs/null_gt_surrounds<tag>.png was cut.
"""
import argparse
import json

import numpy as np
import torch

from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.mouse.null import null_input  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import (MEI_PARAMS, SURROUND_PARAMS, BatchedChangeSurroundStd, _initial,  # noqa: E402
                                              fu_modules)
from fu2026_letter_reply.paths import models as weights, results  # noqa: E402

SCAN = "26865-5-17"


class GTObjective:
    """f(x) = sum_b response of neuron idx[b] to image b, for a GroundTruth module."""

    def __init__(self, gt, idx):
        self.gt, self.idx = gt, torch.as_tensor(idx, device="cuda")

    def responses(self, x):
        return self.gt(x)[torch.arange(x.shape[0], device=x.device), self.idx]

    def __call__(self, x):
        return self.responses(x).sum()


def surrounds(gt, idx, meis, masks):
    _, fv = fu_modules()
    f = GTObjective(gt, idx)
    sur_std = [float(SURROUND_PARAMS["center_std"]), float(SURROUND_PARAMS["surround_std"])]
    tr = BatchedChangeSurroundStd(meis, masks, sur_std)
    x, _, _ = fv.gradient_ascent(f, _initial(len(idx), MEI_PARAMS, float(MEI_PARAMS["contrast"])),
                                 post_update=fv.ops.ChangeStd(sur_std[1]),
                                 gradient_f=fv.utils.Compose([fv.ops.GaussianBlur(float(MEI_PARAMS["blur_sigma"]))]),
                                 transform=tr, step_size=MEI_PARAMS["step_size"], num_iterations=MEI_PARAMS["num_iterations"])
    full = tr(x)
    with torch.no_grad():
        centre = torch.tensor(np.stack([m * k for m, k in zip(meis, masks)]), dtype=torch.float32, device="cuda")[:, None]
        r_c, r_f = f.responses(centre).cpu().numpy(), f.responses(full).cpu().numpy()
    return full.detach().cpu().numpy()[:, 0], 100 * (r_f / r_c - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--betas", type=float, nargs="+", default=[5.0, 1.0])
    ap.add_argument("--patch-betas", type=float, nargs="*", default=[], help="Model C'' (patchy ring) gains")
    ap.add_argument("--tag", default="")
    ap.add_argument("--own-mei", action="store_true", help="optimize the MEI (and Fu's mask) on each simulated neuron too")
    args = ap.parse_args()
    im = np.load(null_input(SCAN, "gauss_fac5", "images.npz"))
    rows = np.linspace(0, len(im["index"]) - 1, args.n).astype(int)
    idx = [int(im["index"][j]) for j in rows]
    meis, masks = [im["mei"][j] for j in rows], [im["mei_mask"][j] for j in rows]
    za = np.load(weights("null_fu", SCAN, "gauss") / "ground_truth.npz")
    zc = np.load(weights("null_fu", SCAN, "gauss_fac5") / "ground_truth.npz")
    params = {k[len("param_"):]: zc[k] for k in zc.files if k.startswith("param_")}
    fac_m = gtm.facilitation_weights(params, gtm.pool_population(), "measured")
    pool, w = zc["pool"], float(zc["pool_w"])
    models = [("Model A", gtm.GroundTruth(za["filters"])),
              ("Model C (ortho, β 5)", gtm.GroundTruth(zc["filters"], "elu1", pool, w, 0.0, zc["fac"], float(zc["fac_beta"])))]
    models += [(f"Model C' (measured, β {b:g})", gtm.GroundTruth(zc["filters"], "elu1", pool, w, 0.0, fac_m, b)) for b in args.betas]
    fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
    models += [(f"Model C'' (patches, β {b:g})", gtm.GroundTruth(zc["filters"], "elu1", pool, w, 0.0, fac_p, b))
               for b in args.patch_betas]
    out, imgs, own = {}, {}, {}
    for name, gt in models:
        gt = gt.cuda().eval()
        if args.own_mei:  # Fu et al.'s full recipe on the simulated neuron: MEI, Fu's mask, then the surround
            from fu2026_letter_reply.mouse.mei_batched import batched_images
            o = batched_images(None, None, idx, None, None, steps=("mei", "facilitatory"), objective=GTObjective(gt, idx))
            comp = np.stack([x["facilitatory"] for x in o])
            mod = np.array([100 * (x["act_facilitatory"] / x["act_masked_mei"] - 1) for x in o])
            own[name] = [x["mei_mask"] for x in o]
        else:
            comp, mod = surrounds(gt, idx, meis, masks)
        imgs[name], out[name] = comp, dict(change_pct=[float(x) for x in mod], median=float(np.median(mod)))
        print(f"{name}: facilitation {np.round(mod, 1)}  median {np.median(mod):+.1f}%", flush=True)
        del gt
        torch.cuda.empty_cache()
    results("mouse", f"null_gt_surrounds{args.tag}.json").write_text(json.dumps(dict(neurons=idx, models=out), indent=1))


if __name__ == "__main__":
    main()
