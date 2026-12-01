"""Calibrate Model C's facilitation gain beta for the null-model positive control (fu2026_letter_reply.mouse.ground_truth).

    python analysis/5_null_models/null_calibrate_c.py [--betas 0.03 0.1 0.3 1] [--n 40]

For each beta, on ``n`` neurons of the Model C ground truth (Model A filters, the Model B pool calibrated to a natural-
image modulation ratio of 0.84, plus the orthogonal facilitatory ring): Fu et al.'s MEI, mask and facilitatory surround
optimised directly on the ground truth (featurevis gradient ascent with their transforms, step 10, MEI RMS 0.05,
surround RMS 0.1, 1,000 iterations, blur 1), the ground truth's own summation field at the MEI contrast (the mouse
protocol), and the facilitation left with the surround blanked inside its fitted-peak SF and its GSF95. Prints the
medians, to choose beta for a target facilitation beyond the summation field. GPU; prints only (no file).

Provenance (before the slope rule; fields = GSF95 / fitted peak of that time): the scan of Model C
gains behind the null twins gauss_fac0.7 / fac2 / fac5 (the null twin and the simulated neurons of stage M use
gauss_fac5's filters and ring). The letter's gains (C at beta 1.2, C'' at beta 1, matched to Fu et al.'s +31%
whole-surround facilitation; results_fu_models.md) come from null_gt_surrounds.py and null_gt_panel.py
--c-beta 1.2 on the simulated neurons.
"""
import argparse
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
import fu2026_letter_reply.mouse  # noqa: F401,E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.units import InputUnits, equal_rms_amplitude, mei_rms_contrast  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.mouse.data import scan_loaders  # noqa: E402
from fu2026_letter_reply.mouse.mei import MEI_PARAMS, SURROUND_PARAMS, fu_modules  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import BatchedChangeSurroundStd, _initial  # noqa: E402
from fu2026_letter_reply.paths import mouse_scan_file  # noqa: E402

import h5py  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from null_pipeline import protocol  # noqa: E402
from null_train import paired_test_images  # noqa: E402


def optimise(model, idx, params=MEI_PARAMS, sur=SURROUND_PARAMS):
    """Fu et al.'s MEI, mask and facilitatory surround on a differentiable ground truth, batched over neurons."""
    base, fv = fu_modules()
    n = len(idx)
    sel = torch.arange(n, device="cuda")
    idx_t = torch.as_tensor(idx, device="cuda")
    f = lambda x: model(x)[sel, idx_t].sum()  # noqa: E731  image b -> neuron idx[b]
    blur = fv.ops.GaussianBlur(float(params["blur_sigma"]))
    c = float(params["contrast"])
    meis, _, _ = fv.gradient_ascent(f, _initial(n, params, c), post_update=fv.ops.ChangeStd(c), gradient_f=blur,
                                    step_size=10.0, num_iterations=params["num_iterations"])
    meis = meis.detach().cpu().numpy()[:, 0]
    masks = np.stack([base.compute_mei_mask(m, base.mask_parameters)[0] for m in meis])
    tr = BatchedChangeSurroundStd(list(meis), list(masks), [float(sur["center_std"]), float(sur["surround_std"])])
    x, _, _ = fv.gradient_ascent(f, _initial(n, params, c), post_update=fv.ops.ChangeStd(float(sur["surround_std"])),
                                 gradient_f=blur, transform=tr, step_size=10.0, num_iterations=params["num_iterations"])
    return meis, masks, tr(x).detach().cpu().numpy()[:, 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--scan", default="26865-5-17")
    args = ap.parse_args()
    t0 = time.time()
    path = mouse_scan_file(args.scan)
    loaders, dat = scan_loaders(path, device="cuda")
    (_, L), = loaders["train"].items()
    images = L.tensors[0]
    with h5py.File(path, "r") as fh:
        units = InputUnits.from_normalisation(float(fh["statistics/images/all/mean"][()]), float(fh["statistics/images/all/std"][()]))
    p = gtm.population("gauss", 1200, seed=0)
    f = gtm.scale_to_drive_sd(gtm.filters(p)[0], images)
    pool_p = gtm.pool_population()
    pool = gtm.scale_to_drive_sd(gtm.filters(pool_p)[0], images)
    full, aper = paired_test_images(images, dat, path)
    w, mr = gtm.calibrate_pool_weight(f, pool, full, aper)
    fac = gtm.facilitation_weights(p, pool_p)
    idx = list(np.random.default_rng(0).choice(len(f), args.n, replace=False))
    print(f"pool weight {w:.3f} (modulation ratio {mr:.3f}); {args.n} neurons", flush=True)
    for beta in args.betas:
        truth = gtm.GroundTruthTwin(f, units, pool=pool, w=w, fac=fac, beta=beta)
        meis, masks, comps = optimise(truth.model, idx)
        amp = equal_rms_amplitude(float(np.median([mei_rms_contrast(m, k) for m, k in zip(meis, masks)])))
        prot = protocol(truth, idx, {"mei": amp})
        rows = []
        for j, i in enumerate(idx):
            centre = meis[j] * masks[j]
            s = comps[j] - centre
            st, rf = prot[i]["size_tuning"]["mei"], prot[i]["rf"]
            x0, y0 = G.px_to_deg(rf["x"], rf["y"], px_origin=truth.px_origin)
            imgs = [centre, comps[j]] + [centre + s * (1 - stimuli.disk(G, x0, y0, st[k] / 2)) for k in ("gsf95", "peak")]
            r = truth.respond(np.stack(imgs), [i])[:, 0]
            rows.append(100 * (r[1:] / r[0] - 1))
        rows = np.array(rows)
        print(f"beta {beta:g}: facilitation full {np.median(rows[:, 0]):+.1f}%, beyond GSF95 {np.median(rows[:, 1]):+.1f}%, "
              f"beyond peak {np.median(rows[:, 2]):+.1f}% (positive in {100 * np.mean(rows[:, 2] > 0):.0f}%); "
              f"GSF95 {np.median([prot[i]['size_tuning']['mei']['gsf95'] for i in idx]):.1f}, peak "
              f"{np.median([prot[i]['size_tuning']['mei']['peak'] for i in idx]):.1f} deg ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
