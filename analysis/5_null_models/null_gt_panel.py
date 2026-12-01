"""Figure 2c on the simulated neurons alone (no twins): MRF, summation field and facilitation beyond the field for the
Letter's Models A, B, C and Model C'' (patchy ring), each simulated neuron treated as the animal.

    .venv/bin/python analysis/5_null_models/null_gt_panel.py [--n 150]

Neurons: the Model C null pipeline's 150 simulated neurons (gauss_fac5, 26865-5-17); the four models share their Gabor
filters, so each neuron is the same RF under four models. Models: A (filter + ELU), B (+ the global normalization
pool), C (B + the Letter's orthogonal ring, beta 5, as gauss_fac5), C'' (B + the patchy ring, ground_truth
facilitation_weights "patches", beta 1: whole-surround facilitation on the simulated neurons ~+29%, Fu et al. +24-31%).
Per model and neuron, all on the simulated neuron:
  MRF      the in vivo dot protocol (model_dot_responses.dot_maps), d25 region diameter
  field    null_pipeline.protocol (sparse-noise RF centre, preferred grating in a 30-deg window, best of 36 phases,
           41 disks) at the MEI's contrast (equal-RMS amplitude of the median own-MEI RMS contrast), slope rule
  beyond   Fu et al.'s recipe (mei_batched.batched_images with the simulated neuron as objective: MEI, Fu's mask,
           facilitatory surround); the surround gray inside the field on the RF centre, MEI unchanged; change of the
           response to the masked MEI (%); whole surround too
Writes results/mouse/null_gt_panel.json (null_gt_mrf_scaled.py then replaces the MRF by the scaled-dot one). GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_in_vivo"))  # dotmap_fits, model_dot_responses
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dotmap_fits as F  # noqa: E402
from model_dot_responses import dot_image, dot_maps  # noqa: E402
from null_pipeline import protocol  # noqa: E402
from null_gt_surrounds import GTObjective  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.size_tuning import MICHELSON, slope_field  # noqa: E402
from fu2026_letter_reply.common.units import InputUnits, equal_rms_amplitude, mei_rms_contrast  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import batched_images  # noqa: E402
from fu2026_letter_reply.mouse.null import null_input  # noqa: E402
from fu2026_letter_reply.paths import inputs, models as weights, mouse_scan_file, results  # noqa: E402

SCAN = "26865-5-17"
RADII = np.linspace(0, 35, 41)


def units():
    import h5py
    with h5py.File(mouse_scan_file(SCAN), "r") as f:
        return InputUnits.from_normalisation(float(f["statistics/images/all/mean"][()]), float(f["statistics/images/all/std"][()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--models", nargs="*", default=None, help="subset of model names to run (merged into the stored json)")
    ap.add_argument("--c-beta", type=float, default=None, help="also run Model C at this ring gain, as 'C (beta X)'")
    ap.add_argument("--dot-scale", type=float, default=1.0, help="dot protocol scale (null_gt_mrf_scaled.py); 1 = in vivo dots")
    args = ap.parse_args()
    u = units()
    zc = np.load(weights("null_fu", SCAN, "gauss_fac5") / "ground_truth.npz")
    P = json.loads(null_input(SCAN, "gauss_fac5", "null_pipeline.json").read_text())["neurons"]
    idx = sorted(int(v["index"]) for v in P.values())[: args.n]
    params = {k[len("param_"):]: zc[k] for k in zc.files if k.startswith("param_")}
    pool, w = zc["pool"], float(zc["pool_w"])
    fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
    mk = lambda *a: gtm.GroundTruthTwin(zc["filters"], u, "cuda", "elu1", *a)  # noqa: E731
    models = {"A": mk(), "B": mk(pool, w, 0.0), "C": mk(pool, w, 0.0, zc["fac"], float(zc["fac_beta"])),
              "C''": mk(pool, w, 0.0, fac_p, 1.0)}
    if args.c_beta is not None:
        models[f"C (β {args.c_beta:g})"] = mk(pool, w, 0.0, zc["fac"], args.c_beta)
    if args.models is not None:
        models = {k: v for k, v in models.items() if k in args.models}
    d = np.load(inputs("mouse", "invivo_dots", f"{SCAN}.npz"))
    xs, ys, levels = np.unique(d["dot_x"]), np.unique(d["dot_y"]), np.unique(d["dot_level"])
    cond = [(x, y, lv) for lv in levels for x in xs for y in ys]
    if args.dot_scale == 1.0:
        pix = np.stack([dot_image(x, y, lv) for x, y, lv in cond])
    else:
        from null_gt_mrf_scaled import dot_image as scaled_dot
        pix = np.stack([scaled_dot(x, y, lv, args.dot_scale) for x, y, lv in cond])
    sig3 = {i: 6 * float(zc["param_sigma"][i]) * G.deg_per_px for i in idx}
    out = {}
    for name, m in models.items():
        print(f"== Model {name}", flush=True)
        maps = dot_maps(m, idx, pix, cond, xs, ys, levels)
        imgs = batched_images(None, None, idx, None, None, steps=("mei", "facilitatory"), objective=GTObjective(m.model, idx))
        amp_mei = equal_rms_amplitude(float(np.median([mei_rms_contrast(o["mei"], o["mei_mask"]) for o in imgs])))
        prot = protocol(m, idx, {"mei": amp_mei})
        rows = {}
        stims, own_idx = [], []
        for j, i in enumerate(idx):
            o, pt = imgs[j], prot[i]
            curve = np.asarray(pt["size_tuning"]["mei"]["curve"], float)
            fld = slope_field(RADII, curve, G.max_disk_radius_deg)["diameter"]
            x0, y0 = G.px_to_deg(pt["rf"]["x"], pt["rf"]["y"], px_origin=0.5)
            centre = o["mei"] * o["mei_mask"]
            sur = o["facilitatory"] - centre
            disk = stimuli.disk(G, x0, y0, fld / 2) if np.isfinite(fld) else np.zeros_like(centre)
            stims += [centre, o["facilitatory"], centre + sur * (1 - disk)]
            own_idx += [j] * 3
            reg = F.regions(maps[i])["d25"]
            rows[str(i)] = dict(mrf=float(reg["diameter"]) * args.dot_scale, mrf_dot_scale=args.dot_scale, mrf_ok=bool(reg["ok"] and not reg["touches_border"]), field=float(fld),
                                s3=sig3[i], mei=float(o["mei_equal_area_deg"]), curve=curve.tolist())
        R = m.respond(np.stack(stims).astype(np.float32), idx)
        R = R[np.arange(len(own_idx)), own_idx].reshape(len(idx), 3)
        for j, i in enumerate(idx):
            rows[str(i)].update(whole=float(100 * (R[j, 1] / R[j, 0] - 1)), beyond=float(100 * (R[j, 2] / R[j, 0] - 1)))
        out[name] = rows
        v = list(rows.values())
        med = lambda k: float(np.nanmedian([r[k] for r in v]))  # noqa: E731
        print(f"Model {name}: MRF {med('mrf'):.1f} deg, field {med('field'):.1f} deg (/3s {np.nanmedian([r['field'] / r['s3'] for r in v]):.2f}), "
              f"MEI {med('mei'):.1f}, whole {med('whole'):+.1f}%, beyond {med('beyond'):+.1f}%", flush=True)
        torch.cuda.empty_cache()
    js = results("mouse", "null_gt_panel.json")
    if args.models is not None or args.c_beta is not None:  # merge into the stored run
        old = json.loads(inputs("mouse", "null_gt_panel.json").read_text())
        assert old["neurons"] == idx
        old["models"].update(out)
        out = old["models"]
    js.write_text(json.dumps(dict(neurons=idx, models=out, mrf_dot_scale=args.dot_scale)))
    print("->", results("mouse", "null_gt_panel.json"))


if __name__ == "__main__":
    main()
