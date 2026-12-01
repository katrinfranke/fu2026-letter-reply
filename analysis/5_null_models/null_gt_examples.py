"""One example simulated neuron under Models A, B, C (beta 1.2) and C'' (beta 1) for Figure 2a:
the MEI, Fu's mask and the MEI + facilitatory surround optimized on that model's neuron (Fu et al.'s recipe, as
null_gt_panel.py), with its 3-sigma radius, its summation field (null_gt_panel.json) and its Gabor centre.

    .venv/bin/python analysis/5_null_models/null_gt_examples.py [--neuron ID]

Default neuron: the one whose field radius (sigma) and facilitation beyond the field are closest to the model medians
in all four models (sum of IQR-normalised distances). Writes results/mouse/null_gt_examples.npz / .json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from null_gt_surrounds import GTObjective  # noqa: E402
from null_gt_panel import SCAN, units  # noqa: E402
import torch  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import batched_images  # noqa: E402
from fu2026_letter_reply.paths import inputs, models as weights, results  # noqa: E402

KEYS = {"A": "A", "B": "B", "C": "C (β 1.2)", "C''": "C''"}


def pick(gt):
    ids = sorted(set.intersection(*[set(gt[k]) for k in KEYS.values()]), key=int)
    cost = np.zeros(len(ids))
    for k in KEYS.values():
        for f in (lambda r: r["field"] / (r["s3"] / 3), lambda r: r["beyond"]):
            v = np.array([f(gt[k][i]) for i in ids])
            cost += np.abs(v - np.median(v)) / (np.subtract(*np.percentile(v, [75, 25])) + 1e-9)
    return int(ids[int(np.argmin(cost))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuron", type=int, default=None)
    ap.add_argument("--tag", default="", help="output suffix (null_gt_examples<tag>.*), e.g. _n729; default overwrites")
    args = ap.parse_args()
    gt = json.loads(inputs("mouse", "null_gt_panel.json").read_text())["models"]
    nid = args.neuron if args.neuron is not None else pick(gt)
    u = units()
    zc = np.load(weights("null_fu", SCAN, "gauss_fac5") / "ground_truth.npz")
    params = {k[len("param_"):]: zc[k] for k in zc.files if k.startswith("param_")}
    pool, w = zc["pool"], float(zc["pool_w"])
    fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
    mk = lambda *a: gtm.GroundTruth(zc["filters"], "elu1", *a).cuda().eval()  # noqa: E731
    models = {"A": mk(), "B": mk(pool, w, 0.0), "C": mk(pool, w, 0.0, zc["fac"], 1.2), "C''": mk(pool, w, 0.0, fac_p, 1.0)}
    x0, y0 = G.px_to_deg(float(zc["param_x"][nid]), float(zc["param_y"][nid]), px_origin=0.5)
    arrays, info = {}, dict(neuron=nid, centre_deg=[x0, y0], sigma_deg=float(zc["param_sigma"][nid] * G.deg_per_px), models={})
    for name, m in models.items():
        o = batched_images(None, None, [nid], None, None, steps=("mei", "facilitatory"), objective=GTObjective(m, [nid]))[0]
        r = gt[KEYS[name]][str(nid)]
        centre = o["mei"] * o["mei_mask"]
        disk = stimuli.disk(G, x0, y0, r["field"] / 2)  # the model's own summation field on the Gabor centre
        beyond = centre + (o["facilitatory"] - centre) * (1 - disk)
        with torch.no_grad():
            R = m(torch.tensor(np.stack([centre, o["facilitatory"], beyond]), dtype=torch.float32, device="cuda")[:, None])[:, nid].cpu().numpy()
        arrays.update({f"{name}/mei": centre, f"{name}/mask": o["mei_mask"], f"{name}/facilitatory": o["facilitatory"],
                       f"{name}/beyond": beyond})
        r = dict(r, whole_img=float(100 * (R[1] / R[0] - 1)), beyond_img=float(100 * (R[2] / R[0] - 1)))
        info["models"][name] = dict(field=r["field"], whole=r["whole"], beyond=r["beyond"], mrf=r["mrf"],
                                    whole_img=r["whole_img"], beyond_img=r["beyond_img"])
        print(name, {k: round(v, 2) for k, v in info["models"][name].items()}, flush=True)
    np.savez_compressed(results("mouse", f"null_gt_examples{args.tag}.npz"), **arrays)
    results("mouse", f"null_gt_examples{args.tag}.json").write_text(json.dumps(dict(info, units=dict(gray=u.gray, pixel_min=u.pixel_min,
                                                                                         pixel_max=u.pixel_max)), indent=1))
    print("neuron", nid, "->", results("mouse", f"null_gt_examples{args.tag}.json"))


if __name__ == "__main__":
    main()
