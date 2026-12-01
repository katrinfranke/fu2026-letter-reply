"""MRF of the simulated neurons with the dot protocol scaled to their RF size.

    .venv/bin/python analysis/5_null_models/null_gt_mrf_scaled.py [--scale auto]

The simulated Gabors are larger than Fu et al.'s neurons (dot-map MRF ~28 vs ~17 deg in vivo), so the in vivo dots
(7.4 deg on a 6.2-deg grid) are relatively finer for them. Here dot diameter and grid spacing are multiplied by
--scale (default: median simulated MRF with the standard dots, Model A, / median in vivo MRF of the 531 reliable
maps), so dot size / MRF matches in vivo; the d25 diameter read on the scaled grid is multiplied by the same factor.
Same models and neurons as null_gt_panel.py (A, B, C, C''). Adds "mrf" (scaled protocol) and keeps the standard-dot
value as "mrf_dots_fixed" in results/mouse/null_gt_panel.json (read-modify-write: read through the overlay, written
under FU26_ROOT). GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_in_vivo"))  # dotmap_fits, model_dot_responses
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dotmap_fits as F  # noqa: E402
from model_dot_responses import DOT_D, SS, H, W, dot_maps  # noqa: E402
from null_gt_panel import SCAN, units  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.paths import inputs, models as weights, results  # noqa: E402

VIVO_MRF_MEDIAN = 16.87  # deg; median in vivo MRF (531 reliable in vivo maps)


def dot_image(x, y, level, scale, bg=128.0):
    """model_dot_responses.dot_image with position and diameter multiplied by ``scale``."""
    yy, xx = (np.mgrid[:H * SS, :W * SS] + 0.5) / SS
    cx, cy = W / 2 + x * scale * W, H / 2 + y * scale * W
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= (DOT_D * scale * W / 2) ** 2
    return np.where(inside, float(level), bg).reshape(H, SS, W, SS).mean((1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="auto")
    args = ap.parse_args()
    js = results("mouse", "null_gt_panel.json")
    payload = json.loads(inputs("mouse", "null_gt_panel.json").read_text())
    out, idx = payload["models"], payload["neurons"]
    for m in out.values():  # keep the standard-dot value once
        for r in m.values():
            r.setdefault("mrf_dots_fixed", r["mrf"])
    k = (float(np.median([r["mrf_dots_fixed"] for r in out["A"].values()])) / VIVO_MRF_MEDIAN
         if args.scale == "auto" else float(args.scale))
    print(f"dot protocol scale {k:.3f} (dot {7.44 * k:.1f} deg, grid step {6.2 * k:.1f} deg)")
    u = units()
    zc = np.load(weights("null_fu", SCAN, "gauss_fac5") / "ground_truth.npz")
    params = {kk[len("param_"):]: zc[kk] for kk in zc.files if kk.startswith("param_")}
    pool, w = zc["pool"], float(zc["pool_w"])
    fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
    mk = lambda *a: gtm.GroundTruthTwin(zc["filters"], u, "cuda", "elu1", *a)  # noqa: E731
    models = {"A": mk(), "B": mk(pool, w, 0.0), "C": mk(pool, w, 0.0, zc["fac"], float(zc["fac_beta"])),
              "C''": mk(pool, w, 0.0, fac_p, 1.0)}
    d = np.load(inputs("mouse", "invivo_dots", f"{SCAN}.npz"))
    xs, ys, levels = np.unique(d["dot_x"]), np.unique(d["dot_y"]), np.unique(d["dot_level"])
    cond = [(x, y, lv) for lv in levels for x in xs for y in ys]
    pix = np.stack([dot_image(x, y, lv, k) for x, y, lv in cond])
    for name, m in models.items():
        maps = dot_maps(m, idx, pix, cond, xs, ys, levels)
        for i in idx:
            reg = F.regions(maps[i])["d25"]
            r = out[name][str(i)]
            r.update(mrf=float(reg["diameter"]) * k, mrf_ok=bool(reg["ok"] and not reg["touches_border"]), mrf_dot_scale=k)
        v = [r["mrf"] for r in out[name].values()]
        print(f"Model {name}: MRF (scaled dots) median {np.median(v):.1f} deg; standard dots "
              f"{np.median([r['mrf_dots_fixed'] for r in out[name].values()]):.1f} deg")
    payload["mrf_dot_scale"] = k
    js.write_text(json.dumps(payload))
    print("->", js)


if __name__ == "__main__":
    main()
