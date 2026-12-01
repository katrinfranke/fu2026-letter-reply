"""The in vivo dot-mapping protocol shown to Fu et al.'s model, for the neurons of invivo_dots/<scan>.npz.

    python analysis/3_in_vivo/model_dot_responses.py 26865-5-17 [--role cnn]

Stimuli copy the scan's stimulus.SingleDot conditions (see invivo_dot_responses.py): oval dots of diameter
0.06 monitor widths on grey 128, black (0) or white (255), at x, y in -0.2..0.2 (fractions of the monitor
width, centred on the monitor). The model's 36 x 64 input spans the monitor width: the Frame2 aperture of
radius 0.2 widths ends at ~12.5 px of the image centre (0.2 x 64 = 12.8 px; measured on 26865-5-17), so one
width = 64 px, a dot is 3.84 px across and the grid spans +-12.8 px. Dots are drawn at 8x resolution and
block-averaged to 36 x 64 (anti-aliased edges), in pixel values, then z-scored with the scan's training
statistics. Positions use image rows increasing with dot_y; the sign of y (and x) relative to the screen is not
known from the tables; the original compare_dotmaps.py tested all four flips (the grid is symmetric about the centre).

Response = Fu's 4-seed ensemble (FuTwin: eye position at the training mean, no behaviour) to the dot image minus
its response to the grey screen. Writes ``FU26_ROOT/results/mouse/invivo_dots/<scan>_model_<role>.npz``:
dot_x, dot_y, dot_level per condition (162), responses (neurons x 162), grey response, model index, unit_ids.

``dot_maps`` runs the same protocol on any model with the twin interface (null models, simulated neurons; used by
null_gt_panel.py and null_gt_mrf_scaled.py, taken from the figure script null_dot_maps.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from fu2026_letter_reply.paths import inputs, results

H, W, SS = 36, 64, 8
DOT_D = 0.06


def dot_image(x, y, level, bg=128.0):
    """(H, W) pixel image: oval dot centred at (x, y) monitor widths from the centre, diameter DOT_D widths."""
    yy, xx = (np.mgrid[:H * SS, :W * SS] + 0.5) / SS  # pixel-edge coordinates, centre of each sub-pixel
    cx, cy = W / 2 + x * W, H / 2 + y * W
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= (DOT_D * W / 2) ** 2
    hi = np.where(inside, float(level), bg)
    return hi.reshape(H, SS, W, SS).mean((1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--role", default="cnn")
    ap.add_argument("--dir", default="invivo_dots", help="directory under results/mouse")
    args = ap.parse_args()
    from fu2026_letter_reply.mouse.fu_twin import FuTwin
    d = np.load(inputs("mouse", args.dir, f"{args.scan}.npz"))
    idx = [int(i) for i in d["index"]]
    xs, ys, levels = np.unique(d["dot_x"]), np.unique(d["dot_y"]), np.unique(d["dot_level"])
    cond = [(x, y, lv) for lv in levels for x in xs for y in ys]
    pix = np.stack([dot_image(x, y, lv) for x, y, lv in cond])

    twin = FuTwin(args.scan, role=args.role)
    assert np.array_equal(twin.unit_ids[idx], d["unit_ids"]), "model index does not match unit_ids"
    with h5_stats(twin) as to_input:
        x = to_input(pix)
        g = to_input(np.full((1, H, W), 128.0))
        with torch.no_grad():
            base = twin.responses(g, idx).cpu().numpy()[0]
            r = torch.cat([twin.responses(x[i:i + 54], idx) for i in range(0, len(x), 54)]).cpu().numpy()
    out = results("mouse", args.dir, f"{args.scan}_model_{args.role}.npz")
    np.savez(out, dot_x=np.array([c[0] for c in cond]), dot_y=np.array([c[1] for c in cond]),
             dot_level=np.array([c[2] for c in cond]), responses=(r - base).T, grey=base, index=np.array(idx),
             unit_ids=d["unit_ids"], images=pix.astype(np.float32))
    print(f"wrote {out}: {len(idx)} neurons x {len(cond)} dots; grey response median {np.median(base):.3f}")


def dot_maps(model, idx, pix, cond, xs, ys, levels):
    """{neuron index: 9 x 9 pooled map} for ``model`` (twin interface; .responses(x, idx) on z-scored input)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dotmap_fits as F
    u = model.units
    to_in = lambda p: torch.as_tensor(u.pixel_min + p / 255.0 * (u.pixel_max - u.pixel_min), dtype=torch.float32,  # noqa: E731
                                      device=model.device)[:, None]
    with torch.no_grad():
        base = model.responses(to_in(np.full((1, H, W), 128.0)), idx).cpu().numpy()[0]
        x = to_in(pix)
        r = torch.cat([model.responses(x[i:i + 54], idx) for i in range(0, len(x), 54)]).cpu().numpy() - base
    out = {}
    for k, i in enumerate(idx):
        mm = np.zeros((2, F.N, F.N))
        for c, (cx, cy, lv) in enumerate(cond):
            mm[list(levels).index(lv), list(xs).index(cx), list(ys).index(cy)] = r[c, k]
        out[i] = F.amp_map(mm, 0.0)
    return out


class h5_stats:
    """Pixel -> model input with the twin's z-scoring (InputUnits: black 0 -> pixel_min, white 255 -> pixel_max)."""

    def __init__(self, twin):
        self.u, self.dev = twin.units, twin.device

    def __enter__(self):
        u = self.u
        return lambda p: torch.as_tensor(u.pixel_min + p / 255.0 * (u.pixel_max - u.pixel_min),
                                         dtype=torch.float32, device=self.dev)[:, None]

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
