"""Macaque appendix figure (Fig. S1), outpainting tiles: score each of Fu et al.'s 120 own outpaintings of the k neurons
on both models, so the tiles can show the neuron's most facilitating ones ("a" = most facilitating).

    CUDA_VISIBLE_DEVICES=0 python -W ignore pipeline/macaque/supp_k_outpaint_scores.py [--units ... --out ...]

Presentation as the tiles (final_figure_ab.macaque_outpaintings = macaque.outpaint.fu_style "low_fac"): the
outpainting masked with the facilitatory composite's energy hull, centre / surround contrast matched to the composite,
MEI x mask as the centre. Change = R / R(MEI) - 1, on the shipped twin (Fu et al.'s Fig. 4 model, the one the surrounds
were optimised on) and on the seed sibling (same architecture, five new seeds). Selection is on the shipped twin.
Writes results/macaque/supp_k_outpaint_scores.json.
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.common.energy import energy_hull  # noqa: E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.macaque.outpaint import fu_style  # noqa: E402
from fu2026_letter_reply.macaque.twin import MacaqueTwin  # noqa: E402
from fu2026_letter_reply.paths import data, results  # noqa: E402

UNITS = ["n003", "n122", "n185", "n089"]  # = final_figure_ab.K_MACAQUE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", default=UNITS)
    ap.add_argument("--out", default="supp_k_outpaint_scores", help="results/macaque/<out>.json (f candidates)")
    args = ap.parse_args()
    zo = [np.load(data("fu_original", f"outpaint_full_{h}.npz")) for h in ("2c8602f3", "e99d7726")]
    stim = {}
    for u in args.units:
        k = int(u[1:])
        rec = Dataset("macaque", "fu2026_v1").load(u)[1]
        mei, mask, fac = (rec[x].astype(np.float64) for x in ("mei", "mask", "facilitatory"))
        own = np.concatenate([z["image"][z["unit"] == k] for z in zo]).astype(np.float64)
        hull, base = energy_hull(fac, mask), mei * mask
        stim[u] = np.stack([base, fac] + [base + (1 - mask) * fu_style(o, hull, mask, fac) for o in own])
    out = {}
    for role in ("shipped", "seedsib"):
        twin = MacaqueTwin(role=role)
        px = twin.units
        for u, X in stim.items():
            R = twin.respond(np.clip(X, px.pixel_min, px.pixel_max).astype(np.float32), [int(u[1:])])[:, 0].astype(np.float64)
            ch = R / R[0] - 1
            out.setdefault(u, {})[role] = dict(mei=float(R[0]), fac=float(ch[1] * 100),
                                               outpaint=[float(x * 100) for x in ch[2:]])
        print(role, {u: (round(out[u][role]["fac"], 1), round(max(out[u][role]["outpaint"]), 1)) for u in stim}, flush=True)
    for u in out:
        o = np.array(out[u]["shipped"]["outpaint"])
        out[u]["order_shipped"] = [int(i) for i in np.argsort(-o)]
    p = results("macaque", f"{args.out}.json")
    p.write_text(json.dumps(dict(units=args.units, presentation="fu_style low_fac", neurons=out), indent=1))
    print("RUN DONE", p, flush=True)


if __name__ == "__main__":
    main()
