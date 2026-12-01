"""Match the `unit` index of Fu et al.'s full-field outpaintings to our neurons.

    python analysis/6_macaque/match_fu_outpaintings.py

Input: data/fu_original/outpaint_full_<hash>.npz (analysis/lab_extraction/fetch_fu_fullfield_outpaintings.py). Per unit the
seed median is the outpainting "centre" and the across-seed SD shows where the energy pinned the image to the MEI.
Weight w = 1 - SD / max SD (high where the MEI is fixed), weighted Pearson r between the median and every candidate
MEI (unmasked); best match, runner-up and margin.
Candidates: mouse = Fu's stored MEIs of the 10 paper scans (data/fu_original/<scan>_cnn.npz, 150 each) plus the seed
medians of the masked outpaintings of groups 262 / 259 (outpaint_group<G>.npz; 259 has no MEIs here); macaque = Fu's
MEIs of the 252 Fig. 4 neurons from the published pipeline on the shipped twin (results/macaque/fu2026_v1/records).
Writes results/shared/fu_outpaint_match.json (per dataset: summary + per unit best / second / r / margin).
"""
import json
from pathlib import Path

import numpy as np

from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.paths import data, results

SCANS = ["26426-11-19", "26614-4-11", "26614-7-12", "26726-1-13", "26865-5-17", "26872-7-18", "28340-2-18",
         "28447-2-12", "28543-3-18", "30746-2-11"]
SETS = {"7d40c4d4": "mouse", "2c8602f3": "macaque", "e99d7726": "macaque"}


def mouse_candidates():
    names, ims = [], []
    for s in SCANS:
        z = np.load(data("fu_original", f"{s}_cnn.npz"))
        names += [f"{s}:{n}" for n in z["neuron_id"]]; ims.append(z["mei"])
    for g in (262, 259):
        z = np.load(data("fu_original", f"outpaint_group{g}.npz"))
        names += [f"g{g}_outpaint:{n}" for n in z["neuron_id"]]; ims.append(np.median(z["exc"], 1))
    return names, np.concatenate(ims).astype(np.float32)


def macaque_candidates():
    ds = Dataset("macaque", "fu2026_v1")
    ids = [i for i in ds.ids() if i.startswith("n")]
    return ids, np.stack([ds.load(i)[1]["mei"] for i in ids]).astype(np.float32)


def wcorr(x, C, w):
    """Weighted Pearson r of image x (H, W) with each candidate C (n, H, W)."""
    w = w / w.sum()
    xc = x - (w * x).sum()
    Cc = C - (w * C).sum((1, 2), keepdims=True)
    return (w * xc * Cc).sum((1, 2)) / np.sqrt((w * xc ** 2).sum() * (w * Cc ** 2).sum((1, 2)))


def main():
    cand = {"mouse": mouse_candidates(), "macaque": macaque_candidates()}
    out = {}
    for h, sp in SETS.items():
        z = np.load(data("fu_original", f"outpaint_full_{h}.npz"))
        names, C = cand[sp]
        units, rows = np.unique(z["unit"]), []
        for u in units:
            A = z["image"][z["unit"] == u]
            med, sd = np.median(A, 0), A.std(0)
            r = wcorr(med, C, 1 - sd / sd.max())
            o = np.argsort(-r)
            rows.append(dict(unit=int(u), n_seeds=len(A), best=names[o[0]], r=float(r[o[0]]), second=names[o[1]],
                             r2=float(r[o[1]]), margin=float(r[o[0]] - r[o[1]])))
        rb = np.array([x["r"] for x in rows]); mg = np.array([x["margin"] for x in rows])
        src = {}
        for x in rows:
            k = x["best"].split(":")[0]; src[k] = src.get(k, 0) + 1
        summ = dict(species=sp, n_units=len(rows), r_median=float(np.median(rb)), r_min=float(rb.min()),
                    share_r_gt_0_9=float((rb > 0.9).mean()), margin_median=float(np.median(mg)),
                    share_margin_gt_0_1=float((mg > 0.1).mean()), best_source_counts=src)
        if sp == "macaque":  # does unit k = k-th of the 252 Fig. 4 neurons (twin index order)?
            summ["unit_equals_kth_record"] = float(np.mean([x["best"] == names[x["unit"]] for x in rows if x["unit"] < len(names)]))
        out[h] = dict(summary=summ, units=rows)
        print(h, json.dumps(summ), flush=True)
    for x, y in zip(out["2c8602f3"]["units"], out["e99d7726"]["units"]):
        assert x["unit"] == y["unit"]
    agree = np.mean([x["best"] == y["best"] for x, y in zip(out["2c8602f3"]["units"], out["e99d7726"]["units"])])
    out["macaque_sets_same_best"] = float(agree)
    print(f"macaque 40- and 80-seed sets: same best match for {agree:.0%} of units", flush=True)
    p = results("shared", "fu_outpaint_match.json")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(out, indent=1))
    print("->", p, "\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
