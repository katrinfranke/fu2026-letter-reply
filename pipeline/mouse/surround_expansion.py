"""Map the facilitatory and suppressive areas by growing the surround outward, stage by stage.

    CUDA_VISIBLE_DEVICES=0 python pipeline/mouse/surround_expansion.py \
        --dataset 26865-5-17_fu_n50_mrf_gsf [--stages 3]

Stage 0 is Fu et al.'s stored MEI + facilitatory (or suppressive) surround. At each further stage the current
composite is fixed: its 95%-energy region (common.energy.energy_region, 1-px blurred) takes the place of the MEI
mask, and a new surround is optimized outside it with Fu's recipe on Fu's model (FuTwin.optimize_surrounds:
seed 1234, step 10, 1000 iterations, gradient blur 1, SD 0.1 over the region it may use; maximized for the
facilitatory chain, minimized for the suppressive one). After every stage: the composite's 95%-energy diameter,
the new ring's 95%-energy diameter, and the modulation of the masked MEI's response by the composite in the paper
model and in the held-out sibling CNN. Writes <dataset>/surround_expansion.json and _images.npz.
"""
import argparse
import json
import time

import numpy as np
from scipy import ndimage

from fu2026_letter_reply.common.energy import energy_diameter, energy_region
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.mouse import GEOMETRY as G
from fu2026_letter_reply.mouse.fu_twin import FuTwin

KINDS = {"facilitatory": "max", "suppressive": "min"}


def own(twin, images, idx):
    R = twin.respond(np.asarray(images, np.float32), idx)
    return R[np.arange(len(idx)), np.arange(len(idx))]


def stats(x):
    x = np.asarray(x, float)
    return dict(median=float(np.median(x)), q25=float(np.percentile(x, 25)), q75=float(np.percentile(x, 75)),
                share_positive=float(np.mean(x > 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stages", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    ds = Dataset("mouse", args.dataset)
    scan = args.dataset.split("_fu")[0]
    ids = ds.ids()
    recs = [ds.load(n) for n in ids]
    idx = [r["index"] for r, _ in recs]
    meis = np.stack([a["mei"] for _, a in recs])
    centres = np.stack([a["mei"] * a["mask"] for _, a in recs])
    paper, sib = FuTwin(scan), FuTwin(scan, role="sibling")
    base = {"paper": own(paper, centres, idx), "sibling": own(sib, centres, idx)}
    out = dict(dataset=args.dataset, stages=args.stages, neurons=ids, summary={}, per_neuron={})
    images = {}
    for kind, objective in KINDS.items():
        comp = np.stack([a[kind] for _, a in recs])
        prev_resp = None
        rows = []
        for stage in range(args.stages + 1):
            if stage > 0:
                region = np.stack([energy_region(c) for c in comp])
                masks = np.stack([np.clip(ndimage.gaussian_filter(r.astype(np.float32), 1), 0, 1) for r in region])
                full, _ = paper.optimize_surrounds(idx, list(comp), list(masks), objective=objective)
                ring = full - comp * masks
                comp = full
            else:
                ring = comp - centres
            r = {m: own(t, comp, idx) for m, t in (("paper", paper), ("sibling", sib))}
            mod = {m: 100 * (r[m] / base[m] - 1) for m in r}
            size = np.array([energy_diameter(c, G) for c in comp])
            ring_size = np.array([energy_diameter(x, G) for x in ring])
            row = dict(stage=stage, size_deg=stats(size), ring_size_deg=stats(ring_size),
                       modulation_pct={m: stats(mod[m]) for m in mod})
            if prev_resp is not None:
                row["increment_pct"] = {m: stats(100 * (r[m] - prev_resp[m]) / base[m]) for m in r}
            prev_resp = r
            rows.append(row)
            out["per_neuron"][f"{kind}_{stage}"] = dict(size_deg=size.tolist(), ring_size_deg=ring_size.tolist(),
                                                        **{f"modulation_pct_{m}": mod[m].tolist() for m in mod})
            images[f"{kind}_{stage}"] = comp.astype(np.float16)
            inc = row.get("increment_pct", {})
            print(f"[{time.strftime('%H:%M:%S')}] {kind} stage {stage}: size {row['size_deg']['median']:.1f} deg, ring "
                  f"{row['ring_size_deg']['median']:.1f} deg; modulation paper {row['modulation_pct']['paper']['median']:+.1f}%, "
                  f"sibling {row['modulation_pct']['sibling']['median']:+.1f}%"
                  + (f"; increment paper {inc['paper']['median']:+.1f}% ({inc['paper']['share_positive'] if objective == 'max' else 1 - inc['paper']['share_positive']:.0%} "
                     f"in the optimized direction), sibling {inc['sibling']['median']:+.1f}%" if inc else ""), flush=True)
        out["summary"][kind] = rows
    ds.write_json("surround_expansion.json", out)
    np.savez_compressed(ds.root / "surround_expansion_images.npz", ids=np.array(ids), **images)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
