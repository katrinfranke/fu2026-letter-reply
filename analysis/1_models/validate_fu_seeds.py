"""Is the seed sibling (train_fu_seeds.py) a sibling of Fu et al.'s paper ensemble, differing only in the seed?

    python analysis/1_models/validate_fu_seeds.py --scan 26865-5-17 [--dataset <scan>_fu_top75_n150_slope_mrf_gsf]

Single networks: Fu's four paper seeds ("fu"), our four new seeds ("new"), and for reference Fu's configuration sibling
("cfgsib", the old held-out evaluator). Both tests use our evaluation code for every network, so differences in how
Fu's database computed val_corr do not enter.

1. Prediction (trial state: each trial's eye position and behaviour, as in training): per-neuron validation
   single-trial correlation, and test correlation to the average over repeats; mean over neurons per network.
2. Agreement (analysis state: eye at the training mean, modulator off, as FuTwin; the test images, one per image id):
   per neuron, Pearson r over images between a single network and the mean of three Fu seeds, in four leave-one-out
   versions: fu seed k vs the other three (Fu's own seed-to-seed agreement, the target); a new seed vs each three-seed
   subset of Fu (averaged); a configuration-sibling seed vs each three-seed subset; a new seed vs the other three new
   seeds. Medians over neurons, for all neurons and for the dataset's analysed neurons.
Pass rule (printed): new seeds' validation correlation within 0.01 of Fu's seeds' (same evaluation), and their
agreement with Fu at least Fu's own leave-one-out agreement minus 0.02 (median over the analysed neurons).
Writes validation.json (mouse.fu_twin.seedsib_validation: next to retrained weights, else results/mouse/fu_seedsib/<scan>).
"""
import argparse
import itertools
import json
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
import fu2026_letter_reply.mouse  # noqa: F401,E402
from fu2026_letter_reply.common.metrics import corr  # noqa: E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.mouse.data import scan_loaders  # noqa: E402
from fu2026_letter_reply.mouse.fu_twin import FuTwin, seedsib_validation  # noqa: E402
from fu2026_letter_reply.mouse.train import evaluate  # noqa: E402
from fu2026_letter_reply.paths import models, mouse_scan_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--dataset", default=None, help="default <scan>_fu_top75_n150_slope_mrf_gsf")
    args = ap.parse_args()
    device = "cuda"
    out = models("fu_seedsib", args.scan)  # FU26_ROOT if retrained here (train_fu_seeds.py), else FU26_DATA
    path = mouse_scan_file(args.scan)
    loaders, dat = scan_loaders(path, batch_size=60, device=device)  # evaluation batch (memory: 7-8k neurons)
    twins = dict(fu=FuTwin(args.scan), new=FuTwin(args.scan, model_dir=out), cfgsib=FuTwin(args.scan, role="sibling"))
    assert twins["new"].n_neurons == twins["fu"].n_neurons
    ds = Dataset("mouse", args.dataset or f"{args.scan}_fu_top75_n150_slope_mrf_gsf")
    sel = np.array(sorted(ds.load(i, arrays=False)["index"] for i in ds.ids()))

    res = dict(scan=args.scan, n_neurons=int(twins["fu"].n_neurons), n_analysed=int(len(sel)), seeds={k: list(map(int, t.seeds)) for k, t in twins.items()},
               prediction={}, agreement={})
    # 1. prediction, trial state
    for k, t in twins.items():
        rows = []
        for m in t.models:
            def call(images, data_key=None, behavior=None, pupil_center=None, m=m, key=t.data_key):  # the ensemble's own readout key
                return m.net(images, key, eye_pos=pupil_center, behavior=behavior)
            with torch.no_grad():
                me = evaluate(call, loaders, dat, device=device)
            rows.append(dict(val=float(np.nanmean(me["validation"]["single_trial_corr"])),
                             test_corr_to_average=float(np.nanmean(me["test"]["corr_to_average"]))))
        res["prediction"][k] = rows
        print(f"{k:7s} val corr " + " ".join(f"{r['val']:.4f}" for r in rows) + "   test corr to average "
              + " ".join(f"{r['test_corr_to_average']:.4f}" for r in rows), flush=True)

    # 2. agreement, analysis state, one presentation per test image
    (_, L), = loaders["test"].items()
    test = L.idx.numpy()
    with __import__("h5py").File(path, "r") as fh:
        ids = fh["item_info/frame2_image_id"][:][test]
    _, first = np.unique(ids, return_index=True)
    x = L.tensors[0][torch.as_tensor(test[first], device=L.tensors[0].device)]
    P = {}
    for k, t in twins.items():
        eye = t.eye.expand(len(x), -1)
        with torch.no_grad():
            P[k] = np.stack([np.concatenate([m.fu_call(x[i:i + 64], t.data_key, eye_pos=eye[i:i + 64]).cpu().numpy()
                                             for i in range(0, len(x), 64)]) for m in t.models])  # (seeds, images, neurons)
    fu = P["fu"]

    def vs_fu_triples(p):  # single network vs each three-seed subset of Fu, averaged over subsets
        return np.nanmean([corr(p, fu[list(c)].mean(0), axis=0) for c in itertools.combinations(range(len(fu)), 3)], 0)

    A = dict(
        fu_vs_other_fu=np.nanmean([corr(fu[k], np.delete(fu, k, 0).mean(0), axis=0) for k in range(len(fu))], 0),
        new_vs_fu=np.nanmean([vs_fu_triples(p) for p in P["new"]], 0),
        cfgsib_vs_fu=np.nanmean([vs_fu_triples(p) for p in P["cfgsib"]], 0),
        new_vs_other_new=np.nanmean([corr(P["new"][k], np.delete(P["new"], k, 0).mean(0), axis=0) for k in range(len(P["new"]))], 0),
        new_ensemble_vs_fu_ensemble=corr(P["new"].mean(0), fu.mean(0), axis=0),
        cfgsib_ensemble_vs_fu_ensemble=corr(P["cfgsib"].mean(0), fu.mean(0), axis=0))
    print(f"agreement over {len(x)} test images, median r (all neurons / analysed {len(sel)}):")
    for k, v in A.items():
        res["agreement"][k] = dict(all=float(np.nanmedian(v)), analysed=float(np.nanmedian(v[sel])),
                                   analysed_q25=float(np.nanpercentile(v[sel], 25)), analysed_q75=float(np.nanpercentile(v[sel], 75)))
        print(f"  {k:32s} {res['agreement'][k]['all']:.3f} / {res['agreement'][k]['analysed']:.3f}")
    vf = np.mean([r["val"] for r in res["prediction"]["fu"]])
    vn = np.mean([r["val"] for r in res["prediction"]["new"]])
    a_fu, a_new = res["agreement"]["fu_vs_other_fu"]["analysed"], res["agreement"]["new_vs_fu"]["analysed"]
    res["pass"] = dict(val_fu=vf, val_new=vn, val_ok=bool(vn >= vf - 0.01), agreement_ok=bool(a_new >= a_fu - 0.02))
    res["pass"]["ok"] = res["pass"]["val_ok"] and res["pass"]["agreement_ok"]
    print(f"PASS={res['pass']['ok']}: val corr new {vn:.4f} vs Fu {vf:.4f}; agreement with Fu {a_new:.3f} vs Fu's own {a_fu:.3f}")
    seedsib_validation(args.scan, write=True).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
