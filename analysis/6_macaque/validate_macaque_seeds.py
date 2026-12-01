"""Is the macaque seed sibling (the shipped V1 architecture retrained with seeds 11-15, train_v1_real.sh with
TRAINED_DIR=models/macaque_seedsib/trained) a sibling of the shipped twin, differing only in the seed?

    EXPERIMENT_DIR=<macaque_real experiment folder> FEATURES_DIR=... TRAINED_MODELS_DIR=... \\
        python analysis/6_macaque/validate_macaque_seeds.py [--dataset fu2026_v1_slope_mrf_gsf]

(analysis/6_macaque/run.sh R sets the environment.) Builds models/macaque_seedsib/ensemble/{member,v1_convnext}_{1..5}.pth.tar
(copies of the trained member_{11..15}) and one-member folders for every shipped and new member, then, with dualneuron's
own evaluation (training.eval_ensemble: the twin's training transform, readout at the learned positions, the recorded
test set, nnvision's centred correlation):
1. prediction: per-neuron correlation to the repeat average for each single member and both 5-member ensembles;
2. agreement over the test images: per neuron, Pearson r between a single member and the mean of four shipped members:
   shipped member k vs the other four (the target); a new member vs each four-member subset of the shipped twin
   (averaged); new ensemble vs shipped ensemble.
Medians over all 458 neurons and over the dataset's analysed neurons. Pass rule (printed): the new ensemble's median
correlation to the average within 0.01 of the shipped ensemble's, and new-vs-shipped agreement at least the shipped
leave-one-out agreement minus 0.02 (analysed neurons). Writes models/macaque_seedsib/validation.json.
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
from PIL import Image

from dualneuron.data.recordings import build_response_matrix, load_sessions
from dualneuron.training.config import TrainConfig
from dualneuron.training.dataset import training_transform
from dualneuron.training.eval_ensemble import correlation_to_average
from dualneuron.twins.nets import load_model

from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.macaque.twin import SHIPPED_DIR
from fu2026_letter_reply.paths import models, models_out

SEEDS = (11, 12, 13, 14, 15)


def link(dst, src):
    """Copy (the lab share does not support symbolic links; members are 362 KB)."""
    import shutil
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def predict(weights_dir, ensemble, x, device):
    m = load_model(architecture="v1", ensemble=ensemble, centered=False, weights_dir=str(weights_dir), device=device).eval()
    with torch.no_grad():
        return np.concatenate([m(x[i:i + 64]).float().cpu().numpy() for i in range(0, len(x), 64)])


def corr_cols(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).mean(0) / (a.std(0) * b.std(0) + 1e-8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="fu2026_v1_slope_mrf_gsf")
    args = ap.parse_args()
    device = "cuda"
    root = models_out("macaque_seedsib")  # written here; the trained members are read from FU26_ROOT/models, else FU26_DATA/models
    trained = models("macaque_seedsib", "trained", "v1", "convnext", "correlations.npy").parent
    for k, s in enumerate(SEEDS, 1):
        assert (trained / f"member_{s}.pth.tar").exists(), f"member_{s} not trained yet"
        link(root / "ensemble" / f"member_{k}.pth.tar", trained / f"member_{s}.pth.tar")       # naming of the earlier training code
        link(root / "ensemble" / f"v1_convnext_{k}.pth.tar", trained / f"member_{s}.pth.tar")  # dualneuron 969b823 (MacaqueTwin)
        for name in ("member_1.pth.tar", "v1_convnext_1.pth.tar"):  # one-member folders, both namings
            link(root / "members" / f"new_{s}" / name, trained / f"member_{s}.pth.tar")
            link(root / "members" / f"shipped_{k}" / name, os.path.join(SHIPPED_DIR, f"v1_convnext_{k}.pth.tar"))

    config = TrainConfig(area="v1", backbone="convnext")
    sessions = load_sessions(config.area)
    test_ids, recorded_avg, _ = build_response_matrix(sessions, "test")
    tf = training_transform(config.area, config.backbone)
    x = torch.stack([tf(Image.fromarray(np.load(os.path.join(config.image_dir, f"{int(i):06d}.npy"))).convert("L"))
                     for i in test_ids]).to(device)

    P = {f"shipped_{k}": predict(root / "members" / f"shipped_{k}", False, x, device) for k in range(1, 6)}
    P.update({f"new_{s}": predict(root / "members" / f"new_{s}", False, x, device) for s in SEEDS})
    P["shipped"] = predict(SHIPPED_DIR, True, x, device)
    P["new"] = predict(root / "ensemble", True, x, device)
    ds = Dataset("macaque", args.dataset)
    sel = np.array(sorted(ds.load(i, arrays=False)["index"] for i in ds.ids()))

    res = dict(seeds=list(SEEDS), n_neurons=int(P["shipped"].shape[1]), n_analysed=int(len(sel)), n_test_images=int(len(test_ids)),
               prediction={}, agreement={})
    print("correlation to the repeat average, median over all / analysed neurons (n > 0.75):")
    for k, p in P.items():
        c = correlation_to_average(p, recorded_avg)
        res["prediction"][k] = dict(median_all=float(np.nanmedian(c)), median_analysed=float(np.nanmedian(c[sel])),
                                    n_above_075=int(np.nansum(c > 0.75)))
        print(f"  {k:10s} {res['prediction'][k]['median_all']:.4f} / {res['prediction'][k]['median_analysed']:.4f} ({res['prediction'][k]['n_above_075']})")
    ship = np.stack([P[f"shipped_{k}"] for k in range(1, 6)])
    new = np.stack([P[f"new_{s}"] for s in SEEDS])

    def vs_shipped_quads(p):
        return np.nanmean([corr_cols(p, ship[list(c)].mean(0)) for c in itertools.combinations(range(5), 4)], 0)
    A = dict(shipped_vs_other_shipped=np.nanmean([corr_cols(ship[k], np.delete(ship, k, 0).mean(0)) for k in range(5)], 0),
             new_vs_shipped=np.nanmean([vs_shipped_quads(p) for p in new], 0),
             new_vs_other_new=np.nanmean([corr_cols(new[k], np.delete(new, k, 0).mean(0)) for k in range(5)], 0),
             new_ensemble_vs_shipped_ensemble=corr_cols(P["new"], P["shipped"]))
    print(f"agreement over {len(test_ids)} test images, median r (all / analysed {len(sel)}):")
    for k, v in A.items():
        res["agreement"][k] = dict(all=float(np.nanmedian(v)), analysed=float(np.nanmedian(v[sel])))
        print(f"  {k:34s} {res['agreement'][k]['all']:.3f} / {res['agreement'][k]['analysed']:.3f}")
    vs, vn = res["prediction"]["shipped"]["median_analysed"], res["prediction"]["new"]["median_analysed"]
    a_s, a_n = res["agreement"]["shipped_vs_other_shipped"]["analysed"], res["agreement"]["new_vs_shipped"]["analysed"]
    res["pass"] = dict(corr_shipped=vs, corr_new=vn, corr_ok=bool(vn >= vs - 0.01), agreement_ok=bool(a_n >= a_s - 0.02))
    res["pass"]["ok"] = res["pass"]["corr_ok"] and res["pass"]["agreement_ok"]
    print(f"PASS={res['pass']['ok']}: corr to average (analysed) new {vn:.4f} vs shipped {vs:.4f}; agreement with shipped "
          f"{a_n:.3f} vs shipped leave-one-out {a_s:.3f}")
    (root / "validation.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
