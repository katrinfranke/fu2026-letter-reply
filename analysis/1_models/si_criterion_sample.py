"""Fu et al.'s less stringent neuron selection applied to every recorded neuron, then the SI distribution of a random
sample (Methods, "Selection of neurons for closed-loop"; Figure S1E).

    CUDA_VISIBLE_DEVICES=4 python analysis/1_models/si_criterion_sample.py --scan 26865-5-17 [--n 50]

1. Every recorded neuron of the scan: response reliability (Fu's leave-one-out measure on the test repeats) and model
   test correlation (Fu's paper model, our stateless setting, prediction vs the repeat average over the 100 test
   images). Ranked on each, ranks averaged, the top ``--top`` (default 75%) kept. Fu also removed duplicate cells by
   3D proximity; the h5 has no cell positions, so that step is skipped (duplicates are sampled at their frequency).
2. ``--n`` neurons drawn at random (seed 0) from that pool, through the 100% size-tuning protocol of
   si_selection_check.py (null_pipeline.protocol); SI = 1 - (R_largest - R_0) / (R_max - R_0).
Also reports how our test correlation agrees with Fu's stored one for the neurons in Fu's MEI table.
``--exclude --seed 1 --tag _add100 --n 100`` adds neurons not in the first sample (150 per scan in all).
(The replication sample, --tag _rep150, is not part of this repository.)
Writes results/mouse/si_criterion_sample_<scan>[<tag>].json.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import rankdata, spearmanr

from fu2026_letter_reply.common.metrics import corr, loo_reliability
from fu2026_letter_reply.common.size_tuning import MICHELSON, suppression_index
from fu2026_letter_reply.mouse import GEOMETRY as G
from fu2026_letter_reply.mouse.fu_twin import FuTwin
from fu2026_letter_reply.paths import data, inputs, mouse_scan_file, results


def null_pipeline():
    """analysis/5_null_models/null_pipeline.py (stage L) as a module, for its 100% size-tuning protocol (``protocol``, ``RADII``)."""
    spec = importlib.util.spec_from_file_location("null_pipeline", Path(__file__).resolve().parents[1] / "5_null_models" / "null_pipeline.py")
    NP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(NP)
    return NP


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--top", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", action="store_true",
                    help="leave out the neurons of the scan's existing si_criterion_sample_<scan>.json (adds new ones)")
    ap.add_argument("--tag", default="", help="output si_criterion_sample_<scan><tag>.json")
    ap.add_argument("--exclude-tags", nargs="+", default=[""],
                    help="with --exclude: samples to exclude (replication: '' _add100)")
    args = ap.parse_args()
    t0 = time.time()
    twin = FuTwin(args.scan)
    with h5py.File(mouse_scan_file(args.scan), "r") as f:
        test = np.where(f["tiers"][:].astype(str) == "test")[0]
        hashes = f["condition_hashes"][:][test]
        resp = f["responses"][:][test]
        imgs = f["images"][:][test].astype(np.float32)
        mean, std = float(f["statistics/images/all/mean"][()]), float(f["statistics/images/all/std"][()])
    rel = loo_reliability(resp, hashes)
    uniq, first, inv = np.unique(hashes, return_index=True, return_inverse=True)
    ybar = np.stack([resp[inv == i].mean(0) for i in range(len(uniq))])
    n_all = resp.shape[1]
    pred = np.concatenate([twin.respond((imgs[first] - mean) / std, list(range(s, min(s + 1024, n_all))))
                           for s in range(0, n_all, 1024)], axis=1)
    tc = corr(ybar, pred, axis=0)
    score = (rankdata(-np.nan_to_num(rel, nan=-9)) + rankdata(-np.nan_to_num(tc, nan=-9))) / 2
    order = np.argsort(score, kind="stable")
    pool = np.sort(order[: int(round(args.top * n_all))])
    fu = np.load(data("fu_original", f"{args.scan}_cnn.npz"))
    fu_ids = fu["neuron_id"].astype(int)
    agree = spearmanr(tc[fu_ids], fu["corr_to_average"]).correlation
    done = set()
    if args.exclude:
        done = {int(i) for t in args.exclude_tags
                for i in json.loads(inputs("mouse", f"si_criterion_sample_{args.scan}{t}.json").read_text())["neurons"]}
    avail = np.array([i for i in pool if int(i) not in done])
    idx = sorted(np.random.default_rng(args.seed).choice(avail, args.n, replace=False).tolist())
    NP = null_pipeline()
    prot = NP.protocol(twin, idx, {"100": twin.units.amplitude(MICHELSON["100"])})
    rows = {str(i): dict(reliability=float(rel[i]), test_corr=float(tc[i]), score_rank=int(np.where(order == i)[0][0]),
                         in_fu_table=bool(i in set(fu_ids)), rf_fit_err=prot[i]["rf"]["fit_err"],
                         si100=suppression_index(NP.RADII, prot[i]["size_tuning"]["100"]["curve"], G.max_disk_radius_deg))
            for i in idx}
    si = np.array([r["si100"] for r in rows.values()], float)
    si = si[np.isfinite(si)]
    summ = dict(n_recorded=int(n_all), pool=int(len(pool)), n=int(len(si)), si_median=float(np.median(si)),
                si_q25=float(np.percentile(si, 25)), si_q75=float(np.percentile(si, 75)),
                share_below_005=float(np.mean(si < 0.05)), share_01=float(np.mean(si >= 0.1)), share_03=float(np.mean(si >= 0.3)),
                reliability_median=float(np.median([r["reliability"] for r in rows.values()])),
                test_corr_median=float(np.median([r["test_corr"] for r in rows.values()])),
                pool_test_corr_median=float(np.nanmedian(tc[pool])), all_test_corr_median=float(np.nanmedian(tc)),
                spearman_our_vs_fu_test_corr=float(agree), fu_table_in_pool=float(np.mean(np.isin(fu_ids, pool))))
    results("mouse", f"si_criterion_sample_{args.scan}{args.tag}.json").write_text(json.dumps(dict(summary=summ, neurons=rows), indent=1))
    print(json.dumps(summ, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
