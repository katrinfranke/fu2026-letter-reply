"""A seed sibling of Fu et al.'s paper ensemble: the scan's paper CNN configuration, trained on the real responses with
new seeds (the held-out evaluator should differ from the paper ensemble only in the seed, not in a
hyperparameter as the old configuration sibling does).

    python analysis/1_models/train_fu_seeds.py --scan 26865-5-17 [--seeds 1 2 3 4]

Network and recipe: fu2026_letter_reply.mouse.fu_train (Fu's configuration from data/fu_original/<scan>.json, role "cnn";
staticnet_mei initialisation, Poisson loss + regularisers, Adam 0.005 then 0.001, early stopping on validation
correlation, batch 60), trained on the scan's Zenodo file with our loaders (normalisation as Fu's TrainStats). Fu's
readout indexes every unit of that file in order, so neuron i here is Fu's neuron i.

Writes FU26_ROOT/models/fu_seedsib/<scan>/fu__<hash>__seed<s>.{pt,json} and _per_neuron.npz, and selection.json (arch "fu",
the ensemble = all finished seeds), which FuTwin(scan, model_dir=...) loads. Each seed's json records Fu's validation
correlation of the same configuration (mean and per seed, from the scan's metadata) next to ours. Finished seeds are
skipped on restart. Validation against Fu's ensemble: analysis/1_models/validate_fu_seeds.py.
"""
import argparse
import json
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
import fu2026_letter_reply.mouse  # noqa: F401,E402  (collections aliases for neuralpredictors 0.3.0)
from fu2026_letter_reply.common.provenance import git_state  # noqa: E402
from fu2026_letter_reply.mouse.data import (aperture_radius, data_key_from_path, reseed_train_sampler,  # noqa: E402
                                       scan_loaders, training_means)
from fu2026_letter_reply.mouse.fu_model import scan_meta  # noqa: E402
from fu2026_letter_reply.mouse.fu_train import FU_TRAIN, build_fu_trainable  # noqa: E402
from fu2026_letter_reply.mouse.train import evaluate, train  # noqa: E402
from fu2026_letter_reply.paths import mouse_scan_file, models_out  # noqa: E402

SIB_SEEDS = (1, 2, 3, 4)  # disjoint from Fu's 1009, 1215, 2606, 99999; four, as the paper ensemble


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SIB_SEEDS))
    ap.add_argument("--max-epoch", type=int, default=FU_TRAIN["max_epoch"])
    args = ap.parse_args()
    device = "cuda"
    meta = scan_meta(args.scan)
    cfg = meta["roles"]["cnn"]["config"]
    h = cfg["net_hash"]
    fu_val = dict(mean=meta["best_model_rule"]["val_corr"][h]["mean"], per_seed={s["seed"]: s["val_corr"] for s in meta["cnn_seeds"]})
    path = mouse_scan_file(args.scan)
    key = data_key_from_path(str(path))
    out = models_out("fu_seedsib", args.scan)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    loaders, dat = scan_loaders(path, batch_size=FU_TRAIN["batch_size"], device=device)
    (_, L), = loaders["train"].items()
    n = int(L.tensors[1].shape[1])
    mean_resp, mean_pupil = training_means(loaders)
    r_test = aperture_radius(path)[dat.tiers == "test"]
    groups = {"full_field": r_test >= 1, "aperture": r_test < 1}
    log(f"{key}: {n} neurons, Fu config {h[:8]} (Fu val corr mean {fu_val['mean']:.4f}), seeds {args.seeds} "
        f"(data ready in {time.time() - t0:.0f} s)")
    for seed in args.seeds:
        name = f"fu__{h[:8]}__seed{seed}"
        if (out / f"{name}.json").exists():
            log(f"skip {name} (done)")
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        reseed_train_sampler(loaders, seed)
        model = build_fu_trainable(cfg, key, n, mean_resp, mean_pupil)
        t1 = time.time()
        model, history = train(model, loaders, seed, schedule=FU_TRAIN["schedule"], max_epoch=args.max_epoch,
                               patience=FU_TRAIN["patience"], device=device, log=log)
        metrics = evaluate(model, loaders, dat, device=device, test_groups=groups)
        summary = {"val_single_trial_corr": float(np.nanmean(metrics["validation"]["single_trial_corr"])),
                   **{f"test_{k}": float(np.nanmean(metrics["test"][k])) for k in ("single_trial_corr", "corr_to_average", "ccnorm")}}
        rec = dict(name=name, scan=args.scan, data_key=key, seed=seed, n_neurons=n, **git_state(), arch="fu", fu_config=cfg,
                   fu_val_corr=fu_val, epochs=history[-1]["epoch"] if history else 0, train_time_s=time.time() - t1,
                   summary=summary, history=history)
        log(f"done {name} ({rec['train_time_s'] / 60:.1f} min, {rec['epochs']} epochs): {json.dumps(summary)} "
            f"(Fu's seeds: val {fu_val['mean']:.4f})")
        torch.save(model.net.state_dict(), out / f"{name}.pt")
        np.savez_compressed(out / f"{name}_per_neuron.npz", val_single_trial_corr=metrics["validation"]["single_trial_corr"],
                            **{f"{tier}_{k}": v for tier, m in metrics.items() if tier.startswith("test") for k, v in m.items()})
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    runs = sorted(p.stem for p in out.glob("fu__*__seed*.json"))
    best = dict(core="fu", readout=h[:8], all_seeds=sorted(json.loads((out / f"{r}.json").read_text())["seed"] for r in runs),
                ensemble_runs=runs)
    (out / "selection.json").write_text(json.dumps(dict(data_key=key, scan=args.scan, arch="fu", role="seed_sibling",
                                                        n_neurons=n, fu_config=cfg, best=best), indent=1))
    log(f"selection: {len(runs)} runs -> {out / 'selection.json'}")


if __name__ == "__main__":
    main()
