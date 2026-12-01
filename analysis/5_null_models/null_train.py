"""Null-model twins: Fu et al.'s architecture trained on ground-truth responses (fu2026_letter_reply.mouse.ground_truth).
GPU.

    python analysis/5_null_models/null_train.py --family gauss --arch fu                    # Model A
    python analysis/5_null_models/null_train.py --family gauss --normalization --arch fu    # Model B
    python analysis/5_null_models/null_train.py --family gauss --facilitation 5 --arch fu   # Model C (beta 5)
    python analysis/5_null_models/null_train.py ... --seeds 2718 3141 1618 4669 --out-suffix sib   # held-out sibling
    SMOKE=1 python analysis/5_null_models/null_train.py --family gauss --arch fu            # 2 epochs, one seed, not saved

1. Ground truth: ``n`` LN Gabor neurons of the family (population seed 0), each filter scaled so its drive has SD 1
   over the scan's training images.
2. Responses: Poisson with mean gain x ground-truth response to the scan's own images, each neuron's gain set so its
   leave-one-out reliability on the repeated test images equals a target drawn from the scan's real neurons (seed 1);
   then divided by their SD over all trials, as NeuroNormalizer does with real responses.
3. Twin: Fu et al.'s architecture and recipe for the scan (fu2026_letter_reply.mouse.fu_train: their config from
   data/fu_original/<scan>.json, batch 60, seeds 1009 1215 2606 99999), trained on the scan's images, trial split, eye
   and behaviour traces, with the synthetic responses.

Writes models/null_fu/<scan>/<tag>/ (FU26_ROOT): ground_truth.npz (parameters, filters, supports, gains, reliability
targets, noiseless and normalised responses), one checkpoint, json and per-neuron metrics per seed (plus the
correlation of the test predictions with the noiseless ground truth), and selection.json listing the seeds as the
ensemble. Finished seeds are skipped on restart. An existing ground_truth.npz (in the output folder) is reused.

Provenance: the letter's null twins (models/null_fu/26865-5-17/<tag>) reused the ground truth of the
superseded retrained-twin null models (models/null/<scan>/<tag>/ground_truth.npz, same code, same seeds), copied by
this script; that copy and the ``--arch twin`` branch (our retrained-twin configuration) were cut in the port.
"""
import argparse
import json
import os
import time
import warnings

import h5py
import numpy as np
import torch

warnings.filterwarnings("ignore")
import fu2026_letter_reply.mouse  # noqa: F401,E402  (collections aliases for neuralpredictors 0.3.0)
from fu2026_letter_reply.common.metrics import corr, loo_reliability  # noqa: E402
from fu2026_letter_reply.common.provenance import git_state  # noqa: E402
from fu2026_letter_reply.mouse import ground_truth as gtm  # noqa: E402
from fu2026_letter_reply.mouse.data import (aperture_radius, data_key_from_path, reseed_train_sampler,  # noqa: E402
                                       scan_loaders, training_means)
from fu2026_letter_reply.mouse.train import evaluate, predict, train  # noqa: E402
from fu2026_letter_reply.mouse.fu_model import scan_meta  # noqa: E402
from fu2026_letter_reply.mouse.fu_train import FU_SEEDS, FU_TRAIN, build_fu_trainable  # noqa: E402
from fu2026_letter_reply.paths import models, models_out, mouse_scan_file  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_test_images(images, dat, path):
    """Full-field and 48-deg aperture versions of the repeated test images, one presentation each, paired by image id."""
    test = np.where(dat.tiers == "test")[0]
    with h5py.File(path, "r") as fh:
        ids = fh["item_info/frame2_image_id"][:]
    ap = aperture_radius(path) < 1
    full, aper = {}, {}
    for t in test:
        (aper if ap[t] else full).setdefault(int(ids[t]), int(t))
    common = sorted(set(full) & set(aper))
    return images[[full[i] for i in common]], images[[aper[i] for i in common]]


def ground_truth_responses(family, n, loaders, dat, path, device, nonlinearity="elu1", normalization=False, beta=None, pool_scale=1.0,
                           fac_profile="ortho"):
    """Filters, noiseless responses, gains, targets and normalised Poisson responses for every trial."""
    (_, L), = loaders["train"].items()
    images = L.tensors[0]
    p = gtm.population(family, n, seed=0)
    f, support = gtm.filters(p)
    f = gtm.scale_to_drive_sd(f, images)
    extra = {}
    if normalization or beta is not None:
        pool_p = gtm.pool_population()
        pool, _ = gtm.filters(pool_p)
        pool = gtm.scale_to_drive_sd(pool, images)
        full, aper = paired_test_images(images, dat, path)
        w, mr = gtm.calibrate_pool_weight(f, pool, full, aper, nonlinearity)
        if pool_scale != 1.0:  # a deliberately stronger normalization (null_calibrate_b.py): no longer matched to Fu's ratio
            w0 = w
            w = w0 * pool_scale
            mr = float(np.median(gtm.modulation_ratio(gtm.GroundTruth(f, nonlinearity, pool, w, 0.0).to(full.device), full, aper)))
            log(f"pool weight scaled x{pool_scale:g}: {w0:.3f} -> {w:.3f}")
        extra = dict(pool=pool.astype(np.float32), pool_w=w, pool_d0=0.0, pool_modulation_ratio=mr)
        log(f"normalization pool: {len(pool)} Gabors, weight {w:.3f} -> median modulation ratio {mr:.3f} ({len(full)} image pairs)")
        if beta is not None:
            extra.update(fac=gtm.facilitation_weights(p, pool_p, fac_profile), fac_beta=float(beta))
            log(f"genuine facilitation (Model C): beta {beta:g}, ring orientation profile {fac_profile}")
    gt = gtm.GroundTruth(f, nonlinearity, extra.get("pool"), extra.get("pool_w", 0.0), 0.0, extra.get("fac"), extra.get("fac_beta", 0.0)).to(device)
    with torch.no_grad():
        rates = torch.cat([gt(images[i:i + 2048]) for i in range(0, len(images), 2048)]).cpu().numpy()
    test = np.where(dat.tiers == "test")[0]
    hashes = dat.condition_hashes
    with h5py.File(path, "r") as fh:
        real_rel = loo_reliability(fh["responses"][:][test], hashes[test])
    rng = np.random.default_rng(1)
    targets = np.clip(rng.choice(real_rel[np.isfinite(real_rel)], n), 0.05, 0.9)
    gains = gtm.gains_for_reliability(rates[test], hashes[test], targets)
    counts = rng.poisson(gains * rates).astype(np.float32)
    sd = counts.std(0)
    sd[sd == 0] = 1.0
    achieved = loo_reliability(counts[test], hashes[test])
    return dict(nonlinearity=nonlinearity, **extra, params=p, filters=f, support=support, rates=rates.astype(np.float32), gains=gains, targets=targets,
                achieved_reliability=achieved, responses=(counts / sd).astype(np.float32), response_sd=sd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=gtm.FAMILIES, required=True)
    ap.add_argument("--nonlinearity", choices=list(gtm.NONLINEARITIES), default="elu1")
    ap.add_argument("--normalization", action="store_true", help="the Letter's Model B: divisive normalization by a global pool")
    ap.add_argument("--facilitation", type=float, default=None, metavar="BETA",
                    help="the Letter's Model C: Model B plus genuine orthogonal facilitation with gain BETA")
    ap.add_argument("--fac-profile", choices=("ortho", "measured"), default="ortho",
                    help="orientation profile of the facilitatory ring (ground_truth.FAC_PROFILES); measured -> tag suffix 'm'")
    ap.add_argument("--pool-scale", type=float, default=1.0,
                    help="Model B: multiply the calibrated pool weight (stronger normalization); tag gets _x<scale>")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--scan", default="26865-5-17")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: Fu et al.'s seeds (fu_train.FU_SEEDS)")
    ap.add_argument("--arch", choices=("fu",), default="fu", help="Fu et al.'s architecture and recipe (the only one kept)")
    ap.add_argument("--max-epoch", type=int, default=500)
    ap.add_argument("--out-suffix", default="", help="write to <tag>_<suffix> (e.g. sib: a held-out sibling with other seeds), "
                    "with the ground truth copied from <tag> so the synthetic responses are identical")
    args = ap.parse_args()
    if args.seeds is None:
        args.seeds = list(FU_SEEDS)
    smoke = bool(os.environ.get("SMOKE"))
    if smoke:
        args.seeds, args.max_epoch = args.seeds[:1], 2
    device = "cuda"
    path = mouse_scan_file(args.scan)
    key = data_key_from_path(str(path))
    tag = args.family + ("" if args.nonlinearity == "elu1" else f"_{args.nonlinearity}") + \
        (f"_fac{args.facilitation:g}" if args.facilitation is not None else ("_norm" if args.normalization else "")) + \
        ("m" if args.facilitation is not None and args.fac_profile == "measured" else "") + \
        (f"_x{args.pool_scale:g}" if args.pool_scale != 1.0 else "")
    out = models_out("null_fu", args.scan, tag + (f"_{args.out_suffix}" if args.out_suffix else ""))
    out.mkdir(parents=True, exist_ok=True)  # a name like "gauss_fac0.7" looks like a file to models_out()
    if args.out_suffix and not (out / "ground_truth.npz").exists():
        import shutil
        src = models("null_fu", args.scan, tag) / "ground_truth.npz"
        shutil.copyfile(src, out / "ground_truth.npz")
        log(f"ground truth copied from {src}")
    fu_cfg = scan_meta(args.scan)["roles"]["cnn"]["config"]
    core_name, ro_name = "fu", fu_cfg["net_hash"][:8]

    t0 = time.time()
    loaders, dat = scan_loaders(path, batch_size=FU_TRAIN["batch_size"], device=device)
    gt_file = out / "ground_truth.npz"
    if gt_file.exists():
        z = np.load(gt_file)
        responses = z["responses"]
        log(f"ground truth loaded from {gt_file}")
    else:
        g = ground_truth_responses(args.family, args.n, loaders, dat, path, device, args.nonlinearity, args.normalization, args.facilitation,
                                 args.pool_scale, args.fac_profile)
        responses = g["responses"]
        if not smoke:
            np.savez_compressed(gt_file, **{f"param_{k}": v for k, v in g.pop("params").items()}, **g,
                                tiers=dat.tiers, condition_hashes=dat.condition_hashes)
        log(f"ground truth: {tag}, {args.n} neurons; test reliability target median {np.median(g['targets']):.3f}, "
            f"achieved {np.nanmedian(g['achieved_reliability']):.3f}")
    (_, L), = loaders["train"].items()
    L.tensors[1] = torch.as_tensor(responses, device=device)  # the tiers' loaders share this tensor list
    test = np.where(dat.tiers == "test")[0]
    rates_test = np.load(gt_file)["rates"][test] if gt_file.exists() else None
    mean_resp, mean_pupil = training_means(loaders)
    r_test = aperture_radius(path)[dat.tiers == "test"]
    groups = {"full_field": r_test >= 1, "aperture": r_test < 1}
    log(f"{key}: {args.n} synthetic neurons, config {core_name} + {ro_name}, seeds {args.seeds} "
        f"(data ready in {time.time() - t0:.0f} s)")

    for seed in args.seeds:
        name = f"{core_name}__{ro_name}__seed{seed}"
        if (out / f"{name}.json").exists() and not smoke:
            log(f"skip {name} (done)")
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        reseed_train_sampler(loaders, seed)
        model = build_fu_trainable(fu_cfg, key, args.n, mean_resp, mean_pupil)
        t1 = time.time()
        model, history = train(model, loaders, seed, schedule=FU_TRAIN["schedule"], max_epoch=args.max_epoch,
                               patience=FU_TRAIN["patience"], device=device, log=log)
        metrics = evaluate(model, loaders, dat, device=device, test_groups=groups)
        summary = {"val_single_trial_corr": float(np.nanmean(metrics["validation"]["single_trial_corr"])),
                   **{f"test_{k}": float(np.nanmean(metrics["test"][k])) for k in ("single_trial_corr", "corr_to_average", "ccnorm")}}
        if rates_test is not None:
            (k, loader), = loaders["test"].items()
            _, yhat = predict(model, loader, k, device)
            true_corr = corr(yhat, rates_test, axis=0)
            summary["test_corr_to_ground_truth"] = float(np.nanmean(true_corr))
        else:
            true_corr = np.full(args.n, np.nan)
        rec = dict(name=name, data_key=key, core=core_name, readout=ro_name, seed=seed, family=args.family, nonlinearity=args.nonlinearity, **git_state(),
                   arch=args.arch, fu_config=fu_cfg,
                   epochs=history[-1]["epoch"] if history else 0, train_time_s=time.time() - t1, summary=summary,
                   history=history)
        log(f"done {name} ({rec['train_time_s'] / 60:.1f} min, {rec['epochs']} epochs): {json.dumps(summary)}")
        if smoke:
            return
        torch.save(model.net.state_dict(), out / f"{name}.pt")
        np.savez_compressed(out / f"{name}_per_neuron.npz", val_single_trial_corr=metrics["validation"]["single_trial_corr"],
                            test_corr_to_ground_truth=true_corr,
                            **{f"{tier}_{k}": v for tier, m in metrics.items() if tier.startswith("test") for k, v in m.items()})
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1))

    runs = sorted(p.stem for p in out.glob("*__seed*.json"))
    best = dict(core=core_name, readout=ro_name, all_seeds=sorted(json.loads((out / f"{r}.json").read_text())["seed"] for r in runs),
                ensemble_runs=runs)
    (out / "selection.json").write_text(json.dumps(dict(data_key=key, family=args.family, nonlinearity=args.nonlinearity,
                                                        arch=args.arch, n_neurons=args.n,
                                                        fu_config=fu_cfg, best=best), indent=1))
    log(f"selection: {len(runs)} runs -> {out / 'selection.json'}")


if __name__ == "__main__":
    main()
