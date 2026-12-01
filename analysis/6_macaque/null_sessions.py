"""Synthetic V1 sessions for the macaque null-model test: the real sessions trial for trial, responses from a ground truth.

    python analysis/6_macaque/null_sessions.py --model A
    python analysis/6_macaque/null_sessions.py --model B
    python analysis/6_macaque/null_sessions.py --model C --beta 2

The real recordings (monkey_color/v1_monkey_data/V1_export: 24,075 stimuli, 32 sessions, 458 units) define everything
except the responses. Each real unit's slot (in dualneuron's SESSION_ORDER, so the global index matches the twin's)
is given one ground-truth neuron (fu2026_letter_reply.macaque.ground_truth). Its responses are Poisson counts with mean
gain x the ground-truth response to the image as the twin sees it (93-px centre crop of the 233-px frame, z-scored
with mean 124.54466 and SD 70.28), for every training and test trial of that session, with the gain set so its
leave-one-out reliability over the session's repeated test images equals the real unit's. Counts go in the first of
the 12 time bins (V1 sums all 12), capped at 255 (uint8).

Writes results/macaque_null/<tag>/experiment/v1/trials/*.pickle (other keys copied from the real sessions) and
models/null_macaque/<tag>/ground_truth.npz (the original wrote both under data/ and models/ of the project root), and the experiment folder the trainer reads,
$FU26_LINK_ROOT/<tag>/v1/{trials, images} (default ~/.cache/fu2026_letter_reply/macaque_null): links to those trials and to the
real stimuli (the lab share does not support links).
"""
import argparse
import glob
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fu2026_letter_reply.common.metrics import loo_reliability
from fu2026_letter_reply.macaque import ground_truth as gtm
from fu2026_letter_reply.paths import data, models_out, results

EXPORT = os.environ.get("FU26_V1_EXPORT", "V1_export")  # the V1 recordings export of dualneuron-blocks (lab only; not public)
LINK_ROOT = Path(os.environ.get("FU26_LINK_ROOT", Path.home() / ".cache" / "fu2026_letter_reply" / "macaque_null"))
IMG_MEAN, IMG_STD, CROP = 124.54466, 70.28, 70  # registry v1/convnext: centre crop 93 of 233 (70 per side)
from dualneuron.data.recordings import SESSION_ORDER  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stimuli():
    """(ids, uint8 crops (n, 93, 93)) of every stimulus, cached after the first read (FU26_DATA/data/macaque_v1, else results/macaque_null)."""
    cache_out = results("macaque_null", "images_crop93.npz")
    cache = cache_out if cache_out.exists() else data("macaque_v1", "images_crop93.npz")
    if cache.exists():
        z = np.load(cache)
        return z["ids"], z["images"]
    files = sorted(glob.glob(os.path.join(EXPORT, "images", "*.npy")))
    ids = np.array([int(os.path.basename(f)[:-4]) for f in files])
    with ThreadPoolExecutor(32) as ex:
        imgs = list(ex.map(lambda f: np.load(f)[CROP:-CROP, CROP:-CROP], files))
    images = np.stack(imgs).astype(np.uint8)
    np.savez(cache_out, ids=ids, images=images)
    return ids, images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("A", "B", "C"), required=True)
    ap.add_argument("--beta", type=float, default=None, help="Model C facilitation gain")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.model == "C" and args.beta is None:
        raise SystemExit("Model C needs --beta")
    tag = f"model_c{args.beta:g}" if args.model == "C" else {"A": "model_a", "B": "model_b"}[args.model]
    t0 = time.time()
    ids, crops = stimuli()
    row = {int(i): k for k, i in enumerate(ids)}
    x = torch.as_tensor((crops.astype(np.float32) - IMG_MEAN) / IMG_STD, device="cuda")[:, None]
    log(f"{len(ids)} stimuli ({x.shape[-1]} px; {(time.time() - t0) / 60:.1f} min)")

    sessions = []
    for f in glob.glob(os.path.join(EXPORT, "neuronal_data", "CSRF19_V1_*.pickle")):
        with open(f, "rb") as fh:
            sessions.append(pickle.load(fh))
    rank = {sid: i for i, sid in enumerate(SESSION_ORDER["v1"])}
    sessions.sort(key=lambda s: rank[int(s["session_id"])])
    n = sum(len(s["unit_ids"]) for s in sessions)
    train_rows = sorted({row[int(i)] for s in sessions for i in s["training_image_ids"]})

    p = gtm.population(n, seed=0)
    f = gtm.scale_to_drive_sd(gtm.filters(p), x[train_rows])
    extra = {}
    if args.model in ("B", "C"):
        pool = gtm.scale_to_drive_sd(gtm.filters(gtm.pool_population()), x[train_rows])
        sel = np.random.default_rng(0).choice(train_rows, 400, replace=False)
        w, mr = gtm.calibrate_pool_weight(f, pool, np.stack([p["x"], p["y"]], 1), x[sel])
        extra = dict(pool=pool.astype(np.float32), pool_w=w, pool_modulation_ratio=mr)
        log(f"normalization pool: weight {w:.3f} -> median modulation ratio {mr:.3f}")
        if args.model == "C":
            extra.update(fac=gtm.facilitation_weights(p, gtm.pool_population()), fac_beta=args.beta)
    gt = gtm.GroundTruth(f, "elu1", extra.get("pool"), extra.get("pool_w", 0.0), 0.0, extra.get("fac"), extra.get("fac_beta", 0.0)).cuda()
    with torch.no_grad():
        rates = torch.cat([gt(x[i:i + 512]) for i in range(0, len(x), 512)]).cpu().numpy()  # (n_images, n)
    log(f"ground truth {tag}: {n} neurons, mean rate {rates.mean():.2f}")

    rng = np.random.default_rng(args.seed)
    out_dir = results("macaque_null", tag, "experiment", "v1", "trials")
    # the lab share (CIFS) has no symbolic links: the experiment folder the trainer reads is two links on the persist
    # disk, v1/trials -> these synthetic trials and v1/images -> the real stimuli
    links = LINK_ROOT / tag / "v1"
    links.mkdir(parents=True, exist_ok=True)
    for name, target in (("trials", out_dir), ("images", os.path.join(EXPORT, "images"))):
        if not (links / name).is_symlink():
            (links / name).symlink_to(target)
    gains, targets, achieved, clipped = np.empty(n), np.empty(n), np.empty(n), 0
    g0 = 0
    for s in sessions:
        k = len(s["unit_ids"])
        cols = np.arange(g0, g0 + k)
        te_rows = np.array([row[int(i)] for i in s["testing_image_ids"]])
        tr_rows = np.array([row[int(i)] for i in s["training_image_ids"]])
        real = loo_reliability(s["testing_responses"].sum(1).T.astype(float), s["testing_image_ids"])
        targets[cols] = np.clip(np.nan_to_num(real, nan=0.05), 0.02, 0.95)
        gains[cols] = gtm.gains_for_reliability(rates[te_rows][:, cols], s["testing_image_ids"], targets[cols])
        new = dict(s)
        for key, rr in (("training_responses", tr_rows), ("testing_responses", te_rows)):
            counts = rng.poisson(gains[cols][None] * rates[rr][:, cols]).T  # (units, trials)
            clipped += int((counts > 255).sum())
            resp = np.zeros_like(s[key])
            resp[:, 0, :] = np.minimum(counts, 255)
            new[key] = resp
        achieved[cols] = loo_reliability(new["testing_responses"].sum(1).T.astype(float), s["testing_image_ids"])
        with open(out_dir / f"CSRF19_V1_{int(s['session_id'])}.pickle", "wb") as fh:
            pickle.dump(new, fh)
        g0 += k
    mdir = models_out("null_macaque", tag)
    mdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mdir / "ground_truth.npz", model=args.model, filters=f, gains=gains, reliability_target=targets,
                        reliability_achieved=achieved, image_ids=ids, rates=rates.astype(np.float32),
                        **{f"param_{k}": v for k, v in p.items()}, **extra)
    log(f"{len(sessions)} sessions -> {out_dir}; reliability target median {np.median(targets):.3f}, achieved "
        f"{np.nanmedian(achieved):.3f} (corr {np.corrcoef(targets, np.nan_to_num(achieved))[0, 1]:.2f}); "
        f"{clipped} counts capped at 255 ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
