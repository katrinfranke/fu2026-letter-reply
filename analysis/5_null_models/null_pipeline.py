"""The MEI and surround pipeline on a null-model twin, validated on its ground truth (analysis/5_null_models/null_train.py). GPU.

    python analysis/5_null_models/null_pipeline.py --stage validate --family gauss [--normalization] [--n 150]
    python analysis/5_null_models/null_pipeline.py --stage protocol --family gauss [--normalization] --contrasts mei 100

Everything runs on the twin, exactly as on the real mouse twins, and every stimulus is then shown to the ground truth,
which plays the animal. Two stages, each saved:

validate (the null-model test as proposed)
  1. Neurons: the twin's ensemble test metrics on the synthetic responses; ``n`` neurons drawn at random (seed 0) from
     the top 25% by correlation to the repeat average (no duplicates to remove; ensemble_test_metrics and
     select_neurons below, from the original's mouse.selection module of the superseded retrained twins).
  2. MEI, mask, facilitatory and suppressive surrounds: Fu et al.'s functions, batched (mouse.mei_batched), step 10,
     MEI RMS 0.05, surround RMS 0.1, on the seed ensemble at the mean eye position and behaviour.
  3. Validation: masked MEI and both composites shown to the ground truth, noiselessly and as Fu et al.'s closed loop:
     40 Poisson trials per image at the neuron's gain, one-sided Wilcoxon rank-sum test, p < 0.05.
  4. How much of the ground truth's filter the surround can reach: its energy weighted by (1 - mask)^2, its energy
     where the mask is below 0.5, and for the finite family the share of the support there.

protocol (the bias of the reply's outside-summation-field test), from the saved images
  5. The summation-field protocol (run_mrf_gsf.sh, mouse settings) on the twin and on the ground truth: sparse noise
     at 100% (4-px dots, |change| map) for the RF centre; preferred grating in a 30-deg disk on the rounded centre and
     size tuning (0-35 deg, 41 radii, 36 phases) with that grating, at each of ``--contrasts`` (default the MEI
     contrast only); DoG / RoG fits; GSF95 and fitted peak.
  6. Blanking (surround_outside_gsf.py): the optimised surround set to grey inside a disk of the twin's MEI-contrast
     GSF95, its fitted peak, or the ground truth's MEI-contrast GSF95 (and the twin's 100% GSF95 when measured), on
     the twin's RF centre; as is and with the remaining surround's contrast restored. Shown to twin and ground truth.

Writes results/null_fu/<scan>/<tag>/null_pipeline.json (per neuron and summary; the protocol stage adds to it) and
images.npz. The blanking keeps the original's peak- and hybrid-rule disks so that null_pipeline.json is unchanged; the
letter reads the slope-rule numbers downstream (distance_profile.py --null, null_reopt_slope.py).

Cut in the port: the stages retune (phase-averaged size tuning), zones (near / far split under the peak
and hybrid rules) and reopt (re-optimisation outside peak / hybrid / k x GSF95 fields; superseded by
null_reopt_slope.py), and the retrained-twin architecture (--arch twin).
"""
import argparse
import json
import time
import warnings

import numpy as np
import torch
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")
import fu2026_letter_reply.mouse  # noqa: F401,E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.fits import best, fit_curve  # noqa: E402
from fu2026_letter_reply.common.rf import fit_rf, pool_map, sparse_noise_responses  # noqa: E402
from fu2026_letter_reply.common.size_tuning import MICHELSON, PHASES_36, preferred_grating, size_tuning_curves  # noqa: E402
from fu2026_letter_reply.common.size_tuning import hybrid_rule, suppression_index  # noqa: E402
from fu2026_letter_reply.common.units import equal_rms_amplitude, mei_rms_contrast  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse.data import scan_loaders  # noqa: E402
from fu2026_letter_reply.mouse.ground_truth import GroundTruthTwin  # noqa: E402
from fu2026_letter_reply.mouse.mei import MEI_PARAMS, SURROUND_PARAMS  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import batched_images  # noqa: E402
from fu2026_letter_reply.common.metrics import loo_reliability, oracle_metrics  # noqa: E402
from fu2026_letter_reply.mouse.null import null_dirs, null_input, null_twin  # noqa: E402
from fu2026_letter_reply.mouse.train import predict  # noqa: E402
from fu2026_letter_reply.paths import mouse_scan_file  # noqa: E402

N_REPEATS, ALPHA = 40, 0.05
ORIS, PHASES = np.linspace(0, np.pi, 37)[:-1], np.linspace(0, 2 * np.pi, 37)[:-1]
SFS = np.geomspace(0.01, 0.16, 21)
RADII = np.linspace(0, 35, 41)
WINDOW_DEG = 30.0
KINDS = ("facilitatory", "suppressive")
IMAGES = ("mei", "mei_mask", "facilitatory", "suppressive")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def weighted_sd(x, w):
    m = (x * w).sum() / w.sum()
    return float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def ensemble_test_metrics(models, loaders, dat, device="cuda"):
    """Per-neuron test metrics of the ensemble (predictions averaged over models) and response reliability.
    (Copied from the original's mouse.selection.)"""
    (key, loader), = loaders["test"].items()
    y, preds = None, []
    for m in models:
        y, yhat = predict(m.to(device).eval(), loader, key, device)
        preds.append(yhat)
    hashes = dat.condition_hashes[np.where(dat.tiers == "test")[0]]
    out = oracle_metrics(y, np.mean(preds, 0), hashes)
    out["reliability"] = loo_reliability(y, hashes)
    return out


def select_neurons(corr_to_average, n=150, top_fraction=0.25, seed=0):
    """Random ``n`` neurons from the top ``top_fraction`` by ``corr_to_average`` (the original's mouse.selection
    .select_neurons with dedup_threshold=None, as the null pipeline called it: synthetic neurons have no duplicates).
    Returns (selected indices in selection order, dict with the candidate pool)."""
    c = np.nan_to_num(np.asarray(corr_to_average, float), nan=-np.inf)
    cut = np.quantile(c[np.isfinite(c)], 1 - top_fraction)
    pool = np.where(c >= cut)[0]
    order = np.random.default_rng(seed).permutation(pool)
    chosen = [int(i) for i in order[:n]]
    return chosen, dict(cutoff=float(cut), pool_size=int(len(pool)), duplicates_skipped=[], top_fraction=top_fraction,
                        dedup_threshold=None, seed=seed)


def own(twin, images, owner, idx):
    """Each image's response in its own neuron: images (B, H, W), owner (B,) positions in ``idx``."""
    R = twin.respond(np.asarray(images), list(idx))
    return R[np.arange(len(owner)), owner]


def protocol(twin, idx, amps):
    """RF centre (100% sparse noise), preferred grating and size tuning at each contrast in ``amps``: per neuron."""
    R = sparse_noise_responses(twin, idx, dot_px=4)
    rf = {i: fit_rf(pool_map(R[i], 4, "abs"), G) for i in idx}
    windows = {i: stimuli.disk(G, *G.px_to_deg(round(rf[i]["x"]), round(rf[i]["y"]), px_origin=twin.px_origin), WINDOW_DEG / 2)
               for i in idx}
    log(f"  RF centres: {len(idx)} neurons, {len({w.tobytes() for w in windows.values()})} grating windows")
    out = {i: dict(rf=rf[i], size_tuning={}) for i in idx}
    for c, amp in amps.items():
        pg = preferred_grating(twin, idx, ORIS, SFS, PHASES, amp, windows=windows)
        log(f"  gratings {c} done")
        for i in idx:
            curve = size_tuning_curves(twin, i, rf[i]["x"], rf[i]["y"], pg[i]["ori"], pg[i]["sf_cpd"], amp, RADII, PHASES_36).max(1)
            b = best(fit_curve(RADII, curve, G.max_disk_radius_deg))
            out[i]["size_tuning"][c] = dict(grating=pg[i], gsf95=b["gsf95"], peak=b["gsf"], r2=b["r2"], curve=curve.tolist())
        log(f"  size tuning {c} done")
    return out


def _tag(args):
    return args.family + ("" if args.nonlinearity == "elu1" else f"_{args.nonlinearity}") + \
        (f"_fac{args.facilitation:g}" if args.facilitation is not None else ("_norm" if args.normalization else "")) + \
        ("m" if args.facilitation is not None and getattr(args, "fac_profile", "ortho") == "measured" else "") + \
        (f"_x{args.pool_scale:g}" if getattr(args, "pool_scale", 1.0) != 1.0 else "")


def setup(args):
    tag = _tag(args)
    mdir, out = null_dirs(args.scan, tag, args.arch, args.suffix)
    z = np.load(mdir / "ground_truth.npz")
    twin = null_twin(args.scan, mdir, len(z["filters"]), args.arch)
    truth = GroundTruthTwin.from_npz(z, twin.units)
    return tag, mdir, out, z, twin, truth


def read_stage(args):
    """null_pipeline.json and images.npz of an earlier stage (FU26_ROOT, else the baseline results)."""
    tag = _tag(args)
    return (json.loads(null_input(args.scan, tag, "null_pipeline.json", args.suffix).read_text()),
            np.load(null_input(args.scan, tag, "images.npz", args.suffix)))


def validate(args):
    t0 = time.time()
    tag, mdir, out_dir, z, twin, truth = setup(args)
    f, support, gains = z["filters"], z["support"], z["gains"]
    params = {k[6:]: z[k] for k in z.files if k.startswith("param_")}
    loaders, dat = scan_loaders(mouse_scan_file(args.scan), device="cuda")
    (_, L), = loaders["train"].items()
    L.tensors[1] = torch.as_tensor(z["responses"], device="cuda")
    metrics = ensemble_test_metrics(twin.models, loaders, dat)
    idx, info = select_neurons(metrics["corr_to_average"], n=args.n, top_fraction=0.25, seed=0)
    del loaders, L
    log(f"{tag}: twin ensemble corr to average {np.nanmean(metrics['corr_to_average']):.3f}, CCnorm "
        f"{np.nanmean(metrics['ccnorm']):.3f}; {len(idx)} neurons from the top 25% (cutoff {info['cutoff']:.3f})")

    res = batched_images(twin.models, twin.data_key, idx, twin.eye, twin.beh, mei_params=dict(MEI_PARAMS, step_size=10.0),
                         sur_params=SURROUND_PARAMS, steps=("mei", "facilitatory", "suppressive"))
    np.savez_compressed(out_dir / "images.npz", index=np.array(idx), filters=f[idx], support=support[idx],
                        **{k: np.stack([r[k] for r in res]) for k in IMAGES})
    log(f"{tag}: MEIs and surrounds done and saved ({(time.time() - t0) / 60:.1f} min)")

    rng = np.random.default_rng(0)
    rows = {}
    for i, r in zip(idx, res):
        center = r["mei"] * r["mei_mask"]
        gt = truth.respond(np.stack([center, r["facilitatory"], r["suppressive"]]), [i])[:, 0]
        trials = rng.poisson(gains[i] * gt[:, None], size=(3, N_REPEATS))
        m = r["mei_mask"]
        e = (f[i] ** 2).sum()
        row = dict(index=int(i), k=float(params["k"][i]), sigma_px=float(params["sigma"][i]),
                   twin_ccnorm=float(metrics["ccnorm"][i]), twin_corr_to_average=float(metrics["corr_to_average"][i]),
                   mask_radius_sigma=float(np.sqrt((m > 0.5).sum() / np.pi) / params["sigma"][i]),
                   mei_equal_area_deg=float(G.equal_area_diameter(m)),
                   mei_filter_corr=float(np.corrcoef(r["mei"].ravel(), f[i].ravel())[0, 1]),
                   reach_energy=float(((f[i] * (1 - m)) ** 2).sum() / e),
                   energy_outside_mask=float((f[i] ** 2 * (m < 0.5)).sum() / e),
                   support_outside_mask=float((support[i] & (m < 0.5)).sum() / support[i].sum()),
                   twin=dict(masked_mei=r["act_masked_mei"], **{kd: r[f"act_{kd}"] for kd in KINDS}),
                   truth=dict(masked_mei=float(gt[0]), facilitatory=float(gt[1]), suppressive=float(gt[2])))
        for who in ("twin", "truth"):
            b = row[who]["masked_mei"]
            row[who].update({f"{kd}_pct": 100 * (row[who][kd] - b) / b for kd in KINDS})
        row["closed_loop"] = dict(
            facilitated=bool(mannwhitneyu(trials[1], trials[0], alternative="greater").pvalue < ALPHA),
            suppressed=bool(mannwhitneyu(trials[2], trials[0], alternative="less").pvalue < ALPHA),
            mean_counts=trials.mean(1).tolist())
        rows[int(i)] = row
    payload = dict(family=args.family, nonlinearity=args.nonlinearity, scan=args.scan, n_repeats=N_REPEATS, alpha=ALPHA,
                   twin_metrics=dict(corr_to_average=float(np.nanmean(metrics["corr_to_average"])),
                                     ccnorm=float(np.nanmean(metrics["ccnorm"]))),
                   selection=info, neurons=rows)
    write(out_dir, payload)
    log(f"{tag}: validation -> {out_dir} ({(time.time() - t0) / 60:.1f} min)")


def hybrid_fields(p):
    """sRF_low (MEI contrast) and sRF_high (100%) under the hybrid rule: the fitted peak where the twin's 100% curve is
    suppressed (SI >= HYBRID_SI), else the 95% point (common.hybrid)."""
    si = suppression_index(RADII, p["size_tuning"]["100"]["curve"], G.max_disk_radius_deg)
    return {c: hybrid_rule(si, p["size_tuning"][c]["gsf95"], p["size_tuning"][c]["peak"])[0] for c in ("mei", "100")} | {"si100": si}


def protocol_stage(args):
    t0 = time.time()
    tag, mdir, out_dir, z, twin, truth = setup(args)
    payload, im = read_stage(args)
    idx = [int(i) for i in im["index"]]
    rows = payload["neurons"]
    amp_mei = equal_rms_amplitude(float(np.median([mei_rms_contrast(m, k) for m, k in zip(im["mei"], im["mei_mask"])])))
    amps = {c: (amp_mei if c == "mei" else twin.units.amplitude(MICHELSON["100"])) for c in args.contrasts}
    log(f"{tag}: protocol at {args.contrasts}; MEI contrast amplitude {amp_mei:.3f} (Michelson {twin.units.michelson(amp_mei):.3f})")
    for who, model in (("twin", twin), ("truth", truth)):
        prot = protocol(model, idx, amps)
        for i in idx:
            rows[str(i)][f"protocol_{who}"] = prot[i]
        log(f"{tag}: protocol on the {who} done ({(time.time() - t0) / 60:.1f} min)")

    blank(twin, truth, im, idx, rows)
    payload["mei_amplitude"], payload["protocol_contrasts"] = amp_mei, list(args.contrasts)
    write(out_dir, payload)
    log(f"{tag}: protocol and blanking -> {out_dir} ({(time.time() - t0) / 60:.1f} min)")


def blank(twin, truth, im, idx, rows):
    """The optimised surrounds blanked inside the twin's fields (and the truth's GSF95), as is and restored; shown to
    twin and truth; written into rows[i]['blanked_<who>']."""
    images, owner, labels = [], [], []
    for j, i in enumerate(idx):
        row = rows[str(i)]
        mei, mask = im["mei"][j], im["mei_mask"][j]
        center = mei * mask
        p = row["protocol_twin"]
        x0, y0 = G.px_to_deg(p["rf"]["x"], p["rf"]["y"], px_origin=twin.px_origin)
        diams = dict(gsf95=p["size_tuning"]["mei"]["gsf95"], peak=p["size_tuning"]["mei"]["peak"],
                     truth_gsf95=row["protocol_truth"]["size_tuning"]["mei"]["gsf95"])
        if "100" in p["size_tuning"]:
            diams["gsf95_100"] = p["size_tuning"]["100"]["gsf95"]
            diams["peak100"] = p["size_tuning"]["100"]["peak"]  # sRF_high, peak rule
            hyb = hybrid_fields(p)  # both fields under the hybrid rule
            diams["hybrid"], diams["hybrid100"] = hyb["mei"], hyb["100"]
        row["blank_diameters_deg"] = diams
        images.append(center); owner.append(j); labels.append((str(i), "base", None, None))
        for kd in KINDS:
            s = im[kd][j] - center
            for cond, d in diams.items():
                b = s * (1 - stimuli.disk(G, x0, y0, d / 2))
                for restored in (False, True):
                    gain = weighted_sd(s, 1 - mask) / max(weighted_sd(b, 1 - mask), 1e-12) if restored else 1.0
                    images.append(np.clip(center + gain * b, twin.units.pixel_min, twin.units.pixel_max))
                    owner.append(j); labels.append((str(i), kd, cond, restored))
    images, owner = np.stack(images), np.array(owner)
    for who, model in (("twin", twin), ("truth", truth)):
        R = own(model, images, owner, idx)
        base = {lab[0]: R[n] for n, lab in enumerate(labels) if lab[1] == "base"}
        for n, (i, kd, cond, restored) in enumerate(labels):
            if kd != "base":
                rows[i].setdefault(f"blanked_{who}", {}).setdefault(kd, {})[f"{cond}{'_restored' if restored else ''}"] = \
                    100 * (R[n] - base[i]) / base[i]


def write(out_dir, payload):
    payload["summary"] = summarize(payload["neurons"])
    (out_dir / "null_pipeline.json").write_text(json.dumps(payload, indent=1, default=float))


def summarize(rows):
    """Medians and shares per group (all neurons; the finite family also per truncation radius k)."""
    rows = list(rows.values())
    groups = {"all": rows}
    for k in sorted({r["k"] for r in rows}):
        groups[f"k={k:g}"] = [r for r in rows if r["k"] == k]
    med = lambda xs: float(np.median(xs))  # noqa: E731
    out = {}
    for g, rs in groups.items():
        s = dict(n=len(rs), **{k: med([r[k] for r in rs]) for k in ("mask_radius_sigma", "mei_equal_area_deg", "reach_energy",
                                                                     "energy_outside_mask", "support_outside_mask", "mei_filter_corr")})
        for kd in KINDS:
            tw, tr = np.array([r["twin"][f"{kd}_pct"] for r in rs]), np.array([r["truth"][f"{kd}_pct"] for r in rs])
            s[kd] = dict(twin_pct=med(tw), truth_pct=med(tr), truth_over_twin=med(tr / tw),
                         closed_loop_significant=float(np.mean([r["closed_loop"]["facilitated" if kd == "facilitatory" else "suppressed"]
                                                                for r in rs])))
            if "blanked_twin" in rs[0]:
                for key in rs[0]["blanked_twin"][kd]:
                    s[kd][f"outside_{key}"] = dict(twin_pct=med([r["blanked_twin"][kd][key] for r in rs]),
                                                   truth_pct=med([r["blanked_truth"][kd][key] for r in rs]))
        if "protocol_twin" in rs[0]:
            for who in ("twin", "truth"):
                for c in rs[0][f"protocol_{who}"]["size_tuning"]:
                    s[f"gsf95_{c}_{who}"] = med([r[f"protocol_{who}"]["size_tuning"][c]["gsf95"] for r in rs])
                    s[f"peak_{c}_{who}"] = med([r[f"protocol_{who}"]["size_tuning"][c]["peak"] for r in rs])
        out[g] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("validate", "protocol"))
    ap.add_argument("--family", required=True, choices=("gauss", "finite"))
    ap.add_argument("--nonlinearity", default="elu1", choices=("elu1", "halfsquare"))
    ap.add_argument("--scan", default="26865-5-17")
    ap.add_argument("--arch", choices=("fu",), default="fu", help="Fu et al.'s architecture (models/null_fu; the only one kept)")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--normalization", action="store_true", help="the Model B ground truth (null_train.py --normalization)")
    ap.add_argument("--facilitation", type=float, default=None, metavar="BETA", help="the Model C ground truth (null_train.py --facilitation)")
    ap.add_argument("--fac-profile", choices=("ortho", "measured"), default="ortho", help="null_train.py --fac-profile (tag suffix 'm')")
    ap.add_argument("--contrasts", nargs="+", default=["mei"], choices=("mei", "100"))
    ap.add_argument("--pool-scale", type=float, default=1.0, help="the stronger Model B (null_train.py --pool-scale)")
    ap.add_argument("--suffix", default="", help="results folder <tag>_<suffix>, e.g. for a quick test")
    args = ap.parse_args()
    {"validate": validate, "protocol": protocol_stage}[args.stage](args)


if __name__ == "__main__":
    main()
