"""The macaque MEI and surround pipeline on a null-model twin (null_sessions.py + null_train.sh), validated on its
ground truth.

    python pipeline/macaque/null_pipeline.py --stage validate --model model_a [--n 150]
    ... --stage protocol --model model_a
    ... --stage protocol --model model_a --contrasts mei 100     # adds the 100% size tuning (hybrid rule)
    SMOKE=1 ... --stage validate --model model_a     # the published twin in place of the null twin, 3 neurons, short runs

Everything runs on the twin as on the published macaque twin; every stimulus is then shown to the ground truth.

validate
  1. Neurons: the twin's test correlations (its correlations.npy, from dualneuron's evaluation on the synthetic test
     repeats); ``n`` drawn at random (seed 0) from those above 0.75, Fu et al.'s criterion.
  2. MEI: Luca's create_mei, batched (gradient ascent from his seeded start, SGD step 10, gradient blur 3, SD 0.05 and
     the pixel range after each step, 1,000 steps); mask: Luca's create_mask_from_mei; facilitatory and suppressive
     surrounds: macaque.surround_opt.optimize_surrounds (Luca's create_surround batched; RMS 0.1, blur 3, step 10).
  3. Validation on the ground truth: noiseless, and 40 Poisson trials per image at the neuron's gain (one-sided
     rank-sum, p < 0.05). Filter energy the surround can reach, (1 - mask)^2-weighted.
protocol (from the saved images; run_mrf_gsf.sh macaque settings), on the twin and on the ground truth
  4. RF centre from sparse noise (4-px dots, 100%, |change| map); preferred grating in a 1-deg disk on the rounded
     centre at the MEI contrast; size tuning on Luca's radii with that grating, best of 36 phases; DoG / RoG fits.
  5. Blanking (surround_outside_gsf.py) inside the twin's MEI-contrast GSF95, its fitted peak and the truth's GSF95,
     as is and with the remaining surround's contrast restored; shown to twin and truth.

Writes results/null_macaque/<tag>/null_pipeline.json, images.npz. (The original also had the stages ``specificity`` and
``alone``, with their outputs in the same folder; the letter does not use them and they are not ported.)
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")
from fu2026_letter_reply.macaque import compat  # noqa: F401,E402  (featurevis, surroundmodulation)
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.fits import best, fit_curve  # noqa: E402
from fu2026_letter_reply.common.rf import fit_rf, pool_map, sparse_noise_responses  # noqa: E402
from fu2026_letter_reply.common.size_tuning import MICHELSON, PHASES_36, preferred_grating, size_tuning_curves  # noqa: E402
from fu2026_letter_reply.common.units import equal_rms_amplitude, mei_rms_contrast  # noqa: E402
from fu2026_letter_reply.macaque import GEOMETRY as G, RADII_DEG, SFS_CPD, UNITS as U  # noqa: E402
from fu2026_letter_reply.macaque.ground_truth import GroundTruthTwin  # noqa: E402
from fu2026_letter_reply.macaque.surround_opt import PIXEL_MAX, PIXEL_MIN, optimize_surrounds  # noqa: E402
from fu2026_letter_reply.macaque.twin import MacaqueTwin  # noqa: E402
from fu2026_letter_reply.paths import inputs, models, results  # noqa: E402
from surroundmodulation.analyses import create_mask_from_mei  # noqa: E402
import featurevis.ops as ops  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
N_REPEATS, ALPHA, CORR_MIN = 40, 0.05, 0.75
ORIS = np.linspace(0, np.pi, 37)[:-1]
STEPS = 20 if SMOKE else 1000
KINDS = ("facilitatory", "suppressive")
IMAGES = ("mei", "mask", "facilitatory", "suppressive")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def weighted_sd(x, w):
    m = (x * w).sum() / w.sum()
    return float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def matched(x, region, target):
    x = x * region
    sd = weighted_sd(x, region)
    return x * (target / sd) if sd > 0 else x


def optimize_meis(model, idxs, std=0.05, blur=3.0, step_size=10, num_steps=STEPS, seed=42, device="cuda"):
    """Luca's create_mei for a batch of neurons: the same seeded start for each, SGD ascent with a blurred gradient,
    then ChangeStd(std) and ClipRange per image after every step."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    x = (torch.randn(1, 1, 93, 93, device=device) * std).repeat(len(idxs), 1, 1, 1).requires_grad_()
    rows, cols = torch.arange(len(idxs), device=device), torch.as_tensor(np.asarray(idxs), device=device)
    opt, blur_op = torch.optim.SGD([x], lr=step_size), ops.GaussianBlur(blur)
    for _ in range(num_steps):
        opt.zero_grad()
        (-model(x)[rows, cols].sum()).backward()
        x.grad = blur_op(x.grad)
        opt.step()
        with torch.no_grad():
            s = torch.std(x.view(len(x), -1), dim=-1).view(-1, 1, 1, 1)
            x[:] = torch.clamp(x * (std / (s + 1e-9)), PIXEL_MIN, PIXEL_MAX)
    with torch.no_grad():
        return x[:, 0].cpu().numpy(), model(x)[rows, cols].cpu().numpy()


def prior(tag, name):
    """Read path of an earlier stage's output (FU26_ROOT/results, else the baseline tree)."""
    return inputs("null_macaque", tag + ("_smoke" if SMOKE else ""), name)


def own(model, images, owner, idx):
    R = model.respond(np.asarray(images), list(idx))
    return R[np.arange(len(owner)), owner]


def setup(args):
    tag = args.model
    # trained weights and ground truth: FU26_ROOT/models if retrained here, else FU26_DATA/models (per file)
    out = results("null_macaque", tag + ("_smoke" if SMOKE else ""))
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(models("null_macaque", tag, "ground_truth.npz"))
    truth = GroundTruthTwin.from_npz(z)
    if SMOKE:
        from fu2026_letter_reply.macaque.twin import correlations, load_v1
        model, corr = load_v1(), correlations()
    else:
        from fu2026_letter_reply.macaque.twin import load_v1, stage_members
        wdir = models("null_macaque", tag, "trained", "v1", "convnext", "correlations.npy").parent
        model = load_v1(device="cuda", weights_dir=stage_members(wdir))
        corr = np.load(wdir / "correlations.npy")
    return tag, out, z, MacaqueTwin(model=model), truth, corr


def validate(args):
    t0 = time.time()
    tag, out, z, twin, truth, corr = setup(args)
    well = np.where(corr > CORR_MIN)[0]
    n = 3 if SMOKE else min(args.n, len(well))
    idx = sorted(np.random.default_rng(0).choice(well, n, replace=False).tolist())
    log(f"{tag}: twin test correlation median {np.nanmedian(corr):.3f}, {len(well)} of {len(corr)} above {CORR_MIN}; {n} neurons")
    meis, act = optimize_meis(twin.model, idx)
    masks = np.stack([create_mask_from_mei(m, zscore_thresh=1.5)[0] for m in meis])
    sur = {kd: optimize_surrounds(twin.model, idx, meis, masks, objective=obj, num_iterations=STEPS)[0]
           for kd, obj in (("facilitatory", "max"), ("suppressive", "min"))}
    np.savez_compressed(out / "images.npz", index=np.array(idx), mei=meis, mask=masks, **sur)
    log(f"{tag}: MEIs and surrounds ({(time.time() - t0) / 60:.1f} min)")
    f, gains = z["filters"], z["gains"]
    sigma = z["param_sigma"]
    rng = np.random.default_rng(0)
    rows = {}
    for j, i in enumerate(idx):
        centre = meis[j] * masks[j]
        stims = np.stack([centre, sur["facilitatory"][j], sur["suppressive"][j]])
        tw, gt = twin.respond(stims, [i])[:, 0], truth.respond(stims, [i])[:, 0]
        trials = rng.poisson(gains[i] * gt[:, None], size=(3, N_REPEATS))
        e = (f[i] ** 2).sum()
        row = dict(index=int(i), twin_corr=float(corr[i]), mei_equal_area_deg=G.equal_area_diameter(masks[j]),
                   mask_radius_sigma=float(np.sqrt((masks[j] > 0.5).sum() / np.pi) / sigma[i]),
                   mei_filter_corr=float(np.corrcoef(meis[j].ravel(), f[i].ravel())[0, 1]),
                   reach_energy=float(((f[i] * (1 - masks[j])) ** 2).sum() / e),
                   twin=dict(masked_mei=float(tw[0]), facilitatory=float(tw[1]), suppressive=float(tw[2])),
                   truth=dict(masked_mei=float(gt[0]), facilitatory=float(gt[1]), suppressive=float(gt[2])),
                   closed_loop=dict(facilitated=bool(mannwhitneyu(trials[1], trials[0], alternative="greater").pvalue < ALPHA),
                                    suppressed=bool(mannwhitneyu(trials[2], trials[0], alternative="less").pvalue < ALPHA)))
        for who in ("twin", "truth"):
            b = row[who]["masked_mei"]
            row[who].update({f"{kd}_pct": 100 * (row[who][kd] - b) / b for kd in KINDS})
        rows[str(i)] = row
    write(out, dict(model=tag, smoke=SMOKE, n_repeats=N_REPEATS, corr_min=CORR_MIN, twin_corr_median=float(np.nanmedian(corr)),
                    n_well=int(len(well)), neurons=rows))
    log(f"{tag}: validation -> {out} ({(time.time() - t0) / 60:.1f} min)")


def protocol_for(model, idx, amp, amp100=None):
    """RF centre, preferred grating and size tuning at the MEI contrast ``amp``; with ``amp100`` also the grating
    searched and the size tuning measured at 100% contrast (``size_tuning_100``), for the hybrid rule's SI."""
    R = sparse_noise_responses(model, idx, dot_px=4)
    rf = {i: fit_rf(pool_map(R[i], 4, "abs"), G) for i in idx}
    win = {i: stimuli.disk(G, *G.px_to_deg(round(rf[i]["x"]), round(rf[i]["y"]), px_origin=model.px_origin), 0.5) for i in idx}
    out = {i: dict(rf=rf[i]) for i in idx}
    for key, a in (("", amp), ("_100", amp100)):
        if a is None:
            continue
        pg = preferred_grating(model, idx, ORIS, SFS_CPD, PHASES_36, a, windows=win)
        for i in idx:
            curve = size_tuning_curves(model, i, rf[i]["x"], rf[i]["y"], pg[i]["ori"], pg[i]["sf_cpd"], a, RADII_DEG, PHASES_36).max(1)
            b = best(fit_curve(RADII_DEG, curve, G.max_disk_radius_deg))
            entry = dict(grating=pg[i], gsf95=b["gsf95"], peak=b["gsf"], r2=b["r2"], curve=curve.tolist())
            if key:
                out[i]["size_tuning_100"] = entry
            else:
                out[i].update(entry)
    return out


def protocol(args):
    t0 = time.time()
    tag, out, z, twin, truth, corr = setup(args)
    payload = json.loads(prior(tag, "null_pipeline.json").read_text())
    im = np.load(prior(tag, "images.npz"))
    idx = [int(i) for i in im["index"]]
    rows = payload["neurons"]
    amp = equal_rms_amplitude(float(np.median([mei_rms_contrast(m, k) for m, k in zip(im["mei"], im["mask"])])))
    log(f"{tag}: protocol at the MEI contrast, amplitude {amp:.3f} (Michelson {U.michelson(amp):.3f})")
    amp100 = U.amplitude(MICHELSON["100"]) if "100" in args.contrasts else None
    for who, model in (("twin", twin), ("truth", truth)):
        p = protocol_for(model, idx, amp, amp100)
        for i in idx:
            rows[str(i)][f"protocol_{who}"] = p[i]
        log(f"{tag}: protocol on the {who} ({(time.time() - t0) / 60:.1f} min)")
    images, owner, labels = [], [], []
    for j, i in enumerate(idx):
        row, mask = rows[str(i)], im["mask"][j]
        centre = im["mei"][j] * mask
        p = row["protocol_twin"]
        x0, y0 = G.px_to_deg(p["rf"]["x"], p["rf"]["y"], px_origin=twin.px_origin)
        diams = dict(gsf95=p["gsf95"], peak=p["peak"], truth_gsf95=row["protocol_truth"]["gsf95"])
        row["blank_diameters_deg"] = diams
        images.append(centre); owner.append(j); labels.append((str(i), "base", None))
        for kd in KINDS:
            s = im[kd][j] - centre
            for cond, d in diams.items():
                b = s * (1 - stimuli.disk(G, x0, y0, d / 2))
                for restored in (False, True):
                    gain = weighted_sd(s, 1 - mask) / max(weighted_sd(b, 1 - mask), 1e-12) if restored else 1.0
                    images.append(np.clip(centre + gain * b, U.pixel_min, U.pixel_max)); owner.append(j)
                    labels.append((str(i), kd, cond + ("_restored" if restored else "")))
    for who, model in (("twin", twin), ("truth", truth)):
        R = own(model, np.stack(images), np.array(owner), idx)
        base = {lab[0]: R[n] for n, lab in enumerate(labels) if lab[1] == "base"}
        for n, (i, kd, cond) in enumerate(labels):
            if kd != "base":
                rows[i].setdefault(f"blanked_{who}", {}).setdefault(kd, {})[cond] = float(100 * (R[n] / base[i] - 1))
    payload["mei_amplitude"] = amp
    write(out, payload)
    log(f"{tag}: protocol and blanking -> {out} ({(time.time() - t0) / 60:.1f} min)")


def write(out, payload):
    rs = list(payload["neurons"].values())
    med = lambda xs: float(np.median(xs))  # noqa: E731
    s = dict(n=len(rs), **{k: med([r[k] for r in rs]) for k in ("mei_equal_area_deg", "mask_radius_sigma", "reach_energy", "mei_filter_corr")})
    for kd in KINDS:
        s[kd] = dict(twin_pct=med([r["twin"][f"{kd}_pct"] for r in rs]), truth_pct=med([r["truth"][f"{kd}_pct"] for r in rs]),
                     closed_loop=float(np.mean([r["closed_loop"]["facilitated" if kd == "facilitatory" else "suppressed"] for r in rs])))
        if "blanked_twin" in rs[0]:
            for key in rs[0]["blanked_twin"][kd]:
                s[kd][f"outside_{key}"] = dict(twin_pct=med([r["blanked_twin"][kd][key] for r in rs]),
                                               truth_pct=med([r["blanked_truth"][kd][key] for r in rs]))
    if "protocol_twin" in rs[0]:
        for who in ("twin", "truth"):
            s[f"gsf95_{who}"] = med([r[f"protocol_{who}"]["gsf95"] for r in rs])
            s[f"peak_{who}"] = med([r[f"protocol_{who}"]["peak"] for r in rs])
    payload["summary"] = s
    (out / "null_pipeline.json").write_text(json.dumps(payload, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("validate", "protocol"))
    ap.add_argument("--model", required=True, help="model_a, model_b, model_c<beta>")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--contrasts", nargs="+", default=["mei"], choices=("mei", "100"),
                    help="protocol: size tuning also at 100%% (size_tuning_100; only the original's ``alone`` stage read it)")
    args = ap.parse_args()
    {"validate": validate, "protocol": protocol}[args.stage](args)


if __name__ == "__main__":
    main()
