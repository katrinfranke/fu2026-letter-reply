"""Published macaque pipeline (lucabaroni/center-surround) on the Fu et al. V1 twin, per neuron:
sparse-noise RF -> size tuning at 11 / 28 / 56% contrast -> MEI -> mask -> facilitatory and
suppressive surrounds, with their responses. Everything downstream (coverage, contrast energy, kept
modulation, zones, ...) is in pipeline/shared/ on the common records.

    python pipeline/macaque/run_published.py N_NEURONS [SEED]

Neurons: a seeded random sample of the 252 well-predicted neurons (r > 0.75), processed in index
order; N_NEURONS = 252 runs all. Output: results/macaque/fu2026_v1/frontend/ (pipeline/macaque/make_records.py
turns it into the common records). Stage 1 (dot maps, preferred gratings) is computed for all 252 at
once and cached in stage1_all252.npz. Each neuron is written to neurons/nXXX.{json,npz} when done;
finished neurons are skipped, so runs can be split (CHUNK="i/k": every k-th neuron from i) and
resumed. SMOKE=1: one neuron, reduced stage 1, 20 optimizer steps, into smoke/.

Luca's functions are used as published (dot_stimulation, find_preferred_grating_parameters,
create_mei, create_mask_from_mei, create_surround); size tuning uses the shared, batched
fu2026_letter_reply.common.size_tuning (Luca's stimuli in degrees, tests/macaque/test_against_luca.py) and its
port of assert_size_tuning; the RF fit is fu2026_letter_reply.common.rf.
Contrasts are in model input units: 0.2 ~ 11% Michelson (published), 0.5 ~ 28%, 1.0 ~ 56%; 100% is
added from frontend/posthoc_c1.7876 (the output of the original's posthoc_contrast.py, which is not ported; it is
read as data by make_records.py, and the 100% curves of the letter's datasets are recomputed by pipeline/shared/size_tuning.py). Sizes are diameters in degrees.
"""
import os
import sys
import json
import time
import functools

from fu2026_letter_reply.macaque import compat  # noqa: F401 (pipeline imports)
from fu2026_letter_reply.common.rf import fit_rf
from fu2026_letter_reply.common.size_tuning import r95_interp, read_out, size_tuning_curves
from fu2026_letter_reply.macaque import CODE_TO_DEG, DATASET, GEOMETRY, PHASES, RADII_DEG
from fu2026_letter_reply.macaque.published import published_mask_sizes
from fu2026_letter_reply.macaque.twin import MacaqueTwin, correlations, load_v1, well_predicted
from fu2026_letter_reply.paths import inputs, results

import numpy as np
import torch

from surroundmodulation.models import SingleCellModel
from surroundmodulation.analyses import (
    create_mask_from_mei, create_mei, create_surround, dot_stimulation, find_preferred_grating_parameters,
)

CONTRASTS = [0.2, 0.5, 1.0]
LO, HI = "0.2", "1.0"
device = "cuda"

n_neurons = int(sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    create_mei = functools.partial(create_mei, num_steps=20)
    create_surround = functools.partial(create_surround, num_iterations=20)
FRONT = results("macaque", DATASET, "frontend")
NDIR = FRONT / ("smoke" if SMOKE else "neurons")
NDIR.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


t_start = time.time()
model = load_v1(device=device)
twin = MacaqueTwin(device=device, model=model)
corr = correlations()
well = well_predicted()
sample = np.sort(np.random.default_rng(seed).choice(well, n_neurons, replace=False))
if SMOKE:
    sample = sample[:1]
if "CHUNK" in os.environ:
    i, k = map(int, os.environ["CHUNK"].split("/"))
    sample = sample[i::k]
log(f"model loaded; {len(sample)} neurons to run (seed {seed}): {sample.tolist()}")

cache = FRONT / "stage1_all252.npz"
cache_in = inputs("macaque", DATASET, "frontend", "stage1_all252.npz")  # read from the baseline tree when not rebuilt
if SMOKE:
    dots = {int(i): m.detach().cpu().numpy() for i, m in dot_stimulation(model, sample, num_dots=2000, device=device).items()}
    best = find_preferred_grating_parameters(model, sample, contrast=0.2, orientations=np.linspace(0, np.pi, 5)[:-1],
                                             spatial_frequencies=np.linspace(1, 6, 3),
                                             phases=np.linspace(0, 2 * np.pi, 5)[:-1], device=device)
    best = {int(i): dict(max_ori=float(best[i]["max_ori"]), max_sf=float(best[i]["max_sf"])) for i in sample}
elif cache_in.exists():
    c = np.load(cache_in, allow_pickle=False)
    dots = {int(i): m for i, m in zip(c["idxs"], c["dots"])}
    best = {int(i): dict(max_ori=o, max_sf=s) for i, o, s in zip(c["idxs"], c["ori"], c["sf"])}
    log("stage 1 loaded from cache")
else:
    t = time.time()
    dots = {int(i): m.detach().cpu().numpy() for i, m in dot_stimulation(model, well, device=device).items()}
    log(f"dot stimulation done ({time.time() - t:.0f}s)")
    t = time.time()
    best = find_preferred_grating_parameters(model, well, contrast=0.2, spatial_frequencies=np.linspace(1, 6, 21), device=device)
    best = {int(i): dict(max_ori=float(best[i]["max_ori"]), max_sf=float(best[i]["max_sf"])) for i in well}
    log(f"preferred gratings done ({time.time() - t:.0f}s)")
    np.savez(cache, idxs=well, dots=np.stack([dots[int(i)] for i in well]),
             ori=[best[int(i)]["max_ori"] for i in well], sf=[best[int(i)]["max_sf"] for i in well])


def resp(idx, img):
    with torch.no_grad():
        return float(model(torch.tensor(img, dtype=torch.float32, device=device).reshape(1, 1, 93, 93))[0, idx])


for k, idx in enumerate(sample):
    idx = int(idx)
    if (NDIR / f"n{idx:03d}.json").exists():
        continue
    t0 = time.time()
    rf = fit_rf(dots[idx], GEOMETRY)
    r = dict(neuron=idx, corr=float(corr[idx]), rf_x=rf["x"], rf_y=rf["y"], rf_fit_err=rf["fit_err"])
    r.update(good_rf=bool(r["rf_fit_err"] < 0.2), pref_ori=best[idx]["max_ori"], pref_sf_cpd=best[idx]["max_sf"] / CODE_TO_DEG)
    single = SingleCellModel(model, idx)

    # size tuning, centred on the sparse-noise RF, preferred grating, best of 36 phases
    curves = {}
    for c in CONTRASTS:
        curve = size_tuning_curves(twin, idx, r["rf_x"], r["rf_y"], best[idx]["max_ori"], best[idx]["max_sf"] / CODE_TO_DEG,
                                   c, RADII_DEG, PHASES).max(axis=1)
        mono, r95, rtop, si = read_out(RADII_DEG, curve)
        curves[str(c)] = curve
        r[f"gsf_c{c}"] = dict(gsf95_grid=float(2 * r95), gsf95=float(2 * r95_interp(RADII_DEG, curve)),
                              peak=float(2 * rtop), monotonic=bool(mono), suppression_index=si)

    # MEI and mask
    mei, mei_act = create_mei(single, gaussianblur=3., device=device)
    mask, px, py = create_mask_from_mei(mei, zscore_thresh=1.5)
    r.update(mei_act=float(mei_act), mei=published_mask_sizes(mask), mask_center=[float(px), float(py)])

    # surrounds and their responses
    center = mei * mask
    base = resp(idx, center)
    r.update(gray=resp(idx, np.zeros((93, 93))), mei_full_resp=resp(idx, mei), mei_masked_resp=base)
    fulls = {}
    for obj, name in (("max", "exc"), ("min", "inh")):
        full, _, _, _ = create_surround(single, mei, mask, objective=obj, gaussianblur=3., device=device, surround_std=.10)
        fulls[name] = full
        mod = resp(idx, full) - base
        r[name] = dict(composite=resp(idx, full), modulation=mod, modulation_pct=100 * mod / base,
                       surround_alone=resp(idx, full - center))

    np.savez(NDIR / f"n{idx:03d}.npz", mei=mei, mask=mask, exc=fulls["exc"], inh=fulls["inh"],
             dot_map=dots[idx], radii=RADII_DEG / CODE_TO_DEG, **{f"curve_c{c}": v for c, v in curves.items()})
    json.dump(r, open(NDIR / f"n{idx:03d}.json", "w"), indent=1)
    log(f"[{k + 1}/{len(sample)}] n{idx} ({time.time() - t0:.0f}s): good_rf={r['good_rf']} "
        f"MEI {r['mei']['equal_area']:.2f} | GSF 56% {r[f'gsf_c{HI}']['gsf95']:.2f} 11% {r[f'gsf_c{LO}']['gsf95']:.2f} | "
        f"fac {r['exc']['modulation_pct']:+.0f}% sup {r['inh']['modulation_pct']:+.0f}%")

log(f"done ({(time.time() - t_start) / 60:.0f} min)")
