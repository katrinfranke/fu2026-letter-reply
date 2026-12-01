"""Macaque: is the facilitation by the surrounds re-optimised beyond sRF_low specific to their pattern?
(analysis/6_macaque/surround_specificity.py applied to the re-optimised surrounds of reopt_outside_srf_macaque.py.)

    python analysis/6_macaque/reopt_specificity_macaque.py [--device cpu] [--roles shipped seedsib]

Region per neuron: outside the MEI mask and outside the sRF_low disk (the region the surround was re-optimised in;
reopt_outside_srf_macaque.npz <id>_disk). Content placed there with the masked MEI, each confined to the region and
scaled to the weighted SD (weights = region) of the neuron's re-optimised facilitatory surround there, clipped to the
pixel range, as surround_specificity.py:
  facilitatory   the re-optimised facilitatory surround (the reference)
  suppressive    the re-optimised suppressive surround
  scrambled      the re-optimised facilitatory surround phase-scrambled (same amplitude spectrum), 10 draws
  other          the re-optimised facilitatory surrounds of 10 other neurons
  noise          1/f noise, 10 draws
  natural        random natural images (macaque V1 stimuli), 10 draws
  grating_iso / grating_orth   the preferred grating at its orientation or orthogonal to it, 4 phases
Modulation = R / R_MEI - 1 (%), per neuron the median over draws. Scored on each of --roles.
Writes results/macaque/reopt_specificity_macaque.json.
"""
import argparse
import json
import os
import time

import numpy as np

from fu2026_letter_reply.common import stimuli
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.macaque import GEOMETRY as G
from fu2026_letter_reply.macaque import UNITS as U
from fu2026_letter_reply.macaque.twin import MacaqueTwin
from fu2026_letter_reply.paths import data, inputs, results

N_DRAWS = 10
PHASES = np.linspace(0, 2 * np.pi, 5)[:-1]


def natural_images(n, seed=0):
    """``n`` macaque V1 stimuli as 93-px crops in model input units (the macaque branch of the original's
    ``natural_surrounds.natural_images``; the crops are cached by null_sessions.py)."""
    cache = inputs("macaque_null", "images_crop93.npz")
    z = np.load(cache if cache.exists() else data("macaque_v1", "images_crop93.npz"))
    pick = np.random.default_rng(seed).choice(len(z["images"]), min(n, len(z["images"])), replace=False)
    return (z["images"][pick].astype(np.float32) - 124.54466) / 70.28  # registry v1/convnext normalisation


def weighted_sd(x, w):
    m = (x * w).sum() / w.sum()
    return float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def matched(x, region, target):
    x = x * region
    sd = weighted_sd(x, region)
    return x * (target / sd) if sd > 0 else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--roles", nargs="+", default=["shipped", "seedsib"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    TAG = os.environ.get("MACAQUE_TAG", "")  # SF-floor rerun: _floor
    stored = json.loads(inputs("macaque", f"reopt_outside_srf_macaque{TAG}.json").read_text())["neurons"]
    arr = np.load(inputs("macaque", f"reopt_outside_srf_macaque{TAG}.npz"))
    ids = list(stored)
    ds = Dataset("macaque", os.environ.get("MACAQUE_DS", "fu2026_v1_slope_mrf_gsf"))
    loaded = {i: ds.load(i) for i in ids}
    reopt_fac = {i: arr[i][3] - arr[i][0] for i in ids}  # images: [centre, fac orig, fac blanked, fac reopt, ...]
    fy, fx = np.meshgrid(np.fft.fftfreq(G.height), np.fft.fftfreq(G.width), indexing="ij")
    freq = np.hypot(fx, fy)
    amp = np.where(freq > 0, 1 / np.maximum(freq, 1e-9), 0)
    # random natural surrounds: 120 macaque V1 stimuli (93-px crops, seed 0), N_DRAWS per neuron
    # drawn with a separate generator (the other conditions' draws are unchanged), placed about grey
    nat = natural_images(120).astype(np.float64)
    stims = {}
    for nid in ids:
        r, a = loaded[nid]
        rng = np.random.default_rng(args.seed + int(r["index"]))
        mask, centre = a["mask"], arr[nid][0]
        region = (1 - mask) * (1 - arr[f"{nid}_disk"])
        ref = reopt_fac[nid] * region
        target = weighted_sd(ref, region)
        c = {"facilitatory": [ref], "suppressive": [matched(arr[nid][6] - centre, region, target)]}
        spec = np.fft.fft2(ref)
        c["scrambled"] = [matched(np.real(np.fft.ifft2(np.abs(spec) * np.exp(2j * np.pi * rng.random(spec.shape)))),
                                  region, target) for _ in range(N_DRAWS)]
        others = rng.choice([i for i in ids if i != nid], N_DRAWS, replace=False)
        c["other"] = [matched(reopt_fac[o], region, target) for o in others]
        c["noise"] = [matched(np.real(np.fft.ifft2(amp * np.fft.fft2(rng.standard_normal(mask.shape)))), region, target)
                      for _ in range(N_DRAWS)]
        rng_n = np.random.default_rng(10_000 + args.seed + int(r["index"]))
        c["natural"] = [matched(nat[i] - U.gray, region, target) for i in rng_n.choice(len(nat), N_DRAWS, replace=False)]
        st = r["size_tuning"]["mei"]
        ori, sf = (st["ori"], st["sf_cpd"]) if "ori" in st else (r["grating"]["ori"], r["grating"]["sf_cpd"])
        for name, o in (("grating_iso", ori), ("grating_orth", ori + np.pi / 2)):
            c[name] = [matched(stimuli.grating(G, o, sf, p), region, target) for p in PHASES]
        images, labels = [centre], [None]
        for kind, xs in c.items():
            for x in xs:
                images.append(np.clip(centre + x, U.pixel_min, U.pixel_max))
                labels.append(kind)
        stims[nid] = (int(r["index"]), np.stack(images), labels)
    out = {nid: dict(si=stored[nid]["si"]) for nid in ids}
    for role in args.roles:
        twin = MacaqueTwin(device=args.device, role=role)
        for nid in ids:
            idx, im, labels = stims[nid]
            R = twin.respond(im, [idx])[:, 0]
            out[nid][role] = {k: float(np.median([100 * (R[i] / R[0] - 1) for i, l in enumerate(labels) if l == k]))
                              for k in dict.fromkeys(labels[1:])}
        v = {k: np.median([out[n][role][k] for n in ids]) for k in out[ids[0]][role]}
        print(f"{role} ({time.time() - t0:.0f} s): " + ", ".join(f"{k} {x:+.1f}%" for k, x in v.items()), flush=True)
    p = results("macaque", f"reopt_specificity_macaque{TAG}.json")
    p.write_text(json.dumps(dict(n_draws=N_DRAWS, roles=args.roles, neurons=out), indent=1))
    print(f"-> {p}", flush=True)


if __name__ == "__main__":
    main()
