"""Image sets for the surround-modulation controls beyond sRF_low: phase-scrambled best natural surrounds and full-field
gratings.

    python analysis/4_surround_controls/natural_top20_pscr.py [--gratings] [--si-range LO HI]

Default: per scan and SI >= 0.1 neuron with natural_rsa results (natural_rsa_10k_kte+kre_reopt_outside_own_rand20): the
neuron's 20 natural images with the most strongly driving centre (top20, full pool order checked by md5), followed by
N_SCR phase scrambles of each (whole image, amplitude spectrum kept, phase from white noise; image order: the 20
originals, then image 0's scrambles, image 1's, ...). Written in the outpainting file format so natural_rsa.py
--outpaint-from runs them through the same pipeline (composite, region, contrast matching, seed-sibling twin);
centre_r = 1 (no centre filter: the MEI replaces the centre in every composite).
--gratings: the same neurons, full-field gratings at the MEI size tuning's orientation (iso) and orthogonal (ortho) and
its SF, 4 phases each.
--si-range LO HI (peak = SI >= 0.05): only neurons with LO <= SI < HI, written under
<name>_si<LO*1000:03d>.npz; the letter's sets are SI >= 0.1 and --si-range 0.05 0.1, scored
separately by natural_rsa.py and merged by analysis/4_surround_controls/merge_peak_outpaint.py.
CPU only. Writes results/mouse/image_sets/<scan>_fu_top75_n150_slope_mrf_gsf_{nat_top20_pscr,gratings}[_si050].npz (the
original wrote them to data/outpaint/). Its --outpaint mode (the same for our diffusion outpaintings) is cut.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import natural_rsa as NR  # noqa: E402
from fu2026_letter_reply.paths import inputs, inputs_glob, results  # noqa: E402

N_SCR = 3
SI_MIN = 0.1
SI_MAX = np.inf
SUFFIX = ""
# --si-range LO HI (peak = SI >= 0.05): only neurons with LO <= SI < HI, written under
# <name>_si<LO*1000:03d>.npz, so the SI >= 0.1 files stay untouched; run with --si-range 0.05 0.1 for the 156 added.
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--gratings", action="store_true", help="full-field gratings instead of the scrambled naturals")
_ap.add_argument("--si-range", nargs=2, type=float, metavar=("LO", "HI"), default=None)
ARGS = _ap.parse_args() if __name__ == "__main__" else _ap.parse_args([])
if ARGS.si_range:
    SI_MIN, SI_MAX = ARGS.si_range
    SUFFIX = f"_si{round(SI_MIN * 1000):03d}"


def _in_range(si_u):
    v = si_u.get("si100", np.nan)
    return bool(SI_MIN <= v < SI_MAX)


STEM = "natural_rsa_10k_kte+kre_reopt_outside_own_rand20"


def rj(*p):
    return json.loads(inputs(*p).read_text())


def runs():
    """(main dataset, natural_rsa json path) per scan with natural_rsa results."""
    return [(f.parent.name.replace("_seedsib", ""), f) for f in inputs_glob(f"*_seedsib/{STEM}.json", "mouse")]


def scramble(x, rng):
    mu = x.mean()
    amp = np.abs(np.fft.fft2(x - mu))
    ph = np.angle(np.fft.fft2(rng.standard_normal(x.shape)))
    return np.real(np.fft.ifft2(amp * np.exp(1j * ph))) + mu


def out_path(name):
    out = results("mouse", "image_sets", f"{name}.npz")
    if SUFFIX and out.exists():
        sys.exit(f"{out} exists; not overwriting")
    return out


def main_gratings():
    """--gratings: per SI >= 0.1 neuron with natural_rsa results, full-field gratings at the MEI's
    preferred orientation (iso) and orthogonal (ortho), the MEI size tuning's SF, 4 phases each (image order: iso
    phases 0, 90, 180, 270 deg, then ortho); amplitude 1 in input units (the pipeline contrast-matches the surround)."""
    from fu2026_letter_reply.common import stimuli
    from fu2026_letter_reply.mouse import GEOMETRY as G
    for d, f in runs():
        si = rj("mouse", d, "summation_rule.json")["neurons"]
        nj = json.loads(f.read_text())["neurons"]
        ids, stacks = [], []
        for u, v in nj.items():
            if not _in_range(si.get(u, {})) or not v["conditions"]["kept/total/energy"].get("top20"):
                continue
            st = rj("mouse", d, "records", f"{u}.json")["size_tuning"]["mei"]
            ims = [stimuli.grating(G, o, st["sf_cpd"], ph) for o in (st["ori"], st["ori"] + np.pi / 2)
                   for ph in np.arange(4) * np.pi / 2]
            ids.append(u), stacks.append(np.stack(ims).astype(np.float32))
        out = out_path(f"{d}_gratings{SUFFIX}")
        if not ids:
            print(f"{d}: no neurons in SI range", flush=True)
            continue
        np.savez_compressed(out, neuron_id=np.array(ids), outpaint=np.stack(stacks),
                            centre_r=np.ones((len(ids), 8), np.float32))
        print(f"{d.split('_')[0]}: {len(ids)} neurons x 8 gratings -> {out}", flush=True)


def main():
    if ARGS.gratings:
        return main_gratings()
    for d, f in runs():
        scan = d.split("_")[0]
        si = rj("mouse", d, "summation_rule.json")["neurons"]
        nj = json.loads(f.read_text())["neurons"]
        nz = np.load(str(f).replace(".json", "_images.npz"))
        imgs, _ = NR._pool_images(scan)
        assert list(nz["pool_md5"]) == [h for h, _, _ in imgs], scan
        ids, stacks = [], []
        for u, v in nj.items():
            if not _in_range(si.get(u, {})) or not v["conditions"]["kept/total/energy"].get("top20"):
                continue
            idx = int(u.lstrip("u"))
            rng = np.random.default_rng([0, idx])
            orig = np.stack([NR._to_input(scan, imgs[int(i)][2]) for i in nz[f"{u}__top20"]])
            scr = np.stack([scramble(x, rng) for x in orig for _ in range(N_SCR)])
            ids.append(u), stacks.append(np.concatenate([orig, scr]).astype(np.float32))
        out = out_path(f"{d}_nat_top20_pscr{SUFFIX}")
        if not ids:
            print(f"{d}: no neurons in SI range", flush=True)
            continue
        np.savez_compressed(out, neuron_id=np.array(ids), outpaint=np.stack(stacks),
                            centre_r=np.ones((len(ids), stacks[0].shape[0]), np.float32), n_orig=20, n_scr=N_SCR)
        print(f"{scan}: {len(ids)} neurons x {stacks[0].shape[0]} images -> {out}", flush=True)


if __name__ == "__main__":
    main()
