"""The example neuron of Fig. 1i's tiles: MEI + facilitatory surround re-optimised beyond
sRF_low, two natural surrounds of strongly driving centres as analysed, MEI + suppressive surround re-optimised.

    python pipeline/mouse/natural_surround_example.py [--key 28340-2-18:u6393] [--pick mod] [--n-show 2]

Ported from final_figure_j_examples.py (it computes, the figure only draws its output). The
natural surrounds are --n-show of the neuron's top 20 (natural_rsa top20, full pool order checked by md5): "mod" (the
letter, the most facilitating, i.e. its best 10%), "fac" (highest r_fac; the original default) or
"typical" (the most strongly driving centres). Shown as analysed: MEI centre + the natural surround in the facilitatory
region (95%-energy region of the re-optimised MEI + fac. composite, outside sRF_low, blurred 1 px, united with the MEI
mask), contrast matched to the surround SD over the whole surround (kept / total / energy, natural_rsa.stimuli), clipped
to the pixel range. Our diffusion outpaintings (the original's third tile, only for the three outpainted scans; the
example scan has none) are cut; the "outpaint" fields stay, empty, so the file format is unchanged. CPU only.

Writes results/mouse/final_figure_j_examples.npz (+ .json with the per-image r and the choice); Fig. 1 reads both.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import natural_rsa as NR  # noqa: E402
from fu2026_letter_reply.common.energy import energy_region  # noqa: E402
from fu2026_letter_reply.common.units import InputUnits  # noqa: E402
from fu2026_letter_reply.config import eval_set  # noqa: E402
from fu2026_letter_reply.paths import inputs, mouse_scan_file, results  # noqa: E402

KEY = "28340-2-18:u6393"  # SI 0.21 (best_natural_surrounds_10-19 #14)
COND = "kept-total-energy"
N_SHOW = 2  # natural images per neuron


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", default=KEY)
    ap.add_argument("--n-show", type=int, default=None)
    ap.add_argument("--out", default="final_figure_j_examples", help="cache name in results/mouse")
    ap.add_argument("--pick", choices=("fac", "typical", "mod"), default="mod",
                    help="mod: the most facilitating of the top 20 (the letter); fac: the most similar to MEI & fac.; "
                         "typical: the strongest centres")
    args = ap.parse_args()
    scan, u = args.key.split(":")
    d = eval_set(scan)
    # re-optimised surrounds (npz order: centre, fac orig / blanked / reopt, sup orig / blanked / reopt)
    z = np.load(inputs("mouse", f"reopt_outside_srf_{scan}.npz"))
    im, disk = z[f"{scan}_{u}"], z[f"{scan}_{u}_disk"]
    e = json.loads(inputs("mouse", f"reopt_outside_srf_{scan}.json").read_text())["neurons"][args.key]["seedsib"]
    rec = np.load(inputs("mouse", d, "records", f"{u}.npz"))
    mask = rec["mask"]
    # natural: the neuron's top images of the full pool (natural_rsa --pool all order, checked by md5)
    zn = np.load(inputs("mouse", d, "natural_rsa_10k_kte+kre_reopt_outside_own_rand20_images.npz"))
    top, chosen = zn[f"{u}__top20"], zn[f"{u}__chosen"]
    imgs, trained = NR._pool_images(scan)
    md5 = [h for h, _, _ in imgs]
    assert list(zn["pool_md5"]) == md5, "pool order changed"
    n_show = args.n_show or N_SHOW
    if args.pick == "mod":  # the n_show of the top 20 that facilitate most (highest modulation)
        m_top = np.array([zn[f"{u}__{COND}__mod"][int(np.where(chosen == i)[0][0])] for i in top])
        i_nats = [int(top[i]) for i in np.argsort(-m_top)[:n_show]]
    elif args.pick == "fac":  # the n_show of the top 20 most similar to MEI & fac. (highest r_fac)
        r_top = np.array([zn[f"{u}__{COND}__r_fac"][int(np.where(chosen == i)[0][0])] for i in top])
        i_nats = [int(top[i]) for i in np.argsort(-r_top)[:n_show]]
    else:
        i_nats = [int(i) for i in top[:n_show]]  # the n_show most strongly driving centres (two)
    i_nat = i_nats[0]
    nats = np.stack([NR._to_input(scan, imgs[i][2]) for i in i_nats])
    rn_all = []
    for i in i_nats:
        p_ = int(np.where(chosen == i)[0][0])
        rn_all.append(dict(pool_index=i, centre_ratio=float(zn["screen"][list(zn["neuron_ids"]).index(u)][i]),
                           **{k: float(zn[f"{u}__{COND}__{k}"][p_]) for k in ("r_fac", "r_sup", "mod")}))
    rn = {k: rn_all[0][k] for k in ("r_fac", "r_sup", "mod")}
    ratio_nat = rn_all[0]["centre_ratio"]
    # the natural surround as the analysis presented it: MEI centre + surround in the facilitatory
    # region, contrast matched over the whole surround (kept / total / energy, own region); grey = 0 in these input units
    a = dict(mei=rec["mei"], facilitatory=im[3], suppressive=im[6])
    rb = energy_region(a["facilitatory"], gray=0.0) & (disk < 0.5)
    region = np.maximum(ndimage.gaussian_filter(rb.astype(np.float32), 1.0), mask)
    _, _, _, comp_nat = NR.stimuli(a, nats, mask, region, "kept", "total", "exact")  # MEI + natural surround, as analysed
    with h5py.File(mouse_scan_file(scan), "r") as f:
        un = InputUnits.from_normalisation(float(f["statistics/images/all/mean"][()]), float(f["statistics/images/all/std"][()]))
    assert un.gray == 0.0
    natural_shown = np.clip(comp_nat, un.pixel_min, un.pixel_max)
    empty = np.zeros((0,) + mask.shape)
    np.savez_compressed(results("mouse", f"{args.out}.npz"), fac=im[3], sup=im[6], centre=im[0], natural=natural_shown,
                        natural_raw=nats, outpaint=empty, outpaint_raw=empty, outpaint_region=region, mask=mask, disk=disk)
    info = dict(key=args.key, fac_reopt=float(e["fac_reopt"]), sup_reopt=float(e["sup_reopt"]), natural=dict(
        pool_index=i_nat, md5=md5[i_nat], trained=bool(imgs[i_nat][1] in trained), centre_ratio=ratio_nat, **rn),
        outpaint={}, natural_all=rn_all, outpaint_all=[])
    results("mouse", f"{args.out}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
