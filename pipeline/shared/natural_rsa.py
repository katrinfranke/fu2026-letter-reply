"""Fu et al.'s Suppl. Fig. S4f-g on a mouse twin: are the surrounds of natural images with highly activating centres
closer, in the twin's population response space, to the neuron's optimised facilitatory surround than to its
suppressive one, and does that similarity track the modulation they produce?

    python pipeline/shared/natural_rsa.py --species mouse --dataset 28447-2-12_fu_top75_n150_slope_mrf_gsf [--limit 50]
        [--pool heldout|all] [--n-images 5000] [--centre exact|leak] [--factorial] [--random 20] [--screen-from NAME]

Follows the paper's Methods ("Exciting natural image patches and natural surrounds", "Representational similarity") and
Jiakun's deposited implementation (third_party/Fu_et_al_2026/analysis/natural_surround.py, compare_natural_surround).

Pool (--pool): "heldout", --n-images natural images (seed 0) the twin never saw (no full-field or aperture-masked copy
  in its train or validation tiers), from the full-field images of the five scans; "all", every unique full-field image
  of the five scans (10,007; the ten Zenodo scans share this set), seen or not, with a per-image flag "seen" (the twin
  trained on it). The paper removed the training images from an ImageNet pool.
Screen: every pool image inside the MEI mask on grey, its in-mask mean removed and scaled to the MEI's in-mask SD
  ("normalized the cropped images to match the contrast of the MEI within the mask"); the target neuron's response
  R_patch against R_MEI, the masked MEI on grey. Sets: "literal", R_patch > 0.8 R_MEI (the paper; a neuron counts when
  it has more than 10 such images); "top20", every neuron's 20 highest R_patch; with --random N also "randomN", N images
  drawn at random (seed: SEED and the neuron's index) from the pool outside its top 20, the comparison set of centres that
  are not selected. --screen-from NAME takes the screen from an earlier output of the same pool (NAME_images.npz).
Stimuli: the MEI in the centre with (a) the natural image's own surround, (b) its optimised facilitatory surround, (c)
  its suppressive surround, all confined to a region and contrast-matched; and the MEI alone.
  region     "hull" (the macaque's): the closed energy hulls at 0.85 (common.energy.energy_hull, as Figure 4 and the
             macaque grating controls) of both composites, intersected;
             "srfhull" (with --outside-srf): the hulls grown from the grey disk (scale x sRF_low, joined
             with the MEI mask) to 85% of each composite's energy beyond it (common.energy.srf_hull); without a disk = "hull";
  --region-mode "intersect" (default): one region, the facilitatory and suppressive regions intersected, for all
             composites; "own" (tag _own): each optimised surround in its own region, and every natural
             surround cut twice: to the facilitatory region (compared with MEI + facilitatory, r_fac; MI and modulation)
             and to the suppressive region (compared with MEI + suppressive, r_sup);
             "energy": the 95%-energy regions (common.energy.energy_region) of both composites; "zscore": the z-score
             composite masks Fu et al.'s code made (records facilitatory_mask / suppressive_mask, > 0.05); either way
             intersected as in the deposited code, blurred 1 px and united with the MEI mask
  luminance  "kept": the natural surround keeps its offset from grey (as the deposited change_sur_std); "removed": its
             mean over the content region (region x (1 - mask)) subtracted (the same for the optimised surrounds)
  contrast   "total": the surround's SD 0.1 weighted by 1 - mask, the whole surround area (the deposited code; this gives
             the natural surround about the optimised surround's contrast where both lie); "region": SD 0.1 weighted by
             the content region
  centre     "exact" (default): every stimulus is the masked MEI (mei * mask, the baseline everywhere in this repo) plus
             the surround term scaled to the target SD, so the centre is identical in all stimuli and in the baseline.
             "leak": the first version, kept to reproduce its outputs (*_centre_leak): the MEI pasted into
             the natural image (mei * mask + image * (1 - mask)), then the deposited change_sur_std, which rescales
             image * mask as one term, so natural content under the mask's soft edge enters the centre unscaled and the
             MEI ends up 10-20% weaker than in the baseline
  Default condition kept / total / energy; --factorial runs all eight.
Population: the responses of all units of the twin (ensemble mean, the target included as in the paper). r_fac, r_sup =
  Pearson correlation of the natural composite's population vector with the facilitatory / suppressive composite's;
  "_chg": the same on the response changes from the MEI alone.
Modulation: the target neuron's MI = (R_nat - R_MEI) / (R_nat + R_MEI) (S4g) and 100 (R_nat - R_MEI) / R_MEI.
--surrounds-from / --outside-srf: the facilitatory and suppressive surrounds re-optimised outside sRF_low
  (reopt_outside_srf.py, Fu's full-field norm) in place of the stored ones, and the region (energy or z-score
  intersection) further confined to beyond the neuron's sRF_low disk, so natural and optimised surrounds are compared
  only where the re-optimised surrounds may carry contrast. Tags _reopt, _outside; --neurons adds _n<N>.
--outpaint-from NAME [NAME ...]: per-neuron image sets in the outpainting file format (neuron_id,
  outpaint (n_neurons, n_images, H, W), centre_r) in place of the natural images: per neuron its own images with centre
  r >= --min-centre-r (set "outpaint"), and as control the images of another neuron of the set (seeded draw) around this
  neuron's MEI (set "other"). Everything else as for the natural surrounds (regions, contrast, centre, scoring); no
  screen, no pool. Output outpaint_rsa<tags>.json. Written for our diffusion outpaintings (outpaint_egg.py; not part of
  this repository); the letter uses it for the image sets of pipeline/mouse/natural_top20_pscr.py (the top-20 natural
  images with their phase scrambles; full-field gratings), read from results/mouse/image_sets/NAME.npz (the original
  run's copies in FU26_DATA/data/outpaint/ otherwise; ``image_set``).
Unit normalisation (--unit-norm mean, default for the macaque): every unit's response divided by its mean firing rate over
  2,000 full-field pool images before the population correlations (the target's MI and modulation use raw responses).
Macaque: --species macaque; pool = the V1 stimuli as 93-px crops (all 24,075 with --pool all, else --n-images
  drawn at random); whether the model trained on an image is not tracked (seen = False); population = the 458 units.
Writes natural_rsa[<tags>][_testN].json (per neuron summaries) and _images.npz (per neuron: the screen response to every
pool image, the chosen images and their per-image values per condition; the pool's image hashes and seen flags).
"""
import glob
import hashlib
import json
import os
import re
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr, wilcoxon

from fu2026_letter_reply.common import cli  # noqa: E402
from fu2026_letter_reply.common.energy import energy_hull, energy_region, srf_hull  # noqa: E402
from fu2026_letter_reply.paths import data, inputs  # noqa: E402

# the five scans whose full-field images make the natural-image pool (the ten Zenodo scans share this set); moved here
# from natural_surrounds.py (an exploratory analysis not used by the letter, not ported), with wsd_pair (its wsd)
MOUSE_SCANS = ("26865-5-17", "28447-2-12", "26726-1-13", "30746-2-11", "28543-3-18")


def wsd_pair(x, w):
    m = (x * w).sum() / w.sum()
    return m, float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def image_set(name):
    """An image set in the outpainting format: results/mouse/image_sets/NAME.npz (natural_top20_pscr.py) if this
    repository made it, else the original run's copy in FU26_DATA/data/outpaint/NAME.npz."""
    p = inputs("mouse", "image_sets", f"{name}.npz")
    return p if p.exists() else data("outpaint", f"{name}.npz")

N_IMAGES, SEED = 5000, 0
LITERAL, MIN_LITERAL, TOP = 0.8, 10, 20
MEI_CONTRAST, SURROUND_STD = 0.05, 0.1   # fu2026_letter_reply.mouse.mei.MEI_PARAMS["contrast"], SURROUND_PARAMS["surround_std"]
LUMINANCE, CONTRAST, REGION = ("kept", "removed"), ("total", "region"), ("energy", "zscore", "hull", "srfhull")
N_RATE_REF = 2000  # full-field pool images for each unit's mean firing rate (--unit-norm mean)
DEFAULT = ("kept", "total", "energy")


def centre_key(img):
    """The central 8 x 8 pixels: the same in a full-field image and its aperture-masked copy."""
    return hashlib.md5(np.ascontiguousarray(img.reshape(36, 64)[14:22, 28:36]).tobytes()).hexdigest()


def _pool_images(scan):
    """Every unique full-field image of the five scans: [(md5, centre key, (36, 64) float32 in pixel units)], and the
    centre keys of the images ``scan``'s twin trained on (train and validation, any aperture)."""
    import h5py
    from fu2026_letter_reply.mouse.data import aperture_radius
    from fu2026_letter_reply.paths import mouse_scan_file
    imgs, seen_full, trained = [], set(), set()
    for sc in MOUSE_SCANS:
        path = mouse_scan_file(sc)
        ap = aperture_radius(path)
        with h5py.File(path, "r") as f:
            tiers, im = f["tiers"][:].astype(str), f["images"][:]
        if sc == scan:
            trained = {centre_key(x) for x in im[np.isin(tiers, ["train", "validation"])]}
        for x in im[ap >= 1]:
            h = hashlib.md5(x.tobytes()).hexdigest()
            if h not in seen_full:
                seen_full.add(h)
                imgs.append((h, centre_key(x), x.reshape(36, 64).astype(np.float32)))  # key on the stored bytes
    return imgs, trained


def _to_input(scan, x):
    import h5py
    from fu2026_letter_reply.paths import mouse_scan_file
    with h5py.File(mouse_scan_file(scan), "r") as f:
        mean, std = float(f["statistics/images/all/mean"][()]), float(f["statistics/images/all/std"][()])
    return (x - mean) / std


def heldout_pool(scan, n=N_IMAGES, seed=SEED):
    """(n, 36, 64) natural images in ``scan``'s input units that its twin never saw, their md5 hashes, and the number
    of never-seen images available."""
    imgs, trained = _pool_images(scan)
    cand = [(h, x) for h, k, x in imgs if k not in trained]
    pick = np.sort(np.random.default_rng(seed).choice(len(cand), min(n, len(cand)), replace=False))
    return _to_input(scan, np.stack([cand[i][1] for i in pick])), [cand[i][0] for i in pick], len(cand)


def full_pool(scan):
    """Every unique full-field image (about 10,000) in ``scan``'s input units, their md5 hashes, and whether the twin
    trained on each."""
    imgs, trained = _pool_images(scan)
    return (_to_input(scan, np.stack([x for _, _, x in imgs])), [h for h, _, _ in imgs],
            np.array([k in trained for _, k, _ in imgs]))


def wmean(x, w):
    return (x * w).sum() / w.sum()


def wsd(x, w):
    m = wmean(x, w)
    return float(np.sqrt((((x - m) ** 2) * w).sum() / w.sum()))


def change_sur_std(img, mask, std=(MEI_CONTRAST, SURROUND_STD), w=None):
    """Fu et al.'s analysis/natural_surround.py change_sur_std (DescrStatsW(...).std = weighted SD, ddof 0); ``w``, the
    surround SD's weights, defaults to theirs, 1 - mask. Used only by --centre leak."""
    sur = 1 - mask
    return img * mask * std[0] / np.std(img * mask) + img * sur * std[1] / wsd(img, sur if w is None else w)


def pearson_rows(A, b):
    """Pearson correlation of every row of A (n, U) with b (U,)."""
    A = A - A.mean(1, keepdims=True)
    b = b - b.mean()
    return (A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b))


def stimuli(a, nat, mask, region, lum, match, centre_mode):
    """(MEI alone, facilitatory, suppressive, natural composites (n, H, W)) for one condition; nat in input units - grey."""
    centre = a["mei"] * mask
    sur, cw = 1 - mask, region * (1 - mask)
    w = sur if match == "total" else cw
    comp_s = [a["facilitatory"] - centre, a["suppressive"] - centre]       # the stored surround terms, x (1 - mask) already
    if lum == "removed":
        nat = nat - ((nat * cw).sum((1, 2)) / cw.sum())[:, None, None]
        comp_s = [s - wmean(s, cw) * sur for s in comp_s]
    if centre_mode == "leak":
        mei_alone = region * centre * mask
        mei_alone = mei_alone * MEI_CONTRAST / np.std(mei_alone)
        fac, sup = (change_sur_std(region * (centre + s), mask, w=w) for s in comp_s)
        nats = np.stack([change_sur_std(region * (centre + n * sur), mask, w=w) for n in nat])
        return mei_alone, fac, sup, nats
    scale = lambda s: centre + s * (SURROUND_STD / max(wsd(s, w), 1e-12))  # noqa: E731
    fac, sup = (scale(region * s) for s in comp_s)
    nats = np.stack([scale(region * n * sur) for n in nat])
    return centre, fac, sup, nats


def summ(r_fac, r_sup, r_fac_c, r_sup_c, mi, mod):
    d, dc = r_fac - r_sup, r_fac_c - r_sup_c
    ok = np.isfinite(d) & np.isfinite(mi)
    rho = lambda x: float(spearmanr(x[ok], mi[ok])[0]) if ok.sum() > 4 and np.std(x[ok]) > 0 else float("nan")  # noqa: E731
    return dict(n=int(len(d)), r_fac=float(r_fac.mean()), r_sup=float(r_sup.mean()), delta=float(d.mean()), delta_chg=float(dc.mean()),
                rho_delta_mi=rho(d), rho_delta_chg_mi=rho(dc), mi_mean=float(mi.mean()), mod_median=float(np.median(mod)),
                share_facilitating=float((mod > 0).mean()))


def load_pool(args, ds):
    """The natural-image pool of a run (as main): (images in input units, ids, seen flags, n available, scan or "macaque")."""
    if args.species == "mouse":
        scan = cli.parse_mouse_dataset(ds.name)[0]
        if args.pool == "all":
            pool, hashes, seen = full_pool(scan)
            n_avail = len(pool)
        else:
            pool, hashes, n_avail = heldout_pool(scan, args.n_images)
            seen = np.zeros(len(pool), bool)
    else:  # macaque: the V1 stimuli as 93-px crops (natural_surrounds.natural_images); training use not tracked
        scan = "macaque"
        z = np.load(data("macaque_v1", "images_crop93.npz"))
        n_avail = len(z["images"])
        pick = np.arange(n_avail) if args.pool == "all" else np.sort(np.random.default_rng(SEED).choice(n_avail, min(args.n_images, n_avail), replace=False))
        pool = (z["images"][pick].astype(np.float32) - 124.54466) / 70.28  # registry v1/convnext normalisation, as natural_surrounds
        hashes = [str(i) for i in z["ids"][pick]]
        seen = np.zeros(len(pool), bool)
    return pool, hashes, seen, n_avail, scan


def main():
    ap = cli.parser(__doc__)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pool", choices=("heldout", "all"), default="heldout")
    ap.add_argument("--n-images", type=int, default=N_IMAGES, help="heldout pool size")
    ap.add_argument("--centre", choices=("exact", "leak"), default="exact")
    ap.add_argument("--factorial", action="store_true")
    ap.add_argument("--conditions", nargs="+", default=None, help="explicit conditions, e.g. kept/total/energy kept/region/energy")
    ap.add_argument("--random", type=int, default=0, help="add N random images per neuron (outside its top 20)")
    ap.add_argument("--screen-from", default=None, help="reuse the screen of an earlier output (its name, same pool)")
    ap.add_argument("--surrounds-from", default=None,
                    help="use the surrounds re-optimised outside sRF_low (pipeline/mouse/reopt_outside_srf.py; NAME = its output stem, "
                         "e.g. reopt_outside_srf, read from results/mouse/NAME_<scan>.npz) instead of the stored ones")
    ap.add_argument("--outside-srf", action="store_true",
                    help="confine the comparison region (and so the natural surrounds) to beyond the neuron's sRF_low disk (the MEI kept)")
    ap.add_argument("--neurons", nargs="+", default=None, help="only these neuron ids (u...)")
    ap.add_argument("--region-mode", choices=("intersect", "own"), default="intersect",
                    help="one intersected region for all composites, or each optimised surround in its own region (tag _own)")
    ap.add_argument("--neurons-from", default=None,
                    help="only the neurons listed under 'neurons' in this JSON (e.g. results/macaque/reopt_outside_srf_macaque_select.json); tag _sel")
    ap.add_argument("--srf-scale", type=float, default=1.0, help="--outside-srf beyond scale x sRF_low (match the re-optimisation's --scale)")
    ap.add_argument("--unit-norm", choices=("none", "mean"), default=None,
                    help="population vectors with every unit divided by its mean firing rate over N_RATE_REF full-field natural "
                         "images of the pool (default: mean for the macaque, none for the mouse)")
    ap.add_argument("--outpaint-from", nargs="+", default=None, help="image sets instead of natural images (image_set: results/mouse/image_sets/NAME.npz)")
    ap.add_argument("--min-centre-r", type=float, default=0.95, help="--outpaint-from: keep outpaintings with centre r >= this")
    ap.add_argument("--tag", default=None, help="--outpaint-from: output name stem instead of the first file's (e.g. <dataset>_t250_s1_pooled20)")
    args = ap.parse_args()
    t0 = time.time()
    ds, twin = cli.dataset(args), cli.twin(args)
    u, H, W = twin.units, twin.geometry.height, twin.geometry.width
    if args.outpaint_from:
        outp = {}
        for nm in args.outpaint_from:
            oz = np.load(image_set(nm))
            for k, n_ in enumerate(oz["neuron_id"]):
                keep = oz["centre_r"][k] >= args.min_centre_r
                if keep.any():  # several files: merged per neuron
                    new = oz["outpaint"][k][keep].astype(np.float32)
                    outp[str(n_)] = np.concatenate([outp[str(n_)], new]) if str(n_) in outp else new
        pool = np.zeros((0, H, W), np.float32)
        hashes, seen, n_avail, scan = [], np.zeros(0, bool), 0, ds.name.split("_")[0]
    else:
        pool, hashes, seen, n_avail, scan = load_pool(args, ds)
    pool0 = pool - u.gray
    if args.conditions:
        conds = [tuple(c.split("/")) for c in args.conditions]
        assert all(c[0] in LUMINANCE and c[1] in CONTRAST and c[2] in REGION for c in conds), conds
    else:
        conds = list(product(LUMINANCE, CONTRAST, REGION)) if args.factorial else [DEFAULT]
    ctag = ("_" + "+".join("".join(x[0] for x in c) for c in conds)) if args.conditions else ""   # kept/total/energy -> kte
    ctag += ("_reopt" if args.surrounds_from else "") + ("_outside" if args.outside_srf else "") + \
        (f"_x{args.srf_scale:g}" if args.outside_srf and args.srf_scale != 1 else "") + ("_own" if args.region_mode == "own" else "")
    reopt = None
    if args.surrounds_from:
        if args.species == "mouse":
            rz = np.load(inputs("mouse", f"{args.surrounds_from}_{scan}.npz"))
            reopt = {k.split("_", 1)[1]: rz[k] for k in rz.files}   # "<scan>_<uid>" -> images, "<scan>_<uid>_disk" -> disk
        else:  # macaque: results/macaque/<NAME>.npz, keys "<id>", "<id>_disk"
            rz = np.load(inputs("macaque", f"{args.surrounds_from}.npz"))
            reopt = {k: rz[k] for k in rz.files}
    name = ("outpaint_rsa_" + (args.tag or re.sub(r"_[abc]$", "", args.outpaint_from[0])) + ctag + (f"_test{args.limit}" if args.limit else "")) if args.outpaint_from else ("natural_rsa" + (("_10k" if args.species == "mouse" else "_all") if args.pool == "all" else "" if args.n_images == N_IMAGES else f"_{args.n_images}")
            + ("_fact" if args.factorial else "") + ctag + (f"_rand{args.random}" if args.random else "") + ("_centre_leak" if args.centre == "leak" else "") + (f"_test{args.limit}" if args.limit else ""))
    if args.species == "macaque":
        from fu2026_letter_reply.macaque.twin import N_NEURONS
        n_units = N_NEURONS
    else:
        n_units = twin.n_neurons
    everyone = list(range(n_units))
    unit_norm = args.unit_norm or ("mean" if args.species == "macaque" else "none")
    rates = None
    if unit_norm == "mean":  # each unit's mean firing rate over full-field natural images (fixed reference set, seed 0)
        ref = np.random.default_rng(SEED).choice(len(pool), min(N_RATE_REF, len(pool)), replace=False)
        rates = twin.respond(np.clip(pool[ref], u.pixel_min, u.pixel_max), everyone, batch=128).astype(np.float64).mean(0)
        rates = np.maximum(rates, 1e-6 * rates.max())
        ctag += "_unitmean"
    ids = ds.ids()[: args.limit] if not args.neurons else [i for i in ds.ids() if i in set(args.neurons)]
    if reopt is not None:
        ids = [i for i in ids if i in reopt]
    if args.outpaint_from:
        ids = [i for i in ids if i in outp]
    if args.neurons_from:
        keep = set(json.loads(Path(args.neurons_from).read_text())["neurons"])
        ids = [i for i in ids if i in keep]
        name += "_sel"
    if unit_norm == "mean" and not name.endswith("_unitmean"):
        name += "_unitmean"
    if args.outside_srf:  # only neurons with a low-contrast summation field (KeyError on 26426-11-19 u1610)
        rule = ds.read_json("summation_rule.json")["neurons"]
        ids = [i for i in ids if i in rule and rule[i].get("slope") is not None and np.isfinite(rule[i]["slope"])]
    name += ("" if not args.neurons else f"_n{len(ids)}")
    stored = None
    if args.screen_from:
        zs = np.load(ds.input(f"{args.screen_from}_images.npz"))
        assert list(zs["pool_md5"]) == list(hashes), "the stored screen used another pool"
        stored = dict(zip([str(i) for i in zs["neuron_ids"]], zs["screen"]))
    cli.log(f"[{ds.name}] -> {name}: twin and pool ready in {time.time() - t0:.0f} s: {len(pool)} images ({args.pool}; "
            f"{int(seen.sum())} seen in training, {n_avail} available), {len(ids)} neurons, {len(conds)} condition(s), "
            f"centre {args.centre}, population {n_units} units")
    out, screens, per_image = {}, [], {}
    for j, nid in enumerate(ids):
        t1 = time.time()
        r, a = ds.load(nid)
        idx, mei, mask = int(r["index"]), a["mei"], a["mask"]
        if reopt is not None:  # images: [centre, fac original, fac blanked, fac re-optimised, sup original, sup blanked, sup re-optimised]
            a = dict(a)
            a["facilitatory"], a["suppressive"] = reopt[nid][3], reopt[nid][6]
        disk = None
        if args.outside_srf:
            if reopt is not None:
                disk = reopt[f"{nid}_disk"]
            else:
                from fu2026_letter_reply.common import stimuli as stim
                x0, y0 = twin.geometry.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
                disk = stim.disk(twin.geometry, x0, y0, args.srf_scale * rule[nid]["slope"] / 2)
        centre = mei * mask
        if args.outpaint_from:  # own outpaintings + another neuron's (control); no screen
            others = [k for k in ids if k != nid]
            oth = others[np.random.default_rng([SEED, idx]).integers(len(others))]
            src0 = np.concatenate([outp[nid], outp[oth]]) - u.gray
            n_own = len(outp[nid])
            seen_l = np.zeros(len(src0), bool)
            chosen = np.arange(len(src0))
            sets = {"outpaint": np.arange(n_own), "other": np.arange(n_own, len(src0))}
            literal, top, ratio = np.array([], int), np.array([], int), np.array([np.nan], np.float32)
            R0 = twin.respond(np.stack([np.full((H, W), u.gray, np.float32), u.gray + centre]), [idx])[:, 0]
            per_image[f"{nid}__other"] = np.array([oth])
            t_screen = 0.0
        else:
            src0, seen_l = pool0, seen
        c_sd = wsd_pair(centre, mask)[1]
        if not args.outpaint_from:
            m_in = (pool0 * mask).sum((1, 2)) / mask.sum()
            sd_in = np.sqrt((((pool0 - m_in[:, None, None]) ** 2) * mask).sum((1, 2)) / mask.sum())
            patches = (pool0 - m_in[:, None, None]) * mask * (c_sd / np.maximum(sd_in, 1e-9))[:, None, None]
            R0 = twin.respond(np.stack([np.full((H, W), u.gray, np.float32), u.gray + centre]), [idx])[:, 0]
            if stored is not None:
                ratio = stored[nid]
            else:
                ratio = twin.respond(np.clip(u.gray + patches, u.pixel_min, u.pixel_max), [idx], batch=256)[:, 0] / R0[1]
            literal, top = np.where(ratio > LITERAL)[0], np.argsort(ratio)[::-1][:TOP]
            rand = (np.sort(np.random.default_rng([SEED, idx]).choice(np.setdiff1d(np.arange(len(ratio)), top), args.random, replace=False))
                    if args.random else np.array([], int))
            chosen = np.union1d(np.union1d(literal, top), rand)
            pos = {k: i for i, k in enumerate(chosen)}
            sets = {"literal": np.array([pos[k] for k in literal], int), "top20": np.array([pos[k] for k in top], int)}
            if args.random:
                sets[f"random{args.random}"] = np.array([pos[k] for k in rand], int)
                per_image[f"{nid}__random{args.random}"] = rand
            t_screen = time.time() - t1
        need = {c[2] for c in conds}
        own = {}  # region type -> (facilitatory region, suppressive region), boolean
        if "energy" in need:
            own["energy"] = tuple(energy_region(a[k], gray=u.gray) for k in ("facilitatory", "suppressive"))
        if "hull" in need or ("srfhull" in need and disk is None):
            # the macaque's surround region: the closed energy hulls (0.85) of both composites
            own["hull"] = tuple(energy_hull(a[k], mask, gray=u.gray) > 0.5 for k in ("facilitatory", "suppressive"))
        if "srfhull" in need:
            own["srfhull"] = own["hull"] if disk is None else \
                tuple(srf_hull(a[k], np.maximum(disk, mask), gray=u.gray) > 0.5 for k in ("facilitatory", "suppressive"))
        if "zscore" in need and "facilitatory_mask" in a and "suppressive_mask" in a:
            own["zscore"] = (a["facilitatory_mask"] > 0.05, a["suppressive_mask"] > 0.05)
        regions = {k: f & s_ for k, (f, s_) in own.items()}
        res = dict(index=idx, R_grey_screen=float(R0[0]), R_mei_screen=float(R0[1]), ratio_max=float(ratio.max()),
                   n_literal=int(len(literal)), included_literal=bool(len(literal) > MIN_LITERAL),
                   n_literal_unseen=int((~seen_l[literal]).sum()), conditions={})
        per_image[f"{nid}__chosen"], per_image[f"{nid}__literal"], per_image[f"{nid}__top20"] = chosen, literal, top
        main_set = "outpaint" if args.outpaint_from else "top20"
        for lum, match, reg in conds:
            def finish(rb):  # beyond sRF_low only; blurred 1 px, united with the MEI mask
                rb = rb if disk is None else (rb & (disk < 0.5))
                return np.maximum(ndimage.gaussian_filter(rb.astype(np.float32), 1.0), mask)
            n_ch = len(chosen)
            if args.region_mode == "intersect":
                region = region_s = finish(regions[reg])
                mei_alone, fac, sup, nats = stimuli(a, src0[chosen], mask, region, lum, match, args.centre)
                parts = [np.stack([mei_alone, fac, sup]), nats]
            else:  # each optimised surround in its own region; the natural surround cut to each
                region, region_s = finish(own[reg][0]), finish(own[reg][1])
                mei_alone, fac, _, nats = stimuli(a, src0[chosen], mask, region, lum, match, args.centre)
                _, _, sup, nats_s = stimuli(a, src0[chosen], mask, region_s, lum, match, args.centre)
                parts = [np.stack([mei_alone, fac, sup]), nats, nats_s]
            imgs = np.clip(u.gray + np.concatenate(parts), u.pixel_min, u.pixel_max)
            P = twin.respond(imgs, everyone, batch=128).astype(np.float64)        # (3 + n [+ n], U)
            R_target = P[:, idx].copy()  # the target neuron's own responses (MI, modulation), before any normalisation
            if rates is not None:
                P = P / rates[None]
            p0, pn = P[0], P[3:3 + n_ch]
            pn_s = P[3 + n_ch:] if args.region_mode == "own" else pn
            r_fac, r_sup = pearson_rows(pn, P[1]), pearson_rows(pn_s, P[2])
            r_fac_c, r_sup_c = pearson_rows(pn - p0, P[1] - p0), pearson_rows(pn_s - p0, P[2] - p0)
            R_mei, R_nat = R_target[0], R_target[3:3 + n_ch]   # MI / modulation: the composites in the facilitatory region
            mi, mod = (R_nat - R_mei) / (R_nat + R_mei), 100 * (R_nat - R_mei) / R_mei
            key = f"{lum}/{match}/{reg}"
            cres = dict(region_share=float((region * (1 - mask)).sum() / (1 - mask).sum()),
                        region_share_sup=float((region_s * (1 - mask)).sum() / (1 - mask).sum()), R_mei=float(R_mei),
                        mod_fac=float(100 * (R_target[1] - R_mei) / R_mei), mod_sup=float(100 * (R_target[2] - R_mei) / R_mei))
            for s, q in sets.items():
                if len(q) == 0 or (s == "literal" and len(q) <= MIN_LITERAL):
                    cres[s] = None
                    continue
                cres[s] = summ(r_fac[q], r_sup[q], r_fac_c[q], r_sup_c[q], mi[q], mod[q])
                qu = q[~seen_l[chosen[q]]]
                cres[s]["unseen"] = summ(r_fac[qu], r_sup[qu], r_fac_c[qu], r_sup_c[qu], mi[qu], mod[qu]) if len(qu) >= 5 else None
            res["conditions"][key] = cres
            for k, v in dict(r_fac=r_fac, r_sup=r_sup, r_fac_chg=r_fac_c, r_sup_chg=r_sup_c, mi=mi, mod=mod).items():
                per_image[f"{nid}__{key.replace('/', '-')}__{k}"] = v.astype(np.float32)
        out[nid] = res
        screens.append(ratio.astype(np.float32))
        d = res["conditions"]["/".join(DEFAULT if DEFAULT in conds else conds[0])][main_set]
        cli.log(f"{j + 1}/{len(ids)} {nid}: screen {t_screen:.0f} s, all {time.time() - t1:.0f} s; literal n {len(literal)} "
                f"({res['n_literal_unseen']} unseen), max ratio {ratio.max():.2f}; {main_set} delta {d['delta']:+.3f} (chg {d['delta_chg']:+.3f}), "
                f"MI {d['mi_mean']:+.3f}, mod {d['mod_median']:+.1f}%")
        if (j + 1) % 10 == 0 or j + 1 == len(ids):
            save(ds, name, args, out, screens, per_image, hashes, seen, conds)
    report(out, conds, ["outpaint", "other"] if args.outpaint_from else ["top20", "literal"] + ([f"random{args.random}"] if args.random else []))
    cli.log(f"done in {time.time() - t0:.0f} s")


def save(ds, name, args, out, screens, per_image, hashes, seen, conds):
    ds.write_json(f"{name}.json", dict(pool=args.pool, n_images=len(hashes), n_seen=int(seen.sum()), seed=SEED, centre=args.centre,
                                       conditions=["/".join(c) for c in conds], literal_threshold=LITERAL, min_literal=MIN_LITERAL,
                                       top=TOP, mei_contrast=MEI_CONTRAST, surround_std=SURROUND_STD, images_file=f"{name}_images.npz",
                                       neurons=out))
    np.savez_compressed(ds.path(f"{name}_images.npz"), neuron_ids=np.array(list(out)), screen=np.stack(screens),
                        pool_md5=np.array(hashes), seen=seen, **per_image)


def report(out, conds, set_names):
    for s in set_names:
        print(f"\n{s}: median over neurons of the per-neuron mean MI (neurons with mean MI > 0; median share of images "
              f"facilitating), median % modulation; mean r_fac - r_sup (neurons with fac closer, Wilcoxon p), the same on "
              f"response changes; unseen images only: MI")
        for c in conds:
            k = "/".join(c)
            v = [o["conditions"][k][s] for o in out.values() if o["conditions"][k][s]]
            if len(v) < 3:
                continue
            g = lambda f: np.median([x[f] for x in v])  # noqa: E731
            rf, rs = np.array([x["r_fac"] for x in v]), np.array([x["r_sup"] for x in v])
            dc = np.array([x["delta_chg"] for x in v])
            un = [x["unseen"]["mi_mean"] for x in v if x.get("unseen")]
            print(f"  {k:22s} n {len(v):3d}  MI {g('mi_mean'):+.3f} ({np.mean([x['mi_mean'] > 0 for x in v]):4.0%}; {g('share_facilitating'):4.0%})"
                  f"  mod {g('mod_median'):+6.1f}%  delta {np.mean(rf - rs):+.3f} ({np.mean(rf > rs):4.0%}, p {wilcoxon(rf, rs).pvalue:.0e})"
                  f"  chg {np.mean(dc):+.3f} ({np.mean(dc > 0):4.0%})  unseen MI {np.median(un) if un else float('nan'):+.3f} (n {len(un)})")


if __name__ == "__main__":
    main()
