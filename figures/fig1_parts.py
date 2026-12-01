"""Data loading and panel helpers of Figure 1, collected from the original repository's draft-figure modules (named
per section); only the functions the submitted figure uses. Everything is read through ``paths.inputs`` (the new
results root, falling back to the original run's results)."""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.stats import gaussian_kde, wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline" / "mouse"))
import dotmap_fits as F  # noqa: E402  (stage D)
import matisse_size_analysis as MA  # noqa: E402  (stage E)

from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.energy import energy_hull  # noqa: E402
from fu2026_letter_reply.common.surround import _matched  # noqa: E402
from fu2026_letter_reply.common.units import InputUnits, mei_rms_contrast  # noqa: E402
from fu2026_letter_reply.config import FU_SCANS, PEAK_SI  # noqa: E402
from fu2026_letter_reply.macaque import GEOMETRY as MG  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply import release as R  # noqa: E402
from fu2026_letter_reply.paths import inputs  # noqa: E402
from fu2026_letter_reply.release_examples import example, image_statistics, images, neuron_row  # noqa: E402
from fu2026_letter_reply import release_invivo as RI  # noqa: E402
from fu2026_letter_reply.table import load_mouse  # noqa: E402
from style import FS_L, FS_S, INK, INK2, MEIC, MEI_TXT, MODEL, RULE, SRF, SRF_LIGHT, VIOL_PCT, VIVO, vplot  # noqa: E402


# ---- per-neuron sizes and dot maps (original: reply_mrf_panels, reply_figure1) ----
DPP = G.deg_per_px
IMG_EXT = [-G.width / 2 * DPP, G.width / 2 * DPP, G.height / 2 * DPP, -G.height / 2 * DPP]  # y down, as the dot maps
X_DEG = (np.arange(G.width) + 0.5 - G.width / 2) * DPP
Y_DEG = (np.arange(G.height) + 0.5 - G.height / 2) * DPP
GRID_EXT = np.array([-1, 1, 1, -1]) * F.N / 2 * F.STEP_DEG
UP_DEG = F.px_to_deg(np.arange(F.NUP))


def region(up, t):
    lab, _ = ndimage.label(up >= t * up.max())
    return lab == lab[np.unravel_index(up.argmax(), up.shape)]


def load_sizes():
    """Per neuron with sizes: sizes, fields, SI; and the dot-map regions where the maps qualify (data release)."""
    df = R.mouse_neurons()
    rows = []
    for i in range(len(df)):
        d = df.iloc[i]
        row = dict(scan=d.scan, u=f"u{d.unit_id}", si=d.si_100, mei=d.mei_diameter_deg, fac=d.fac_surround_diameter_deg,
                   sup=d.sup_surround_diameter_deg, lo=d.srf_low_deg, hi=d.srf_high_deg)  # Fu's masks
        if np.isfinite(d.dotmap_reliability):
            row.update(rel=d.dotmap_reliability, ok=bool(d.mrf_regions_ok), vivo_d=d.mrf_vivo_deg, model_d=d.mrf_model_deg,
                       vivo_xy=(d.mrf_vivo_x_deg, d.mrf_vivo_y_deg), model_xy=(d.mrf_model_x_deg, d.mrf_model_y_deg))
        rows.append({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
    return rows


def load_rows():
    """load_sizes() plus the map correlation of every neuron with a dot map."""
    rows = load_sizes()
    for r, v in zip(rows, R.mouse_neurons().dotmap_r_map):
        r["r_map"] = float(v)
    return rows


def upsampled(m, xs, ys):
    sx, sy = np.median(np.diff(xs)) * MA.DEG_PER_WIDTH, np.median(np.diff(ys)) * MA.DEG_PER_WIDTH
    up = np.clip(ndimage.zoom(ndimage.gaussian_filter(m, 0.5, mode="constant"), (sx, sy), order=3, mode="nearest", grid_mode=True), 0, None)
    ext = [(xs[0] - np.diff(xs).mean() / 2) * MA.DEG_PER_WIDTH, (xs[-1] + np.diff(xs).mean() / 2) * MA.DEG_PER_WIDTH,
           (ys[-1] + np.diff(ys).mean() / 2) * MA.DEG_PER_WIDTH, (ys[0] - np.diff(ys).mean() / 2) * MA.DEG_PER_WIDTH]
    return up.T, ext


# ---- blanking profiles (original: reply_figure.load_profiles with FIELD_RULE = 'slope') ----
R1 = 8  # index of R = 1 (sRF_low) on the profiles' r_beyond grid (asserted where used)


def load_profiles():
    """{(scan, id): dict(si, srf_low, srf_high, paper, sibling)}: facilitation kept beyond R x sRF_low (stored
    facilitatory surround, paper model and seed sibling), the R grid, and the scans (data release)."""
    df = R.mouse_neurons()
    rb = R.array("mouse_profiles", "r_beyond")
    pa, sb = R.array("mouse_profiles", "fac_kept_paper"), R.array("mouse_profiles", "fac_kept_sibling")
    out = {}
    for i in range(len(df)):
        if np.isfinite(sb[i]).all():
            d = df.iloc[i]
            out[(d.scan, f"u{d.unit_id}")] = dict(si=float(d.si_100), srf_low=float(d.srf_low_deg), srf_high=float(d.srf_high_deg),
                                                 paper=pa[i].astype(float), sibling=sb[i].astype(float))
    return out, rb, [s for s in FU_SCANS if s in set(df.scan)]


# ---- re-optimisation beyond sRF_low (original: final_figure_f) ----
SI_HI = PEAK_SI  # neurons with a size-tuning peak


def load_with_reopt():
    df = R.mouse_neurons()
    rows = load_mouse()[0]
    for r, (_, d) in zip(rows, df.iterrows()):
        for key, tag in (("reopt1", "x1"), ("reopt125", "x1p25")):
            if np.isfinite(d[f"fac_mod_reopt_{tag}_pct"]):
                r[key], r[key + "_sup"] = float(d[f"fac_mod_reopt_{tag}_pct"]), float(d[f"sup_mod_reopt_{tag}_pct"])
    return rows


def ci_median(v, rng, n=2000):
    bs = np.median(rng.choice(v, (n, len(v))), axis=1)
    return float(np.median(v)), [float(x) for x in np.percentile(bs, [2.5, 97.5])]


# ---- natural surrounds, population RSA (original: final_figure_g, reopt_rsa_fig3e) ----
RSA_COND = "kept/total/energy"
STEM = "reopt_outside_own"  # 1x sRF_low


def rsa_stats(xy):
    d = xy[:, 1] - xy[:, 0]
    return dict(n=int(len(xy)), above=float(np.mean(d > 0)), delta_median=float(np.median(d)), p=float(wilcoxon(d).pvalue))


def load_natural_rsa(si_min=None):
    """(r_sup, r_fac) of the 20 best natural surrounds per neuron (natural_rsa, own region), optional SI filter (data release)."""
    df = R.mouse_neurons()
    ok = np.isfinite(df.nat_top20_r_fac.to_numpy(float)) & (np.ones(len(df), bool) if si_min is None else df.si_100.to_numpy(float) >= si_min)
    xy = np.stack([df.nat_top20_r_sup.to_numpy(float)[ok], df.nat_top20_r_fac.to_numpy(float)[ok]], 1)
    return xy[np.isfinite(xy).all(1)], df.scan.nunique()


def load_natural():
    """One row per neuron with a peak (SI >= PEAK_SI) and natural-surround results (data release; as the stage-K
    surround_modulation.load_natural): modulation by the re-optimised surrounds, the natural sets and the controls."""
    df = R.mouse_neurons()
    names = dict(fac="fac_mod_reopt_energy_pct", sup="sup_mod_reopt_energy_pct", nat_best="nat_mod_best10_pct", nat_mean="nat_mod_mean_pct",
                 nat_worst="nat_mod_worst10_pct", random="nat_mod_random20_pct")
    opt = dict(scr_of_best="nat_scr_of_best2_pct", scr_best="nat_scr_best10_pct", grating_iso="surround_grating_iso_pct",
               grating_ortho="surround_grating_ortho_pct")
    rows = []
    for i in range(len(df)):
        d = df.iloc[i]
        if not d.si_100 >= PEAK_SI or not np.isfinite(d.nat_top20_r_fac) or not np.isfinite(d.nat_mod_random20_pct):
            continue
        r = dict(key=f"{d.scan}:u{d.unit_id}", si=float(d.si_100), **{k: float(d[c]) for k, c in names.items()})
        r.update({k: float(d[c]) for k, c in opt.items() if np.isfinite(d[c])})
        rows.append(r)
    return rows


def panel_natural_rsa(ax, num, si_min=None, ms_nat=1.5):
    """Population r with the MEI + suppressive (x) and + facilitatory (y) surround for the 20 best natural surrounds of
    every neuron (Fig. 1i; natural surrounds only)."""
    nat, ns = load_natural_rsa(si_min)
    num["si_min"] = si_min
    num.update(natural=dict(rsa_stats(nat), scans=ns))
    lo = np.floor(np.percentile(nat.ravel(), 1) * 10) / 10  # zoom to the data; the rest drawn on the edge
    lim = (lo, 1.0)
    num["clipped"] = dict(natural=int((nat < lo).any(1).sum()), lower_limit=float(lo))
    nat = np.clip(nat, lo, 1)
    ax.plot(lim, lim, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.scatter(nat[:, 0], nat[:, 1], s=ms_nat, color="0.6", alpha=0.6, lw=0, zorder=2, rasterized=True,
               label="Natural")
    pt = lambda p: f"p < 10$^{{{int(np.ceil(np.log10(p)))}}}$" if p > 0 else "p < 10$^{-300}$"  # noqa: E731
    ax.set_xlim(lim), ax.set_ylim(lim), ax.set_aspect("equal")
    ax.set_xticks([lo, 1], [f"{lo:g}", "1"]), ax.set_yticks([lo, 1], [f"{lo:g}", "1"])
    # axis = Pearson r of population responses (name the measure, not "similarity")
    ax.set_xlabel("Population r,\nMEI + suppressive", labelpad=1)
    ax.set_ylabel("Population r,\nMEI + facilitatory", labelpad=-7)  # closer: the ticks are only at the ends
    num["p_text"] = dict(natural=pt(num["natural"]["p"]))


# ---- grating control (original: final_figure_h_mei, reply_figure3) ----
BAR_COLS = ("#c8c8c8", "#7a7a7a", "white")
ISO_PHASE = "centre"  # iso grating at the phase of the optimal centre grating


def mei_rows(prof):
    """Per neuron (si, optimized whole, iso, ortho mean of 4 phases), MEI centre, hull85 footprint. Iso: at the centre's
    phase (data release: grating_iso_pct)."""
    df = R.mouse_neurons()
    rows = []
    for i in range(len(df)):
        d = df.iloc[i]
        p = prof.get((d.scan, f"u{d.unit_id}"))
        if p is not None and np.isfinite(d.grating_iso_pct):
            rows.append((p["si"], float(p["sibling"][0]), float(d.grating_iso_pct), float(d.grating_ortho_pct)))
    return np.array(rows)


def violin_groups(ax, R, num, ylim, conds, si_lo=0.05, yticks=(-25, 0, 25, 50, 75), gap=0.6, peak_only=False, label_inside=False, show_label=True):
    """Violins for SI >= 0.1 and SI < 0.05 side by side (h and i): R = rows (si, value per condition),
    conds = ((tick label, colour), ...); same colour per condition, oblique tick labels, group names + n above. Violin =
    VIOL_PCT percentiles (2nd-98th), black bar = quartiles, white tick = median; json also gets the bootstrap CI."""
    rng = np.random.default_rng(0)
    ax.axhline(0, color=INK2, lw=0.6, zorder=0.5)
    nc = len(conds)
    groups = ((f"SI ≥ {SI_HI:g}", R[:, 0] >= SI_HI), (f"SI < {si_lo:g}", R[:, 0] < si_lo))
    if peak_only:  # neurons with a size-tuning peak only
        groups = groups[:1]
    xs, labs = [], []
    for g, (gl, m) in enumerate(groups):
        ng = num.setdefault("groups", {}).setdefault(gl, dict(n=int(m.sum()), violins={}))
        for j, (kl, col) in enumerate(conds):
            v = R[m, j + 1]
            v = v[np.isfinite(v)]
            md, (lo, hi) = ci_median(v, rng)
            x = g * (nc + gap) + j
            p1, q1, q3, p99 = np.percentile(v, [VIOL_PCT[0], 25, 75, VIOL_PCT[1]])
            yy = np.linspace(p1, p99, 200)
            dd = gaussian_kde(v, bw_method=0.25)(yy)
            dd = 0.42 * dd / dd.max()
            ax.fill_betweenx(yy, x - dd, x + dd, facecolor=col, edgecolor=INK, lw=0.4, zorder=3)
            ax.plot([x, x], [q1, q3], color=INK, lw=1.8, solid_capstyle="butt", zorder=5)
            ax.plot([x - 0.1, x + 0.1], [md, md], color="white", lw=1.2, solid_capstyle="butt", zorder=6)
            ng["violins"][kl] = dict(n=int(len(v)), median=md, ci=[lo, hi], q1=q1, q3=q3, p1=p1, p99=p99,
                                     share_pos=float(np.mean(v > 0)))
            xs.append(x), labs.append(kl)
        if not show_label:
            pass
        elif label_inside:  # inside the axes, top right
            ax.text(0.98, 0.98, f"{gl}\nn = {int(m.sum())}", transform=ax.transAxes, fontsize=FS_S, color=INK,
                    ha="right", va="top", linespacing=1.0)
        else:
            ax.text(g * (nc + gap) + (nc - 1) / 2, 1.02, f"{gl}\nn = {int(m.sum())}", transform=ax.get_xaxis_transform(),
                    fontsize=FS_S, color=INK, ha="center", va="bottom", linespacing=1.0)  # above the violins
    ax.set_xticks(xs, labs, fontsize=FS_S, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_xlim(-0.6, len(groups) * nc + (len(groups) - 1) * gap - 0.4), ax.set_ylim(*ylim), ax.set_yticks(list(yticks))
    ax.set_ylabel("Modulation (%)")
    ax.yaxis.set_label_coords(-0.33 / ax.get_position().width * 0.131, 0.6)  # same distance in inches for any width  # up and close to the tick numbers


def mei_example(axes, key, prof, num):
    e = grating_stimuli(key, prof)  # optimized image, hull and crop as in h
    s_, u = key.split(":")
    ex, a = example(key), images(key)
    c = dict(targets=dict(matched=float(ex["grating_hull85_target_contrast"])),
             matched=dict(iso=[float(v) for v in ex["grating_hull85_iso_pct"]], ortho=[float(v) for v in ex["grating_hull85_ortho_pct"]]))
    mask = a["mask"]
    region = energy_hull(a["facilitatory"], mask).astype(float) * (1 - mask)
    t_s = mei_rms_contrast(a["facilitatory"] - a["mei"] * mask, region)
    assert abs(t_s - c["targets"]["matched"]) < 1e-4 * max(1, abs(t_s))
    st = dict(ori=ex["grating_mei_ori_rad"], sf_cpd=ex["grating_mei_sf_cpd"])
    centre = a["mei"] * mask  # grey = 0 in these input units (asserted below)
    un = InputUnits.from_normalisation(*image_statistics(s_))
    assert un.gray == 0.0
    lo_, hi_ = un.pixel_min, un.pixel_max
    imgs = [(e["opt"], e["opt_pct"], "Optim.")]
    cp = dict(centre_phase=ex["grating_hull85_centre_phase_rad"], iso=ex["grating_hull85_iso_centre_phase_pct"]) if ISO_PHASE == "centre" else None
    for o_name, o in (("iso", st["ori"]), ("ortho", st["ori"] + np.pi / 2)):
        centred = cp is not None and o_name == "iso"  # iso tile and number at the centre's phase
        s = _matched(stimuli.grating(G, o, st["sf_cpd"], cp["centre_phase"] if centred else 0.0), region, t_s)
        pct = float(cp["iso"]) if centred else float(np.mean(c["matched"][o_name]))
        imgs.append((np.clip(centre + s, lo_, hi_), pct, o_name.capitalize()))
    v = max(np.abs(im).max() for im, _, _ in imgs)
    x0, x1, y0, y1 = e["crop"]
    for ax, (im, pct, lab) in zip(axes, imgs):
        ax.imshow(im, cmap="gray", vmin=-v, vmax=v, interpolation="nearest")
        ax.contour(e["hull"], levels=[0.5], colors=INK2, linewidths=0.6)
        ax.contour(mask, levels=[0.5], colors=MEIC, linewidths=0.7)
        ax.set_xlim(x0, x1), ax.set_ylim(y0, y1)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color(INK2), sp.set_linewidth(0.5)
        ax.set_title(f"{lab} {pct:+.0f}%", fontsize=FS_S, color=INK, pad=2)
    num["example"] = dict(key=key, optimized=e["opt_pct"], iso_phases=c["matched"]["iso"], ortho_phases=c["matched"]["ortho"])


def example_data(key):
    """Everything an example row needs, from the per-neuron records (paper model; no GPU): curves at both contrasts,
    the slope-rule fields, the MEI size (Fu et al.'s mask), the MEI and MEI + facilitatory surround, and the preferred
    grating of each size-tuning curve (its orientation, SF, phase and amplitude) in a disk of the field's size on the
    size-tuning centre."""
    s, u = key.split(":")
    ex, a, row = example(key), images(key), neuron_row(s, u)
    units = InputUnits.from_normalisation(*image_statistics(s))
    rec = dict(rf=dict(x=ex["rf_x_px"], y=ex["rf_y_px"]), size_tuning={c: dict(ori=ex[f"grating_{c}_ori_rad"], sf_cpd=ex[f"grating_{c}_sf_cpd"],
               phase=ex[f"grating_{c}_phase_rad"], amplitude=ex[f"grating_{c}_amplitude"]) for c in ("100", "mei")})
    x0, y0 = G.px_to_deg(rec["rf"]["x"], rec["rf"]["y"], px_origin=0.5)
    out = dict(radii=np.asarray(a["radii_deg"], float), hi=float(row.srf_high_deg), lo=float(row.srf_low_deg), mei_d=float(row.mei_diameter_deg),
               curve={c: np.asarray(a[f"curve_{c}"], float) for c in ("100", "mei")}, rf=rec["rf"],
               display=dict(gray=units.gray, pixel_min=units.pixel_min, pixel_max=units.pixel_max),
               mei=a["mei"] * a["mask"], mei_mask=a["mask"], facilitatory=a["facilitatory"], suppressive=a["suppressive"])
    for c, field in (("100", out["hi"]), ("mei", out["lo"])):
        st = rec["size_tuning"][c]
        g = stimuli.grating(G, st["ori"], st["sf_cpd"], st["phase"])
        out[f"grating_{c}"] = units.gray + st["amplitude"] * stimuli.disk(G, x0, y0, field / 2) * g
    dmap = ex["dotmap_vivo"]
    up = np.clip(F.smooth_up(dmap), 0, None).T
    reg = region(up, 0.25)
    out.update(vivo_map=up, vivo_region=reg.astype(float), vivo_d=float(row.mrf_vivo_deg),
               vivo_rel=float(row.dotmap_reliability))
    return out


def grating_stimuli(key, prof=None):
    """MEI + optimized facilitatory surround and the panel d grating stimulus (optimal grating in the MEI mask + the same
    grating continued into the footprint), rebuilt on CPU from the seed-sibling set's records and the stored best
    centre phase; with the changes in response (seed sibling)."""
    s_, u = key.split(":")
    ex, a = example(key), images(key)
    c = dict(centre_phase=ex["grating_footprint_centre_phase_rad"], optimised=ex["grating_footprint_optimised_pct"],
             iso=[ex["grating_footprint_iso_pct"]])
    units = InputUnits.from_normalisation(*image_statistics(s_))
    mask = a["mask"]
    hull = energy_hull(a["facilitatory"], mask)
    region = hull.astype(float) * (1 - mask)
    t_c, t_s = mei_rms_contrast(a["mei"], mask), mei_rms_contrast(a["facilitatory"] - a["mei"] * mask, region)
    st = dict(ori=ex["grating_mei_ori_rad"], sf_cpd=ex["grating_mei_sf_cpd"])
    g = stimuli.grating(G, st["ori"], st["sf_cpd"], c["centre_phase"])
    iso = np.clip(units.gray + _matched(g, mask, t_c) + _matched(g, region, t_s), units.pixel_min, units.pixel_max) - units.gray
    opt = a["facilitatory"] - units.gray  # both images centred on grey for display
    ys, xs = np.nonzero(hull > 0.5)
    half = min(max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + 4, G.height / 2)
    lo_y, hi_y = -0.5 + half, G.height - 0.5 - half
    lo_x, hi_x = -0.5 + half, G.width - 0.5 - half
    cy = float(np.clip((ys.max() + ys.min()) / 2, lo_y, hi_y))
    cx = float(np.clip((xs.max() + xs.min()) / 2, lo_x, hi_x))
    s_u = (s_, u)
    opt_pct = float(prof[s_u]["sibling"][0]) if prof is not None and s_u in prof else float(c["optimised"])  # seed sibling, as the boxes
    return dict(opt=opt, iso=iso, opt_pct=opt_pct, iso_pct=float(c["iso"][0]), hull=hull,
                crop=(cx - half, cx + half, cy + half, cy - half))


# ---- sizes from three sources (original: final_figure_c, literature_sizes_panel) ----
AWAKE, ANAES = INK, "#8a8a8a"  # awake black (no extra colour), anaesthetised grey
LIT = [
    # RF maps: converted to the d25 equivalent of a Gaussian (d25 = 3.33 sigma, option b). Values,
    # labels and contrasts match Table 1 of the letter (fig. = read from a figure)
    ("awake", "Murgas 2020, L2/3 2P", "mrf", 17.7, None, "RF map, FWHM 12.5 -> d25 eq.", "n.s."),
    ("awake", "Durand 2016, SU (sparse noise 4°)", "mrf", 15.7, None, "RF map, area >35% 146 deg² -> d25 eq.", "n.s."),
    ("awake", "Murgas 2020, L2/3 2P", "gsf", 11.7, 13.7, "GSF, fit peak (low contrast: fig. 5D)", "80% / 10%"),
    ("awake", "Keller 2020 Nature, L2/3 2P", "gsf", 13.1, None, "GSF, fit peak", "100%"),
    ("awake", "Mossing 2021, L2/3 2P", "pop", 8.0, 22.0, "GSF, pop. peak (fig.)", "100% / 6%"),
    ("awake", "Dipoppa 2018, L2/3 2P Pyr", "pop", 15.0, None, "GSF, pop. peak (fig. 4A3)", "n.s."),
    ("awake", "Vaiceliunaite 2013, all-layer MUA", "gsf", 19.8, None, "GSF, RoG peak, mean", "n.s."),
    ("awake", "Adesnik 2012, L2/3 SU", "gsf", 27.0, None, "GSF, peak (true diameter; apparent width 22)", "100%"),
    ("awake", "Plomp 2019, L3 MUAe", "gsf", 21.7, None, "GSF, RoG peak", "n.s."),
    ("awake", "Vaiceliunaite 2013, MUA, paired", "gsf", 21.9, 27.9, "GSF, RoG peak", "100% / c50"),
    # Ayaz = median of the size-tuned units (16 deg, 60 of 89, text),
    # not the fig. 3H mean of all units incl. untuned (22.9 / 25.7)
    ("awake", "Ayaz 2013, L4/L5", "gsf", 16.0, None, "GSF, 95% of max, median of size-tuned units (text)", "100%"),
    ("awake", "Vangeneugden 2019, all layers", "pop", 20.0, None, "GSF, peak bin of the population average (fig.)", "100%"),
    ("anaes", "Niell & Stryker 2008, L2/3 + L4", "mrf", 17.0, None, "RF map (swept bars), FWHM ~12 -> d25 eq.", "100%"),
    ("anaes", "Gao 2010, urethane", "mrf", 9.8, None, "RF map (5° patches), +-2 SD 11.8 -> d25 eq.", "n.s."),
    ("anaes", "Tan 2015, L2/3 2P, light", "mrf", 20.3, None, "RF map, Gaussian fit, mean of ON 19.3 / OFF 21.3 "
     "(full width = 2 sigma assumed)", "n.s."),
    ("anaes", "Durand 2016, urethane, SU", "mrf", 14.3, None, "RF map, area >35% 122 deg² -> d25 eq.", "n.s."),
    ("anaes", "Roth 2016, L2/3 2P", "mrf", 25.0, None, "RF map, half max 246 deg² (11° smoothing) -> d25 eq.", "n.s."),
    ("anaes", "Smith & Häusser 2010, L2/3 2P", "mrf", 17.4, None, "RF map, z > 4 area 237 deg², NOT converted", "n.s."),
    ("anaes", "Gao 2010, urethane", "gsf", 33.3, None, "GSF, 90% (plateau cells)", "max."),
    ("anaes", "Self 2014, L4 MUA", "gsf", 17.5, None, "GSF, fit peak, median", "80%"),
    ("anaes", "Van den Bergh 2010, all layers", "gsf", 28.9, None, "GSF, RoG peak", "99%"),
    ("anaes", "Vaiceliunaite 2013, all-layer MUA", "gsf", 32.7, None, "GSF, RoG peak, mean", "n.s."),
    ("anaes", "Nienborg 2013, superficial, sedated", "gsf", 22.8, None, "GSF, 98% of max", "100%"),
    ("anaes", "Vangeneugden 2019, all layers", "pop", 42.0, None, "GSF, peak bin of the population average (fig.)", "100%"),
]


def model_matisse_peaks(allr):
    """Model sRF_high matched to the in vivo measurement (replaces the grating slope-rule sRF_high
    in c): the paper model's response to the optimal Matisse2 noise pattern (matisse_model_optimal.py --scans: stored
    in vivo noise, best direction and position in the grating-field window, in vivo contrast) in hard disks, read out
    as in vivo: the peak disk among 10-70 deg in 10-deg steps. Neurons = e's set (reply_mrf_panels.load) with a result."""
    mm = RI.model_matisse()  # data release: arrays/model_matisse.h5, axis 0 = neuron_index of mouse_neurons.csv (allr's order)
    D = mm["diameters_deg"]
    g = np.isin(D, np.arange(10, 71, 10.0))
    out = []
    for i in range(len(allr)):
        if np.isfinite(mm["noise_field"][i]) and np.isfinite(mm["grating_field"][i]):
            out.append(D[g][np.argmax(mm["noise_curve"][i][g])])
    return np.array(out, float)


def panel_sizes_sources(ax, num):
    """c simplified: mouse sizes in degrees from three sources, for MRF and sRF_high each: ours in vivo
    (MRF: d25 of Fu et al.'s mice with reliable dot maps; sRF_high: measured peak, size-tuning mice, RF within 10 deg),
    ours model (paper model, Fu et al.'s mice: MRF d25 from the same dots; sRF_high = model_matisse_peaks
    by 70 deg), literature (literature_sizes_panel.LIT; circles awake, triangles anaesthetised, open low contrast).
    Violins with the median as a dark dot (as the awake studies); MEI median + IQR as a gold band."""
    rows = load_rows()
    ok = [r for r in rows if r.get("ok") and r["rel"] > 0.5]
    allr = load_sizes()
    S = RI.invivo_summary()  # data release
    c = S["criteria"]
    sel = [r for d in S["scans"].values() if d.get("protocol") == "fast" for r in d["units"].values()
           if MA.selected(r, 10.0, c["min_resp_rel"], c["min_map_rel"])]
    fin = lambda v: (lambda a: a[np.isfinite(a)])(np.array(v, float))  # noqa: E731
    groups = [("mrf", 0.0, [(fin([r["vivo_d"] for r in ok]), VIVO, "in vivo"),
                            (fin([r["model_d"] for r in ok]), MODEL, "model")]),
              ("srf", 3.05, [(fin([r["size"]["peak"] for r in sel]), SRF, "in vivo"),
                             (model_matisse_peaks(allr), SRF_LIGHT, "model")])]  # matched stimulus
    # MEI as its own violin between MRF and sRF_high; x labels are
    # the three quantities, in vivo / model told apart by the legend (dark = in vivo, light = model; the MEI is a model
    # stimulus)
    groups.insert(1, ("mei", 2.2, [(fin([r["mei"] for r in ok]), MEIC, "model")]))
    rng = np.random.default_rng(2)
    heads = []  # column labels above the distributions (replace the in vivo / model legend)
    for kind, x0, ours in groups:
        for j, (v, col, lab) in enumerate(ours):
            x = x0 + 0.62 * j
            vp = vplot(ax, [v], positions=[x], widths=0.5, showextrema=False, bw_method=0.25)
            for b in vp["bodies"]:
                b.set_facecolor(col), b.set_edgecolor(col), b.set_linewidth(0.6), b.set_alpha(0.55), b.set_zorder(3)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot(x, md, "o", color=INK, ms=3.0, zorder=6)  # median as a dot, like the awake studies
            num[kind if kind == "mei" else f"{kind}_{lab.replace(' ', '_')}"] = dict(n=len(v), q1=q1, median=md, q3=q3)
            heads.append((x, lab.capitalize() if lab != "in vivo" else "In vivo", SRF if col == SRF_LIGHT else
                          MEI_TXT if col == MEIC else col))
        if kind == "mei":
            continue
        xl = x0 + 1.24
        lit = []
        for g, lab, k, hi, lo, meas, con in LIT:
            if (kind == "mrf") != (k == "mrf"):
                continue
            col_ = AWAKE if g == "awake" else ANAES
            mk = "o" if g == "awake" else "^"
            x = xl + (-0.1 if g == "awake" else 0.12) + rng.uniform(-0.06, 0.06)
            ax.plot(x, hi, mk, color=col_, ms=3.0, mew=0.7, zorder=4)
            # low-contrast values not drawn for now; kept in the json
            lit.append(dict(label=lab, state=g, high=hi, low=lo))
        num[f"{kind}_literature"] = lit
        heads.append((xl, "Lit.", INK2))
    # column labels at the bottom, 45 deg; quantity names on top
    ax.set_xticks([x for x, _, _ in heads], [t for _, t, _ in heads], fontsize=FS_S, rotation=45, ha="right",
                  rotation_mode="anchor")
    for tl, (_, _, col) in zip(ax.get_xticklabels(), heads):
        tl.set_color(col)
    ax.tick_params(axis="x", length=0, pad=2)
    for x, t in ((0.62, "MRF"), (2.2, "MEI"), (3.67, "sRF$_{high}$")):
        ax.text(x, 74, t, ha="center", va="bottom", fontsize=FS_L, color=INK)
    for xs in (1.75, 2.65):
        ax.axvline(xs, color=RULE, lw=0.5, zorder=0)
    # room above 70 deg for the column labels; the y axis line stops at 70
    ax.set_xlim(-0.4, 4.75), ax.set_ylim(0, 88), ax.set_yticks([0, 35, 70])
    ax.spines["left"].set_bounds(0, 70)
    ax.set_ylabel("Diameter (°)", labelpad=0)
    # legend: literature states only (open symbols = low contrast, in the caption)
    h = [plt.Line2D([], [], marker="o", ls="", color=AWAKE, ms=3.0), plt.Line2D([], [], marker="^", ls="", color=ANAES, ms=3.0)]
    ax.legend(h, ["Awake", "Anesthetized"], fontsize=FS_S, frameon=False, loc="upper left", bbox_to_anchor=(-0.025, 70 / 88),  # a bit left, off the violins
             
              handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)


# ---- macaque records for Fig. 1j: read through macaque.sets (set and tag from MACAQUE_DS / MACAQUE_TAG; original: reply_figure3_macaque) ----
# Fig. 1j on the SF-floor set (set_floor_grating: gratings floored, neurons whose floored grating drives
# < 50% excluded). Must be set before macaque.sets is imported.
os.environ.setdefault("MACAQUE_DS", "fu2026_v1_floor_mrf_gsf")
os.environ.setdefault("MACAQUE_TAG", "_floor")
from fu2026_letter_reply.macaque import sets as MS  # noqa: E402

DS, TAG = MS.DS, MS.TAG
MACAQUE_DPP, MACAQUE_PX0 = MS.DPP, MS.PX0
macaque_to_img = MS.to_img


# ---- simulated neuron (original: null_gt_panel.units) ----
def gt_units():
    return InputUnits.from_normalisation(*image_statistics("26865-5-17"))

