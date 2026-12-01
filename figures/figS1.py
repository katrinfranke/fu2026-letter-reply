"""Fig. S1: Fu et al.'s model of macaque V1, model results only. Reads the data release only (FU26_RELEASE: tables/macaque_*.csv,
arrays/macaque_*.h5, through fu2026_letter_reply.release_macaque); writes FU26_ROOT/results/figures/figS1.{png,pdf,json}.

    .venv/bin/python figures/figS1.py     # CPU, seconds

Model = the shipped twin (Fu et al.'s Fig. 4 model, dualneuron V1GrayTaskDriven, 5-member ensemble); "retrained" = the seed
sibling (same architecture, five new seeds), the evaluator (keep the sibling). Set: the SF-floored set (fu2026_v1_floor_mrf_gsf),
the one the release holds.
  a  three example neurons: size tuning at 100% (dashed) and at the MEI's contrast (solid), sRF_high / sRF_low, MEI and model
     MRF as lines; tiles: model MRF (sparse noise), MEI, the preferred grating at sRF_high and sRF_low, MEI + facilitatory and
     + suppressive surround (Fu et al.'s), change on the retrained model inside.
  b  size / own model MRF: MEI and sRF_high against the macaque literature ratios of Table 1.
  c  diameters (deg): model MRF, MEI, sRF_high, sRF_low, MEI + supp. / fac. (closed energy hull 0.85), all neurons.
  d  facilitatory / suppressive surrounds of Fu et al. and re-optimised beyond sRF_low (retrained model; Models A / B of
     Coen-Cagli et al. as medians on their simulated neurons).
  e  specificity in the re-optimised region: the re-optimised facilitatory surround against other content of the same contrast.
  f  the two orthogonal-patch neurons: MEI + facilitatory surround, the two of Fu et al.'s 120 outpaintings most similar to it
     (pixel space), MEI + suppressive surround behind the same mask.
Writes FU26_ROOT/results/figures/figS1.{png,pdf,json}.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig1 import D_CROP, D_MAP_IN, NULL_MODELS  # noqa: E402
from style import E_GREY, FS_L, FS_S, INK, INK2, MEI_TXT, MEIC, MODEL, NULL_RED, RULE, SRF, SRF_LIGHT, SRF_LOW, style  # noqa: E402

from fu2026_letter_reply import release_macaque as RM  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.energy import energy_hull  # noqa: E402
from fu2026_letter_reply.macaque import GEOMETRY as G, UNITS  # noqa: E402
from fu2026_letter_reply.macaque.sets import DPP, PX0, to_img  # noqa: E402  # geometry only
from fu2026_letter_reply.paths import results  # noqa: E402

AWAKE, ANAES = INK, "#8a8a8a"
# the SF-floor set (run with MACAQUE_DS=fu2026_v1_floor_mrf_gsf MACAQUE_TAG=_floor) and every
# modulation scored on the retrained model (seed sibling); a = three neurons whose sRF_high about equals the MEI
# (|sRF_high / MEI - 1| <= 0.1, sRF_low >= sRF_high, retrained facilitation > 5% whole and > 0 re-optimised, grating
# within 15 deg of the MEI orientation: 43 candidates; n376 +68% skipped as extreme).
TAG = "_floor"  # name of the SF-floored set in the stage outputs (recorded in figS1.json)
ROLE = "seedsib"
W_FIG, H_FIG = 7.6, 8.39  # a with three rows (n173 added)
A_EXAMPLES = ["n254", "n206", "n173"]  # n173 (#2 of supp_a_larger_surround: larger, less iso surround) added
CROP = 1.6  # fixed tile window (deg); the tiles use DEG_PER_IN
# tile scale (as Fig. 1): 0.25 deg as long as Fig. 1d's 10 deg, the scale of Fig. 1k
DEG_PER_IN = 0.25 / (10 * D_MAP_IN / D_CROP)
TW = 0.74  # tile size (in) in a and f
LIGHT, DARK = "#c8c8c8", "#3a3a3a"  # Fu et al.'s surrounds / re-optimised (as Fig. 1i)
# macaque literature, summation field / MRF (Table 1; final_figure_c.MACAQUE): (label, ratio, low-contrast ratio)
# Kagan 1.5-1.6 (midpoint drawn), Roberts 2007 added (2-3 deg ecc., ratio of medians);
# anaesthetised: Cavanaugh 2002a (same cells), Angelucci 2002 (vs Dow 1981), Shushruth 2009 (population means)
LIT_AWAKE = [("Kapadia 1999", 0.6, 2.2), ("Kagan 2002", 1.55, None), ("Gieselmann 2008", 0.50 / 0.49, None),
             ("Roberts 2007", 1.5, 1.9)]
LIT_ANAES = [("Cavanaugh 2002", 2.0, 5.0), ("Angelucci 2002", 2.2, None), ("Shushruth 2009", 2.4, 4.0)]


def label(fig, x, y, t):
    fig.text(x / W_FIG, y / H_FIG, t, fontsize=10, fontweight="bold", color=INK, va="top")


def full_image(ax):
    """The whole 2.67-deg image (no surround energy cut; 95% of the surrounds' energy reaches
    1.4-1.7 deg from the RF centre, beyond any Fig.-1-scale window)."""
    ax.set_xlim(-0.5, G.width - 0.5), ax.set_ylim(G.height - 0.5, -0.5)


def frame(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True), sp.set_color(INK2), sp.set_linewidth(0.5)


def txt(ax, x, y, t, c, ha="left", va="bottom"):
    ax.text(x, y, t, transform=ax.transAxes, color=c, fontsize=FS_S, fontweight="bold", ha=ha, va=va, zorder=7)


def rf_centre(r):
    x0, y0 = G.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=PX0)
    return (x0, y0), to_img(x0, y0)


def violin(ax, x, v, col, w=0.42, edge=INK, pr=(1, 99)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    p1, q1, md, q3, p99 = np.percentile(v, [pr[0], 25, 50, 75, pr[1]])
    yy = np.linspace(p1, p99, 200)
    dd = gaussian_kde(v, bw_method=0.25)(yy)
    dd = w * dd / dd.max()
    ax.fill_betweenx(yy, x - dd, x + dd, facecolor=col, edgecolor=edge, lw=0.4, zorder=3)
    ax.plot([x, x], [q1, q3], color=INK, lw=1.8, solid_capstyle="butt", zorder=5)
    ax.plot([x - 0.1, x + 0.1], [md, md], color="white", lw=1.2, solid_capstyle="butt", zorder=6)
    rng = np.random.default_rng(0)
    bs = np.median(rng.choice(v, (2000, len(v))), axis=1)
    return dict(n=int(len(v)), median=float(md), ci=[float(c) for c in np.percentile(bs, [2.5, 97.5])],
                q1=float(q1), q3=float(q3), share_pos=float(np.mean(v > 0)))


def model_groups(ax, groups, conds, ylim, yticks, gap=0.9, pr=(1, 99), titles=True):
    """Violins per model group: groups = ((name, {cond key: values}), ...), conds = ((key, tick label, colour), ...)."""
    ax.axhline(0, color=INK2, lw=0.6, zorder=0.5)
    nc, xs, labs, out = len(conds), [], [], {}
    for g, (gname, vals) in enumerate(groups):
        out[gname] = {}
        for j, (k, lab, col) in enumerate(conds):
            x = g * (nc + gap) + j
            out[gname][k] = violin(ax, x, vals[k], col, pr=pr)
            out[gname][k]["violin_percentiles"] = list(pr)
            xs.append(x), labs.append(lab)
        if titles:
            ax.text(g * (nc + gap) + (nc - 1) / 2, 1.02, gname, transform=ax.get_xaxis_transform(), fontsize=FS_S,
                    color=INK, ha="center", va="bottom")
    ax.set_xticks(xs, labs, fontsize=FS_S, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_xlim(-0.6, len(groups) * nc + (len(groups) - 1) * gap - 0.4), ax.set_ylim(*ylim), ax.set_yticks(list(yticks))
    ax.set_ylabel("Modulation (%)", labelpad=1)
    return out


# --- a: example neurons ------------------------------------------------------------------------------------------------
def panel_a(fig, axd, units, D, sib, top, num):
    tw, cw, rh = TW, 1.3, TW
    x_t = 0.45 + cw + 0.3
    tg = (W_FIG - 0.1 - x_t - 6 * tw) / 5  # tiles spread to the right edge (align)
    titles = ["MRF (model)", "MEI", "Grating at\nsRF$_{high}$", "Grating at\nsRF$_{low}$", "MEI & fac.", "MEI & supp."]
    num["a"] = {}
    for k, u in enumerate(units):
        y = top - 0.32 - (k + 1) * rh - k * 0.1
        r = RM.record(u)
        a = RM.record_arrays(u)
        p = D[u]
        (xd, yd), (cx, cy) = rf_centre(r)
        mrf_d = float(r["mrf"]["100"]["diameter_deg"])
        # size tuning
        ax = axd(0.45, y, cw, rh)
        radii = np.asarray(a["radii_deg"], float)
        ins = radii <= G.max_disk_radius_deg + 1e-9
        dia = 2 * radii[ins]
        ax.axvline(p["mei"], color=MEIC, lw=1.1, zorder=1)
        ax.axvline(mrf_d, color=MODEL, lw=1.1, zorder=1)
        for c, ls, field, face, col in (("100", (0, (3, 2)), p["hi"], "white", SRF), ("mei", "-", p["lo"], SRF_LOW, SRF_LOW)):
            yv = np.asarray(a[f"curve_{c}"], float)
            yn = (yv - yv[0]) / (yv[ins].max() - yv[0])
            ax.plot(dia, yn[ins], color=INK, lw=1.0, ls=ls, zorder=2)
            ytri = 1.27 if (c == "100" and abs(p["hi"] - p["lo"]) < 0.1) else 1.12
            # sRF_high dotted, sRF_low solid, both light violet vertical lines (as Fig. 1d; no triangles)
            ax.axvline(field, color=SRF_LIGHT, lw=1.2, ls=(0, (1, 1.2)) if c == "100" else "-", zorder=1.5)
        ax.set_xlim(0, 2 * G.max_disk_radius_deg), ax.set_ylim(-0.03, 1.18)
        ax.set_yticks([0, 1]), ax.set_xticks([0, 1, 2])
        ax.text(0.97, 0.06, f"SI {p['si']:.2f}", transform=ax.transAxes, fontsize=FS_L, color=INK2, ha="right",
                fontweight="bold")  # as Fig. 1d
        if k == len(units) - 1:
            ax.set_xlabel("Grating diameter (°)", labelpad=1)
        else:
            ax.set_xticklabels([])
        ax.set_ylabel("Response", labelpad=0, fontsize=FS_L)  # as Fig. 1d (font sizes as the main figure)
        # tiles
        imgs = dict(mei=a["mei"] * a["mask"], fac=a["facilitatory"], sup=a["suppressive"])
        for c, field in (("100", p["hi"]), ("mei", p["lo"])):
            st = r["size_tuning"][c]
            imgs[f"g_{c}"] = UNITS.gray + st["amplitude"] * stimuli.disk(G, xd, yd, field / 2) * stimuli.grating(
                G, st["ori"], st["sf_cpd"], st["phase"])
        span = max(np.abs(imgs[q]).max() for q in ("mei", "fac", "sup"))
        h = tw * DEG_PER_IN / 2 / DPP
        sb = sib.get(u, {}).get(ROLE, {})
        for j, name in enumerate(("mrf", "mei", "g_100", "g_mei", "fac", "sup")):
            b = axd(x_t + j * (tw + tg), y, tw, rh)
            if name == "mrf":
                m = np.asarray(a["dot_map_100"], float)
                b.imshow(m, cmap="gray", vmin=0, vmax=np.nanmax(m), interpolation="bilinear")
                b.add_patch(Circle((cx, cy), mrf_d / 2 / DPP, fill=False, ec=MODEL, lw=0.8))
                txt(b, 0.05, 0.04, f"{mrf_d:.2f}°", MODEL)
            else:
                vmax = span if not name.startswith("g_") else max(span, np.abs(imgs[name]).max())
                b.imshow(imgs[name], cmap="gray", vmin=-vmax, vmax=vmax, interpolation="nearest")
            if name == "mei":
                b.contour(a["mask"], levels=[0.5], colors=MEIC, linewidths=0.7)
                txt(b, 0.05, 0.04, f"{p['mei']:.2f}°", MEIC)
            if name == "g_100":  # sRF_high dashed, sRF_low solid light violet (as Fig. 1d)
                b.add_patch(Circle((cx, cy), p["hi"] / 2 / DPP, fill=False, ec=SRF_LIGHT, lw=0.9, ls=(0, (3, 2))))
                txt(b, 0.05, 0.04, f"{p['hi']:.2f}°", SRF_LIGHT)
            if name == "g_mei":
                b.add_patch(Circle((cx, cy), p["lo"] / 2 / DPP, fill=False, ec=SRF_LIGHT, lw=0.9))
                txt(b, 0.05, 0.04, f"{p['lo']:.2f}°", SRF_LIGHT)
            if name in ("fac", "sup"):
                b.contour(a["mask"], levels=[0.5], colors=MEIC, linewidths=0.7)
                b.add_patch(Circle((cx, cy), p["lo"] / 2 / DPP, fill=False, ec=SRF_LIGHT, lw=0.9))
                b.add_patch(Circle((cx, cy), p["hi"] / 2 / DPP, fill=False, ec=SRF_LIGHT, lw=0.8, ls=(0, (3, 2))))
                txt(b, 0.05, 0.04, f"{sb[name + '_original']:+.0f}%", "white")  # retrained model
            full_image(b)
            frame(b)
            if k == 0:
                b.set_title(titles[j], fontsize=FS_S, color=INK, pad=2, linespacing=1.0)
                if j == 0:
                    L = 0.5 / (G.width * DPP)
                    b.plot([0.92 - L, 0.92], [0.88, 0.88], transform=b.transAxes, color="white", lw=1.1,
                           solid_capstyle="butt", zorder=8)
                    b.text(0.92 - L / 2, 0.84, "0.5°", transform=b.transAxes, color="white", fontsize=FS_S,
                           ha="center", va="top", zorder=8)
        num["a"][u] = dict(si=p["si"], mrf=mrf_d, mei=p["mei"], srf_high=p["hi"], srf_low=p["lo"],
                           fac_shipped=p["fac_whole"], sup_shipped=p["sup_whole"],
                           fac_retrained=sb.get("fac_original"), sup_retrained=sb.get("sup_original"))
    label(fig, 0.08, top, "a")


# --- b: ratios ---------------------------------------------------------------------------------------------------------
def panel_b(fig, axd, rows, box, num):
    ax = axd(*box)
    mei_r = np.array([r["mei"] / r["mrf"] for r in rows])
    hi_r = np.array([r["hi"] / r["mrf"] for r in rows])
    ax.axhline(0, color=RULE, lw=0.6, zorder=0)
    # 5th-95th percentile violins in b-e
    num["b"] = dict(mei_over_mrf=violin(ax, 0, np.log10(mei_r), MEIC, w=0.36, edge=MEIC, pr=(5, 95)),
                    srf_high_over_mrf=violin(ax, 1, np.log10(hi_r), SRF_LIGHT, w=0.36, edge=SRF_LIGHT, pr=(5, 95)))
    for d_ in num["b"].values():  # back to ratios
        d_.update(median=float(10 ** d_["median"]), ci=[float(10 ** c) for c in d_["ci"]], q1=float(10 ** d_["q1"]),
                  q3=float(10 ** d_["q3"]), share_pos=None)
    num["b"]["mei_over_srf_high"] = float(np.median(mei_r / hi_r))
    xl = 1.75
    # high contrast only; anaesthetised as grey triangles (as
    # Fig. 1c); awake black circles; one point per study (anaesthetised studies extracted, replacing 2-3x)
    for k, (lab, v, lo) in enumerate(LIT_AWAKE):
        ax.plot(xl + 0.2 + 0.05 * (k - (len(LIT_AWAKE) - 1) / 2), np.log10(v), "o", color=AWAKE, ms=3.2, zorder=4)  # tight column as Fig. 1c
    for j_, (lab, v, lo) in enumerate(LIT_ANAES):
        ax.plot(xl + 0.55 + 0.05 * (j_ - (len(LIT_ANAES) - 1) / 2), np.log10(v), "^", color=ANAES, ms=3.6, zorder=5)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], ls="", marker="o", color=AWAKE, ms=3.2), Line2D([], [], ls="", marker="^", color=ANAES, ms=3.6)],
              ["Awake", "Anesthetized"], fontsize=FS_S, frameon=False, loc="upper left", handletextpad=0.1,
              borderaxespad=0.1, labelspacing=0.2)
    ax.set_xticks([0, 1, xl + 0.375], ["MEI", "sRF$_{high}$", "sRF$_{high}$\nliterature"], fontsize=FS_L)  # as Fig. 1b
    for t, c in zip(ax.get_xticklabels(), (MEI_TXT, SRF, INK2)):
        t.set_color(c)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_yticks(np.log10([0.5, 1, 2, 4]), ["0.5", "1", "2", "4"])
    ax.set_ylim(np.log10(0.35), np.log10(4.5)), ax.set_xlim(-0.5, xl + 0.95)
    ax.set_ylabel("Size / model MRF", labelpad=1)
    # n (228) in the legend only


# --- c: sizes ----------------------------------------------------------------------------------------------------------
def panel_c(fig, axd, rows, box, num):
    ax = axd(*box)
    # as Fig. 1e, grey violins (E_GREY, alpha 0.75), coloured tick labels, MEI median as a dashed gold line
    cols = (("mrf", "MRF", MODEL), ("mei", "MEI", MEI_TXT), ("hi", "sRF$_{high}$", SRF), ("lo", "sRF$_{low}$", SRF_LOW),
            ("sup", "MEI &\nsupp.", INK2), ("fac", "MEI &\nfac.", INK))
    num["c"] = {}
    for i, (k, lab, _) in enumerate(cols):
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        yy = np.linspace(*np.percentile(v, [5, 95]), 200)  # 5th-95th percentile (Fig. 1e: min-max)
        dd = gaussian_kde(v, bw_method=0.25)(yy)
        dd = 0.30 * dd / dd.max()
        ax.fill_betweenx(yy, i - dd, i + dd, facecolor=E_GREY, edgecolor=E_GREY, alpha=0.75, lw=0.6, zorder=3)
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color=INK, lw=1.8, solid_capstyle="butt", zorder=5)
        ax.plot([i - 0.05, i + 0.05], [md, md], color="white", lw=1.2, solid_capstyle="butt", zorder=6)
        num["c"][k] = dict(n=int(len(v)), q1=float(q1), median=float(md), q3=float(q3), p95=float(np.percentile(v, 95)))
    ax.axhline(num["c"]["mei"]["median"], color=MEIC, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(range(len(cols)), [c[1] for c in cols], fontsize=FS_L)  # as Fig. 1e
    for t, c in zip(ax.get_xticklabels(), cols):
        t.set_color(c[2])
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_xlim(-0.6, len(cols) - 0.4), ax.set_ylim(0, 2.5), ax.set_yticks([0, 1, 2])  # 0-2.5 deg: the highest 95th percentile is ~2.35
    ax.set_ylabel("Diameter (°)", labelpad=1)


# --- d, e: population modulation -----------------------------------------------------------------------------------------
def panel_d(fig, axd, box, num):
    sib = RM.second_model()
    keys = ("fac_original", "fac_reopt", "sup_original", "sup_reopt")
    groups = [("Retrained model", {k: [v[ROLE][k] for v in sib.values()] for k in keys})]
    conds = (("fac_original", "Fac.", LIGHT), ("fac_reopt", "Re-opt.", DARK), ("sup_original", "Supp.", LIGHT),
             ("sup_reopt", "Re-opt.", DARK))
    ax = axd(*box)
    # violins 5th-95th percentile, y axis fitted to them
    lo_ = min(np.percentile(groups[0][1][k], 5) for k, _, _ in conds)
    hi_ = max(np.percentile(groups[0][1][k], 95) for k, _, _ in conds)
    pad = 0.06 * (hi_ - lo_)
    # Coen-Cagli et al.'s Models A / B as in Fig. 1g, medians on the simulated neuron (ground truth) of
    # Fu et al.'s procedure and of the re-optimisation beyond the null twin's sRF_low (null_reopt_macaque.py)
    nn = RM.null_model_neurons()
    nulls = {lab: nn[tag] for tag, lab in (("model_a", "Model A"), ("model_b", "Model B")) if tag in nn}
    nmed = {lab: [float(np.median([v[f"{k}_truth"] for v in d_.values()])) for k, _, _ in conds] for lab, d_ in nulls.items()}
    lo_, hi_ = min([lo_, *(min(m) for m in nmed.values())]), max([hi_, *(max(m) for m in nmed.values())])
    pad = 0.06 * (hi_ - lo_)
    num["d"] = model_groups(ax, groups, conds, (lo_ - pad, hi_ + pad), (-20, 0, 20), pr=(5, 95), titles=False)  # no model title
    num["d"]["n"] = len(sib)
    from matplotlib.lines import Line2D
    num["d"]["null_models"] = {}
    for (_, lab, ls) in NULL_MODELS:
        if lab not in nmed:
            continue
        for x, y in enumerate(nmed[lab]):
            ax.plot([x - 0.38, x + 0.38], [y, y], color=NULL_RED, lw=0.9, ls=ls, zorder=8)
        num["d"]["null_models"][lab] = dict(zip([k for k, _, _ in conds], nmed[lab]), n=len(nulls[lab]))
    if nmed:
        ax.legend([Line2D([], [], color=NULL_RED, lw=0.9, ls=ls) for _, _, ls in NULL_MODELS],
                  [lab for _, lab, _ in NULL_MODELS], fontsize=FS_S, frameon=False, loc="upper right",
                  bbox_to_anchor=(1.0, 1.04), handlelength=1.6, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2,
                  labelcolor=NULL_RED)


def panel_e(fig, axd, box, num):
    s = RM.specificity()
    # phase-scrambled, random natural surrounds, iso and ortho gratings and the re-optimised suppressive
    # surround (other neurons' surrounds and 1/f noise stay in the json); violins 5th-95th percentile as d
    conds = (("facilitatory", "Fac. re-opt.", DARK), ("scrambled", "Phase-scr.", LIGHT), ("natural", "Random natural", LIGHT),
             ("grating_iso", "Iso grating", LIGHT), ("grating_orth", "Ortho grating", LIGHT), ("suppressive", "Supp. re-opt.", DARK))
    groups = [(g, {k: [v[role][k] for v in s.values()] for k, _, _ in conds})
              for g, role in (("Retrained model", ROLE),)]
    ax = axd(*box)
    lo_ = min(np.percentile(groups[0][1][k], 5) for k, _, _ in conds)
    hi_ = max(np.percentile(groups[0][1][k], 95) for k, _, _ in conds)
    pad = 0.06 * (hi_ - lo_)
    num["e"] = model_groups(ax, groups, conds, (lo_ - pad, hi_ + pad), (-20, 0, 20), gap=0.8, pr=(5, 95), titles=False)
    for g, role in (("Retrained model", ROLE),):  # paired: fac. > each control
        f = np.array([v[role]["facilitatory"] for v in s.values()])
        num["e"][g]["share_fac_above"] = {k: float(np.mean(f > np.array([v[role][k] for v in s.values()])))
                                          for k, _, _ in conds[1:]}
    num["e"]["n"] = len(s)


# --- f: orthogonal-patch neurons with outpaintings -----------------------------------------------------------------------
F_UNITS = ["n003", "n342"]  # the two neurons of panel f (outpaintings: +5-6% on the retrained model, 94% / 77% of 120 facilitate)
def panel_f(fig, axd, x0, top, num, sib, n_out=2):  # 2
    """The n_out of the neuron's 120 outpaintings (as presented) most similar to its facilitatory surround in pixel space
    (weighted Pearson r inside the facilitatory composite's 85% energy hull, outside the MEI mask; macaque.outpaint.pixel_r,
    tables/macaque_outpaint_scores.csv), no modulation printed (a visual comparison). The images: arrays/macaque_outpaint.h5."""
    D = RM.per_neuron()
    tw, tg, vg = 1.0, 0.08, 0.14  # larger: four 1-in tiles end at 7.54 in
    h = tw * DEG_PER_IN / 2 / DPP
    titles = ["MEI & fac."] + [""] * n_out + ["MEI & supp.,\nsame mask"]
    num["f"] = {}
    for q, u in enumerate(F_UNITS):
        a = RM.record_arrays(u)
        r = RM.record(u)
        p = D[u]
        _, (cx, cy) = rf_centre(r)
        centre_ = a["mei"] * a["mask"]
        sc = RM.outpaint_scores(u)
        rs = sc.pixel_r.to_numpy()
        idx = [int(i) for i in np.argsort(-rs)[:n_out]]
        outp = [RM.outpaint_image(u, i) for i in idx]
        span = max(np.abs(a["mei"] * a["mask"]).max(), np.abs(a["facilitatory"]).max(), np.abs(a["suppressive"]).max())
        sup_r = sib[u][ROLE]["sup_original"]  # MEI + Fu et al.'s suppressive surround on the retrained model
        # the suppressive surround behind the outpaintings' mask (the facilitatory composite's energy
        # hull, as macaque_outpaintings), not contrast-matched, to show the difference; modulation not scored
        sup_im = centre_ + (1 - a["mask"]) * a["suppressive"] * energy_hull(a["facilitatory"].astype(np.float64), a["mask"])
        ims = [a["facilitatory"], *outp, sup_im]
        y = top - 0.36 - (q + 1) * tw - q * vg
        for j, im in enumerate(ims):
            b = axd(x0 + 0.15 + j * (tw + tg), y, tw, tw)
            b.imshow(im, cmap="gray", vmin=-span, vmax=span, interpolation="nearest")
            b.contour(a["mask"], levels=[0.5], colors=MEIC, linewidths=0.7)
            b.add_patch(Circle((cx, cy), p["lo"] / 2 / DPP, fill=False, ec=SRF_LIGHT, lw=0.9))
            full_image(b)
            frame(b)
            if j == 0:
                txt(b, 0.06, 0.95, f"{q + 1}", "white", va="top")
                if q == 0:  # 0.5-deg scale bar as in a
                    L = 0.5 / (G.width * DPP)
                    b.plot([0.92 - L, 0.92], [0.92, 0.92], transform=b.transAxes, color="white", lw=1.1,
                           solid_capstyle="butt", zorder=8)
                    b.text(0.92 - L / 2, 0.89, "0.5°", transform=b.transAxes, color="white", fontsize=FS_S,
                           ha="center", va="top", zorder=8)
            if q == 0:
                b.set_title(titles[j], fontsize=FS_S, color=INK, pad=2, linespacing=1.0)
                if j == 1:  # one title over the outpaintings
                    b.text((n_out * (tw + tg) - tg) / (2 * tw), 1.0, "MEI & outpainted, most similar\nto the facilitatory surround",
                           transform=b.transAxes, fontsize=FS_S, color=INK, ha="center", va="bottom")
        o = sc.fu_pct.to_numpy()
        os_ = sc.second_pct.to_numpy()
        own = RM.outpaint_shown(u).iloc[0]  # the neuron's own facilitatory surround, evaluated with the outpaintings
        num["f"][u] = dict(outpaint_idx=idx, fac_shipped=float(own.fac_shipped_pct), fac_retrained=float(own.fac_second_pct),
                           best_shipped=[float(o[i]) for i in idx], same_on_retrained=[float(os_[i]) for i in idx],
                           outpaint_median_shipped=float(np.median(o)), share_outpaint_fac_shipped=float(np.mean(o > 0)),
                           sup_retrained=sup_r, srf_low=p["lo"], si=p["si"],
                           best_retrained=[float(os_[i]) for i in idx], outpaint_median_retrained=float(np.median(os_)),
                           select="similar", pixel_r=[float(rs[i]) for i in idx], pixel_r_median=float(np.median(rs)))
    label(fig, x0, top, "f")


def main():
    style()
    D = RM.per_neuron()
    rows = []
    for u, d in D.items():
        m = RM.record(u)["mrf"]["100"]
        if m.get("good") and np.isfinite(d["hi"]) and np.isfinite(d["lo"]):
            rows.append(dict(d, u=u, mrf=float(m["diameter_deg"])))
    sib = RM.second_model()
    ex = RM.excluded()
    rows = [r_ for r_ in rows if r_["u"] not in ex]  # SF-floor set: floored grating drives < 50% (set_floor_grating.py)
    num = dict(n_neurons=len(rows), excluded=sorted(ex), set=RM.setup()["set"], tag=TAG, role=ROLE)
    fig = plt.figure(figsize=(W_FIG, H_FIG))
    axd = lambda x, y, w, h: fig.add_axes([x / W_FIG, y / H_FIG, w / W_FIG, h / H_FIG])  # noqa: E731
    top = H_FIG - 0.08
    panel_a(fig, axd, A_EXAMPLES, D, sib, top, num)
    y2 = top - 0.72 - len(A_EXAMPLES) * (TW + 0.1)  # second row: b, c, d (top of the label)
    hb = 1.35
    panel_b(fig, axd, rows, (0.5, y2 - 0.25 - hb, 1.75, hb), num)
    label(fig, 0.08, y2, "b")
    panel_c(fig, axd, rows, (2.85, y2 - 0.25 - hb, 2.3, hb), num)
    label(fig, 2.5, y2, "c")
    panel_d(fig, axd, (5.85, y2 - 0.25 - hb, 1.65, hb), num)  # narrower
    label(fig, 5.4, y2, "d")
    y3 = y2 - 2.15  # third row: e (left), f (right)
    panel_e(fig, axd, (0.5, y3 - 0.3 - 1.6, 2.35, 1.6), num)
    label(fig, 0.08, y3, "e")
    panel_f(fig, axd, 3.15, y3, num, sib)
    for ext in ("png", "pdf"):
        fig.savefig(results("figures", f"figS1.{ext}"))
    results("figures", "figS1.json").write_text(json.dumps(num, indent=1, default=float))
    print("->", results("figures", "figS1.png"))


if __name__ == "__main__":
    main()
