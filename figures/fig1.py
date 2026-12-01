"""Figure 1 of the reply (rows 1-4, panels a-k), built from the results; numbers of every panel in figure1.json.

    FU26_RELEASE=<unpacked data release> uv run python figures/fig1.py

Rows (each answers one question, its topic sentence printed above it): 1 (a-c) the MEI against the in vivo MRF and
summation field; 2 (d-g) blanking the surround inside the summation field and re-optimising it beyond; 3 (h-i)
gratings and natural surrounds in the re-optimised region; 4 (j-k) the macaque model and a simulated neuron, the
neurons without a size-tuning peak. Data loading and panel helpers in fig1_parts.py, colours in style.py.

Reads the data release (FU26_RELEASE: tables/, arrays/); writes FU26_ROOT/results/figures/figure1.{png,pdf} and
FU26_ROOT/results/figures/figure1.json. run/quickstart.sh runs it and compares the result with the original figure.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, ConnectionPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig1_parts as FP  # noqa: E402
from fig1_parts import F, MA, upsampled  # noqa: E402  (pipeline modules dotmap_fits, matisse_size_analysis)
from style import (E_GREY, FRAME, FS_L, FS_S, INK, INK2, MEI_TXT, MEIC, MODEL, NULL_RED, RULE, SI_HI_C,  # noqa: E402
                   SI_LO_C, SPAN, SRF, SRF_LIGHT, SRF_LOW, VIOL_PCT, VIVO, style, vplot)

from fu2026_letter_reply import release_invivo as RI  # noqa: E402
from fu2026_letter_reply import release_nulls as RN  # noqa: E402
from fu2026_letter_reply.paths import inputs, results  # noqa: E402

CROP = (56, 44)  # tile window (deg), centred on the in vivo MRF
# a: example neurons (in vivo MRF 14 -> 17 deg, reliability >= 0.85; the first two of reply_figure1.EXAMPLES)
A_EXAMPLES = ["26726-1-13:5074", "26872-7-18:850"]


def tiles(axes, key, rows, k, first, num):
    """Three cropped tiles of one Fu et al. neuron (as reply_figure1.example_row, window around the in vivo MRF)."""
    s, u = key.split(":")
    ex, z = FP.example(f"{s}:u{u}"), FP.images(f"{s}:u{u}")
    dmap, mmap = ex["dotmap_vivo"], ex["dotmap_model"]
    row = next(r for r in rows if r["scan"] == s and r["u"].lstrip("u") == u)
    mei = z["mei"] * z["mask"]
    ups = {"vivo": np.clip(F.smooth_up(dmap), 0, None).T, "model": np.clip(F.smooth_up(mmap), 0, None).T}
    regs = {k_: FP.region(v, 0.25).astype(float) for k_, v in ups.items()}
    cx, cy = row["vivo_xy"]
    for ax, key_ in ((axes[0], "vivo"), (axes[1], "model")):
        ax.add_patch(Rectangle((cx - 100, cy - 100), 200, 200, color=FRAME, zorder=0))
        ax.imshow(ups[key_], cmap="gray", extent=FP.GRID_EXT, vmin=0, vmax=ups[key_].max(), zorder=1,
                  interpolation="bilinear")
        ax.contour(FP.UP_DEG, FP.UP_DEG, regs[key_], levels=[0.5], colors=VIVO if key_ == "vivo" else MODEL,
                   linewidths=0.9, zorder=3)
    lim = np.abs(mei).max()
    axes[2].set_facecolor((0.5, 0.5, 0.5))
    axes[2].imshow(mei, cmap="gray", vmin=-lim, vmax=lim, extent=FP.IMG_EXT, interpolation="nearest")
    axes[2].contour(FP.X_DEG, FP.Y_DEG, z["mask"], levels=[0.5], colors=MEIC, linewidths=0.9, zorder=3)
    for key_, col in (("vivo", VIVO), ("model", MODEL)):
        axes[2].contour(FP.UP_DEG, FP.UP_DEG, regs[key_], levels=[0.5], colors=col, linewidths=0.9, zorder=4)
    for ax in axes:
        ax.set_xlim(cx - CROP[0] / 2, cx + CROP[0] / 2), ax.set_ylim(cy + CROP[1] / 2, cy - CROP[1] / 2)
        ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color(INK2), sp.set_linewidth(0.5)
    for ax, txt, col in ((axes[0], f"{row['vivo_d']:.0f}°", VIVO), (axes[1], f"{row['model_d']:.0f}°", MODEL),
                         (axes[2], f"{row['mei']:.0f}°", MEIC)):
        ax.text(0.04, 0.04, txt, transform=ax.transAxes, color=col, fontsize=FS_S, va="bottom", ha="left", zorder=6,
                fontweight="bold")
    if first:
        x0, y0 = cx + CROP[0] / 2 - 13, cy + CROP[1] / 2 - 4
        axes[0].plot([x0, x0 + 10], [y0, y0], color="white", lw=1.2, solid_capstyle="butt", zorder=6)
        axes[0].text(x0 + 5, y0 - 1.5, "10°", color="white", fontsize=FS_S, ha="center", va="bottom", zorder=6)
    num.setdefault("a_examples", []).append(dict(key=key, mrf_vivo=row["vivo_d"], mrf_model=row["model_d"],
                                                 mei=row["mei"], vivo_xy=row["vivo_xy"], rel=row["rel"]))


A_SCH_X, A_SCH_Y = (-13.5, 34.0), (-22.0, 14.0)  # a schematic window (deg)


def pop_schematic(ax, num_c, num):
    """a, right: population medians as concentric circles, styled as f: in vivo MRF (Fu et al.'s
    mice, qualifying maps), in vivo sRF_high (size-tuning mice, peak disk) and MEI; labels with leader lines."""
    med = dict(mrf=num_c["mrf_in_vivo"]["median"], srf=num_c["srf_in_vivo"]["median"], mei=num_c["mei"]["median"])
    for k, col, ls, lw, z in (("mei", MEIC, "-", 1.7, 3), ("mrf", VIVO, "-", 0.9, 4), ("srf", SRF_LIGHT, (0, (1, 1.2)), 1.1, 4)):
        ax.add_patch(Circle((0, 0), med[k] / 2, fill=False, ec=col, ls=ls, lw=lw, zorder=z))
    xl = 16
    for k, ang, yl, lab, col in (("mei", 50, 11, "MEI", MEI_TXT), ("srf", 0, 0, "sRF$_{high}$", SRF),
                                 ("mrf", -45, -11, "MRF", VIVO)):
        r = med[k] / 2
        x0_, y0_ = r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang))
        ax.plot([x0_, xl - 1, xl], [y0_, yl, yl], color=INK2, lw=0.5, ls=(0, (1, 1.2)), zorder=5)
        ax.text(xl + 1, yl, f"{lab} {med[k]:.0f}°", fontsize=FS_S, color=col, ha="left", va="center")
    ax.plot([-5, 5], [-16, -16], color=INK, lw=1.2, solid_capstyle="butt")
    ax.text(0, -17, "10°", fontsize=FS_S, color=INK, ha="center", va="top")
    ax.set_xlim(*A_SCH_X), ax.set_ylim(*A_SCH_Y), ax.set_aspect("equal"), ax.axis("off")
    ax.set_title("Population medians", fontsize=FS_S, color=INK, pad=2)
    num["a_schematic"] = med


def swarm_jitter(v, rng, half=0.44, bw=2.0, floor=0.08):
    """Horizontal jitter whose width follows the local density (histogram, ``bw`` deg bins), violin-like, so stacks of
    equal values (the 10-deg disk steps of sRF_high) spread out in proportion to their count."""
    edges = np.arange(v.min() - bw, v.max() + 2 * bw, bw)
    cnt, _ = np.histogram(v, edges)
    w = cnt[np.clip(np.digitize(v, edges) - 1, 0, len(cnt) - 1)] / cnt.max()
    return rng.uniform(-1, 1, len(v)) * half * (floor + (1 - floor) * w)


def panel_b3_ratio(ax, mei_mrf, srf_mrf, n_fu, n_st, mice_fu, mice_st, mouse_fu=None, mouse_st=None):
    """b3 normalised: every size divided by the same neuron's in vivo MRF (d25), so the MRF is 1 for
    everyone (dashed line). MEI / MRF (Fu et al.'s mice) and sRF_high / MRF (size-tuning mice)
    as two violins (density of log10 ratio, kernel 0.25 SD; quartile bar, median tick, median as text), split by a
    rule, each with its own n and number of mice, because the two come from different mice and recordings (was:
    sRF_high violin with the MEI as a median line + band)."""
    out = dict()
    for x, v, col, key, n in ((0, mei_mrf, MEIC, "mei_over_mrf", n_fu), (1, srf_mrf, SRF, "srf_over_mrf", n_st)):  # MEI first again
        lv = np.log10(v)
        vp = vplot(ax, [lv], positions=[x], widths=0.6, showextrema=False, bw_method=0.25)
        for b in vp["bodies"]:
            b.set_facecolor(col), b.set_edgecolor(col), b.set_linewidth(0.6), b.set_alpha(0.55), b.set_zorder(3)
        q1, md, q3 = np.percentile(lv, [25, 50, 75])
        ax.plot([x, x], [q1, q3], color=INK, lw=2.2, solid_capstyle="butt", zorder=5)
        ax.plot([x - 0.06, x + 0.06], [md, md], color="white", lw=1.4, solid_capstyle="butt", zorder=6)
        # medians in the legend, not in the panel
        out[key] = dict(q1=10 ** q1, median=10 ** md, q3=10 ** q3, n=n)
    ax.axvline(0.5, color=RULE, lw=0.5, zorder=0)  # different mice / recordings on either side
    ax.axhline(0, color=VIVO, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ticks = [0.25, 1, 2, 4]
    ax.set_yticks(np.log10(ticks), ["0.25", "1", "2", "4"])
    ax.set_ylim(np.log10(0.25), np.log10(6))
    ax.set_ylabel("Diameter / MRF")
    ax.yaxis.set_label_coords(-0.17, 0.55)  # next to the narrow 1-4 labels; 0.25 sits below it
    ax.set_xticks([0, 1], ["MEI", "sRF$_{high}$"], fontsize=FS_L)
    ax.get_xticklabels()[0].set_color(MEI_TXT), ax.get_xticklabels()[1].set_color(SRF)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, 1.45)
    tr = ax.get_xaxis_transform()
    for x, n, m in ((0, n_fu, mice_fu), (1, n_st, mice_st)):
        ax.text(x, -0.11, f"n = {n}\n{m} mice", transform=tr, ha="center", va="top", fontsize=FS_S, color=INK2,
                linespacing=1.1)
    out["mice"] = dict(fu=mice_fu, size_tuning=mice_st)
    # do the two means differ? Welch t-test on log10 ratios (the plotted axis), neurons; and the same
    # on per-mouse means (neurons are nested in mice: 8 vs 5 mice). Star above both violins if both p < 0.05.
    from scipy import stats
    la, lb = np.log10(mei_mrf), np.log10(srf_mrf)
    t_n = stats.ttest_ind(la, lb, equal_var=False)
    test = dict(test="Welch t-test on log10(size / MRF)", neurons=dict(t=float(t_n.statistic), p=float(t_n.pvalue),
                mean_mei=float(10 ** la.mean()), mean_srf=float(10 ** lb.mean()), n=[int(len(la)), int(len(lb))]))
    sig = t_n.pvalue < 0.05
    if mouse_fu is not None:
        ma = np.array([la[mouse_fu == m].mean() for m in np.unique(mouse_fu)])
        mb = np.array([lb[mouse_st == m].mean() for m in np.unique(mouse_st)])
        t_m = stats.ttest_ind(ma, mb, equal_var=False)
        test["mice"] = dict(t=float(t_m.statistic), p=float(t_m.pvalue), n=[int(len(ma)), int(len(mb))],
                            mean_mei=float(10 ** ma.mean()), mean_srf=float(10 ** mb.mean()))
        sig = sig and t_m.pvalue < 0.05
    out["test"] = test
    if sig:
        yb = np.log10(5.0)
        ax.plot([0, 0, 1, 1], [yb - 0.04, yb, yb, yb - 0.04], color=INK, lw=0.6, clip_on=False)
        ax.text(0.5, yb - 0.01, "*", ha="center", va="bottom", fontsize=FS_L + 1, color=INK)
    return out


def matisse_example(key, sel5):
    """The b1 neuron: given, or the RF-within-5-deg neuron with an interior peak (not 10 or 70 deg) whose peak / MRF is
    closest to the population median (10-deg set), ties to the higher curve reliability."""
    if key:
        s, u = key.split(":")
        return next((s_, u_, r) for s_, u_, r in sel5 if s_ == s and str(u_) == u)
    cand = [(s, u, r) for s, u, r in sel5 if 11 < r["size"]["peak"] < 69]
    return cand


def panel_b(sel10, sel5, ok, b_key, num, srf_style="violin", axes=None, extra=False,
            map_title="Same neuron, one recording"):
    # extra=True: a second example (no size-tuning peak) on the same a3; draws only its map, curve
    # and its marker in the violin (filled), not the violins or the arrow
    S = RI.invivo_summary()  # data release: the 222 neurons of the selection
    mr10 = np.array([r["mrf"]["d25"] for *_, r in sel10])
    pk10 = np.array([r["size"]["peak"] for *_, r in sel10])
    med_ratio = float(np.median(pk10 / mr10))
    if b_key:
        s, u, r = matisse_example(b_key, sel5)
    else:
        cand = matisse_example(None, sel5)
        # near-median ratio (within 0.1), then the RF centre closest to the aperture centre
        cand = [t for t in cand if abs(t[2]["size"]["peak"] / t[2]["mrf"]["d25"] - med_ratio) < 0.1]
        cand.sort(key=lambda t: t[2]["mrf"]["offset"])
        s, u, r = cand[0]
        num["b_candidates"] = [f"{c[0]}:{c[1]} ratio {c[2]['size']['peak'] / c[2]['mrf']['d25']:.2f} "
                               f"rel {c[2]['size']['curve_rel']:.2f}" for c in cand[:8]]
    A = RI.invivo_arrays()  # data release: dot map and repeat statistics of the 222 neurons (no trial-level responses)
    T_ = RI.invivo_sizes_table()
    k = int(np.where((T_.scan == s) & (T_.unit_id == int(u)))[0][0])
    up, ext = upsampled(A["dotmap_amp"][k], A["dotmap_xs"][k], A["dotmap_ys"][k])
    ax0, ay0 = S["scans"][s]["aperture_deg"]

    if axes is None:
        fig = plt.figure(figsize=(4.2, 1.75))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.9], wspace=0.6, left=0.02, right=0.99, top=0.8, bottom=0.3)
        a1, a2, a3 = (fig.add_subplot(gs[0, j]) for j in range(3))
    else:
        a1, a2, a3 = axes
        fig = a1.figure
    a1.add_patch(Rectangle((ax0 - 100, ay0 - 100), 200, 200, color=FRAME, zorder=0))
    a1.imshow(up, extent=ext, cmap="gray", origin="upper", vmin=0, vmax=up.max(), zorder=1, interpolation="bilinear")
    xx, yy = np.linspace(ext[0], ext[1], up.shape[1]), np.linspace(ext[3], ext[2], up.shape[0])
    a1.contour(xx, yy, (up >= 0.25 * up.max()).astype(float), levels=[0.5], colors=VIVO, linewidths=0.9, zorder=3)
    a1.add_patch(Circle((ax0, ay0), r["size"]["peak"] / 2, fill=False, color=SRF_LIGHT, lw=1.0, zorder=4))
    a1.plot(ax0, ay0, "+", color=SRF_LIGHT, ms=3, mew=0.6, zorder=4)
    half = B_MAP_HALF  # 40 deg: the plateau neuron's 70-deg sRF_high disk fits
    a1.set_xlim(ax0 - half, ax0 + half), a1.set_ylim(ay0 + half, ay0 - half)
    a1.set_aspect("equal"), a1.set_xticks([]), a1.set_yticks([])
    for sp in a1.spines.values():
        sp.set_visible(True), sp.set_color(INK2), sp.set_linewidth(0.5)
    x0, y0 = ax0 + half - 13, ay0 + half - 4
    a1.plot([x0, x0 + 10], [y0, y0], color="white", lw=1.2, solid_capstyle="butt", zorder=6)
    a1.text(x0 + 5, y0 - 1.5, "10°", color="white", fontsize=FS_S, ha="center", va="bottom", zorder=6)
    # extra map: black backing so the sizes read over the 70-deg sRF_high circle (exception to no backing)
    back = dict(bbox=dict(facecolor="black", edgecolor="none", pad=0.6), zorder=7) if extra else {}
    a1.text(0.04, 0.96, f"MRF {r['mrf']['d25']:.0f}°", transform=a1.transAxes, color=VIVO, fontsize=FS_S, va="top",
            fontweight="bold", **back)
    a1.text(0.04, 0.84, f"sRF$_{{high}}$ {r['size']['peak']:.0f}°", transform=a1.transAxes, color=SRF_LIGHT, fontsize=FS_S,
            va="top", fontweight="bold", **back)

    D, c = np.r_[0, r["size"]["D"]], np.r_[0, r["size"]["curve"]]
    # single trials: the k-th repeat at every disk size, preferred direction (the cross-validated
    # choice of the first half), minus the grey mean, on the curve's normalisation; replaces the two halves' curves
    pref = r["size"]["pref"][0]
    nt = int(A["n_trials"][k])
    # error bars = SEM over the 100 repeats (single trials too spiky to draw; the trial SD is 0.3-1.8x
    # the peak and would dwarf the curve)
    sem = A["trial_sem"][k] / c.max()
    a2.errorbar(D[1:], c[1:] / c.max(), yerr=sem, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.2, capthick=0.6,
                zorder=2)
    num["b_trials"] = dict(n_trials=int(nt), pref=float(pref), both_halves_pref=r["size"]["pref"],
                           sem=sem.tolist(), sd=(A["trial_sd"][k] / c.max()).tolist())
    a2.plot(D, c / c.max(), "-o", color=INK, lw=1.1, ms=2.2, zorder=3)  # mean over all repeats (= the cross-validated curve here)
    a2.axhline(0, color=RULE, lw=0.5, zorder=0)
    a2.axvline(r["mrf"]["d25"], color=VIVO, lw=1.0, zorder=2)
    a2.plot([r["size"]["peak"]], [1.12], "v", color=SRF, ms=3.5, zorder=4)
    a2.set_xlim(0, 72), a2.set_xticks([0, 35, 70]), a2.set_ylim(-0.4, 1.2), a2.set_yticks([0, 1])
    a2.set_xlabel("Disk diameter (°)"), a2.set_ylabel("Response (norm.)", labelpad=0)

    # b3: two same-cell pairs on one degree axis
    fu_mrf = np.array([r_["vivo_d"] for r_ in ok])
    fu_mei = np.array([r_["mei"] for r_ in ok])
    r1, r2 = fu_mrf / fu_mei, pk10 / mr10
    num["b"] = dict(example=f"{s}:{u}", ex_mrf=r["mrf"]["d25"], ex_peak=r["size"]["peak"], ex_offset=r["mrf"]["offset"],
                    ex_curve_rel=r["size"]["curve_rel"], n_fu=len(ok), n_matisse=len(sel10),
                    fu_mrf_median=float(np.median(fu_mrf)), fu_mei_median=float(np.median(fu_mei)),
                    mrf_over_mei=float(np.median(r1)), mrf_below_mei=float(np.mean(r1 < 1)),
                    matisse_mrf_median=float(np.median(mr10)), srf_high_median=float(np.median(pk10)),
                    srf_over_mrf=float(np.median(r2)), srf_below_mrf=float(np.mean(r2 < 1)),
                    srf_at_least_2x=float(np.mean(r2 >= 2)), peak_at_10=float(np.mean(pk10 <= 11)))
    if srf_style == "ratio":
        mouse_fu = np.array([r_["scan"].split("-")[0] for r_ in ok])
        mouse_st = np.array([t[0].split("-")[0] for t in sel10])
        if not extra:
            num["b3"] = panel_b3_ratio(a3, fu_mei / fu_mrf, pk10 / mr10, len(ok), len(sel10), len(set(mouse_fu)),
                                       len(set(mouse_st)), mouse_fu, mouse_st)
        # b1 and b2 are one neuron in one recording: say so above the map, and join the map's MRF
        # outline and sRF_high disk to the MRF line and sRF_high marker of the size-tuning curve
        a1.text(0.5, 1.03, map_title, transform=a1.transAxes, ha="center", va="bottom",
                fontsize=FS_S, color=INK2)
        m = (up >= 0.25 * up.max()) & (np.abs(xx[None, :] - ax0) < half) & (np.abs(yy[:, None] - ay0) < half)
        m &= xx[None, :] > ax0 + 2  # right of the sRF_high disk's bottom, so the two connectors do not cross
        iy, ix = np.where(m)
        low = iy == iy[np.argmax(yy[iy])]  # lowest row of the MRF outline in the map (y grows downward)
        links = [((xx[ix[low]].mean(), yy[iy[low]].max()), (r["mrf"]["d25"], 1.2), VIVO)]
        if r["size"]["peak"] / 2 < half:  # the sRF_high disk's bottom is inside the map (not for a 70-deg plateau)
            links.append(((ax0, ay0 + r["size"]["peak"] / 2), (r["size"]["peak"], 1.17), SRF_LIGHT))
        for (xa, ya), (xb, yb), col in links:
            fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), coordsA=a1.transData, coordsB=a2.transData, color=col,
                                           lw=0.7, ls=(0, (2, 1.5)), zorder=8, clip_on=False))
        # where the example neuron sits in the sRF_high violin: marker at its sRF_high / MRF, arrow
        # from the map
        ly = np.log10(r["size"]["peak"] / r["mrf"]["d25"])
        a3.plot([1], [ly], "o", ms=3.6, mfc=INK if extra else "white", mec=INK, mew=0.7, zorder=9, clip_on=False)
        num["b"]["ex_ratio"] = float(10 ** ly)
        # which neuron is which dot: "Neuron 2" beside its filled dot, "Neuron 1" at the arrow
        if B_PLATEAU:
            a3.text(1.12, ly, "Neuron 2" if extra else "", ha="left", va="center", fontsize=FS_S, color=INK2, zorder=9)
        if extra:
            return fig
        if B_PLATEAU:
            # along the arrow: at the chord's midpoint, tilted to its angle, just above it
            pA = a1.transAxes.transform((0.0, 0.3))
            pB = a3.transData.transform((1.0, ly))
            ang = np.degrees(np.arctan2(pA[1] - pB[1], pA[0] - pB[0]))
            d = pA - pB
            nrm = np.array([-d[1], d[0]]) / np.hypot(*d)
            nrm *= np.sign(nrm[1])  # the side above the chord, where arc3 rad 0.15 bulges
            pm = pB + 0.62 * d + nrm * (0.075 * np.hypot(*d) + 1.5 / 72 * fig.dpi)  # toward the map, over the arc
            mid = a1.transAxes.inverted().transform(pm)
            fig.text(mid[0], mid[1], "Neuron 1", transform=a1.transAxes, ha="center", va="bottom", rotation=ang,
                     rotation_mode="anchor", fontsize=FS_S, color=INK2, zorder=9)
        fig.add_artist(ConnectionPatch((0.0, 0.3), (1.0, ly), "axes fraction", "data", axesA=a1, axesB=a3,
                                       arrowstyle="-|>,head_length=0.35,head_width=0.18", color=INK2, lw=0.8,
                                       shrinkA=2, shrinkB=4, mutation_scale=10, zorder=10,
                                       connectionstyle="arc3,rad=0.15"))
        num["b"]["ex_ratio"] = float(10 ** ly)
        return fig
    cols = [(fu_mrf, VIVO), (fu_mei, MEIC), (mr10, VIVO), (pk10, SRF)]
    pos = [0, 1.05, 2.8, 3.85]
    rng = np.random.default_rng(0)
    jit = [swarm_jitter(v, rng) for v, _ in cols]
    # sRF_high takes 10-deg disk steps; spread it: violins of every column behind the points, or the
    # sRF_high points jittered +-2 deg vertically (display only; the box and the ratios use the measured values)
    yplot = [v.copy() for v, _ in cols]
    if srf_style == "jitter":
        yplot[3] = yplot[3] + rng.uniform(-2.0, 2.0, len(yplot[3]))
    if srf_style == "violin":
        for (v, col), p in zip(cols, pos):
            vp = vplot(a3, [v], positions=[p], widths=0.9, showextrema=False, bw_method=0.25)
            for b in vp["bodies"]:
                b.set_facecolor(col), b.set_edgecolor("none"), b.set_alpha(0.3), b.set_zorder(1.5)
    for (i, j) in ((0, 1), (2, 3)):
        for a, b, ja, jb in zip(yplot[i], yplot[j], jit[i], jit[j]):
            a3.plot([pos[i] + ja, pos[j] + jb], [a, b], color=INK2, lw=0.15, alpha=0.18, zorder=1, rasterized=True)
    if srf_style == "violins":
        # violins instead of boxes: smooth density (kernel 0.25 x SD; sRF_high about 4.5 deg, smoothing its 10-deg
        # steps, as the earlier violin variant), median (white tick) and quartiles (black bar) inside, no points; faint pair lines behind
        for (v, col), p in zip(cols, pos):
            vp = vplot(a3, [v], positions=[p], widths=0.8, showextrema=False, bw_method=0.25)  # kernel 0.25 SD of each column
            for b in vp["bodies"]:
                b.set_facecolor(col), b.set_edgecolor(col), b.set_linewidth(0.6), b.set_alpha(0.55), b.set_zorder(3)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            a3.plot([p, p], [q1, q3], color=INK, lw=2.2, solid_capstyle="butt", zorder=5)
            a3.plot([p - 0.07, p + 0.07], [md, md], color="white", lw=1.4, solid_capstyle="butt", zorder=6)
    else:
        for p, jx, yv, (v, col) in zip(pos, jit, yplot, cols):
            a3.scatter(p + jx, yv, s=1.8, color=col, alpha=0.6, lw=0, zorder=4, rasterized=True)
        for (v, col), p in zip(cols, pos):
            a3.boxplot([v], positions=[p], widths=0.2, showfliers=False, whis=(10, 90), patch_artist=True,
                       boxprops=dict(facecolor=(1, 1, 1, 0.75), edgecolor=INK, lw=0.8), medianprops=dict(color=INK, lw=1.4),
                       whiskerprops=dict(color=INK, lw=0.7), capprops=dict(color=INK, lw=0.7), zorder=5)
    a3.set_xticks(pos, ["MRF", "MEI", "MRF", "sRF$_{high}$"], fontsize=FS_L)
    for t, col in zip(a3.get_xticklabels(), [VIVO, MEI_TXT, VIVO, SRF]):
        t.set_color(col)
    a3.set_ylim(0, 72), a3.set_yticks([0, 35, 70]), a3.set_ylabel("Diameter (°)", labelpad=0)
    a3.set_xlim(-0.5, 4.35)
    tr = a3.get_xaxis_transform()
    a3.text(0.525, -0.2, f"Fu et al. mice\nn = {len(ok)}", transform=tr, ha="center", va="top", fontsize=FS_S, color=INK2)
    a3.text(3.325, -0.2, f"Size-tuning mice\nn = {len(sel10)}", transform=tr, ha="center", va="top", fontsize=FS_S, color=INK2)
    a3.text(0.525, 1.04, f"MRF / MEI {np.median(r1):.2f}\n< 1 in {np.mean(r1 < 1) * 100:.0f}%", transform=tr, ha="center",
            va="bottom", fontsize=FS_S, color=INK)
    a3.text(3.325, 1.04, f"sRF$_{{high}}$ / MRF {np.median(r2):.2f}\n< 1 in {np.mean(r2 < 1) * 100:.0f}%", transform=tr,
            ha="center", va="bottom", fontsize=FS_S, color=INK)
    return fig


D_TILE, D_GAP, D_PAIR = 0.62, 0.05, 0.05  # panel d: tile size and gaps (in)


E_SI_MIN = 0.05  # e: peak = SI >= 0.05
D_MAP = 0.72  # d image tiles (in): larger than the curve rows, down to the curves' x label


def d_row(fig, ax_in, y_row, key, prof, first, last, num, y_map=None, curve_box=None, tile_boxes=None, cb_box=None):
    # curve_box (x, y, w, h), tile_boxes {name: (x, y, size)}, cb_box (x, y, w, h): free placement
    """Panel d, one neuron (from reply_figure3.example_row), axes placed in inches (``ax_in``), tiles
    close together: size tuning (paper model; 100% dashed, MEI contrast solid; sRF_high open / sRF_low filled triangle
    in their purples; in vivo MRF and MEI as vertical lines); the MEI with the in vivo MRF outline and the MEI mask;
    the preferred grating at sRF_high and sRF_low; MEI + facilitatory surround, whole and blanked (surround gray inside
    sRF_low, MEI kept: centre + s (1 - disk), as distance_profile.py), the same for the suppressive surround; MEI mask
    outline and the sRF_high (dashed) / sRF_low (solid) circles on the composites. Sizes inside the tiles in their
    colours (no backing); the seed sibling's change under each composite."""
    from fu2026_letter_reply.mouse import GEOMETRY as G
    from fu2026_letter_reply.common import stimuli
    s, u = key.split(":")
    e = FP.example_data(key)
    p = prof[(s, u)]
    hi, lo, radii = e["hi"], e["lo"], e["radii"]
    ax = ax_in(*curve_box) if curve_box else ax_in(0.34, y_row + 0.04, 0.86, D_TILE - 0.04)
    D = 2 * radii
    inside = radii <= G.max_disk_radius_deg + 1e-9
    ax.axvline(e["mei_d"], color=MEIC, lw=1.1, zorder=1)
    ax.axvline(e["vivo_d"], color=VIVO, lw=1.1, zorder=1)
    right = []
    for c, ls, field, col, face in (("100", (0, (3, 2)), hi, SRF, "white"), ("mei", "-", lo, SRF_LOW, SRF_LOW)):
        y = e["curve"][c]
        yn = (y - y[0]) / (y[inside].max() - y[0])
        ax.plot(D[inside], yn[inside], color=INK, lw=1.0, ls=ls, zorder=2)
        right += list(yn[inside][D[inside] >= 45])
        # summation fields as vertical lines like the MRF / MEI: sRF_high dotted,
        # sRF_low solid, as the circles on the tiles
        ax.axvline(field, color=SRF_LIGHT, lw=1.2,  # both fields in the tiles' light violet
                   ls=(0, (1, 1.2)) if c == "100" else "-", zorder=1.5)
    ax.set_xlim(0, 2 * G.max_disk_radius_deg), ax.set_ylim(-0.03, 1.2)
    ax.set_yticks([0, 1]), ax.set_xticks([0, 35, 70])
    ax.set_ylabel("Response", labelpad=0, fontsize=FS_L)  # no "(norm.)"
    ax.set_xlabel("Grating diameter (°)" if last else "", labelpad=1)
    if not last:
        ax.set_xticklabels([])
    ysi = max((0.8, 0.55, 0.3), key=lambda q: min(abs(q * 1.23 - 0.03 - t) for t in right))
    si_col = INK2  # grey
    ax.text(0.98, ysi, f"SI {p['si']:.2f}", transform=ax.transAxes, fontsize=FS_L, color=si_col, ha="right", va="center",
            fontweight="bold")
    Dp = e["display"]
    to_px = lambda x: (x - Dp["pixel_min"]) / (Dp["pixel_max"] - Dp["pixel_min"]) * 255  # noqa: E731
    bg = to_px(Dp["gray"])
    cx, cy = (e["rf"]["x"] + 0.5 - G.width / 2) * FP.DPP, (e["rf"]["y"] + 0.5 - G.height / 2) * FP.DPP
    half = D_CROP / 2
    x0, y0 = G.px_to_deg(e["rf"]["x"], e["rf"]["y"], px_origin=0.5)
    keep = 1 - stimuli.disk(G, x0, y0, lo / 2)  # surround gray inside sRF_low (as distance_profile.py)
    for name in ("facilitatory", "suppressive"):
        e[name + "_blanked"] = e["mei"] + (e[name] - e["mei"]) * keep
    full, bey = float(p["sibling"][0]), float(p["sibling"][FP.R1])
    sp = np.asarray(FP.example(key)["sup_kept_sibling"], float)
    sfull, sbey = float(sp[0]), float(sp[FP.R1])
    # no blanked tiles; first neuron = gratings at sRF_high / sRF_low, MEI, MEI + fac., MEI + supp.;
    # neurons 2 and 3 only the two composites, next to their curves (the space to the right left open for now).
    # Summation fields outlined on every tile: sRF_high dotted, sRF_low solid (violet); no sizes on the MEI tile.
    tiles = [("facilitatory", "MEI & fac.", f"{full:+.0f}%", 2),  # no "surround"
             ("suppressive", "MEI & supp.", f"{sfull:+.0f}%", 3)]
    if first:
        # one tile per group: the two gratings span the same columns as the composites of rows 2-3
        tiles = [("grating_100", "sRF$_{high}$", None, 0), ("grating_mei", "sRF$_{low}$", None, 1),  # no "Grating at"
                 ("mei", "MEI", None, 1.5)] + tiles
    HI_LS = (0, (1, 1.2))  # dotted sRF_high outline
    lab = lambda a, y, t, c: a.text(0.05, y, t, transform=a.transAxes, color=c, fontsize=FS_S,  # noqa: E731
                                    fontweight="bold", va="bottom", ha="left", zorder=7)
    x = 1.50
    prev = tiles[0][3]
    for name, title, note, grp in tiles:
        if grp != prev:
            x += D_PAIR
            prev = grp
        if tile_boxes is not None:
            if name not in tile_boxes:
                continue
            a = ax_in(tile_boxes[name][0], tile_boxes[name][1], tile_boxes[name][2], tile_boxes[name][2])
        else:
            a = ax_in(x, y_row if y_map is None else y_map, D_MAP, D_MAP)
        x += D_MAP + D_GAP
        a.imshow(to_px(e[name]), cmap="gray", vmin=bg - SPAN / 2, vmax=bg + SPAN / 2, extent=FP.IMG_EXT,
                 interpolation="nearest")
        if name != "grating_100" and name != "grating_mei":  # Fu et al.'s MEI mask (0.5 level)
            a.contour(FP.X_DEG, FP.Y_DEG, e["mei_mask"], levels=[0.5], colors=MEIC, linewidths=0.8, zorder=3)
        if name == "mei":  # MEI mask and size only (no MRF / summation-field overlay)
            lab(a, 0.03, f"{e['mei_d']:.0f}°", MEIC)  # degrees only
        elif name == "grating_100":
            lab(a, 0.03, f"{hi:.0f}°", SRF_LIGHT)
            a.add_patch(Circle((cx, cy), hi / 2, fill=False, ec=SRF_LIGHT, lw=0.9, ls=HI_LS, zorder=5))
        elif name == "grating_mei":
            lab(a, 0.03, f"{lo:.0f}°", SRF_LIGHT)  # all summation fields light violet on the images
            a.add_patch(Circle((cx, cy), lo / 2, fill=False, ec=SRF_LIGHT, lw=0.9, zorder=5))
        else:  # composites
            a.add_patch(Circle((cx, cy), lo / 2, fill=False, ec=SRF_LIGHT, lw=0.9, zorder=5))
            a.add_patch(Circle((cx, cy), hi / 2, fill=False, ec=SRF_LIGHT, lw=0.9, ls=HI_LS, zorder=5))
        a.set_xlim(cx - half, cx + half), a.set_ylim(cy + half, cy - half)
        a.set_xticks([]), a.set_yticks([])
        for sp_ in a.spines.values():
            sp_.set_visible(True), sp_.set_color(INK2), sp_.set_linewidth(0.5)
        if first:
            a.set_title(title, fontsize=FS_S, color=INK, loc="center", pad=2)  # centred as in a
        else:  # rows 2-3 sit under row 1's gratings: one-line titles of their own
            a.set_title(title.split("\n")[0], fontsize=FS_S, color=INK, loc="center", pad=1.5)
        if note:  # modulation inside the tile, bottom left, small
            a.text(0.05, 0.03, note, transform=a.transAxes, color="white", fontsize=FS_S, fontweight="bold",
                   va="bottom", ha="left", zorder=7)
        if name == "grating_100":  # scale bar on the left-most tile, further from the corner
            xb, yb = cx + half - 12.5, cy - half + 3.5  # further into the corner, away from the grating
            a.plot([xb, xb + 10], [yb, yb], color="white", lw=1.2, solid_capstyle="butt")
            a.text(xb + 5, yb + 1.2, "10°", color="white", fontsize=FS_S, ha="center", va="top")
    if first:  # grey scale of the tiles in 8-bit screen values: grey +- SPAN / 2
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        cb_ax = ax_in(*cb_box) if cb_box else ax_in(x - D_GAP + 0.03, y_row if y_map is None else y_map, 0.04, D_MAP)
        cb = fig.colorbar(ScalarMappable(Normalize(bg - SPAN / 2, bg + SPAN / 2), "gray"), cax=cb_ax)
        cb.set_ticks([round(bg - SPAN / 2), round(bg), round(bg + SPAN / 2)])
        cb.set_ticklabels([str(round(bg - SPAN / 2)), "", str(round(bg + SPAN / 2))])
        cb.ax.tick_params(labelsize=FS_S, length=1.5, pad=1)
        cb.outline.set_linewidth(0.4)
        cb_ax.text(3.2, 0.5, "8-bit", transform=cb_ax.transAxes, rotation=90, fontsize=FS_S, color=INK, ha="left",
                   va="center")  # in place of the middle tick label
        num["d_greyscale_8bit"] = dict(black=bg - SPAN / 2, grey=bg, white=bg + SPAN / 2)
    num.setdefault("d_examples", []).append(dict(key=key, si=p["si"], srf_low=lo, srf_high=hi, mei=e["mei_d"],
                                                 mrf_vivo=e["vivo_d"], whole=full, beyond=bey, sup_whole=sfull,
                                                 sup_beyond=sbey))


def reopt_example(axes, key, first=False, transpose=False):
    """h example: facilitatory and suppressive surround, Fu et al.'s original and re-optimised outside
    sRF_low (grey disk, violet outline), from reopt_outside_srf_<scan>.npz (centre, fac orig / blanked / reopt, sup orig /
    blanked / reopt); MEI mask gold; 50-deg crop on the MEI; changes = seed sibling (evaluator model), as the bars."""
    s_, u = key.split(":")
    ex = FP.example(key)
    im, disk = ex["reopt_images"], ex["reopt_disk"]
    e = {k: ex[f"reopt_{k}_pct"] for k in ("fac_original", "fac_reopt", "sup_original", "sup_reopt")}
    mask = FP.images(key)["mask"]
    ys, xs = np.nonzero(mask > 0.5)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    h = tile_half_px(axes[0])  # d's scale
    cy, cx = np.clip(cy, h - 0.5, im.shape[1] - 0.5 - h), np.clip(cx, h - 0.5, im.shape[2] - 0.5 - h)
    v = np.abs(im).max()
    conds = ((1, "Original", e["fac_original"], False), (3, "Re-opt.", e["fac_reopt"], True),
             (4, "Original", e["sup_original"], False), (6, "Re-opt.", e["sup_reopt"], True))
    for a, (j, lab, pct, dk) in zip(axes, conds):
        a.imshow(im[j], cmap="gray", vmin=-v, vmax=v, interpolation="nearest")
        a.contour(mask, levels=[0.5], colors=MEIC, linewidths=0.7)
        if dk:
            a.contour(disk, levels=[0.5], colors=SRF_LIGHT, linewidths=0.8)
        a.set_xlim(cx - h, cx + h), a.set_ylim(cy + h, cy - h)
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True), sp.set_color(INK2), sp.set_linewidth(0.5)
        if j in (1, 3) and not transpose:  # column titles on the top row only (2 x 2 layout)
            a.set_title(lab, fontsize=FS_S, color=INK, pad=2)
        a.text(0.05, 0.03, f"{pct:+.0f}%", transform=a.transAxes, color="white", fontsize=FS_S, fontweight="bold",
               va="bottom", ha="left", zorder=7)  # % inside, as in d
    if transpose:  # columns fac. / supp., rows Fu et al. / re-opt.
        for a, t_ in ((axes[0], "MEI & fac."), (axes[2], "MEI & supp.")):
            a.set_title(t_, fontsize=FS_S, color=INK, pad=2)
        for a, t_ in ((axes[0], "Fu et al."), (axes[1], "Re-opt.")):
            a.set_ylabel(t_, fontsize=FS_S, color=INK, labelpad=2)
    else:
        for a, t_ in ((axes[0], "MEI & fac."), (axes[2], "MEI & supp.")):  # row labels
            a.set_ylabel(t_, fontsize=FS_S, color=INK, labelpad=2)
    return dict(key=key, **{k: float(e[k]) for k in ("fac_original", "fac_reopt", "sup_original", "sup_reopt")})


def panel_e_two(ax, num, only_hi=False, si_min=E_SI_MIN):
    """e: the sizes of every model neuron for two SI groups, SI < 0.05 (left half) and SI >= 0.1 (right
    half), as split violins (kernel 0.25 SD as elsewhere); quartile bar and median tick per half. Columns MRF (model),
    MEI, sRF_high, sRF_low, MEI + supp., MEI + fac. Replaces the pooled violins + five SI-group median lines."""
    from scipy.stats import gaussian_kde
    rows = FP.load_sizes()
    si = np.array([r["si"] if r["si"] is not None else np.nan for r in rows], float)
    groups = ((si < 0.05, SI_LO_C, -1, "SI < 0.05"), (si >= E_SI_MIN, SI_HI_C, 1, f"SI ≥ {E_SI_MIN:g}"))
    if only_hi:  # SI >= 0.1 only, whole violins
        groups = ((si >= si_min, E_GREY, 0, f"SI ≥ {si_min:g}"),)  # ">=" for any threshold
    keys = (("model_d", "MRF", MODEL), ("mei", "MEI", MEI_TXT), ("hi", "sRF$_{high}$", SRF), ("lo", "sRF$_{low}$", SRF_LOW),
            ("sup", "MEI &\nsupp.", INK2), ("fac", "MEI &\nfac.", INK))
    out = num.setdefault("e", {})
    for i, (k, lab, _) in enumerate(keys):
        allv = np.array([r[k] if r[k] is not None else np.nan for r in rows], float)
        for m, col, side, glab in groups:
            v = allv[m & np.isfinite(allv)]
            kde = gaussian_kde(v, bw_method=0.25)
            yy = np.linspace(*np.percentile(v, VIOL_PCT), 200)  # 2nd-98th percentile
            dd = kde(yy)
            dd = 0.30 * dd / dd.max()  # slim violins
            if side == 0:
                ax.fill_betweenx(yy, i - dd, i + dd, facecolor=col, edgecolor=col, alpha=0.75, lw=0.6, zorder=3)
            else:
                ax.fill_betweenx(yy, i, i + side * dd, facecolor=col, edgecolor=col, alpha=0.75, lw=0.6, zorder=3)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            xq = i + side * 0.07
            ax.plot([xq, xq], [q1, q3], color=INK, lw=1.8, solid_capstyle="butt", zorder=5)
            ax.plot([xq - 0.05, xq + 0.05], [md, md], color="white", lw=1.2, solid_capstyle="butt", zorder=6)
            out.setdefault(lab.replace("\n", " "), {})[glab] = dict(n=int(len(v)), q1=float(q1), median=float(md), q3=float(q3))
    if only_hi:  # MEI median as a horizontal line across the columns
        mm = num["e"]["MEI"][groups[0][3]]["median"]
        ax.axhline(mm, color=MEIC, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(range(len(keys)), [c[1] for c in keys], fontsize=FS_L)
    for t, c in zip(ax.get_xticklabels(), keys):
        t.set_color(c[2])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(keys) - 0.4), ax.set_ylim(0, 80), ax.set_yticks([0, 35, 70])  # above 70: legend
    ax.spines["left"].set_bounds(0, 70)
    ax.set_ylabel("Diameter (°)", labelpad=0)
    from matplotlib.patches import Patch
    ax.legend([Patch(facecolor=g[1], edgecolor=g[1], alpha=0.75) for g in groups],
              [f"{g[3]} (n = {int(g[0].sum())})" for g in groups], fontsize=FS_S, frameon=False, loc="upper left",
              ncol=2, handlelength=1.0, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
    out["groups_n"] = {g[3]: int(g[0].sum()) for g in groups}


SCH_YBOT = -33  # schematic axes: y from SCH_YBOT to 23 deg (bracket and its label below the disk)


SCH_X = (-29.0, 50.0)  # schematic x range (deg): disk plus side brackets and their labels
SCH_Y = (-24.0, 24.0)


def size_schematic(ax, num, group, legend=False, reopt=False):
    """Median sizes of one SI group as concentric circles, after the Letter's Fig. S1a: facilitatory
    surround extent (MEI + fac.) as a black outline, in vivo MRF (qualifying maps), MEI, sRF_high (dotted) and sRF_low
    (solid). Side brackets on the upper half: right, centre -> sRF_low edge ("sRF_low") and sRF_low edge -> surround
    edge ("facilitation"); left, centre -> MEI edge ("MEI"); dotted guides from the circle tops."""
    rows = FP.load_sizes()
    si = np.array([r["si"] if r["si"] is not None else np.nan for r in rows], float)
    m = si >= E_SI_MIN if group == "hi" else si < E_SI_MIN  # one threshold
    sel = [r for r, k in zip(rows, m) if k]
    med = {k: float(np.median([r[k] for r in sel if r.get(k) is not None])) for k in ("mei", "hi", "lo", "sup", "fac")}
    # reliable maps only (reliability > 0.5), the criterion of panels a-c and of the Methods (n = 531)
    vivo = [r["vivo_d"] for r in sel if r.get("ok") and r["rel"] > 0.5]
    med["vivo_d"], med["vivo_n"] = float(np.median(vivo)), len(vivo)
    rf, rl, rm = med["fac"] / 2, med["lo"] / 2, med["mei"] / 2
    ax.add_patch(Circle((0, 0), rf, fill=False, ec=INK, lw=1.0, zorder=2))
    for k, col, ls, lw, z in (("mei", MEIC, "-", 1.7, 3), ("vivo_d", VIVO, "-", 0.9, 4),
                              ("hi", SRF_LIGHT, (0, (1, 1.2)), 1.0, 4), ("lo", SRF_LIGHT, "-", 0.9, 4)):
        r_draw = med[k] / 2
        if k == "mei" and abs(r_draw - rl) < 1.5:  # MEI ~ sRF_low (with peak): drawn 0.75 deg inside so it shows
            r_draw = rl - 0.75  # (visibility only, the bracket keeps the median)
        ax.add_patch(Circle((0, 0), r_draw, fill=False, ec=col, ls=ls, lw=lw, zorder=z))

    # one full-diameter bracket per size, nested to the right: MEI, sRF_low, facilitatory
    # surround; vertical labels beside each; dotted guides from the circle tops and bottoms
    for j, (r_, lab, col) in enumerate(((rm, "MEI", MEI_TXT), (rl, "sRF$_{low}$", SRF),
                                        (rf, "Facilitatory surround", INK))):
        x = rf + 3 + 7.5 * j
        for y_ in (r_, -r_):
            ax.plot([0, x], [y_, y_], color=INK2, lw=0.5, ls=(0, (1, 1.2)), zorder=1)
        ax.plot([x - 1, x, x, x - 1], [-r_, -r_, r_, r_], color=INK, lw=0.8, solid_capstyle="butt", clip_on=False)
        ax.text(x + 1.2, 0, lab, fontsize=FS_S, color=col, rotation=90, ha="left", va="center", clip_on=False)
    ax.set_xlim(*SCH_X), ax.set_ylim(*SCH_Y), ax.set_aspect("equal"), ax.axis("off")
    n = int(len(sel))
    ax.set_title("Comparison of MRF, MEI, sRF and\nsurround sizes of in silico neurons" if reopt else
                 "Neurons with\nsize-tuning peak" if group == "hi" else "Neurons without\nsize-tuning peak",
                 fontsize=FS_S, color=INK, pad=1)  # descriptive, no SI / n (SI groups in the legend text)
    if reopt:  # guides down from the sRF_low edges to an sRF_low bracket below the disk,
        # arrows outward from its ends (the region re-optimized)
        yb = -rf - 4.5  # bracket and its label
        ya = yb - 6.5
        for x in (-rl, rl):
            ax.plot([x, x], [0, yb], color=INK2, lw=0.5, ls=(0, (1, 1.2)), zorder=1, clip_on=False)
        ax.plot([-rl, -rl, rl, rl], [yb + 1, yb, yb, yb + 1], color=INK, lw=0.8, solid_capstyle="butt", clip_on=False)
        ax.text(0, yb - 0.6, "sRF$_{low}$", fontsize=FS_S, color=SRF, ha="center", va="top", clip_on=False)
        num.setdefault("schematic", {})[group] = dict(n=int(len(sel)), **med)
        return
    if group == "hi":  # 10-deg scale bar, bottom left of the top schematic
        ax.plot([-29, -19], [-23, -23], color=INK, lw=1.2, solid_capstyle="butt", clip_on=False)
        ax.text(-24, -22, "10°", fontsize=FS_S, color=INK, ha="center", va="bottom")
    if group == "hi":  # MRF / sRF_high key under the scale bar, one below the other
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], color=VIVO, lw=1.0), Line2D([], [], color=SRF_LIGHT, ls=(0, (1, 1.2)), lw=1.0)]
        ax.legend(hs, ["MRF", "sRF$_{high}$"], fontsize=FS_S, frameon=False, ncol=1, loc="upper left",
                  bbox_to_anchor=(-38, -24.5), bbox_transform=ax.transData,  # left, clear of the bottom title handlelength=1.4, handletextpad=0.4,
                  borderaxespad=0, borderpad=0, labelspacing=0.2)
    if False:  # the two circles without a bracket
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], color=VIVO, lw=1.0), Line2D([], [], color=SRF_LIGHT, ls=(0, (1, 1.2)), lw=1.0)]
        ax.legend(hs, ["MRF", "sRF$_{high}$"], fontsize=FS_S, frameon=False, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.45, 0.0), handlelength=1.4, handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
    num.setdefault("schematic", {})[group] = dict(n=n, **med)


M_H = 2.35  # height of the last row (in)
M_EXAMPLES = ["n122", "n089"]  # two neurons
M_TILE, M_CROP = 0.76, 1.6  # tile (in), window (deg); larger
J_TAG = "_n646"  # j: simulated neuron 646, patches least ring-like; "_n729" / "" = neurons 729 / 913


M_OUTPAINT = {"n122": [1, 11], "n089": [16, 1]}  # i: which of Fu et al.'s 120 outpaintings per neuron (0-based; pick
# from results/figs/reply_figure/final/panel_i_outpaint_sheet.png, final_figure_i_sheet.py)


I_X0 = 0.003  # re-optimised block (label x, in): left of the row and lettered h (switch h and i,
# the text cites the re-optimised surrounds first)
GX = 3.6  # grating-control block offset (in): right of the row, lettered i


def j_examples(axes, num):
    """j examples: one SI >= 0.1 neuron (final_figure_j_examples.py cache), 2 x 2 in reading order:
    MEI & fac. re-optimised outside sRF_low, MEI + one natural surround and MEI + one outpainted surround (the most
    similar to MEI & fac., as analysed: facilitatory region outside sRF_low, contrast matched), MEI & supp.
    re-optimised; one grey scale; MEI mask gold, sRF_low violet; window over the full surround (fac. region and the
    supp. composite's 95%-energy region + 2 px); re-opt. changes (seed sibling) inside the tiles."""
    from fu2026_letter_reply.common.energy import energy_region
    from fu2026_letter_reply.release_examples import natural_example
    z, info = natural_example()
    mask, disk = z["mask"], z["disk"]
    reg = (z["outpaint_region"] > 0.1) | energy_region(z["sup"], gray=0.0) | (mask > 0.5)
    ys, xs = np.nonzero(reg)
    h = min(max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + 2, mask.shape[0] / 2)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    cy, cx = np.clip(cy, h - 0.5, mask.shape[0] - 0.5 - h), np.clip(cx, h - 0.5, mask.shape[1] - 0.5 - h)
    v = max(np.abs(z["fac"]).max(), np.abs(z["sup"]).max())
    # two natural surrounds of strongly driving centres: the neuron's 2 most facilitating of its top 20, i.e. its best
    # 10% (final_figure_j_examples.py --pick mod --n-show 2), modulation inside
    nm = [q["mod"] for q in info["natural_all"]]
    conds = ((z["fac"], "MEI & fac.", f"{info['fac_reopt']:+.0f}%"), (z["natural"][0], "MEI & natural", f"{nm[0]:+.0f}%"),
             (z["natural"][1], "MEI & natural", f"{nm[1]:+.0f}%"), (z["sup"], "MEI & supp.", f"{info['sup_reopt']:+.0f}%"))
    if len(axes) == 3:  # column as in Fu et al.'s Fig. 3: fac., one natural, supp.
        conds = (conds[0], conds[1], conds[3])
    for a, (im, t_, pct) in zip(axes, conds):
        a.imshow(im, cmap="gray", vmin=-v, vmax=v, interpolation="nearest")
        a.contour(mask, levels=[0.5], colors=MEIC, linewidths=0.7)
        a.contour(disk, levels=[0.5], colors=SRF_LIGHT, linewidths=0.8)
        a.set_xlim(cx - h, cx + h), a.set_ylim(cy + h, cy - h)
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True), sp.set_color(INK2), sp.set_linewidth(0.5)
        a.set_title(t_, fontsize=FS_S, color=INK, pad=2)
        if pct:
            a.text(0.05, 0.03, pct, transform=a.transAxes, color="white", fontsize=FS_S, fontweight="bold",
                   va="bottom", ha="left", zorder=7)
    to_8bit(axes, info["key"].split(":")[0])
    num["j_examples"] = info


K_MACAQUE = ["n003", "n185", "n089"]  # the three neurons of panel j


def pct0(v):
    """+5% / -7% / 0% (no sign on a rounded zero)."""
    return "0%" if round(v) == 0 else f"{v:+.0f}%"


def panel_k(fig, axd, x0, ym, num, tk=0.82, letter="k", letter_x=None):
    """k: two macaque neurons (Fu et al.'s Fig. 4 model, shipped twin), one per row. Left, the MEI with
    the neuron's own facilitatory surround; right, the same MEI with the facilitatory surround optimized for a Gabor
    fitted to the MEI (scripts/macaque/k_gabor_comparison.py --twin: a linear-nonlinear neuron as the Letter's Model A,
    Fu et al.'s surround optimization around the same center). Percentages: the model neuron's response change. MEI mask
    gold, sRF_low solid / sRF_high dashed light violet; window on the RF at d's scale bar length (0.25 deg = d's
    10 deg), 0.25-deg bar. Was 2 x 2 neurons, MEI & fac. only."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "macaque"))
    from fu2026_letter_reply.macaque import GEOMETRY as MG
    from fu2026_letter_reply import release_macaque as RM  # the release only (tables/macaque_*.csv, arrays/macaque_*.h5)
    N = RM.neurons().set_index("unit")
    # right column = Model A itself: the Gabor fitted to the MEI, inside the MEI mask, with the surround
    # optimized for that Gabor neuron (k_gabor_comparison.py --centre gabor --tag _gaborcentre); % = Model A's own
    # facilitation. Was the MEI with the Gabor neuron's surround, scored on the macaque model.
    gn = RM.gabor("gaborcentre")
    # the macaque neuron's response to the MEI with Model A's surround (same centre as the left column; MEI-centre run)
    gm = RM.gabor("default")
    gk, gky, top_k = 0.2, 0.12, ym - 0.38  # gaps x / y (in)
    # window so that the 0.25-deg bar is as long on paper as d's 10-deg bar
    k_crop = 0.25 * tk / (10 * D_MAP_IN / D_CROP)
    h = k_crop / 2 / FP.MACAQUE_DPP
    num["k_crop_deg"] = float(k_crop)
    num["k"] = {}
    for r_, u in enumerate(K_MACAQUE):
        a = {k: RM.image(k_, u) for k, k_ in (("mei", "mei"), ("mask", "mask"), ("facilitatory", "fac_surround"))}
        n_ = N.loc[u]
        p = dict(fac_whole=n_.fu_fac_whole_pct, si=n_.si_100, lo=n_.srf_low_deg, hi=n_.srf_high_deg)
        e = gn[u]
        xd, yd = MG.px_to_deg(n_.rf_x_px, n_.rf_y_px, px_origin=FP.MACAQUE_PX0)
        cx, cy = FP.macaque_to_img(xd, yd)
        gab = RM.gabor_image("gabor_facilitatory", u, run="gaborcentre")
        span = max(np.abs(a["mei"] * a["mask"]).max(), np.abs(a["facilitatory"]).max(), np.abs(gab).max())
        for c_, (img, mod) in enumerate(((a["facilitatory"], p["fac_whole"]),
                                         (gab, e["gabor_response_fac_own_pct"]))):
            ax = axd(x0 + 0.2 + c_ * (tk + gk), top_k - (r_ + 1) * tk - r_ * gky, tk, tk)
            ax.imshow(img, cmap="gray", vmin=-span, vmax=span, interpolation="nearest")
            ax.contour(a["mask"], levels=[0.5], colors=MEIC, linewidths=0.7)
            if c_ == 0:  # the macaque neuron's sRF_low / sRF_high; not Model A's
                ax.add_patch(Circle((cx, cy), p["lo"] / 2 / FP.MACAQUE_DPP, fill=False, ec=SRF_LIGHT, lw=0.9))
                ax.add_patch(Circle((cx, cy), p["hi"] / 2 / FP.MACAQUE_DPP, fill=False, ec=SRF_LIGHT, lw=0.8, ls=(0, (3, 2))))
            ax.set_xlim(cx - h, cx + h), ax.set_ylim(cy + h, cy - h), ax.set_xticks([]), ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(True), sp_.set_color(INK2), sp_.set_linewidth(0.5)
            # Model A tiles: Model A's own change at the top, the in silico neuron's change to Model A's surround at the bottom
            lab_ = f"{mod:+.0f}%" if c_ == 0 else f"Neuron {pct0(gm[u]['model_response_fac_gabor_surround_pct'])}"
            ax.text(0.05, 0.03, lab_, transform=ax.transAxes, color="white", fontsize=FS_S,
                    fontweight="bold", va="bottom", ha="left", zorder=7, linespacing=1.1)
            if c_ == 1:
                ax.text(0.05, 0.95, f"Model A {mod:+.0f}%", transform=ax.transAxes, color="white", fontsize=FS_S,
                        fontweight="bold", va="top", ha="left", zorder=7)
            if c_ == 0:
                ax.text(0.06, 0.95, f"{r_ + 1}", transform=ax.transAxes, color="white", fontsize=FS_S, fontweight="bold",
                        va="top", ha="left", zorder=7)  # neuron number
            if r_ == 0 and c_ == 0:  # 0.25-deg scale bar, bottom right, in axes fractions so its label stays inside the tile
                L = 0.25 / k_crop
                ax.plot([0.94 - L, 0.94], [0.09, 0.09], transform=ax.transAxes, color="white", lw=1.2,
                        solid_capstyle="butt", zorder=8)
                ax.text(0.94 - L / 2, 0.12, "0.25°", transform=ax.transAxes, color="white", fontsize=FS_S, ha="center",
                        va="bottom", zorder=8)
        num["k"][u] = dict(fac_whole=p["fac_whole"], si=p["si"], srf_low=p["lo"], srf_high=p["hi"],
                           gabor_fit_r=e["fit_r"], fac_gabor_surround=e["model_response_fac_gabor_surround_pct"],
                           model_a_own_fac=e["gabor_response_fac_own_pct"],
                           neuron_to_model_a_surround_mei_centre=gm[u]["model_response_fac_gabor_surround_pct"],
                           off_share_model=e["off_share_model_surround"], off_share_gabor=e["off_share_gabor_surround"])
    for c_, lab in enumerate(("Macaque neuron,\nMEI & fac.", "Model A (Gabor fit),\nGabor & fac.")):  # column titles
        fig.text((x0 + 0.2 + c_ * (tk + gk) + tk / 2) / fig.get_figwidth(), (top_k + 0.04) / fig.get_figheight(), lab,
                 fontsize=FS_S, color=INK, ha="center", va="bottom", linespacing=1.1)
    fig.text((x0 if letter_x is None else letter_x) / fig.get_figwidth(), (ym - 0.1) / fig.get_figheight(), letter, fontsize=10, fontweight="bold",
             color=INK, va="top")


def simulated_block(fig, axd, y_top, x0_in, num, column=False, curve_bottom=None, maps=None):
    """j: one simulated neuron (ground truth, no twin) with a patchy facilitatory surround, Model C''
    (ring at 3.5 sigma, 8 sectors each pooling one orientation drawn from the measured orientation shares of Fu et
    al.'s facilitatory surrounds; null_gt_panel.py). Maps: its centre (the Gabor filter) and its facilitatory surround
    (ring envelope filled per sector with a grating at the sector's orientation, the neuron's SF; drawn as the Letter
    draws Model C), 3 sigma dashed. Size tuning of this neuron at the MEI's contrast with its MRF (dot map d25), 3 sigma
    (as a diameter) and its summation field (slope rule). Modulation of this neuron by its optimized facilitatory
    surround (Fu's recipe on the simulated neuron): whole, gray inside 3 sigma, gray inside the summation field; the
    same filter without surround (Model A) as reference. Stimuli: null_gt_examples<J_TAG>.npz; responses on CPU."""
    import torch
    from fu2026_letter_reply.common import stimuli
    from fu2026_letter_reply.mouse import GEOMETRY as G
    from fu2026_letter_reply.mouse import ground_truth as gtm
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # release: arrays/null_examples.h5 (example neuron's stimuli), tables/null_patchy.csv (per-neuron fields), arrays/null_ground_truth.h5
    ex = RN.examples()
    assert J_TAG == "_n646" and int(ex["example_neuron"]) == 646
    E = dict(neuron=int(ex["example_neuron"]), centre_deg=[float(c) for c in ex["centre_deg"]],
             units={k: float(ex[f"units_{k}"]) for k in ("gray", "pixel_min", "pixel_max")})
    Z = {f"{m}/{k}": ex[f"{m}_{k}"] for m in ("A", "C''") for k in ("mei", "mask", "facilitatory")}
    ids = [int(u) for u in ex["neuron_ids"]]
    Pn = {}
    for m in ("A", "C''"):
        t_ = RN.patchy(m)
        cur = ex[f"curve_{m}"]
        Pn[m] = {str(u): dict(mrf=r.mrf_deg, field=r.srf_low_deg, mei=r.mei_diameter_deg, curve=cur[ids.index(u)])
                 for u, r in zip(t_.neuron_id, t_.itertuples())}
    nid = str(E["neuron"])
    i_n = int(nid)
    cx, cy = E["centre_deg"][0], -E["centre_deg"][1]  # y up -> image coordinates (y down)
    cyv = float(np.clip(cy, -35 + 35, 35 - 35))
    zc = RN.ground_truth()
    params = {k[len("param_"):]: zc[k] for k in zc if k.startswith("param_")}
    sig, th = float(params["sigma"][i_n]), float(params["theta"][i_n])
    r3 = 3 * sig * G.deg_per_px  # 3 sigma (radius, deg)
    # --- maps: centre and facilitatory surround (sector orientations as ground_truth.facilitation_weights_patches)
    rng_p = np.random.default_rng(0)
    offs = np.asarray(gtm.FAC_PATCH_ORIS)[rng_p.choice(len(gtm.FAC_PATCH_ORIS), size=(len(params["theta"]), gtm.FAC_PATCHES),
                                                        p=gtm.FAC_PATCH_PROBS)][i_n]
    H_, W_px = zc["filters"].shape[1:]
    yy, xx = np.mgrid[:H_, :W_px].astype(float)
    dx, dy = xx - params["x"][i_n], yy - params["y"][i_n]
    sector = (np.floor((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * gtm.FAC_PATCHES).astype(int)) % gtm.FAC_PATCHES
    ori = th + offs[sector]
    f_px = float(params["cycles_per_sigma"][i_n]) / sig
    ring = np.exp(-((np.hypot(dx, dy) - gtm.FAC_RING_SIGMA * sig) ** 2) / (2 * (gtm.FAC_WIDTH_SIGMA * sig) ** 2))
    sur_map = ring * np.cos(2 * np.pi * f_px * (dx * np.cos(ori) + dy * np.sin(ori)))
    cf = zc["filters"][i_n] / np.abs(zc["filters"][i_n]).max()
    # column=True: panel f beside d, maps side by side over the size tuning, no bars
    t0 = 0.56 if column else 0.68
    for k, (img, title) in enumerate(() if column and not maps else  # column: drawn by fs_columns
                                     ((cf, "Center"), (sur_map, "Facilitatory\nsurround"))):
        a0 = (axd(*maps[k]) if maps else  # maps = two (x, y, w, h) boxes (beside the column)
              axd(x0_in + k * (t0 + 0.08), y_top - t0, t0, t0) if column else
              axd(x0_in, y_top - (k + 1) * t0 - k * 0.2, t0, t0))  # stacked
        a0.imshow(img, cmap="gray", vmin=-1, vmax=1, extent=FP.IMG_EXT, interpolation="bilinear")
        a0.add_patch(Circle((cx, cy), r3, fill=False, ec="white" if k == 0 else INK, lw=0.8, ls=(0, (3, 2))))
        a0.set_xlim(cx - 35, cx + 35), a0.set_ylim(cyv + 35, cyv - 35)
        a0.set_xticks([]), a0.set_yticks([])
        for sp_ in a0.spines.values():
            sp_.set_visible(True), sp_.set_color(INK2), sp_.set_linewidth(0.5)
        a0.set_title(title, fontsize=FS_S, color=INK, pad=2, linespacing=1.1)
        if k == 0:
            a0.text(0.96, 0.03, "3σ", transform=a0.transAxes, color="white", fontsize=FS_S, fontweight="bold", ha="right", va="bottom")
    # --- size tuning of this (Model C'') neuron
    v = Pn["C''"][nid]
    # f: the curve's x axis on e's, top under the maps + title
    ax = (None if column else axd(x0_in + 0.28, curve_bottom, 2 * t0 + 0.08 - 0.28, y_top - t0 - 0.62 - curve_bottom) if column else
          axd(x0_in + 1.05, y_top - 1.3, 0.85, 1.2))  # narrower: room for i's second outpainting
    D = 2 * np.linspace(0, 35, 41)
    y = np.asarray(v["curve"], float)
    yn = (y - y[0]) / (y.max() - y[0])
    for _ in ([] if column else [0]):
      ax.axvline(v["mrf"], color=VIVO, lw=1.0, zorder=1)  # ground-truth MRF: dark orange, as in vivo
      ax.axvline(2 * r3, color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=1)
      ax.plot(D, yn, color=INK, lw=1.1, zorder=2)
      if column:  # sRF_low as a light-violet line, as in d
          ax.axvline(v["field"], color=SRF_LIGHT, lw=1.2, zorder=1)
      else:
          ax.scatter([v["field"]], [1.13], s=16, marker="v", color=SRF_LOW, zorder=4, clip_on=False)
      for xv, t_, c_, ha in ((v["mrf"], "MRF", VIVO, "right"), (2 * r3, "3σ", INK2, "left"),
                             (v["field"], "sRF$_{low}$", SRF if column else SRF_LOW, "center")):
          ax.text(xv, 1.27, t_, color=c_, fontsize=FS_S, ha=ha, va="bottom", clip_on=False)
      ax.set_xlim(0, 70), ax.set_ylim(-0.03, 1.2), ax.set_xticks([0, 35, 70]), ax.set_yticks([0, 1])
      ax.set_xlabel("Grating diameter (°)", labelpad=0), ax.set_ylabel("Response (norm.)", labelpad=1)
    # --- modulation: whole, beyond 3 sigma, beyond the summation field (this neuron; Model A as reference)
    u = FP.gt_units()
    pool, w = zc["pool"], float(zc["pool_w"])
    fac_p = gtm.facilitation_weights(params, gtm.pool_population(), "patches")
    gts = {"A": gtm.GroundTruthTwin(zc["filters"], u, "cpu", "elu1"),
           "C''": gtm.GroundTruthTwin(zc["filters"], u, "cpu", "elu1", pool, w, 0.0, fac_p, 1.0)}
    x0d, y0d = E["centre_deg"]
    res = {}
    for m, gt in gts.items():
        centre = Z[f"{m}/mei"]  # stored already masked (null_gt_examples.py)
        s_ = Z[f"{m}/facilitatory"] - centre
        imgs = [centre, Z[f"{m}/facilitatory"], centre + s_ * (1 - stimuli.disk(G, x0d, y0d, r3)),
                centre + s_ * (1 - stimuli.disk(G, x0d, y0d, Pn[m][nid]["field"] / 2))]
        with torch.no_grad():
            R = gt.respond(np.stack(imgs).astype(np.float32), [i_n])[:, 0]
        res[m] = {k_: float(100 * (R[j] / R[0] - 1)) for j, k_ in ((1, "whole"), (2, "beyond_3sigma"), (3, "beyond_field"))}
        res[m]["field"] = Pn[m][nid]["field"]
    # bars: all simulated Model C'' neurons (n 150; null_gt_beyond3s.py, both disks on the Gabor centre as for this
    # neuron), median + 95% bootstrap CI as f and h; this neuron's values stay in the json
    popr = RN.patchy("C''")
    ax3 = None if column else axd(x0_in + 2.3, y_top - 1.3, 1.0, 1.2)
    cols = (("whole", "Whole", "#c8c8c8"), ("beyond_3sigma", ">3σ", "#7a7a7a"), ("beyond_field", ">sRF$_{low}$", "#3a3a3a"))  # short: narrower bars
    rng_b, pop = np.random.default_rng(0), {}
    for c, (k_, lab_, col) in enumerate(cols):
        vals = popr[{"whole": "disk3s_whole_pct", "beyond_3sigma": "disk3s_beyond_3sigma_pct", "beyond_field": "disk3s_beyond_field_pct"}[k_]].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        md, (lo_, hi_) = FP.ci_median(vals, rng_b)
        pop[k_] = dict(n=len(vals), median=md, ci=[lo_, hi_], q1=float(np.percentile(vals, 25)), q3=float(np.percentile(vals, 75)))
        if ax3 is None:
            continue
        ax3.bar(c, md, 0.7, color=col, edgecolor=INK, lw=0.5, zorder=2)
        ax3.errorbar(c, md, yerr=[[md - lo_], [hi_ - md]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.2, capthick=0.6, zorder=3)
    num["simulated"] = dict(neuron=i_n, sigma_deg=sig * G.deg_per_px, three_sigma_diameter=2 * r3, mrf=v["mrf"],
                            sector_offsets_deg=[float(np.degrees(o)) for o in offs], modulation=res, population=pop)
    if column:  # f / recorded column drawn by fs_columns
        return dict(v=v, r3=r3, res=res["C''"], cx=cx, cy=cy, comp=Z["C''/facilitatory"], mask=Z["C''/mask"],
                    units=E["units"], D=D, yn=yn)
    if ax3 is None:  # f: what is left beyond sRF_low, shaded on the curve
        ax.set_title("sRF$_{low}$ absorbs facilitatory\nsurround with iso content", fontsize=FS_S, color=INK, pad=13,
                     linespacing=1.1)
        ax.axvspan(v["field"], 70, color="#e6e6e6", lw=0, zorder=0)
        ax.text((v["field"] + 70) / 2, 0.42, f"{res['C' + chr(39) * 2]['beyond_field']:+.0f}%\nbeyond", ha="center",
                va="center", fontsize=FS_S, color=INK)
        return
    ax3.axhline(0, color=INK2, lw=0.6)
    ax3.set_xticks(range(3), [c_[1] for c_ in cols], fontsize=FS_S)
    ax3.tick_params(axis="x", length=0)
    ax3.set_xlim(-0.6, 2.6), ax3.set_ylim(-2, 40), ax3.set_yticks([0, 20, 40])
    ax3.set_ylabel("Modulation (%)", labelpad=0)
    num["simulated"] = dict(neuron=i_n, sigma_deg=sig * G.deg_per_px, three_sigma_diameter=2 * r3, mrf=v["mrf"],
                            sector_offsets_deg=[float(np.degrees(o)) for o in offs], modulation=res, population=pop)


def mask_chord(mask):
    """Longest chord of mask > 0.5 (deg), the MEI size rule of the published pipeline."""
    m = np.asarray(mask) > 0.5
    X, Y = (FP.X_DEG, FP.Y_DEG) if np.ndim(FP.X_DEG) == 2 else np.meshgrid(FP.X_DEG, FP.Y_DEG)
    pts = np.c_[X[m], Y[m]]
    from scipy.spatial import ConvexHull
    h = pts[ConvexHull(pts).vertices]
    return float(np.max(np.hypot(*(h[:, None, :] - h[None, :, :]).transpose(2, 0, 1))))


FS_CROP = 60  # tile window (deg): holds the simulated sRF_low (56 deg); beyond the canvas filled with mean grey of the two right-hand columns (deg)


def fs_columns(fig, axd, prof, rec_keys, xs, w, top, t, curve_bottom, num, sim_first=False, sim_maps=None,
               sim_title="Simulated neuron,\nmixed-orientation\nfacilitatory surround", rec_title=None):
    """Right of d / e: matching columns, recorded neurons without a size-tuning peak (models of the
    recorded neurons; two, one title over both, SI inside the tile) and the simulated Model C'' neuron
    (mixed-orientation facilitatory surround). Each: one tile = MEI + facilitatory surround with MRF (orange), MEI mask
    (gold) and sRF_low (light violet) outlines and the modulation inside; below, the size tuning at MEI contrast
    (recorded: 100% dashed as well) with MRF, MEI and sRF_low as lines, the range beyond sRF_low shaded with the
    modulation left there. xs = left edges of the curve axes, w = their width; tiles (t) centred above."""
    from fu2026_letter_reply.mouse import GEOMETRY as G
    sim = simulated_block(fig, axd, top, xs[-1], num, column=True, curve_bottom=curve_bottom, maps=sim_maps)
    to8 = lambda x, U: (x - U["pixel_min"]) / (U["pixel_max"] - U["pixel_min"]) * 255  # noqa: E731
    cols = []
    for rec_key in rec_keys:
        s_, u_ = rec_key.split(":")
        e = FP.example_data(rec_key)
        p = prof[(s_, u_)]
        Dp = e["display"]
        rx, ry = (e["rf"]["x"] + 0.5 - G.width / 2) * FP.DPP, (e["rf"]["y"] + 0.5 - G.height / 2) * FP.DPP
        D_rec = 2 * e["radii"]
        inside = e["radii"] <= G.max_disk_radius_deg + 1e-9
        curves_rec = []
        for c, ls in (("100", (0, (3, 2))), ("mei", "-")):
            y = e["curve"][c]
            curves_rec.append((D_rec[inside], ((y - y[0]) / (y[inside].max() - y[0]))[inside], ls))
        ha_m, ha_l = ("center", "left") if e["lo"] - e["mei_d"] > 8 else ("right", "left")
        cols.append(dict(title=None, si=p["si"], key=rec_key,
                         img=to8(e["facilitatory"], Dp), bg=to8(Dp["gray"], Dp), mask=e["mei_mask"], c=(rx, ry),
                         mrf_region=e["vivo_region"], mrf=e["vivo_d"], lo=e["lo"], pct=float(p["sibling"][0]),
                         beyond=float(p["sibling"][FP.R1]), curves=curves_rec,
                         hi=e["hi"],  # sRF_high, dotted light violet
                         lines=[(e["vivo_d"], VIVO, "-", "MRF", "right"), (e["mei_d"], MEIC, "-", "MEI", ha_m),
                                (e["hi"], SRF_LIGHT, (0, (1, 1.2)), "sRF$_{high}$", ha_l),
                                (e["lo"], SRF_LIGHT, "-", "sRF$_{low}$", ha_l)]))
    e = FP.example_data(rec_keys[0])  # chord check below on the first recorded neuron
    cols.append(dict(title=sim_title, si=None,
                     img=to8(sim["comp"], sim["units"]), bg=to8(sim["units"]["gray"], sim["units"]), mask=sim["mask"],
                     c=(sim["cx"], sim["cy"]), mrf_region=None, mrf=sim["v"]["mrf"], lo=sim["v"]["field"],
                     pct=sim["res"]["whole"], beyond=sim["res"]["beyond_field"], curves=[(sim["D"], sim["yn"], "-")],
                     lines=[(sim["v"]["mrf"], VIVO, "-", "MRF", "left"), (sim["v"]["mei"], MEIC, "-", "MEI", "right"),
                            (sim["v"]["field"], SRF_LIGHT, "-", "sRF$_{low}$", "left")],  # MEI < MRF here
                     s3=2 * sim["r3"]))  # 3-sigma diameter of the centre Gabor (show it in g)
    num["fs_mei_chord_check"] = dict(recorded_chord=mask_chord(e["mei_mask"]), recorded_stored=e["mei_d"],
                                     simulated_chord=mask_chord(sim["mask"]), simulated_3sigma=2 * sim["r3"])
    # the simulated neuron's degrees are arbitrary: scale its tile window and curve x axis so that its
    # sRF_low looks as large as the recorded neuron's; its x axis without numbers
    for c_ in cols[:-1]:
        c_["k"] = 1.0
    cols[-1]["k"] = cols[-1]["lo"] / cols[0]["lo"]
    # the simulated curve out to 102 deg (sim_neuron_wide_tuning.py; reproduces the stored 0-70 deg curve), drawn on
    # the display axis x / k so that it spans the recorded neuron's 0-70 deg
    W = {k: RN.examples()[f"wide_{k}"] for k in ("curve", "radii_deg", "max_abs_diff_vs_stored", "amp")}
    yw = np.asarray(W["curve"], float)
    k = cols[-1]["k"]
    cols[-1]["curves"] = [(2 * np.asarray(W["radii_deg"]) / k, (yw - yw[0]) / (yw.max() - yw[0]), "-")]
    cols[-1]["lines"] = [(xv / k, *rest) for xv, *rest in cols[-1]["lines"]]
    num["fs_sim_wide"] = dict(scale=k, max_abs_diff_vs_stored=W["max_abs_diff_vs_stored"], amp=W["amp"])
    out = num.setdefault("fs_columns", [])
    xs_draw = (list(xs[1:]) + [xs[0]]) if sim_first else list(xs)  # sim_first: simulated column leftmost
    for j, (x0, c) in enumerate(zip(xs_draw, cols)):
        leftmost = x0 == min(xs_draw)
        a = axd(x0 + (w - t) / 2, top - t, t, t)
        a.set_facecolor((0.5, 0.5, 0.5))  # mean grey where the window runs past the stimulus canvas
        a.imshow(c["img"], cmap="gray", vmin=c["bg"] - SPAN / 2, vmax=c["bg"] + SPAN / 2, extent=FP.IMG_EXT,
                 interpolation="nearest")
        a.contour(FP.X_DEG, FP.Y_DEG, c["mask"], levels=[0.5], colors=MEIC, linewidths=0.8, zorder=3)
        if c["mrf_region"] is not None:  # in vivo MRF region, as in a
            a.contour(FP.UP_DEG, FP.UP_DEG, c["mrf_region"], levels=[0.5], colors=VIVO, linewidths=0.8, zorder=4)
        else:  # ground-truth MRF: its diameter as a circle
            a.add_patch(Circle(c["c"], c["mrf"] / 2, fill=False, ec=VIVO, lw=0.8, zorder=4))
        a.add_patch(Circle(c["c"], c["lo"] / 2, fill=False, ec=SRF_LIGHT, lw=0.9, zorder=5))
        if c.get("hi"):  # recorded neuron: sRF_high dotted
            a.add_patch(Circle(c["c"], c["hi"] / 2, fill=False, ec=SRF_LIGHT, lw=1.0, ls=(0, (1, 1.2)), zorder=5))
        if c.get("s3"):  # simulated neuron: 3 sigma of its centre, dashed
            a.add_patch(Circle(c["c"], c["s3"] / 2, fill=False, ec="white", lw=0.8, ls=(0, (3, 2)), zorder=5))
        h = FS_CROP * c["k"] / 2
        a.set_xlim(c["c"][0] - h, c["c"][0] + h), a.set_ylim(c["c"][1] + h, c["c"][1] - h)
        a.set_xticks([]), a.set_yticks([])
        for sp_ in a.spines.values():
            sp_.set_visible(True), sp_.set_color(INK2), sp_.set_linewidth(0.5)
        if c["title"]:
            a.set_title(c["title"], fontsize=FS_S, color=INK, pad=2, linespacing=1.1)
        else:
            a.text(0.05, 0.97, f"SI {c['si']:.2f}", transform=a.transAxes, color="white", fontsize=FS_S,
                   fontweight="bold", va="top", ha="left", zorder=7)
        if j == 0:  # one title over the recorded neurons
            n_rec = len(cols) - 1
            xc = (x0 + xs_draw[n_rec - 1] + w) / 2
            if rec_title:  # as an axes title, aligned with the simulated neuron's
                a.set_title(rec_title, fontsize=FS_S, color=INK, pad=2)
            else:
              fig.text(xc / fig.get_figwidth(), (top + 0.04) / fig.get_figheight(),
                     ("Recorded neuron,\nno size-tuning peak" if n_rec == 1 else "Recorded neurons,\nno size-tuning peak"), fontsize=FS_S, color=INK, ha="center",
                     va="bottom", linespacing=1.1)
        a.text(0.05, 0.03, f"{c['pct']:+.0f}%", transform=a.transAxes, color="white", fontsize=FS_S, fontweight="bold",
               va="bottom", ha="left", zorder=7)
        ax = axd(x0, curve_bottom, w, top - t - 0.42 - curve_bottom)
        for xv, col, ls, lab, ha in c["lines"]:
            ax.axvline(xv, color=col, lw=1.1, ls=ls, zorder=1)
            if True:  # a colour key above the first column instead of labels at the lines (they collided)
                continue
            ax.text(xv, 1.27, lab, color=col if col != SRF_LIGHT else SRF, fontsize=FS_S, ha=ha, va="bottom",
                    clip_on=False)
        for D_, y_, ls in c["curves"]:
            ax.plot(D_, y_, color=INK, lw=1.0, ls=ls, zorder=2)
        if c.get("s3"):  # 3 sigma of the simulated centre
            ax.axvline(c["s3"] / c["k"], color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=1)
            ax.text(c["s3"] / c["k"], 1.04, "3σ", transform=ax.get_xaxis_transform(), color=INK2, fontsize=FS_S,
                    ha="center", va="bottom")
        xm = 70  # display axis (simulated: deg / k)
        lo_d = c["lo"] / c["k"]
        ax.axvspan(lo_d, xm, color="#e6e6e6", lw=0, zorder=0)
        ax.text((lo_d + xm) / 2, 0.42, f"{c['beyond']:+.0f}%\nleft", linespacing=1.1, ha="center", va="center", fontsize=FS_S,  # number only
                color=INK)
        ax.set_xlim(0, xm), ax.set_ylim(-0.03, 1.2), ax.set_xticks([0, xm / 2, xm]), ax.set_yticks([0, 1])
        if c["k"] != 1:
            ax.set_xticklabels([])
        if j > 0:
            ax.set_xticklabels([])
        else:  # colour key: MRF, MEI, sRF_low (the lines' colours)
            for xk, (lab_, col_) in zip((0.0, 0.3, 0.6), (("MRF", VIVO), ("MEI", MEI_TXT), ("sRF$_{low}$", SRF))):
                ax.text(xk, 1.04, lab_, transform=ax.transAxes, color=col_, fontsize=FS_S, ha="left", va="bottom")
            if c.get("hi"):  # sRF_high above sRF_low, its line dotted
                ax.text(0.6, 1.17, "sRF$_{high}$", transform=ax.transAxes, color=SRF, fontsize=FS_S, ha="left",
                        va="bottom")
        if j == 0:  # one x label under the recorded neurons, "Diameter" under the simulated one
            ax.set_xlabel("Grating diameter (°)", labelpad=1)
            ax.xaxis.set_label_coords((xs_draw[len(cols) - 2] + w - xs_draw[0]) / (2 * w), -0.2)  # centred under the recorded ones
        elif c["k"] != 1:
            ax.set_xlabel("Diameter", labelpad=1)
        if leftmost:
            ax.set_ylabel("Response", labelpad=0)
        else:  # shares the leftmost column's y axis
            ax.set_yticklabels([])
        out.append(dict(title=(c["title"] or c["key"]).replace("\n", " "), display_scale=c["k"], whole=c["pct"], beyond_srf_low=c["beyond"], mrf=c["mrf"],
                        srf_low=c["lo"]))


ROW_GAPS = (0.0, 0.13, 0.3)  # white space below rows 1-3 (equal-looking gaps; row 1 already has room)
TOP_H = 2.2  # height of the a-c row (in)
W_FIG = 7.6  # figure width (in)
D_H = 3.0  # height of the d block
D_CROP = 50  # d tile window (deg)
D_MAP_IN = 0.62  # d tile size (in): D_CROP over D_MAP_IN is the scale every mouse tile (h, i, j) shares


def to_8bit(axes, scan):
    """Redraw the images on ``axes`` (input units, grey = 0) in 8-bit pixel values on d's fixed window, grey +- SPAN / 2
    (every map on d's colour bar, 54-174)."""
    from fu2026_letter_reply.common.units import InputUnits
    un = InputUnits.from_normalisation(*FP.image_statistics(scan))
    to8 = lambda x: (x - un.pixel_min) / (un.pixel_max - un.pixel_min) * 255  # noqa: E731
    bg = to8(un.gray)
    span = 120  # reply_figure.SPAN, d's window
    for a in axes:
        for im in a.images:
            im.set_data(to8(np.asarray(im.get_array(), float)))
            im.set_clim(bg - span / 2, bg + span / 2)


def tile_half_px(a):
    """Half window (model px) that gives axes ``a`` d's degrees per inch (h / i / j maps scaled as d)."""
    from fu2026_letter_reply.mouse import GEOMETRY as G
    w_in = a.get_position().width * a.figure.get_figwidth()
    return w_in * D_CROP / D_MAP_IN / 2 / G.deg_per_px


def recrop_px(a, shape):
    """Re-centre axes ``a`` (image px, y down) on its current window at d's scale, clipped to the image."""
    h = tile_half_px(a)
    (x0, x1), (y1, y0) = a.get_xlim(), a.get_ylim()
    cx = np.clip((x0 + x1) / 2, h - 0.5, shape[1] - 0.5 - h)
    cy = np.clip((y0 + y1) / 2, h - 0.5, shape[0] - 0.5 - h)
    a.set_xlim(cx - h, cx + h), a.set_ylim(cy + h, cy - h)
E_H = 1.9  # height of the e row
G_REC2 = "26614-4-11:u3016"  # g, second recorded neuron without a peak
H_THIRD = "26865-5-17:u3902"
G_EXAMPLES = ["26872-7-18:u6477", "28543-3-18:u4813"]  # g examples
R_EXAMPLES = ["28340-2-18:u791"]  # one example, MEI a bit smaller than sRF_low
R_EXAMPLES_OLD = ["28340-2-18:u7609", "26865-5-17:u3436"]  # 2nd: SI 0.01, near the medians of SI < 0.05
H_EXAMPLES = ["28340-2-18:u2438"]  # h example: d's first neuron (SI 0.54; iso suppressive)


A_X0, B3_X0, B_X0, B_GAP, B_LAB = 0.44, 2.32, 3.4, 0.08, 1.98  # row 1 x (in)
B_MAP_HALF = 40  # b maps: half-width (deg) around the aperture centre
B_EXAMPLE = "18023-5-5:66"  # pinned (kept when the map-rel cut went to 0.2)
B_PLATEAU = "17604-5-8:1341"  # b's second example, no size-tuning peak (SI 0, candidate #1)


def abc_row(args, rows, ok, sel10, sel5, fig, ax, W_, H_, label_top=None):
    """Row a-c; ax(x, y, w, h) in inches within the row. Factored out of compose."""
    ta, ga = 0.70, 0.04
    tah = ta * CROP[1] / CROP[0]
    a_axes = []
    for k, key in enumerate(A_EXAMPLES):
        axes = [ax(A_X0 + k * (ta + ga), TOP_H - 0.22 - (j + 1) * tah - j * ga, ta, tah) for j in range(3)]
        tiles(axes, key, rows, k, k == 0, dict())
        a_axes += axes
        axes[0].set_title(f"Neuron {k + 1}", fontsize=FS_L, color=INK, pad=2)
        if k == 0:
            for a_, t_, c_ in zip(axes, ["In vivo\nMRF", "Model\nMRF", "MEI"], [VIVO, MODEL, MEI_TXT]):
                a_.set_ylabel(t_, fontsize=FS_L, color=c_, rotation=0, ha="right", va="center", labelpad=4)
    # b1 and b2 share their left edge (the map starts at the curve's y axis); b3 normalised, narrow, full height
    # second b example without a size-tuning peak (17604-5-8:1341): its map and curve right of the first
    bw = 0.72
    b1 = ax(B_X0, 1.07 + 0.78 - bw, bw, bw)
    b2 = ax(B_X0, 0.4, bw, 0.56)
    b3 = ax(B3_X0, 0.4, 0.74, 1.52)
    nb = dict()
    panel_b(sel10, sel5, ok, B_EXAMPLE, nb, "ratio", (b1, b2, b3), map_title="Neuron 1\nSize-tuning peak")
    nb2 = dict()
    b1p, b2p = ax(B_X0 + bw + B_GAP, 1.07 + 0.78 - bw, bw, bw), ax(B_X0 + bw + B_GAP, 0.4, bw, 0.56)
    panel_b(sel10, sel5, ok, B_PLATEAU, nb2, "ratio", (b1p, b2p, b3), extra=True, map_title="Neuron 2\nNo peak")
    b2p.set_ylabel(""), b2p.set_xlabel(""), b2p.tick_params(axis="y", labelleft=False)
    b2p.set_xticks([0, 35, 70], ["", "35", "70"])  # its 0 would touch the first curve's 70
    b2.xaxis.label.set_x((2 * bw + B_GAP) / 2 / bw)  # one x label under both curves
    nb["b_plateau"] = nb2["b"]
    num_c = dict()
    c_ax = ax(5.62, 0.4, 1.93, 1.66)
    FP.panel_sizes_sources(c_ax, num_c)  # larger
    top = (H_ - 0.03) / H_ if label_top is None else label_top / H_
    # b centred between a and c: equal gaps between the drawn extents (tick labels included)
    b_axes = [b1, b2, b3, b1p, b2p]
    r_ = fig.canvas.get_renderer()
    ext = lambda axs: [a_.get_tightbbox(r_, bbox_extra_artists=[]).transformed(fig.dpi_scale_trans.inverted()) for a_ in axs]  # noqa: E731
    a_right = max(b_.x1 for b_ in ext(a_axes))
    bb = ext(b_axes)
    b_left, b_right, c_left = min(b_.x0 for b_ in bb), max(b_.x1 for b_ in bb), ext([c_ax])[0].x0
    dx = ((c_left - b_right) - (b_left - a_right)) / 2
    for a_ in b_axes:
        p_ = a_.get_position()
        a_.set_position([p_.x0 + dx / W_, p_.y0, p_.width, p_.height])
    nb["b_shift_in"] = float(dx)
    for x, l in ((0.003, "a"), ((B_LAB + dx) / W_, "b"), (5.22 / W_, "c")):
        fig.text(x, top, l, fontsize=10, fontweight="bold", color=INK, va="top")
    return nb, num_c


# ---- one question per row, heading above it; peak = SI >= 0.05
HEAD_H = 0.2  # height of a row heading (in)
HEADINGS = {
    1: "Across the population, the MEI is at least as large as two classic in vivo estimates of the center RF",
    2: "Optimized surrounds extend beyond the summation field and still modulate the response when confined beyond it",
    3: "Continuing the center's orientation does not facilitate; natural completions of the optimal center resemble "
       "facilitatory surrounds",  # more high level
}
ROW2_X = 0.2  # extra row-2 height for f's example neuron; e and g's violins grow with it
ROW2_H = 3.03 + ROW2_X  # row 2 below its heading: d-g (in)
NULL_MODELS = (("gauss", "Model A", "-"), ("gauss_norm", "Model B", (0, (2.5, 1.5))))
F_EX = ("26426-11-19", "u43")  # f example: SI 0.33, MEI 21 deg < sRF_low 32 deg


def row_heading(fig, y_top, text, x=0.003):
    """Topic sentence above a row (y_top in inches from the bottom)."""
    # FS_L + 0.4: at + 0.5 heading 3 ran 3 pt past the right edge of the page
    fig.text(x, y_top / fig.get_figheight(), text, fontsize=FS_L + 0.4, fontweight="bold", color=INK, va="top")


def panel_g_reopt(fig, axd, x_lab, y_lab, gn):
    """g (rework): one example, 2 x 2 tiles (columns MEI + fac. / MEI + supp., rows Fu et al. /
    re-optimised beyond sRF_low), and below each column the violins of the neurons with a size-tuning peak (Fu et al.
    light, re-optimised dark). Returns the tiles (fac Fu, fac re-opt., supp Fu, supp re-opt.)."""
    t, gx, gy = 0.6, 0.3, 0.06  # tile, column gap (room for the second violin's ticks), row gap
    xs = [x_lab + 0.26, x_lab + 0.26 + t + gx]
    yt = y_lab - 0.18
    tiles = [axd(xs[c], yt - (r + 1) * t - r * gy, t, t) for c in range(2) for r in range(2)]
    key = R_EXAMPLES[0]
    gn["example"] = reopt_example(tiles, key, transpose=True)
    to_8bit(tiles, key.split(":")[0])
    R = np.array([(r["si"], r["facilitatory/x0"], r["reopt1"], r["suppressive/x0"], r["reopt1_sup"])
                  for r in FP.load_with_reopt()], float)
    yv_top = yt - 2 * t - gy - 0.14
    vb, vh = 0.42, yv_top - 0.14  # violins down to the row's bottom; tick labels below
    for c, (name, cols, ylim, yt_) in enumerate((("fac", (1, 2), (-15, 100), (0, 40, 80)),
                                                 ("supp", (3, 4), (-85, 15), (-80, -40, 0)))):  # for the A/B key
        av = axd(xs[c], y_lab - 2.42 - ROW2_X, t, yv_top - (y_lab - 2.42 - ROW2_X))
        ng = {}
        FP.violin_groups(av, R[:, [0, *cols]], ng, ylim, (("Fu et al.", "#c8c8c8"), ("Re-opt.", "#3a3a3a")),
                         yticks=yt_, peak_only=True, show_label=False)  # SI and n are in e
        av.set_xlim(-0.6, 1.6)
        av.set_ylabel("Modulation (%)" if c == 0 else "")
        av.yaxis.set_label_coords(-0.23 / t, 0.5)  # close to the tick labels
        # Models A / B: median per model, Fu et al. and re-optimised, scored on the simulated neuron
        # (null_reopt_slope.py; suppression with --objective min)
        d_ = {tag: {f"{w}_truth": RN.models(tag)[f"{name[:3]}_{w}_truth_pct"].dropna().to_numpy() for w in ("full", "reopt")}
              for tag, _, _ in NULL_MODELS}
        ng["null_models"] = {}
        for tag, lab, ls in NULL_MODELS:
            m0, m1 = (float(np.median(d_[tag][f"{w}_truth"])) for w in ("full", "reopt"))
            for x, y in ((0, m0), (1, m1)):
                av.plot([x - 0.38, x + 0.38], [y, y], color=NULL_RED, lw=0.9, ls=ls, zorder=8)
            ng["null_models"][lab] = dict(fu=m0, reopt=m1, n=len(d_[tag]["full_truth"]))
        if c == 0:
            from matplotlib.lines import Line2D
            av.legend([Line2D([], [], color=NULL_RED, lw=0.9, ls=ls) for _, _, ls in NULL_MODELS],
                      [lab for _, lab, _ in NULL_MODELS], fontsize=FS_S, frameon=False, loc="upper right",
                      bbox_to_anchor=(1.0, 1.04), handlelength=1.6, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2, labelcolor=NULL_RED)
        gn[name] = ng
    fig.text(x_lab / fig.get_figwidth(), y_lab / fig.get_figheight(), "g", fontsize=10, fontweight="bold", color=INK,
             va="top")
    return tiles


def f_example_disc(ax, r, inner, title):
    """f's example neuron: region where the surround is optimized shaded (inner radius -> window edge),
    MEI gold, sRF_low light violet; no facilitatory-surround outline."""
    lim = 23.0  # just outside the facilitatory surround (44.5 deg)
    ax.add_patch(Rectangle((-lim, -lim), 2 * lim, 2 * lim, fc="#d4d4d4", ec="none", zorder=0))
    ax.add_patch(Circle((0, 0), inner, fc="white", ec="none", zorder=1))
    ax.add_patch(Circle((0, 0), r["lo"] / 2, fill=False, ec=SRF_LIGHT, lw=0.9, zorder=4))
    ax.add_patch(Circle((0, 0), r["mei"] / 2, fill=False, ec=MEIC, lw=1.5, zorder=4))
    ax.add_patch(Rectangle((-lim, -lim), 2 * lim, 2 * lim, fill=False, ec=INK2, lw=0.5, zorder=5))
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_aspect("equal"), ax.axis("off")
    ax.set_title(title, fontsize=FS_S, color=INK, pad=1.5, linespacing=1.05)


def row2(fig, axd, y0, dn):
    """d-g. y0 = the reference line the old compose used (d / f / g labels at y0 - 0.24)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
    prof, rb, _ = FP.load_profiles()
    assert abs(rb[FP.R1] - 1) < 1e-9
    W_, H_ = fig.get_figwidth(), fig.get_figheight()
    ex = "28340-2-18:u2438"  # d: SI 0.54 neuron, unchanged
    top1, LAB2, dm = y0 - 0.44, 0.24, D_MAP_IN
    y_row, y_map = top1 - D_TILE, top1 - dm
    xt = [1.30 + j * (dm + 0.08) for j in range(3)]
    y2 = y_map - 0.2 - dm
    boxes = {"grating_100": (xt[0], y_map, dm), "grating_mei": (xt[1], y_map, dm), "mei": (xt[2], y_map, dm),
             "facilitatory": (xt[2], y2, dm), "suppressive": (xt[2], y2 - 0.2 - dm, dm)}
    d_row(fig, axd, y_row, ex, prof, True, True, dn, y_map, tile_boxes=boxes, cb_box=(xt[2] + dm + 0.10, y_map, 0.04, dm))
    fig.text(0.003, (y0 - LAB2) / H_, "d", fontsize=10, fontweight="bold", color=INK, va="top")
    e_top, e_bottom = y0 - 1.5, y0 - 2.62 - ROW2_X
    panel_e_two(axd(0.42, e_bottom, 2.2, e_top - e_bottom), dn, only_hi=True, si_min=E_SI_MIN)
    fig.text(0.003, (e_top + 0.08) / H_, "e", fontsize=10, fontweight="bold", color=INK, va="top")
    upd = 0.02  # in per deg, as before
    sw, shh = upd * (SCH_X[1] - SCH_X[0]), upd * (SCH_Y[1] - SCH_Y[0])
    # f: column from d's colour bar (3.89 in) to g; median schematic at its right and 0.15 in higher,
    # key (10 deg, MRF, sRF_high) left of it; below, an example neuron with MEI < sRF_low drawn twice, shaded where
    # the surround is optimized (Fu et al.: outside the MEI; re-opt.: beyond sRF_low)
    fx, fw = 3.79, W_ - 0.03 - 1.76 - 3.89  # 0.1 in left: centred between d / e and g
    xs0 = fx + fw - sw
    y_sch = y0 - 0.57 - shh
    sch_hi = axd(xs0, y_sch, sw, shh)
    size_schematic(sch_hi, dn, "hi", reopt=True)
    fig.text((fx + 0.05) / W_, (y0 - LAB2) / H_, "f", fontsize=10, fontweight="bold", color=INK, va="top")
    from matplotlib.lines import Line2D
    kb = axd(fx, y_sch - 0.05, 0.5, 0.42)
    kb.set_xlim(0, 1), kb.set_ylim(0, 1), kb.axis("off")
    kb.plot([0.02, 0.02 + 10 * upd / 0.5], [0.9, 0.9], color=INK, lw=1.2, solid_capstyle="butt")
    kb.text(0.02 + 10 * upd / 0.5 + 0.05, 0.9, "10°", fontsize=FS_S, color=INK, ha="left", va="center")
    kb.legend([Line2D([], [], color=VIVO, lw=1.0), Line2D([], [], color=SRF_LIGHT, ls=(0, (1, 1.2)), lw=1.0)],
              ["MRF", "sRF$_{high}$"], fontsize=FS_S, frameon=False, ncol=1, loc="upper left",
              bbox_to_anchor=(0.04, 0.78), handlelength=1.0, handletextpad=0.3, borderaxespad=0, borderpad=0,
              labelspacing=0.2)
    r_ex = next(r for r in FP.load_sizes() if (r["scan"], r["u"]) == F_EX)
    de, ge = 0.66, 0.1
    xe = fx + (fw - 2 * de - ge) / 2
    ye = y0 - 2.08 - de  # clear of the sRF_low bracket label
    ex_axes = [axd(xe, ye, de, de), axd(xe + de + ge, ye, de, de)]
    f_example_disc(ex_axes[0], r_ex, r_ex["mei"] / 2, "Fu et al.:\noutside the MEI")
    f_example_disc(ex_axes[1], r_ex, r_ex["lo"] / 2, "Re-opt.:\nbeyond sRF$_{low}$")
    fig.text((xe + de + ge / 2) / W_, (ye + de + 0.25) / H_, "Example: MEI smaller than sRF$_{low}$", fontsize=FS_S,
             color=INK, ha="center", va="bottom")
    fig.text((xe + de + ge / 2) / W_, (ye - 0.03) / H_, "Shaded: surround area optimized", fontsize=FS_S, color=INK2,
             ha="center", va="top")
    dn["f_example"] = dict(key=":".join(F_EX), **{k: float(r_ex[k]) for k in ("si", "mei", "lo", "hi", "fac")})
    gn = {}
    g_tiles = panel_g_reopt(fig, axd, W_ - 0.03 - 1.76, y0 - LAB2, gn)  # right edge of the figure
    arr = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=INK2, lw=0.8, shrinkA=2, shrinkB=2,
               mutation_scale=10, zorder=10)
    fig.add_artist(ConnectionPatch((1.0, 0.75), (0.0, 0.15), "axes fraction", "axes fraction", axesA=ex_axes[1],
                                   axesB=g_tiles[1], connectionstyle="arc3,rad=-0.25", **arr))  # from the example
    dn["g"] = gn


H_TH = 0.68  # h tiles (larger again)
ROW3_H = 2.14  # row 3 below its heading: h-i (in)


def row3(fig, axd, y_top, num):
    """h-i. h: grating control, two example neurons (MEI & fac. / iso / ortho) and violins of
    the neurons with a size-tuning peak; i: natural surrounds, the example tiles (fac. / natural / supp. with population
    r) and the population-r scatter. y_top = top of the row below its heading."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
    prof, _, _ = FP.load_profiles()
    W, H = fig.get_figwidth(), fig.get_figheight()
    # h
    hn = num.setdefault("h", {})
    th, gap = H_TH, 0.05
    h_titles = dict(Optim="MEI & fac.", Iso="MEI & Iso", Ortho="MEI & Ortho")
    hn["examples"] = []
    h_keys = G_EXAMPLES  # two neurons (third one reverted; H_THIRD unused)
    h_top = y_top - 0.22  # h up a bit
    for k, key in enumerate(h_keys):
        yk = h_top - (k + 1) * th - k * 0.06
        g_tiles = [axd(0.3 + j * (th + gap), yk, th, th) for j in range(3)]
        nk = {}
        FP.mei_example(g_tiles, key, prof, nk)
        for a_ in g_tiles:
            recrop_px(a_, (36, 64))
        to_8bit(g_tiles, key.split(":")[0])
        for a_ in g_tiles:
            lab_, pct_ = a_.get_title().rsplit(" ", 1)
            a_.set_title(h_titles[lab_.rstrip(".")] if k == 0 else "", fontsize=FS_S, color=INK, pad=2)
            a_.text(0.05, 0.03, pct_, transform=a_.transAxes, color="white", fontsize=FS_S, fontweight="bold",
                    va="bottom", ha="left", zorder=7)
        g_tiles[0].set_ylabel(f"Neuron {k + 1}", fontsize=FS_S, color=INK, labelpad=2)
        if k == 0:  # 10-deg scale bar in the first tile (model pixels)
            from fu2026_letter_reply.mouse import GEOMETRY as G
            x0_, x1_ = g_tiles[0].get_xlim()
            yb_ = max(g_tiles[0].get_ylim()) - 1.5
            L = 10 / G.deg_per_px
            xb_ = x1_ - 1.2 - L
            g_tiles[0].plot([xb_, xb_ + L], [yb_, yb_], color="white", lw=1.2, solid_capstyle="butt", zorder=8)
            g_tiles[0].text(xb_ + L / 2, yb_ - 0.6, "10°", color="white", fontsize=FS_S, ha="center", va="bottom", zorder=8)
        hn["examples"].append(nk.get("example", {"key": key}))
    xv = 0.3 + 3 * th + 2 * gap + 0.5
    h_bot = h_top - len(h_keys) * th - (len(h_keys) - 1) * 0.06
    num["h_maps_bottom"] = h_bot
    av = axd(xv, h_bot + 0.3, 0.92, h_top - h_bot - 0.3)  # larger  # tick labels above the maps' bottom
    FP.violin_groups(av, FP.mei_rows(prof), hn, (-40, 95), tuple(zip(("Fac.", "Iso", "Ortho"), FP.BAR_COLS)),
                     peak_only=True, show_label=False)
    av.set_ylabel("Modulation (%)")
    av.yaxis.set_label_coords(-0.27 / 0.92, 0.5)
    fig.text(0.003, (y_top - 0.02) / H, "h", fontsize=10, fontweight="bold", color=INK, va="top")
    # i
    inn = num.setdefault("i", {})
    x0 = 3.95
    tj, rgap = 0.62, 0.25
    top_j = y_top - 0.2
    xl, xn = x0 + 0.3, x0 + 0.3 + tj + 0.16
    a_fac = axd(xl, top_j - tj, tj, tj)
    a_sup = axd(xl, top_j - 2 * tj - rgap, tj, tj)
    a_nat = axd(xn, top_j - tj - rgap / 2 - tj / 2, tj, tj)
    j_examples([a_fac, a_nat, a_sup], inn)
    q = inn["j_examples"]["natural_all"][0]
    arr_ = dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", color=INK, lw=0.7, shrinkA=2, shrinkB=2,
                mutation_scale=10, zorder=10)
    fig.add_artist(ConnectionPatch((0.5, 1.22), (1.0, 0.55), "axes fraction", "axes fraction", axesA=a_nat, axesB=a_fac,
                                   connectionstyle="arc3,rad=0.45", **arr_))
    fig.add_artist(ConnectionPatch((0.55, 0.0), (1.0, 0.45), "axes fraction", "axes fraction", axesA=a_nat, axesB=a_sup,
                                   connectionstyle="arc3,rad=-0.45", **arr_))
    yn_top, yn_bot = top_j - tj - rgap / 2 + tj / 2, top_j - tj - rgap / 2 - tj / 2
    fig.text((xn + tj * 0.5) / W, (yn_top + 0.22) / H, f"Similarity to\nMEI & fac.\nr = {q['r_fac']:.2f}",
             fontsize=FS_S, color=INK, ha="left", va="bottom", linespacing=1.1)
    fig.text((xn + tj * 0.5) / W, (yn_bot - 0.12) / H, f"Similarity to\nMEI & supp.\nr = {q['r_sup']:.2f}",
             fontsize=FS_S, color=INK, ha="left", va="top", linespacing=1.1)
    hs = 1.2
    hcol = 2 * tj + rgap
    sc = axd(W - 0.06 - hs, top_j - hcol / 2 - hs / 2 + 0.1, hs, hs)
    FP.panel_natural_rsa(sc, inn, si_min=FP.SI_HI, ms_nat=5)
    sc.set_title("Representational\nsimilarity analysis", fontsize=FS_S, color=INK, pad=2, linespacing=1.1)
    sc.set_ylabel("Similarity to MEI & fac.\n(Pearson r)", labelpad=-6)
    sc.set_xlabel("Similarity to MEI & supp.\n(Pearson r)", labelpad=1)
    s_, u_ = inn["j_examples"]["key"].split(":")
    r_ = FP.neuron_row(s_, u_)  # table columns nat_top20_r_*: the neuron's natural_rsa entry, conditions[kept/total/energy].top20
    v_ = dict(r_fac=float(r_.nat_top20_r_fac), r_sup=float(r_.nat_top20_r_sup))
    lo_ = inn["clipped"]["lower_limit"]
    xy_ = (max(v_["r_sup"], lo_), max(v_["r_fac"], lo_))
    sc.plot(*xy_, "o", mfc="0.6", mec=INK, ms=6, mew=1.0, zorder=9)
    sc.annotate("Example", xy=xy_, xytext=(xy_[0] + 0.12, xy_[1] - 0.32), fontsize=FS_S, color=INK, ha="center",
                va="top", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=3), zorder=9)
    inn["example_point"] = dict(r_sup=v_["r_sup"], r_fac=v_["r_fac"], note="mean over the neuron's top 20")
    fig.text(x0 / W, (y_top - 0.02) / H, "i", fontsize=10, fontweight="bold", color=INK, va="top")


ROW4_H = 2.86  # larger k tiles  # row 4 below its headings: j-l (in)
HEADINGS4 = (  # one heading per block (j macaque, k neurons without a peak)
    (2.6, "The summation field does not separate the center from a facilitatory\n"
           "surround that shares its orientation selectivity"),  # j has no heading: part of row 3: the section's conclusion
)


K_SCH_UPD = 0.017  # k schematic, in per deg


def k_reopt_violins(ax, num):
    """k: how much modulation remains after re-optimizing beyond sRF_low in the neurons without a peak
    (SI < 0.05, n 471): facilitatory and suppressive surrounds of Fu et al. (light) and re-optimized (dark), as g."""
    R = np.array([(r["si"], r["facilitatory/x0"], r["reopt1"], r["suppressive/x0"], r["reopt1_sup"])
                  for r in FP.load_with_reopt()], float)
    R = R[R[:, 0] < E_SI_MIN]
    from scipy.stats import gaussian_kde
    ax.axhline(0, color=INK2, lw=0.6, zorder=0.5)
    out = dict(n=int(len(R)))
    for x, j, col, key in ((0, 1, "#c8c8c8", "fac_fu"), (1, 2, "#3a3a3a", "fac_reopt"),
                           (2.6, 3, "#c8c8c8", "sup_fu"), (3.6, 4, "#3a3a3a", "sup_reopt")):
        v = R[:, j][np.isfinite(R[:, j])]
        p1, q1, md, q3, p99 = np.percentile(v, [VIOL_PCT[0], 25, 50, 75, VIOL_PCT[1]])
        yy = np.linspace(p1, p99, 200)
        dd = gaussian_kde(v, bw_method=0.25)(yy)
        dd = 0.42 * dd / dd.max()
        ax.fill_betweenx(yy, x - dd, x + dd, facecolor=col, edgecolor=INK, lw=0.4, zorder=3)
        ax.plot([x, x], [q1, q3], color=INK if j % 2 else "white", lw=1.6, solid_capstyle="butt", zorder=5)
        ax.plot([x - 0.1, x + 0.1], [md, md], color="white" if j % 2 else INK, lw=1.1, solid_capstyle="butt", zorder=6)
        out[key] = dict(median=float(md), q1=float(q1), q3=float(q3), share_pos=float(np.mean(v > 0)))
    ax.set_xticks([0, 1, 2.6, 3.6], ["Fu et al.", "Re-opt."] * 2, rotation=45, ha="right", rotation_mode="anchor",
                  fontsize=FS_S)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_xlim(-0.6, 4.2), ax.set_ylim(-85, 100), ax.set_yticks([-50, 0, 50])  # top: room for the A/B key
    ax.set_ylabel("Modulation (%)", labelpad=1)
    tr = ax.get_xaxis_transform()
    for x, lab in ((0.5, "Fac."), (3.1, "Supp.")):
        ax.text(x, 1.02, lab, transform=tr, ha="center", va="bottom", fontsize=FS_S, color=INK)
    # Models A / B in red as in g: medians, Fu et al. and re-optimized, scored on the simulated neuron
    out["null_models"] = {}
    for name, xs_ in (("fac", (0, 1)), ("sup", (2.6, 3.6))):
        d_ = {tag: {f"{w}_truth": RN.models(tag)[f"{name}_{w}_truth_pct"].dropna().to_numpy() for w in ("full", "reopt")}
              for tag, _, _ in NULL_MODELS}
        for tag, lab, ls in NULL_MODELS:
            m0, m1 = (float(np.median(d_[tag][f"{w}_truth"])) for w in ("full", "reopt"))
            for x, y in zip(xs_, (m0, m1)):
                ax.plot([x - 0.38, x + 0.38], [y, y], color=NULL_RED, lw=0.9, ls=ls, zorder=8)
            out["null_models"][f"{name} {lab}"] = dict(fu=m0, reopt=m1)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=NULL_RED, lw=0.9, ls=ls) for _, _, ls in NULL_MODELS],
              [lab for _, lab, _ in NULL_MODELS], fontsize=FS_S, frameon=False, loc="upper right",
              bbox_to_anchor=(1.02, 1.0), handlelength=1.6, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2,
              labelcolor=NULL_RED)
    num["reopt_violins"] = out


def row4(fig, axd, y_top, num):
    """j-k. j: macaque (Fu et al.'s Fig. 4 model). k: neurons without a peak, in reading
    order: the simulated Model C'' neuron (center and facilitatory-surround maps, MEI & fac. tile, size tuning), one
    recorded neuron (tile, size tuning), the median schematic of the recorded neurons. The surround-modulation violins
    (seven kinds of surround) are no longer drawn; their numbers stay in num["surround_modulation"] for the text."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
    prof, _, _ = FP.load_profiles()
    W, H = fig.get_figwidth(), fig.get_figheight()
    # numbers only: modulation by each kind of surround (neurons with a peak)
    rows = [r for r in FP.load_natural() if "scr_of_best" in r and "grating_iso" in r]
    sm = num.setdefault("surround_modulation", dict(n=len(rows)))
    for k_ in ("fac", "sup", "nat_best", "scr_of_best", "random", "grating_iso", "grating_ortho"):
        v = np.array([r[k_] for r in rows], float)
        sm[k_] = dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                      share_pos=float(np.mean(v > 0)))
    # j: macaque
    panel_k(fig, axd, 0.1, y_top + 0.62, num.setdefault("j_macaque", {}), tk=0.82, letter="j", letter_x=0.025)  # tiles start at h's maps (x 0.3)
    # k: simulated neuron, recorded neuron, summary of the recorded neurons
    kn = num.setdefault("k_no_peak", {})
    tm, w, t = 0.9, 0.9, 0.9  # larger maps and tiles
    xm = 5.45  # simulated neuron's maps column, left of its tile (recorded neuron + schematic first, then simulated)
    top = y_top - 0.15
    maps = [(xm, top - tm, tm, tm), (xm, top - 2 * tm - 0.27, tm, tm)]  # center map level with the simulated tile
    fig.text((xm + tm / 2) / W, (top - 2 * tm - 0.33) / H, "Simulated neuron,\nmixed-orientation\nfacilitatory surround",
             fontsize=FS_S, color=INK, ha="center", va="top", linespacing=1.1)  # at the bottom
    xs = (2.72, 6.55)  # recorded at xs[0], simulated (maps at xm) at xs[1]; schematic + violins between
    n_ax = len(fig.axes)
    fs_columns(fig, axd, prof, ["26865-5-17:u6572"], xs, w, top, t, y_top - 2.42, kn, sim_first=False, sim_maps=maps,
               sim_title="Simulated neuron", rec_title="Recorded neuron")
    xt_rec = xs[0] + (w - t) / 2
    rec_tile = next(a for a in fig.axes[n_ax:] if abs(a.get_position().x0 * W - xt_rec) < 0.02
                    and a.get_position().height * H < t + 0.05)
    upd = K_SCH_UPD  # 0.02 = f's scale; smaller: room for the re-opt. violins below
    sw, shh = upd * (SCH_X[1] - SCH_X[0]), upd * (SCH_Y[1] - SCH_Y[0])
    xsch = 3.85  # right of the recorded neuron (recorded neuron + schematic first, simulated neuron last)
    # centred vertically on k (tiles top to the curves' x label), title above and key below included
    y_sch = top - 0.1 - shh  # top of k, title level with the tile titles
    sch_lo = axd(xsch, y_sch, sw, shh)  # level with the curves
    x_div = (xsch + sw + xm) / 2  # dotted line between the recorded neurons' block and the simulated neuron
    fig.add_artist(plt.Line2D([x_div / W] * 2, [(top + 0.2) / H, (y_top - 2.62) / H], color=INK2, lw=0.6,
                              ls=(0, (1, 2)), transform=fig.transFigure))
    from matplotlib.lines import Line2D
    kb = axd(xsch + 0.14, y_sch - 0.26, sw - 0.14, 0.3)  # clear of the curve's x label; up 0.1
    kb.set_xlim(*SCH_X), kb.set_ylim(0, 1), kb.axis("off")
    kb.plot([SCH_X[0], SCH_X[0] + 10], [0.35, 0.35], color=INK, lw=1.2, solid_capstyle="butt")
    kb.text(SCH_X[0] + 5, 0.45, "10°", fontsize=FS_S, color=INK, ha="center", va="bottom")
    kb.legend([Line2D([], [], color=VIVO, lw=1.0), Line2D([], [], color=SRF_LIGHT, ls=(0, (1, 1.2)), lw=1.0)],
              ["MRF", "sRF$_{high}$"], fontsize=FS_S, frameon=False, ncol=2, loc="center left",
              bbox_to_anchor=(0.22, 0.4), handlelength=1.4, handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
    size_schematic(sch_lo, kn, "lo")
    k_reopt_violins(axd(xsch + 0.42, y_top - 2.36, sw - 0.5, (y_sch - 0.42) - (y_top - 2.36)), kn)
    sch_lo.set_title("Recorded neurons\nwithout size-tuning peak", fontsize=FS_S, color=INK, pad=9, linespacing=1.1)
    arr = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=INK2, lw=0.8, shrinkA=2, shrinkB=2,
               mutation_scale=10, zorder=10)
    fig.add_artist(ConnectionPatch((0.12, 0.9), (1.0, 0.5), "axes fraction", "axes fraction", axesA=sch_lo,
                                   axesB=rec_tile, connectionstyle="arc3,rad=-0.3", **arr))  # from the disk
    fig.text(2.6 / W, (y_top - 0.02) / H, "k", fontsize=10, fontweight="bold", color=INK, va="top")


def compose_rework(args, rows, ok, sel10, sel5, out, upto=2):
    """The figure, built row by row (upto = last row built). Writes <out>/figure1.{png,pdf} and the panel
    numbers <out>/figure1.json."""
    W_ = W_FIG
    hs = [HEAD_H - 0.07 + TOP_H, HEAD_H + ROW2_H,  # row 1 closer to its heading
           HEAD_H + ROW3_H, 2.3 * HEAD_H + ROW4_H][:upto]  # row 4: three-line headings
    H_ = sum(hs)
    fig = plt.figure(figsize=(W_, H_))
    y = H_
    row_heading(fig, y - 0.02, HEADINGS[1])
    ya = y - hs[0]
    ax = lambda x, y_, w, h: fig.add_axes([x / W_, (y_ + ya) / H_, w / W_, h / H_])  # noqa: E731
    nb, num_c = abc_row(args, rows, ok, sel10, sel5, fig, ax, W_, H_, label_top=y - HEAD_H + 0.07 - 0.03)
    num = dict(b3=nb["b3"], b_plateau=nb.get("b_plateau"), c=num_c)
    y -= hs[0]
    axd = lambda x, y_, w, h: fig.add_axes([x / W_, y_ / H_, w / W_, h / H_])  # noqa: E731
    from matplotlib.lines import Line2D
    sep = dict(color="#8c8c8c", lw=0.6,  # darker
               transform=fig.transFigure)  # fine grey separators
    hline = lambda yy, x0=0.003, x1=W_ - 0.003: fig.add_artist(Line2D([x0 / W_, x1 / W_], [yy / H_, yy / H_], **sep))  # noqa: E731
    X_JK = 0.3 + 3 * H_TH + 2 * 0.05  # j | k: in line with the right edge of h's maps
    if upto >= 2:
        hline(y)
        row_heading(fig, y - 0.16, HEADINGS[2])  # close to its panels
        dn = {}
        row2(fig, axd, y - HEAD_H + 0.09, dn)  # d-g letters just under the heading
        num["row2"] = dn
        y -= hs[1]
    if upto >= 3:
        hline(y)
        row_heading(fig, y - 0.16, HEADINGS[3])  # close to its panels
        n3 = {}
        row3(fig, axd, y - HEAD_H - 0.12, n3)
        num["row3"] = n3
        y -= hs[2]
    if upto >= 4:
        hline(y, x0=X_JK)  # step: j sits under row 3, left of the vertical line
        fig.add_artist(Line2D([X_JK / W_, X_JK / W_], [0.04 / H_, y / H_], **sep))
        for x_, t_ in HEADINGS4:
            fig.text(x_ / W_, (y - 0.19) / H_, t_, fontsize=FS_L + 0.4, fontweight="bold", color=INK, va="top",
                     linespacing=1.1)
        n4 = {}
        row4(fig, axd, y - 2.3 * HEAD_H - 0.12, n4)
        num["row4"] = n4
        y -= hs[3]
    style()
    if upto < 4:  # partial previews never replace the full figure or its numbers
        fig.savefig(out / f"figure_rework_upto{upto}.png")
        print("->", out / f"figure_rework_upto{upto}.png")
        return
    (out / "figure1.json").write_text(json.dumps(num, indent=1, default=float))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure1.{ext}")
    print("->", out / "figure1.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-rel", type=float, default=0.5, help="dot-map reliability above which a neuron's MRF counts")
    ap.add_argument("--upto", type=int, default=4, help="last row built (1-4)")
    args = ap.parse_args()
    style()
    rows = FP.load_rows()
    ok = [r for r in rows if r.get("ok") and r["rel"] > args.min_rel]
    S = RI.invivo_summary()  # data release: the 222 neurons of the selection
    c = S["criteria"]
    fast = [(s, u, r) for s, d in S["scans"].items() if d.get("protocol") == "fast" for u, r in d["units"].items()]
    sel10 = [t for t in fast if MA.selected(t[2], 10.0, c["min_resp_rel"], c["min_map_rel"])]
    sel5 = [t for t in fast if MA.selected(t[2], 5.0, c["min_resp_rel"], c["min_map_rel"])]
    compose_rework(args, rows, ok, sel10, sel5, results("figures"), upto=args.upto)


if __name__ == "__main__":
    main()
