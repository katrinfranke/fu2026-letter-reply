"""Colours, text sizes and matplotlib settings of Figure 1 (values as in the submitted figure; decisions dated)."""
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, RULE = "#0b0b0b", "#52514e", "#c9c8c3"
FS = 6.5  # base text size (pt)
FS_L, FS_S = 7.0, 6.0  # the figure's two text sizes (pt): labels / ticks, annotations
BLUES = ["#a9cef7", "#6fa8ec", "#2a78d6", "#154d94", "#0a2a5c"]  # SI groups: the only meaning of blue

VIVO, MODEL = "#b8470f", "#f39a5a"  # MRF: in vivo / ground truth dark orange, model light orange
MEIC = "#f2c14e"  # MEI (mask outline, violins)
MEI_TXT = "#9a7a1a"
SRF = "#6a4c93"  # in vivo summation field (Matisse2 peak); violet
SRF_LIGHT = "#c4a8f0"
SRF_LOW = "#35205c"  # sRF_low (dark purple); sRF_high = SRF  # sRF_high on the dark dot map (SRF too dark there)
FRAME = "#2b2b2b"  # outside the dot grid (not mapped)
SURC = "#e07b39"  # surround footprint outline
NULL_RED = "#d0202e"
E_GREY = "0.6"  # e violins grey
SI_LO_C, SI_HI_C = BLUES[1], BLUES[3]

VIOL_PCT = (2, 98)  # every violin in the figure is drawn over this percentile range; stats use all
SPAN = 120  # 8-bit display range of the stimulus tiles (black to white around grey)


def style():
    plt.rcParams.update({"font.size": FS_L, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "ytick.major.pad": 1.5,  # y label close to the numbers
                         "savefig.dpi": 300, "pdf.fonttype": 42})


def vplot(ax, data, positions, widths=0.5, bw_method=0.25, **kw):
    """ax.violinplot with the density estimated on all values (kernel factor bw_method, as violinplot) but drawn only
    between the VIOL_PCT percentiles. Returns violinplot's dict (bodies)."""
    from scipy.stats import gaussian_kde
    stats = []
    for v in data:
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        lo, hi = np.percentile(v, VIOL_PCT)
        c = np.linspace(lo, hi, 100)
        stats.append(dict(coords=c, vals=gaussian_kde(v, bw_method=bw_method)(c), mean=float(v.mean()),
                          median=float(np.median(v)), min=float(lo), max=float(hi)))
    kw.pop("showextrema", None)
    return ax.violin(stats, positions=positions, widths=widths, showextrema=False, **kw)
