"""The mouse per-neuron table, read from the data release (tables/mouse_neurons.csv): one row per neuron of the main
sample with the per-neuron measures the figure and the numbers use. Written by release/export.py (collector:
release/collect_table.py, which reads the working results).

Values are the seed sibling's (the held-out evaluator) unless a key says ``/paper`` (Fu et al.'s paper model, on which
MEIs and surrounds were optimised) or in vivo. Sizes are diameters in degrees; modulations in % of the response to the
masked MEI. Row keys are those of the original ``final_summary.load_mouse``; the release's column names are in
data_dictionary.csv.
"""
import numpy as np

from fu2026_letter_reply.config import FU_SCANS
from fu2026_letter_reply.release import mouse_neurons

# row key -> release column
KEYS = {"si": "si_100", "lo": "srf_low_deg", "hi": "srf_high_deg", "offset": "rf_to_mei_centre_deg", "mei": "mei_diameter_deg",
        "fac_size": "fac_surround_diameter_deg", "sup_size": "sup_surround_diameter_deg",
        "facilitatory/x0": "fac_mod_whole_pct", "facilitatory/x0/paper": "fac_mod_whole_paper_pct",
        "facilitatory/slope": "fac_mod_blank_srf_low_pct", "facilitatory/slope100": "fac_mod_blank_srf_high_pct",
        "suppressive/x0": "sup_mod_whole_pct", "suppressive/x0/paper": "sup_mod_whole_paper_pct",
        "suppressive/slope": "sup_mod_blank_srf_low_pct", "suppressive/slope100": "sup_mod_blank_srf_high_pct",
        "grating/iso": "grating_centre_iso_pct", "grating/ortho": "grating_centre_ortho_pct"}


def load_mouse():
    """One row per neuron (seed sibling unless named paper / in vivo) and the scans found."""
    df = mouse_neurons()
    cols = {k: df[c].to_numpy(float) for k, c in KEYS.items()}
    inc = df.mrf_included.to_numpy(bool)
    vx, vy, mx, my = (df[f"mrf_{w}_{a}_deg"].to_numpy(float) for w in ("vivo", "model") for a in ("x", "y"))
    vd, md = df.mrf_vivo_deg.to_numpy(float), df.mrf_model_deg.to_numpy(float)
    rows = []
    for i, (s, u) in enumerate(zip(df.scan, df.unit_id)):
        r = dict(scan=s, u=f"u{u}")
        r.update({k: float(v[i]) for k, v in cols.items()})
        if inc[i]:
            r.update(mrf_vivo=float(vd[i]), mrf_model=float(md[i]), mrf_vivo_xy=(float(vx[i]), float(vy[i])),
                     mrf_model_xy=(float(mx[i]), float(my[i])))
        rows.append(r)
    return rows, [s for s in FU_SCANS if s in set(df.scan)]
