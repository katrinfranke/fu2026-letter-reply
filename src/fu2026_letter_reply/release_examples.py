"""Readers of the example panels' part of the data release: ``tables/mouse_scans.csv``, ``arrays/examples.h5`` (one group per
example neuron of Figure 1, ``<scan>/u<unit_id>``) and ``arrays/mouse_reopt_images.h5`` (written by release/export_examples.py).
"""
from functools import lru_cache

import h5py
import numpy as np

from fu2026_letter_reply import release as R
from fu2026_letter_reply.paths import release_in


def image_statistics(scan):
    """(mean, SD) of the scan's images = the model's input units (tables/mouse_scans.csv)."""
    t = R.table("mouse_scans")
    r = t[t.scan == scan]
    if len(r) != 1:
        raise KeyError(f"scan {scan} is not in tables/mouse_scans.csv")
    return float(r.image_mean.iloc[0]), float(r.image_std.iloc[0])


def neuron_row(scan, u):
    """The neuron's row of tables/mouse_neurons.csv (Series); u = 'u1047' or 1047."""
    df = R.mouse_neurons()
    r = df[(df.scan == scan) & (df.unit_id == R.key_of(scan, u))]
    if len(r) != 1:
        raise KeyError(f"neuron {scan}:{u} is not in tables/mouse_neurons.csv")
    return r.iloc[0]


@lru_cache(maxsize=None)
def example(key):
    """One example neuron's group of arrays/examples.h5 as a dict: attributes (scalars) and datasets (arrays), plus ``row`` =
    the neuron's index in tables/mouse_neurons.csv. key = 'scan:u<unit_id>'."""
    s, u = key.split(":")
    with h5py.File(release_in("arrays", "examples.h5"), "r") as h:
        path = f"{s}/u{R.key_of(s, u)}"
        if path not in h:
            raise KeyError(f"{key} is not an example of the release (arrays/examples.h5); add it to EXAMPLES in release/export_examples.py")
        g = h[path]
        out = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in g.attrs.items()}
        out.update({k: g[k][()] for k in g})
    return out


def images(key):
    """The example's MEI, mask, surround composites (float32) from arrays/mouse_images.h5 and its size-tuning curves from
    arrays/mouse_size_tuning.h5, by the group's neuron_index; dict with mei, mask, facilitatory, suppressive, radii_deg,
    curve_100, curve_mei (the names of the working records)."""
    i = int(example(key)["neuron_index"])
    out = {k: R.array("mouse_images", v)[i] for k, v in (("mei", "mei"), ("mask", "mask"), ("facilitatory", "fac_surround"),
                                                           ("suppressive", "sup_surround"))}
    out.update(radii_deg=R.array("mouse_size_tuning", "radii_deg"), curve_100=R.array("mouse_size_tuning", "curve_100")[i],
               curve_mei=R.array("mouse_size_tuning", "curve_mei")[i])
    return out


def natural_example():
    """The natural-surround example of Figure 1i: (arrays dict with the names of the working cache: fac, sup, natural, outpaint_region,
    mask, disk; info dict: key, re-optimised modulations, the two natural surrounds' statistics)."""
    with h5py.File(release_in("arrays", "examples.h5"), "r") as h:
        found = [(s, u) for s in h for u in h[s] if "natural_fac" in h[s][u]]
    assert len(found) == 1, found
    s, u = found[0]
    key = f"{s}:{u}"
    e = example(key)
    arrays = dict(fac=e["natural_fac"], sup=e["natural_sup"], natural=e["natural_images"], outpaint_region=e["natural_region"],
                  mask=e["natural_mask"], disk=e["natural_disk"])
    na = [dict(pool_index=int(e["natural_pool_index"][k]), centre_ratio=float(e["natural_centre_ratio"][k]), r_fac=float(e["natural_r_fac"][k]),
               r_sup=float(e["natural_r_sup"][k]), mod=float(e["natural_mod_pct"][k])) for k in range(len(e["natural_pool_index"]))]
    first = dict(pool_index=na[0]["pool_index"], md5=str(e["natural_md5"]), trained=bool(e["natural_trained"]),
                 **{k: na[0][k] for k in ("centre_ratio", "r_fac", "r_sup", "mod")})
    info = dict(key=key, fac_reopt=float(e["natural_fac_reopt_pct"]), sup_reopt=float(e["natural_sup_reopt_pct"]), natural=first,
                outpaint={}, natural_all=na, outpaint_all=[])
    return arrays, info
