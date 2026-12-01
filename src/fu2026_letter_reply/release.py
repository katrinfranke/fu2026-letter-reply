"""Readers of the data release (tables/*.csv, arrays/*.h5; see release/export.py for the column definitions).

Everything the figure and the numbers need comes through here; nothing in this module reads the working results.
The release folder is ``paths.RELEASE`` (``FU26_RELEASE``).
"""
from functools import lru_cache

import h5py
import pandas as pd

from fu2026_letter_reply.paths import release_in


@lru_cache(maxsize=None)
def table(name):
    """tables/<name>.csv as a DataFrame."""
    return pd.read_csv(release_in("tables", f"{name}.csv"))


@lru_cache(maxsize=None)
def array(name, key):
    """arrays/<name>.h5[key] as an ndarray (axis 0 = neuron_index of tables/mouse_neurons.csv for mouse_*.h5)."""
    with h5py.File(release_in("arrays", f"{name}.h5"), "r") as h:
        return h[key][()]


@lru_cache(maxsize=None)
def mouse_neurons():
    """tables/mouse_neurons.csv with the per-neuron columns of tables/mouse_neurons_extra.csv (keyed by scan + unit_id)
    merged on; the extra columns are NaN where a neuron has no row there. Row order = neuron_index."""
    df = table("mouse_neurons")
    ex = table("mouse_neurons_extra")
    out = df.merge(ex, on=["scan", "unit_id"], how="left", validate="one_to_one")
    assert len(out) == len(df) and (out.neuron_index.to_numpy() == df.neuron_index.to_numpy()).all()
    return out


def neuron_index():
    """{(scan, 'u<unit_id>'): row} of tables/mouse_neurons.csv."""
    df = mouse_neurons()
    return {(s, f"u{u}"): i for i, (s, u) in enumerate(zip(df.scan, df.unit_id))}


def key_of(scan, u):
    """'u1047' or 1047 -> unit id as int."""
    return int(str(u).lstrip("u"))
