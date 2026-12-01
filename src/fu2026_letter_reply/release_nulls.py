"""Readers of the release's null-model files (tables/null_*.csv, arrays/null_examples.h5, arrays/null_ground_truth.h5; written by
release/export_nulls.py). Nothing here reads the working results."""
from functools import lru_cache

import h5py

from fu2026_letter_reply import release
from fu2026_letter_reply.paths import release_in

TAGS = {"gauss": "A", "gauss_norm": "B", "gauss_fac5": "C''"}  # null_fu model folder -> Model name of the table


def models(model):
    """tables/null_models.csv rows of Model 'A', 'B' or "C''" (rows in the order of the original files)."""
    df = release.table("null_models")
    return df[df.model == TAGS.get(model, model)].reset_index(drop=True)


def patchy(model):
    """tables/null_patchy.csv rows of one variant ('A', 'B', 'C', "C''", 'C (β 1.2)'), in neuron order."""
    df = release.table("null_patchy")
    return df[df.model == model].reset_index(drop=True)


def sweep():
    return release.table("null_threshold_sweep")


def setup(item):
    df = release.table("null_setup")
    return df.set_index("item").value[item]


@lru_cache(maxsize=None)
def _h5(name):
    out = {}
    with h5py.File(release_in("arrays", f"{name}.h5"), "r") as h:
        for k, d in h.items():
            out[k] = d[()]
    return out


def examples():
    """arrays/null_examples.h5 as a dict (stimuli of the example neuron, curves, wide tuning curve, scalars)."""
    return _h5("null_examples")


def ground_truth():
    """arrays/null_ground_truth.h5 as a dict (param_*, filters, pool, pool_w, targets, achieved_reliability)."""
    return _h5("null_ground_truth")
