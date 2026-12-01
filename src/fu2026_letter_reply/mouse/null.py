"""Null-model twins (Fu et al.'s architecture trained on the Letter's model neurons): folders and loading.

Networks: models/null_fu/<scan>/<tag>/ (read from FU26_ROOT if retrained here, else FU26_DATA); results:
results/null_fu/<scan>/<tag>[_<suffix>] (written under FU26_ROOT; read file by file with ``null_input``, which falls back
to the baseline results).
"""
from fu2026_letter_reply.paths import inputs, models, models_out, results


def default_arch():
    return "fu"


def null_dirs(scan, tag, arch=None, suffix="", train=False):
    """(model folder, results folder). ``train=True``: the model folder this repository writes (created); otherwise
    the folder trained weights are read from."""
    _check(arch)
    mdir = models_out("null_fu", scan, tag) if train else models("null_fu", scan, tag)
    rdir = results("null_fu", scan, tag + (f"_{suffix}" if suffix else ""))
    for d in ([mdir] if train else []) + [rdir]:
        d.mkdir(parents=True, exist_ok=True)
    return mdir, rdir


def null_input(scan, tag, name, suffix=""):
    """Read path of one result file of a null model (null_pipeline.json, images.npz; overlay per file, see
    paths.inputs: a stage re-run here may hold null_pipeline.json while images.npz is still the baseline's)."""
    return inputs("null_fu", scan, tag + (f"_{suffix}" if suffix else ""), name)


def null_results_root(scan, arch=None):
    """Read root of one scan's null results (overlay; see paths.inputs)."""
    _check(arch)
    return inputs("null_fu", scan)


def null_twin(scan, model_dir, n_neurons, arch=None, device="cuda"):
    _check(arch)
    from fu2026_letter_reply.mouse.fu_twin import FuTwin
    return FuTwin(scan, device=device, model_dir=model_dir, n_neurons=n_neurons)


def _check(arch):
    if arch not in (None, "fu"):
        raise ValueError(f"only Fu et al.'s architecture ('fu') is part of this repository, not {arch!r}")
