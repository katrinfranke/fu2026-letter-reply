"""Command-line plumbing shared by the analysis scripts: --species / --dataset -> Dataset and twin.

Mouse datasets are Fu et al.'s models: ``<scan>_fu[_suffix]``; a suffix ``_seedsib`` (seed sibling) or ``_sib``
(configuration sibling) selects the held-out evaluator. Macaque: the shipped V1 twin of Fu et al. (Fig. 4), or its seed sibling for datasets ending in _seedsib.
"""
import argparse
import re
import time

from fu2026_letter_reply.common.records import Dataset


def parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--species", required=True, choices=("macaque", "mouse"))
    ap.add_argument("--dataset", default=None,
                    help="macaque: fu2026_v1 (default); mouse: <scan>_fu[_suffix] (Fu et al.'s models)")
    return ap


def dataset(args):
    if args.species == "macaque":
        from fu2026_letter_reply.macaque import DATASET
        return Dataset("macaque", args.dataset or DATASET)
    if not args.dataset:
        raise SystemExit("--dataset <scan>_fu[_suffix] is required for the mouse")
    return Dataset("mouse", args.dataset)


def twin(args, device="cuda"):
    if args.species == "macaque":
        from fu2026_letter_reply.macaque.twin import MacaqueTwin
        return MacaqueTwin(device=device, role="seedsib" if (args.dataset or "").endswith("_seedsib") else "shipped")
    from fu2026_letter_reply.mouse.fu_twin import FuTwin
    # held-out evaluator copies of a dataset: _seedsib = the seed sibling, _sib = the configuration sibling
    role = "seedsib" if args.dataset.endswith("_seedsib") else "sibling" if args.dataset.endswith("_sib") else "cnn"
    return FuTwin(parse_mouse_dataset(args.dataset)[0], device=device, role=role)


def add_good_mrf(ap):
    ap.add_argument("--good-mrf", action="store_true",
                    help="only neurons whose 100%% sparse-noise fit (record mrf['100']) is good")


def good_mrf(rec):
    """True when the record's 100% sparse-noise fit, which centres everything downstream, is good (error < 0.2).
    A failed fit at a lower contrast only drops that contrast's MRF (size_comparison.py)."""
    return bool(rec.get("mrf", {}).get("100", {}).get("good"))


def ids(ds, args):
    """The dataset's neuron ids, only those with a good 100% sparse-noise fit under ``--good-mrf``."""
    out = ds.ids()
    if getattr(args, "good_mrf", False):
        out = [i for i in out if good_mrf(ds.load(i, arrays=False))]
    return out


FU_RE = r"^(?P<scan>\d+-\d+-\d+)_fu(?:_.*)?$"


def is_fu_dataset(name):
    """'26865-5-17_fu' and its derived sets ('26865-5-17_fu_mrf_gsf'): Fu et al.'s original models."""
    return re.match(FU_RE, name.rsplit("/", 1)[-1]) is not None


def parse_mouse_dataset(name):
    """Fu et al.'s sets ('26865-5-17_fu[_...]') -> ('26865-5-17', 10.0): their MEIs and surrounds used step 10."""
    fu = re.match(FU_RE, name.rsplit("/", 1)[-1])
    if not fu:
        raise SystemExit(f"mouse dataset names look like <scan>_fu[_suffix], not {name!r}")
    return fu["scan"], 10.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
