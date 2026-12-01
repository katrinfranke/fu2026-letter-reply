"""Write regression/baseline_manifest.json: the frozen state of the original run that this repository is checked against.

    .venv/bin/python regression/make_manifest.py --reads reads1.txt [reads2.txt ...] [--add]

Inputs: lists of absolute paths a build read (one per line; made with regression/readtrace.py, which runs a script and
logs every file it opens). Each file under FU26_BASELINE, FU26_DATA or the original repository is recorded with its
size and sha256, relative to its root. Outputs: the original run's figure and number files (OUTPUTS), hashed, and
their scalar values flattened into ``values`` so the target stays in this repository even if the baseline tree moves.
``--add`` keeps the entries already in the manifest (to extend it when numbers.py reads more files).
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from fu2026_letter_reply.paths import BASELINE, DATA, REPO

# the original working repository (not public); only needed to re-freeze a baseline
ORIGINAL_REPO = Path(os.environ.get("FU26_ORIGINAL_REPO", "/nonexistent"))
MANIFEST = REPO / "regression" / "baseline_manifest.json"
# the original run's outputs at the frozen tag: Figure 1, Fig. S1 and the files their numbers were taken from. The copies the checks
# compare with pixel by pixel are in regression/reference/ (Figure 1 and Fig. S1 png, Fig. S1 json); the manifest holds every output's sha256.
REFERENCE = REPO / "regression" / "reference"
OUTPUTS = ["figure_rework.png", "figure_rework.pdf", "final_figure_rework.json", "final_figure_ab.json", "final_figure_bc.json",
           "supp_figure_macaque_floor.png", "supp_figure_macaque_floor.pdf", "supp_figure_macaque_floor.json", "final_summary.json",
           "results_final.md"]


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def classify(p):
    """(root name, path relative to it) or None for files that are not inputs (interpreter, .env, egg-info)."""
    p = Path(os.path.realpath(p))
    for name, root in (("baseline", BASELINE), ("data", DATA), ("original_repo", ORIGINAL_REPO)):
        root = Path(os.path.realpath(root))
        if p.is_relative_to(root):
            rel = p.relative_to(root)
            if name == "original_repo" and rel.parts[0] != "docs":
                return None
            return name, str(rel)
    return None


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k)))
        return out
    if isinstance(obj, list) and len(obj) <= 16 and all(not isinstance(v, (dict, list)) for v in obj):
        return {prefix: obj}
    if isinstance(obj, list):
        return {}  # per-neuron arrays: covered by the file hash
    return {prefix: obj}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reads", nargs="+", required=True)
    ap.add_argument("--frozen", type=Path, required=True, help="folder with the original run's outputs at the tag (OUTPUTS)")
    ap.add_argument("--tag", required=True, help="tag of the original repository the outputs belong to")
    ap.add_argument("--add", action="store_true")
    args = ap.parse_args()
    manifest, tag, frozen = MANIFEST, args.tag, args.frozen
    assert BASELINE is not None, "set FU26_BASELINE"
    old = json.loads(manifest.read_text()) if args.add and manifest.exists() else {}
    inputs = {(e["root"], e["path"]): e for e in old.get("inputs", [])}
    paths = sorted({l.strip() for f in args.reads for l in Path(f).read_text().splitlines() if l.strip()})
    for p in paths:
        c = classify(p)
        if c is None or c in inputs or not Path(p).is_file():
            continue
        inputs[c] = dict(root=c[0], path=c[1], size=os.path.getsize(p), sha256=sha256(p))
        print(f"{c[0]:13s} {c[1]}", flush=True)
    outputs, values = [], {}
    for rel in OUTPUTS:
        p = frozen / rel
        outputs.append(dict(root="frozen", path=rel, size=p.stat().st_size, sha256=sha256(p)))
        if p.suffix == ".json":
            values[rel] = flatten(json.loads(p.read_text()))
    commit = subprocess.run(["git", "-C", str(ORIGINAL_REPO), "rev-parse", tag], capture_output=True,
                            text=True).stdout.strip()
    man = dict(
        made=time.strftime("%Y-%m-%d %H:%M"), baseline_tag=tag, original_commit=commit,
        roots=dict(baseline="FU26_BASELINE (results of the original run)", data="FU26_DATA", original_repo="the original working repository"),
        note="inputs = every file the original Fig. 1 build (final_figure_ab.py) and number summary (final_summary.py) "
             "read, traced with regression/readtrace.py; outputs = what they wrote (re-run byte-identical / "
             "pixel-identical when frozen); values = the outputs' scalars",
        inputs=sorted(inputs.values(), key=lambda e: (e["root"], e["path"])), outputs=outputs, values=values)
    manifest.write_text(json.dumps(man, indent=1, default=float))
    print(f"{len(man['inputs'])} inputs, {len(outputs)} outputs, "
          f"{sum(len(v) for v in values.values())} values -> {manifest}")


if __name__ == "__main__":
    main()
