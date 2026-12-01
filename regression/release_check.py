"""Rebuild Figure 1, Figure S1 and numbers.json from the data release and compare them with the original run.

    uv run python regression/release_check.py --release <release folder> [--out <folder>] [--keep]

1. Verifies the release against its MANIFEST.tsv (sha256 of every file).
2. Runs figures/fig1.py, figures/figS1.py and fu2026_letter_reply.numbers in a fresh, empty FU26_ROOT (so no stale output can pass),
   with every file they open logged (regression/readtrace.py). On a machine that also has the original results (FU26_BASELINE /
   FU26_DATA), any file read from there instead of the release is listed and fails the check; for a complete release the list is empty.
3. regression/check.py compares the figures (pixel-identical to regression/reference/figure_rework.png and
   supp_figure_macaque_floor.png, figS1.json equal to supp_figure_macaque_floor.json) and the numbers (regression/numbers_expected.json).

--out copies figure1.png / .pdf / .json, figS1.png / .pdf / .json and numbers.json to a folder; --keep keeps the whole scratch FU26_ROOT.
--rebuild-macaque (lab only) also re-exports the macaque tables and arrays from the working results and compares them with the release.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--keep", action="store_true", help="keep the scratch FU26_ROOT")
    ap.add_argument("--out", type=Path, help="copy figure1.png / .pdf / .json, figS1.png / .pdf / .json and numbers.json to this folder")
    ap.add_argument("--rebuild-macaque", action="store_true",
                    help="also re-export the macaque tables / arrays from the working results (FU26_ROOT / FU26_BASELINE of the calling environment) "
                         "and compare them with the release")
    args = ap.parse_args()
    if not (args.release / "tables").is_dir():
        sys.exit(f"{args.release} is not an unpacked data release (no tables/ folder); unpack the tar.gz first")
    verify_manifest(args.release)
    tmp = Path(tempfile.mkdtemp(prefix="fu26_release_check_"))
    env = dict(os.environ, FU26_ROOT=str(tmp), FU26_RELEASE=str(args.release.resolve()), HDF5_USE_FILE_LOCKING="FALSE",
               FU26_ORIGINAL_REPO="/nonexistent")
    py = sys.executable
    reads = set()
    for name, script, extra in (("figure", REPO / "figures" / "fig1.py", []), ("figure S1", REPO / "figures" / "figS1.py", []),
                                ("numbers", REPO / "src" / "fu2026_letter_reply" / "numbers.py", [])):
        log = tmp / f"reads_{name.replace(' ', '_')}.txt"
        r = subprocess.run([py, str(REPO / "regression" / "readtrace.py"), str(log), str(tmp / "redirect"), str(script), *extra],
                           env=env, cwd=REPO, capture_output=True, text=True)
        print(f"{name}: exit {r.returncode}")
        if r.returncode:
            print(r.stderr[-1500:])
            sys.exit(1)
        reads |= set(log.read_text().split())
    # roots of the original results / inputs, where this machine has them (FU26_DATA, FU26_BASELINE; from the environment or .env)
    from fu2026_letter_reply.paths import BASELINE, DATA
    roots = [os.path.realpath(r) + os.sep for r in (DATA, BASELINE) if r]
    def under(p):
        """Path relative to the original root it lies under, or None."""
        q = os.path.realpath(p)
        return next((q[len(r):] for r in roots if q.startswith(r)), None)

    left = [p for p in reads if under(p) is not None]
    kinds = Counter(re.sub(r"[0-9]{5}-[0-9]+-[0-9]+", "<scan>", re.sub(r"/u?[0-9]+\.(json|npz)$", "/<unit>.\\1", under(p))) for p in left)
    print(f"{len(left)} files still read from the original results / inputs ({len(kinds)} kinds):")
    for k, n in sorted(kinds.items()):
        print(f"  {n:4d}  {k}")
    if left:
        print(f"FAIL: {len(left)} files are read from the original results (figures / numbers must read the release only)")
    rebuilt_ok = rebuild_macaque(args.release, tmp) if args.rebuild_macaque else True
    r = subprocess.run([py, str(REPO / "regression" / "check.py"), "--root", str(tmp)], env=env, cwd=REPO)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        outs = [f"figures/{n}.{e}" for n in ("figure1", "figS1") for e in ("png", "pdf", "json")] + ["numbers.json"]
        for f in outs:
            shutil.copy2(tmp / "results" / f, args.out / Path(f).name)
        print(f"outputs: {args.out.resolve()} ({', '.join(Path(f).name for f in outs)})")
    if args.keep:
        print(f"scratch root: {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(int(r.returncode != 0 or bool(left) or not rebuilt_ok))


def verify_manifest(release):
    """Every file of the release against the size and sha256 in its MANIFEST.tsv."""
    man = release / "MANIFEST.tsv"
    if not man.exists():
        print("release: no MANIFEST.tsv, files not verified")
        return
    bad, n = [], 0
    for line in man.read_text().splitlines()[1:]:
        rel, size, sha = line.split("\t")
        f, n = release / rel, n + 1
        if not f.is_file() or f.stat().st_size != int(size) or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            bad.append(rel)
    if bad:
        sys.exit(f"release: {len(bad)} of {n} files differ from MANIFEST.tsv (incomplete download?): {', '.join(bad[:5])}")
    print(f"release: {n} files, all equal to MANIFEST.tsv")


def datasets(h):
    """{path: dataset} of every dataset in an open HDF5 file, groups included (arrays/macaque_outpaint.h5 is <unit>/<idx>)."""
    out = {}
    h.visititems(lambda name, o: out.__setitem__(name, o) if hasattr(o, "dtype") else None)
    return out


def rebuild_macaque(release, tmp):
    """Re-export the macaque part from the working results into a scratch release and compare every macaque table / array with ``release``."""
    import h5py
    import numpy as np
    import pandas as pd
    new = tmp / "macaque_rebuild"
    (new).mkdir()
    (new / "data_dictionary.csv").write_bytes((release / "data_dictionary.csv").read_bytes())
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), HDF5_USE_FILE_LOCKING="FALSE")
    r = subprocess.run([sys.executable, str(REPO / "release" / "export_macaque.py"), "--release", str(new)], env=env, cwd=REPO, capture_output=True, text=True)
    if r.returncode:
        print("macaque rebuild failed:\n" + r.stderr[-1500:])
        return False
    ok, n = True, 0
    for p in sorted((new / "tables").glob("macaque_*.csv")):
        n += 1
        same = pd.read_csv(p).equals(pd.read_csv(release / "tables" / p.name))
        ok &= same
        print(f"macaque rebuild: {p.name} {'equal' if same else 'DIFFERENT'}")
    for p in sorted((new / "arrays").glob("macaque_*.h5")):
        n += 1
        with h5py.File(p) as a, h5py.File(release / "arrays" / p.name) as b:
            da, db = datasets(a), datasets(b)
            same = set(da) == set(db) and all(da[k].dtype == db[k].dtype and np.array_equal(da[k][()], db[k][()], equal_nan=True) for k in da)
        ok &= same
        print(f"macaque rebuild: {p.name} {'equal' if same else 'DIFFERENT'}")
    dd, old = pd.read_csv(new / "data_dictionary.csv", keep_default_na=False), pd.read_csv(release / "data_dictionary.csv", keep_default_na=False)
    key = lambda d: d.sort_values(["table", "column"]).reset_index(drop=True)  # noqa: E731  # order of the rows does not matter
    same = key(dd).equals(key(old))
    print(f"macaque rebuild: data_dictionary.csv {'equal' if same else 'DIFFERENT'} ({n} files)")
    return ok and same


if __name__ == "__main__":
    main()
