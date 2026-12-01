"""Compare this repository's Figure 1, Fig. S1 and numbers.json with the original run.

    .venv/bin/python regression/check.py [--root <FU26_ROOT>]

Figure: figure1.json against the values of the original final_figure_rework.json frozen in baseline_manifest.json
(every scalar equal, apart from the keys in REMOVED, which belong to analyses the letter does not use); figure1.png
against the original figure_rework.png pixel by pixel: the copy in regression/reference (FU26_FROZEN overrides)
(the original results tree kept changing after the tag), checked against its sha256 in the manifest. Exit code 1 on
any difference. Fig. S1: figS1.{png,json} against the frozen supp_figure_macaque_floor.{png,json} (sha256 in the manifest).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "regression"))
from make_manifest import MANIFEST, REFERENCE, flatten  # noqa: E402

from fu2026_letter_reply.paths import ROOT  # noqa: E402

# tag-state outputs of the original run (see README.txt there); hashes in the manifest
FROZEN = Path(os.environ.get("FU26_FROZEN", REFERENCE))

# Keys of the original figure json that this repository no longer writes, with the reason.
REMOVED = {
    r"^row3/i/outpaint(_other_neuron)?/": "our diffusion outpaintings (t250_s1_pooled20): computed but not drawn in Fig. 1i "
                                          "and not cited in the letter; the plan leaves them out",
    r"^row3/i/clipped/outpaint$": "same",
    r"^row3/i/p_text/outpaint$": "same",
}


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (np.isnan(a) and np.isnan(b))
    return a == b


def check_figure(root):
    ok = True
    man = json.loads(MANIFEST.read_text())
    want = man["values"]["final_figure_rework.json"]
    got_p = root / "results" / "figures" / "figure1.json"
    got = flatten(json.loads(got_p.read_text()))
    removed = {k for k in want if any(re.search(p, k) for p in REMOVED)}
    missing = sorted(set(want) - set(got) - removed)
    extra = sorted(set(got) - set(want))
    diff = sorted(k for k in set(want) & set(got) if not same(want[k], got[k]))
    still = sorted(removed & set(got))
    print(f"figure1.json: {len(want)} original values, {len(removed)} removed on purpose, "
          f"{len(missing)} missing, {len(extra)} new, {len(diff)} different, {len(still)} removed keys still written"
)
    for k in missing[:20] + extra[:20] + still[:20]:
        print("   key", k)
    for k in diff[:40]:
        print(f"   {k}: original {want[k]!r} -> {got[k]!r}")
    ok &= not (missing or extra or diff or still)
    frozen = FROZEN / "figure_rework.png"
    sha = [o["sha256"] for o in man["outputs"] if o["path"].endswith("figure_rework.png")][0]
    if not frozen.exists():
        print(f"figure1.png: no frozen original at {frozen}; image not compared")
        ok = False
    elif hashlib.sha256(frozen.read_bytes()).hexdigest() != sha:
        print(f"figure1.png: {frozen} does not match the manifest's sha256")
        ok = False
    else:
        a = np.asarray(Image.open(frozen))
        b = np.asarray(Image.open(root / "results" / "figures" / "figure1.png"))
        if a.shape != b.shape:
            print(f"figure1.png: shape {b.shape} vs original {a.shape}")
            ok = False
        else:
            d = (a != b).any(-1)
            n = int(d.sum())
            print(f"figure1.png: {n} pixels differ from the frozen figure_rework.png")
            ok &= n == 0
    return ok


def check_figs1(root):
    """Fig. S1 (figS1.png / figS1.json) against the frozen supp_figure_macaque_floor.{png,json} (regression/reference; sha256 in the
    manifest): every pixel and every json value equal."""
    ok = True
    man = json.loads(MANIFEST.read_text())
    for name, got_name in (("supp_figure_macaque_floor.png", "figS1.png"), ("supp_figure_macaque_floor.json", "figS1.json")):
        frozen = FROZEN / name
        sha = [o["sha256"] for o in man["outputs"] if o["path"].endswith(name)][0]
        got_p = root / "results" / "figures" / got_name
        if not frozen.exists() or hashlib.sha256(frozen.read_bytes()).hexdigest() != sha:
            print(f"{got_name}: frozen {frozen} missing or not the manifest's sha256")
            ok = False
        elif not got_p.exists():
            print(f"{got_name}: not found at {got_p} (run figures/figS1.py)")
            ok = False
        elif name.endswith(".png"):
            a, b = np.asarray(Image.open(frozen)), np.asarray(Image.open(got_p))
            n = int((a != b).any(-1).sum()) if a.shape == b.shape else -1
            print(f"{got_name}: {n if n >= 0 else 'shape ' + str(b.shape) + ' vs ' + str(a.shape)} pixels differ from the frozen {name}")
            ok &= n == 0
        else:
            want, got = flatten(json.loads(frozen.read_text())), flatten(json.loads(got_p.read_text()))
            diff = sorted(k for k in set(want) | set(got) if k not in want or k not in got or not same(want[k], got[k]))
            print(f"{got_name}: {len(want)} frozen values, {len(diff)} different or missing")
            for k in diff[:20]:
                print(f"   {k}: frozen {want.get(k)!r} -> {got.get(k)!r}")
            ok &= not diff
    return ok


def check_numbers(root):
    """numbers.json result values (as printed) against regression/numbers_expected.json."""
    p = root / "results" / "numbers.json"
    if not p.exists():
        print(f"numbers.json: not found at {p} (run python -m fu2026_letter_reply.numbers)")
        return False
    got = json.loads(p.read_text())
    want = json.loads((REPO / "regression" / "numbers_expected.json").read_text())["values"]
    diff = sorted(k for k in want if got.get(k, {}).get("printed") != want[k])
    letter = sorted(k for k, v in got.items() if v.get("match") is False)
    print(f"numbers.json: {len(want)} result values, {len(diff)} differ from the expected ones; "
          f"{len(letter)} differ from the letter (known list: docs/numbers.md)")
    for k in diff[:40]:
        print(f"   {k}: expected {want[k]!r} -> {got.get(k, {}).get('printed')!r}")
    return not diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--no-s1", action="store_true", help="skip Fig. S1")
    args = ap.parse_args()
    ok = check_figure(args.root)
    ok &= args.no_s1 or check_figs1(args.root)
    ok &= check_numbers(args.root)
    print("REGRESSION OK" if ok else "REGRESSION DIFFERS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
