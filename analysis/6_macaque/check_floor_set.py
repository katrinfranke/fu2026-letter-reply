"""Check the SF-floor set (fu2026_v1_floor_mrf_gsf) against the test that motivated it: its slope fields (summation_rule
.json: slope100 = sRF_high, slope = sRF_low) and SI must equal test_grating_screen_variants.json "floor".
Exit code 1 on a mismatch, so analysis/6_macaque/run.sh (stage P) stops before the re-optimisation.

    python analysis/6_macaque/check_floor_set.py
"""
import json
import os
import sys

import numpy as np

from fu2026_letter_reply.paths import inputs


def main():
    ds = os.environ.get("MACAQUE_DS", "fu2026_v1_floor_mrf_gsf")
    rule = json.loads(inputs("macaque", ds, "summation_rule.json").read_text())["neurons"]
    T = json.loads(inputs("macaque", "test_grating_screen_variants.json").read_text())["neurons"]
    dev = []
    for u, e in T.items():
        f, r = e["floor"], rule.get(u)
        if r is None:
            dev.append((u, "missing", np.inf))
            continue
        for k_test, k_rule in (("hi", "slope100"), ("lo", "slope"), ("si", "si100")):
            a, b = f[k_test], r[k_rule]
            if not (np.isnan(a) and (b is None or np.isnan(b))):
                dev.append((u, k_test, abs(a - (np.nan if b is None else b))))
    bad = [d for d in dev if not d[2] <= 1e-6]
    print(f"{ds}: {len(T)} neurons compared, max deviation {max(d[2] for d in dev if np.isfinite(d[2])):.2e}, "
          f"{len(bad)} mismatches {bad[:5]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
