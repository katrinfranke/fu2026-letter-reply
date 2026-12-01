#!/usr/bin/env bash
# Figure 1, Figure S1, numbers.json (and the regression check against the original run), CPU only, about 1.5 min.
#
#   bash run/figures.sh            # FU26_ROOT / FU26_RELEASE from .env
#
# Reads the data release (FU26_RELEASE, default FU26_ROOT/release); writes FU26_ROOT/results/figures/figure1.{png,pdf,json},
# figS1.{png,pdf,json} and FU26_ROOT/results/numbers.json; then regression/check.py compares with the original run.
main() {
  set -euo pipefail
  cd "$(dirname "$0")/.."
  export HDF5_USE_FILE_LOCKING=FALSE
  PY=${PY:-.venv/bin/python}
  $PY figures/fig1.py
  $PY figures/figS1.py
  $PY -m fu2026_letter_reply.numbers
  $PY regression/check.py
}
main "$@"
exit $?
