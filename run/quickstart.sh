#!/usr/bin/env bash
# Quick start: rebuild Figure 1, Figure S1 and every number of the reply from the data release and compare them with the original run.
# CPU only, no model weights; a minute or two after the download.
#
#   bash run/quickstart.sh                        # downloads the release (169 MB) and unpacks it into work/release/
#   bash run/quickstart.sh <release.tar.gz>       # a tarball already downloaded
#   bash run/quickstart.sh <unpacked folder>      # a release already unpacked
#
# Results: work/quickstart/figure1.{png,pdf,json}, figS1.{png,pdf,json}, numbers.json; the last lines printed say whether the
# figures are pixel-identical to regression/reference/figure_rework.png and supp_figure_macaque_floor.png (figS1.json equal to
# supp_figure_macaque_floor.json) and the numbers equal regression/numbers_expected.json.
main() {
  set -euo pipefail
  cd "$(dirname "$0")/.."
  NAME=fu2026_letter_reply_release
  URL=https://github.com/katrinfranke/fu2026-letter-reply/releases/download/letter-release/$NAME.tar.gz
  SRC=${1:-}
  if [ -z "$SRC" ]; then
    mkdir -p work
    SRC=work/$NAME.tar.gz
    if [ ! -f "$SRC" ]; then
      echo "downloading $URL"
      curl -fL --retry 3 -o "$SRC.part" "$URL"
      mv "$SRC.part" "$SRC"
    fi
  fi
  if [ -d "$SRC" ]; then
    REL=$SRC
  else
    REL=work/release   # the default FU26_RELEASE, so figures/fig1.py and numbers.py also run by hand afterwards
    if [ ! -d "$REL/tables" ]; then
      mkdir -p "$REL"
      tar -xzf "$SRC" -C "$REL" --strip-components=1
    fi
  fi
  [ -x .venv/bin/python ] || uv sync
  .venv/bin/python regression/release_check.py --release "$REL" --out work/quickstart
}
main "$@"
exit $?
