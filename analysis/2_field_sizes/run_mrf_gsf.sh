#!/usr/bin/env bash
# Minimum response field, summation field and size comparison for one dataset, run on a fresh copy of it
# so the source records keep what they have.
#
#   analysis/2_field_sizes/run_mrf_gsf.sh macaque fu2026_v1 [N]     # all neurons -> fu2026_v1_mrf_gsf; N -> fu2026_v1_testN
#   analysis/2_field_sizes/run_mrf_gsf.sh mouse 26865-5-17_fu_top75_n150_slope [N]  # -> ..._mrf_gsf
#
# 1. sizes:   equal-area diameters of the MEI and the MEI + surround composites; the dataset's MEI contrast
#             (median RMS inside the MEI masks, as an equal-RMS sinusoid amplitude), over all its neurons
# 2. MRF:     sparse noise, every dot position once, bright and dark, on the middle of the pixel range: at 100%
#             (white and black; centres everything below) and at the MEI contrast. Map = sum of |response
#             change| over both polarities (--pooling abs; the signed sum, Luca's map, and the bright / dark maps
#             are fitted alongside, every dot's response is kept); 3-SD diameter (Fu et al.).
#             Dots: macaque 4 px (Luca), mouse 4 px (7.75 deg; Fu et al. in vivo 7 deg)
# 3. grating: preferred orientation / SF inside a fixed disk on the 100% MRF centre (rounded to the pixel, so
#             neurons share passes), searched separately at 100% and at the MEI contrast (macaque 1 deg, mouse
#             30 deg; Coen-Cagli et al. 2015, Nurminen et al. 2018)
# 4. GSF:     size tuning at the MEI contrast and at 100%, each with the grating preferred at that contrast;
#             DoG / RoG fits
# 5. compare: MEI and surround sizes against MRF and GSF per contrast
# Steps 3-5 leave out every neuron whose 100% sparse-noise fit fails (--good-mrf); a failed fit at the MEI
# contrast only drops that neuron's MEI-contrast MRF from the comparison.
# MACAQUE_PY / MOUSE_PY override the interpreter (default: the repository's .venv/bin/python if present, else python), e.g. a
# temporary copy of the environments on local disk when the network volume is slow; results still go to
# FU26_ROOT.
# The body is a function called on the last line, so bash parses the whole file before running:
# editing the script while it runs cannot shift what it executes.
main() {
  set -euo pipefail
  cd "$(dirname "$0")/../.."
  SPECIES=$1; SRC=$2; N=${3:-}
  DEFPY=python; [ -x .venv/bin/python ] && DEFPY=.venv/bin/python
  if [ "$SPECIES" = macaque ]; then
    PY=${MACAQUE_PY:-$DEFPY}
    WINDOW=1.0; RF_ARGS=(); GRATING_ARGS=(); TUNING_ARGS=()
    # MEI-sized windows (median 0.70 deg): Luca's grid (0.88-5.28 cpd, made for large gratings) put 35% of neurons at its
    # floor. Log grid matched to the mouse in cycles per window (mouse 0.01-0.16 cpd in its median 25.6 deg
    # window = 0.26-4.1 cycles -> 0.37-5.9 cpd here).
    [ "${GRATING_WINDOW:-fixed}" = mei ] && GRATING_ARGS=(--sf-min 0.37 --sf-max 5.9 --n-sf 21 --sf-log)
  else
    PY=${MOUSE_PY:-$DEFPY}
    WINDOW=30.0; RF_ARGS=(--dot-px 4); GRATING_ARGS=(--sf-min 0.01 --sf-max 0.16 --n-sf 21 --sf-log); TUNING_ARGS=(--radius-max 35)
  fi
  export HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  step() { local t=$(date +%s); echo "=== [$(date +%T)] ${*:2}"; "$@" 2>&1 | grep -v -i -E "warn|Loading weights|^Iter|^Final|HAMI" | tail -12; echo "    $(( $(date +%s) - t )) s"; }

  step $PY analysis/2_field_sizes/sizes.py --species "$SPECIES" --dataset "$SRC"
  if [ -n "$N" ]; then
    DS=${SRC}_test$N
    SUBSET=(--n "$N"); [ "$SPECIES" = macaque ] && SUBSET+=(--good-rf)
  else
    DS=${SRC}_mrf_gsf; SUBSET=()
  fi
  step $PY analysis/1_models/subset_dataset.py --species "$SPECIES" --dataset "$SRC" --to "$DS" "${SUBSET[@]}" --fresh
  A=(--species "$SPECIES" --dataset "$DS")
  step $PY analysis/2_field_sizes/rf_mapping.py "${A[@]}" --contrast 100 --primary --pooling abs "${RF_ARGS[@]}"
  step $PY analysis/2_field_sizes/rf_mapping.py "${A[@]}" --contrast mei --pooling abs "${RF_ARGS[@]}"
  # RF_CENTRE=mei: grating window and size tuning on the MEI mask's centroid instead of the 100% sparse-noise centre
  if [ "${RF_CENTRE:-sparse}" = mei ]; then step $PY analysis/2_field_sizes/set_mei_centre.py --species "$SPECIES" --dataset "$DS"; fi
  # MEI_GRATING=scaled: the 100% preferred grating, contrast scaled, for the MEI-contrast size tuning (no second search)
  if [ "${MEI_GRATING:-own}" = scaled ]; then GC="100"; GMODE=record; else GC="100 mei"; GMODE=own; fi
  for C in $GC; do
    if [ "${GRATING_WINDOW:-fixed}" = mei ]; then WIN=(--window mei); else WIN=(--window fixed --window-deg $WINDOW --round-centre); fi
    step $PY analysis/2_field_sizes/preferred_grating.py "${A[@]}" --good-mrf "${WIN[@]}" --contrast $C "${GRATING_ARGS[@]}"
  done
  step $PY analysis/2_field_sizes/size_tuning.py "${A[@]}" --good-mrf --contrasts mei 100 --grating $GMODE --redo \
    --phase "${ST_PHASE:-best}" "${TUNING_ARGS[@]}"
  step $PY analysis/2_field_sizes/fit_size_tuning.py "${A[@]}" --good-mrf
  step $PY analysis/2_field_sizes/size_comparison.py "${A[@]}" --good-mrf
  echo "DONE $DS"
}
main "$@"
exit $?
