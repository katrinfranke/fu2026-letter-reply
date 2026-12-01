#!/usr/bin/env bash
# Null models (stage L) and Model C'' simulated neurons (stage M); README.md in this folder: the commands and arguments
# that produced the reply's files, in their order.
#
#   bash analysis/5_null_models/run.sh [L] [M]           # default both; FU26_* roots from .env; GPU=<id> (default 0)
#   bash analysis/5_null_models/run.sh summaries         # only the CPU summaries over existing results (< 1 min)
#
# All on scan 26865-5-17 (geometry, images, trial split). Training writes FU26_ROOT/models/null_fu/26865-5-17/<tag>;
# everything else reads trained weights through paths.models (FU26_ROOT, else FU26_DATA) and results through
# paths.inputs (FU26_ROOT, else FU26_BASELINE). GPU steps: about 15 min per null twin, 20-35 min per pipeline stage,
# 1-2 h for the re-optimisations.
#
#   L  Models A (gauss), B (gauss_norm), C (gauss_fac5, beta 5; its filters and ring are reused by M): twin + held-out
#      sibling, Fu's pipeline on the twin (validate, protocol), blanking profile in slope-field units
#      (distance_profile_null_slope_sib.json, read by the letter), re-optimisation beyond sRF_low (null_reopt_slope[_sup]
#      .json: +20.4 / +18.0 -> +0.4 / -1.8; -21.2 / -23.3 -> -0.4 / -4.6), stronger Model B (null_strongb_summary.json),
#      and the calibration of the slope rule's 0.1%/deg (null_threshold_sweep.json, null_vs_fu_slope.json,
#      null_gt_threshold.json).
#   M  Model C'' (patchy ring, beta 1) and C (orthogonal ring, beta 1.2) on the simulated neurons themselves, no twins:
#      null_gt_panel.json, null_gt_beyond3s.json, null_gt_examples_n646.*, sim_neuron_wide_tuning_n646.json (Fig. 1k and
#      Methods).
#
# Upstream: stage G's analysis/4_surround_controls/distance_profile.py for the profiles; stage C's orientation_content.json
# of the nine main sets for the C'' ring probabilities (hard-coded in mouse/ground_truth.py; checked below).
main() {
  set -uo pipefail
  cd "$(dirname "$0")/../.."
  PY=${PY:-.venv/bin/python}
  export HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=${GPU:-0}
  STAGES=${*:-L M}
  log=$($PY -c 'from fu2026_letter_reply.paths import logs; print(logs())')/null_$(date +%Y%m%d_%H%M).log
  say() { echo "[$(date '+%F %T')] $*" | tee -a "$log"; }
  run() { local t=$(date +%s); say "START $*"; "$@" >> "$log" 2>&1; local rc=$?; say "END rc=$rc ($(( $(date +%s) - t )) s) $1 ${2:-} ${3:-}"; return $rc; }
  SIB=(--seeds 2718 3141 1618 4669 --out-suffix sib)
  say "stages: $STAGES; GPU $CUDA_VISIBLE_DEVICES"
  for st in $STAGES; do
    case $st in
      L) stage_l ;;
      M) stage_m ;;
      summaries) summaries ;;
      *) say "unknown stage $st"; return 1 ;;
    esac
  done
  say "ALL DONE"
}

flags() {  # null_train / null_pipeline flags of a tag
  case $1 in
    gauss) echo "--family gauss --arch fu" ;;
    gauss_norm) echo "--family gauss --normalization --arch fu" ;;
    gauss_fac5) echo "--family gauss --facilitation 5 --arch fu" ;;
    gauss_norm_x*) echo "--family gauss --normalization --pool-scale ${1#gauss_norm_x} --arch fu" ;;
  esac
}

null_model() {  # twin, held-out sibling (same synthetic responses, other seeds), Fu's pipeline on the twin
  local F; read -r -a F <<< "$(flags "$1")"
  run $PY -W ignore analysis/5_null_models/null_train.py "${F[@]}" || return 1
  run $PY -W ignore analysis/5_null_models/null_train.py "${F[@]}" "${SIB[@]}" || return 1
  run $PY -W ignore analysis/5_null_models/null_pipeline.py --stage validate "${F[@]}" || return 1
  run $PY -W ignore analysis/5_null_models/null_pipeline.py --stage protocol "${F[@]}" --contrasts mei 100
}

stage_l() {
  # 1. Models A, B (run_fu_null.sh; siblings run_fu_null_sibling.sh) and C (run_fu_null_modelc.sh;
  #    sibling run_fu_null_modelc_sib.sh).
  for t in gauss gauss_norm gauss_fac5; do null_model $t || say "FAILED $t"; done
  # 2. Calibration of the slope rule: blanking profiles of A and B under the fitted-peak field of that time
  #    (run_distance_profile_all.sh, null part; run_fu_null_sibling.sh). Dataset _fu_n150_mrf_gsf = the first rerun's
  #    26865-5-17 set (only its geometry is used with --no-fu; read from the baseline).
  run $PY -W ignore analysis/4_surround_controls/distance_profile.py --dataset 26865-5-17_fu_n150_mrf_gsf --no-fu --kinds facilitatory \
      --null-n 0 --stages 0 --out distance_profile_null_all
  run $PY -W ignore analysis/4_surround_controls/distance_profile.py --dataset 26865-5-17_fu_n150_mrf_gsf --no-fu --kinds facilitatory \
      --null gauss gauss_norm --null-n 0 --stages 0 --null-sibling sib --out distance_profile_null_all_sib
  # 3. The letter's profile: A, B, C in slope-field units on simulated neuron, twin and sibling
  #    (run_fu_null_modelc_sib.sh) -> distance_profile_null_slope_sib.json.
  run $PY -W ignore analysis/4_surround_controls/distance_profile.py --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf --no-fu --field slope \
      --kinds facilitatory --null gauss gauss_norm gauss_fac5 --null-n 0 --stages 0 --null-sibling sib \
      --out distance_profile_null_slope_sib
  # 4. Stronger Model B (run_fu_null_strongb.sh): pool-weight scale with median SI(100%) closest to 0.25 (-> 2).
  run $PY -W ignore analysis/5_null_models/null_calibrate_b.py
  local K; K=$($PY analysis/5_null_models/null_strongb_summary.py --choose --target-si 0.25 | tail -1)
  say "stronger Model B: pool scale $K -> tag gauss_norm_x$K"
  null_model "gauss_norm_x$K" || say "FAILED gauss_norm_x$K"
  run $PY -W ignore analysis/4_surround_controls/distance_profile.py --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf --no-fu --field slope \
      --kinds facilitatory --null "gauss_norm_x$K" --null-n 0 --stages 0 --null-sibling sib --out distance_profile_null_strongb_sib
  run $PY analysis/5_null_models/null_strongb_summary.py --tag "gauss_norm_x$K"
  # 5. Re-optimisation beyond the twin's slope-rule sRF_low (the suppressive version: panel g).
  run $PY -W ignore analysis/5_null_models/null_reopt_slope.py                     # facilitation -> null_reopt_slope.json
  run $PY -W ignore analysis/5_null_models/null_reopt_slope.py --objective min     # suppression -> null_reopt_slope_sup.json
  # 6. CPU summaries (the field-threshold scan on the simulated neurons, null_gt_threshold.py, runs in stage M).
  summaries
}

summaries() {  # CPU only, over existing results
  run $PY -W ignore analysis/5_null_models/null_threshold_sweep.py   # needs null_size_fits.json (original run's results; no script here makes it)
  run $PY -W ignore analysis/5_null_models/null_vs_fu_slope.py       # needs stage G's distance_profile_top75_slope_seedsib_<scan>.json
}

stage_m() {
  # The C'' ring's orientation probabilities (iso 0.30, oblique 0.45, orthogonal 0.21; ground_truth.FAC_PATCH_PROBS) are
  # the medians of the facilitatory surrounds' orientation content over the 1,350 main-sample neurons (stage C:
  # analysis/4_surround_controls/orientation_content.py). Check, CPU:
  run $PY - <<'EOF'
import numpy as np
from fu2026_letter_reply.common.records import Dataset
from fu2026_letter_reply.config import FU_SCANS, main_set
v = [x["facilitatory"]["shares"] for s in FU_SCANS for x in Dataset("mouse", main_set(s)).read_json("orientation_content.json").values()]
print(len(v), "neurons; median shares", {k: round(float(np.median([x[k] for x in v])), 3) for k in ("iso", "oblique", "orthogonal")})
EOF
  # Gains: surrounds optimised on six simulated neurons per model, C' / C'' at several gains -> C'' beta 1
  # matches Fu et al.'s whole-surround facilitation (+31%).
  run $PY -W ignore analysis/5_null_models/null_gt_surrounds.py
  run $PY -W ignore analysis/5_null_models/null_gt_surrounds.py --betas 1 --patch-betas 5 2 1 --tag _patches
  run $PY -W ignore analysis/5_null_models/null_gt_surrounds.py --betas 1 --patch-betas 2 1 --own-mei --tag _ownmei
  # Population: A, B, C (beta 5), C''; MRF with the dot protocol scaled to the simulated RFs (x 1.665); then
  # C at beta 1.2 (matched to Fu's +31%) with the scaled dots, merged into null_gt_panel.json.
  run $PY -W ignore analysis/5_null_models/null_gt_panel.py
  run $PY -W ignore analysis/5_null_models/null_gt_mrf_scaled.py
  run $PY -W ignore analysis/5_null_models/null_gt_panel.py --models "C (β 1.2)" --c-beta 1.2 --dot-scale 1.665
  # Field threshold (0.02-2 %/deg) on the simulated neurons (part of the 0.1%/deg calibration, stage L).
  run $PY -W ignore analysis/5_null_models/null_gt_threshold.py
  # Fig. 1k simulated neuron and population values, wide size tuning of that neuron (CPU, ~1 min).
  run $PY -W ignore analysis/5_null_models/null_gt_examples.py --neuron 646 --tag _n646
  run $PY -W ignore analysis/5_null_models/null_gt_beyond3s.py
  run $PY -W ignore analysis/5_null_models/sim_neuron_wide_tuning.py
}

main "$@"
exit $?
