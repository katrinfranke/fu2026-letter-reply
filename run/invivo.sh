#!/usr/bin/env bash
# In vivo stages D, E, F, N (docs/stages_D-F_L-N.md): the commands and arguments that produced the letter's files.
#
#   bash run/invivo.sh [D] [E] [F] [N]          # default: all four; FU26_* roots from .env
#   EXTRACT=1 bash run/invivo.sh ...            # also the LAB-ONLY DataJoint extractions (needs ~/.dj_env)
#   GPU=0 bash run/invivo.sh F                  # GPU for the model steps (default 0)
#
#   D  in vivo MRF in Fu et al.'s mice: [lab] dot responses -> [GPU] the same dots on Fu's model -> dot-map fits (CPU,
#      ~3 min) -> summary. Fig. 1a-c, n 531.
#   E  in vivo size tuning (Matisse2, 5 mice): [lab] responses -> analysis (CPU, ~6 min) -> DoG fits -> direction
#      variants. Fig. 1b-c, n 222; Methods 0.62 / 0.71 / 0.76.
#   F  model size tuning with the in vivo noise: [lab] movies -> [GPU] optimal noise pattern in disks, 9 scans. Fig. 1c.
#   N  closed-loop tests: [lab] closed-loop responses -> [GPU] model sizes of the target neurons (tier 1 on Fu's stored
#      MEIs / surrounds) -> statistics (CPU, ~2 min). Whole-surround test 278 / 191, crop subset 169 / 96.
#
# Upstream (other drivers): the records of stage A/B (<scan>_fu, make_fu_records.py; <scan>_fu_top75_n150_*), the size
# protocol of stage C (pipeline/shared/run_mrf_gsf.sh and its steps). Every step reads through paths.inputs, so a stage
# can run alone against FU26_BASELINE. Log: $FU26_ROOT/logs/invivo_<date>.log.
main() {
  set -uo pipefail
  cd "$(dirname "$0")/.."
  PY=${PY:-.venv/bin/python}
  export HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=${GPU:-0}
  EXTRACT=${EXTRACT:-0}
  STAGES=${*:-D E F N}
  log=$($PY -c 'from fu2026_letter_reply.paths import logs; print(logs())')/invivo_$(date +%Y%m%d_%H%M).log
  say() { echo "[$(date '+%F %T')] $*" | tee -a "$log"; }
  run() { local t=$(date +%s); say "START $*"; "$@" >> "$log" 2>&1; local rc=$?; say "END rc=$rc ($(( $(date +%s) - t )) s) $1 ${2:-} ${3:-}"; return $rc; }
  lab() { if [ "$EXTRACT" = 1 ]; then run "$@"; else say "SKIP (lab only; EXTRACT=1 to run) $*"; fi; }
  if [ "$EXTRACT" = 1 ]; then set -a; . ~/.dj_env; set +a; fi
  ALL_SCANS="26426-11-19 26614-4-11 26614-7-12 26726-1-13 26865-5-17 26872-7-18 28340-2-18 28447-2-12 28543-3-18"
  say "stages: $STAGES; extraction: $([ "$EXTRACT" = 1 ] && echo yes || echo no); GPU $CUDA_VISIBLE_DEVICES"
  for st in $STAGES; do
    case $st in
      D) stage_d ;;
      E) stage_e ;;
      F) stage_f ;;
      N) stage_n ;;
      *) say "unknown stage $st"; return 1 ;;
    esac
  done
  say "ALL DONE"
}

stage_d() {
  # Original: scripts/mouse/run_invivo_dots.sh. The records only supply unit ids and model indices; the
  # letter's extracts named the sparse-noise-centred variant <scan>_fu_top75_n150_mrfc_mrf_gsf, which holds the same
  # neurons in the same order as the main set <scan>_fu_top75_n150_slope_mrf_gsf.
  for s in $ALL_SCANS; do
    lab $PY pipeline/extract/invivo_dot_responses.py "$s" --dataset "${s}_fu_top75_n150_mrfc_mrf_gsf"
  done
  for s in $ALL_SCANS; do run $PY pipeline/mouse/model_dot_responses.py "$s"; done              # GPU, role cnn
  for s in $ALL_SCANS; do run $PY -W ignore pipeline/mouse/dotmap_fits.py "$s" --boot 200 --workers 24; done
  run $PY -W ignore pipeline/mouse/dotmap_fit_summary.py $ALL_SCANS
}

stage_e() {
  # Extraction: the four fast scans, then 18023-5-5 and the four slow scans
  # (onset = second flip). The analysis takes every extracted scan (sorted); its random splits share one
  # generator (see matisse_size_analysis.py), so keep the scan list as it is.
  lab $PY pipeline/extract/matisse_size_extract.py 17601-7-4 17604-5-8 18799-4-18 18979-2-5 18023-5-5 \
      17601-4-8 17604-4-7 18023-3-13 17601-6-16
  run $PY -W ignore pipeline/mouse/matisse_size_analysis.py      # -> matisse_size/summary.json (map reliability >= 0.5, n 222)
  # map reliability >= 0.2 (n 389); the previous summary / fits / direction are kept as *_maprel05_20261130.json
  run $PY -W ignore pipeline/mouse/matisse_size_recut.py --min-map-rel 0.2 --archive summary_maprel05_20261130.json
  run $PY -W ignore pipeline/mouse/matisse_size_fit.py           # -> fits.json (DoG ratio 0.71)
  run $PY -W ignore pipeline/mouse/matisse_size_direction.py     # -> direction.json (preferred orientation 0.76)
  run $PY -W ignore pipeline/mouse/matisse_srf2x_crosstab.py     # -> srf2x_crosstab.json (sRF_high >= 2 x MRF against the peak; letter, first section)
}

stage_f() {
  lab $PY pipeline/mouse/matisse_model_size.py --fetch           # movies of 18023-5-5 (DataJoint)
  run $PY -W ignore pipeline/mouse/matisse_model_optimal.py --scans $ALL_SCANS --role cnn   # GPU; optimal_cnn_<scan>.json
}

tier1() {
  # The size protocol on Fu et al.'s stored MEIs / surrounds of one scan (original scripts/run_fu_tier1.sh with the
  # environment of scripts/run_fu_s5_slope.sh): N neurons of <scan>_fu<FU_SET> (all if fewer), sparse-noise RF centre,
  # grating screened in an MEI-sized disk, MEI-contrast curve = the 100% grating scaled, fixed phase, slope rule.
  # The original's zone steps (surround_zones.py, zone_summary.py --rule fitpeak / hybrid / slope) are left out:
  # nothing of the letter reads them for these datasets.
  local S=$1 N=$2
  local B=${S}_fu${FU_SET:-} BN DS avail
  BN=${B}_n${N}${VARIANT}; DS=${BN}_mrf_gsf
  avail=$($PY -c "from fu2026_letter_reply.common.records import Dataset; print(len(Dataset('mouse', '$B').ids()))")
  local SUB=(--species mouse --dataset "$B" --to "$BN" --seed 0 --fresh); [ "$avail" -gt "$N" ] && SUB+=(--n "$N")
  say "tier 1 $S: $N of $avail neurons -> $DS"
  run $PY pipeline/shared/subset_dataset.py "${SUB[@]}" || return 1
  MOUSE_PY=$PY run bash pipeline/shared/run_mrf_gsf.sh mouse "$BN" || return 1
  run $PY -c "from fu2026_letter_reply.common.records import Dataset; from fu2026_letter_reply.common.hybrid import dataset_rule; import fu2026_letter_reply.mouse as m; print(len(dataset_rule(Dataset('mouse','$DS'), m.GEOMETRY, refresh=True)), 'neurons')"
  run $PY pipeline/shared/energy_sizes.py --dataset "$DS"
  run $PY pipeline/shared/surround_outside_gsf.py --species mouse --dataset "$DS"
  run $PY pipeline/shared/surround_outside_gsf.py --species mouse --dataset "$DS" --rescale
}

stage_n() {
  # 1. Closed-loop responses (Jiakun Fu's DataJoint): the S5 crop experiments (loops 18-22), whole-surround loops 14, 17,
  #    40 (log s5_whole_extract_20261124_2249) and the natural-surround loops 30-32.
  lab $PY pipeline/extract/s5_invivo_extract.py
  lab $PY pipeline/extract/s5_invivo_extract.py --types "surround new" "surround exc control" "diffusion surround" \
      "diffusion surround noInh" --loop-groups 14 17 40 --out-dir s5_invivo_whole
  lab $PY pipeline/extract/s5_invivo_extract.py --types "natural surround minmax" --loop-groups 30 31 32 --out-dir s5_invivo_whole
  # 2. Model sizes of the target neurons on Fu's paper model (GPU). Environment of scripts/run_fu_s5_slope.sh.
  export FU_SET="" RF_CENTRE=sparse MEI_GRATING=scaled VARIANT=_s5 GRATING_WINDOW=mei ST_PHASE=fixed
  #    loop 40 (30746-2-11, not one of the nine scans): its <scan>_fu records (run_prep_30746.sh)
  run $PY -W ignore pipeline/mouse/make_fu_records.py 30746-2-11 --cap 150
  #    <day1>_fu_n200_s5_mrf_gsf: 26726-1-13 26614-7-12 26865-5-17 26872-7-18, 26426-11-19
  #    26614-4-11 30746-2-11; every stored neuron (100-200 per scan). 26728-1-15 has no converted model.
  for s in 26726-1-13 26614-7-12 26865-5-17 26872-7-18 26426-11-19 26614-4-11 30746-2-11; do
    tier1 "$s" 200 || say "FAILED tier 1 $s"
  done
  #    loops 30-32: Fu's stored records miss most targets -> records of the targets only (<day1>_fu_cl), then tier 1 with
  #    N 500 (= all) -> <day1>_fu_cl_n500_s5_mrf_gsf (logs fu_cl_s5_<scan>_20261124_2353; no run script in
  #    the original, reconstructed here).
  run $PY pipeline/mouse/closed_loop_targets.py
  for s in 28340-2-18 28447-2-12 28543-3-18; do
    t=$($PY -c "from fu2026_letter_reply.paths import inputs; print(inputs('mouse', 's5_invivo_whole', 'targets_$s.txt'))")
    run $PY -W ignore pipeline/mouse/make_fu_records.py "$s" --units "$t" --suffix _cl || { say "FAILED records $s"; continue; }
    FU_SET=_cl tier1 "$s" 500 || say "FAILED tier 1 $s (_cl)"
  done
  # 3. Statistics (CPU).
  run $PY -W ignore pipeline/mouse/s5_invivo_stats.py                    # s5_invivo_stats.json (S5 reconstructed)
  run $PY -W ignore pipeline/mouse/s5_invivo_faronly.py --source s5      # s5_invivo_faronly_s5.json
  run $PY -W ignore pipeline/mouse/s5_invivo_faronly.py --source old     # s5_invivo_faronly.json (first rerun's sets, baseline)
  run $PY -W ignore pipeline/mouse/s5_invivo_mei_larger.py               # crop subset 169 / 96
  run $PY -W ignore pipeline/mouse/invivo_whole_mei_larger.py            # letter: 278 / 191, +37% / -52%
}

main "$@"
exit $?
