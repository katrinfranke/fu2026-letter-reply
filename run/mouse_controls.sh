#!/usr/bin/env bash
# Stages G-K (controls on the main sample), docs/stages_A-C_G-K.md. Reconstructed from the original
# run_fu_tier1.sh / run_fu_sibling.sh (blanking), run_fu_seedsib.sh (evaluator controls, distance profiles),
# run_reopt_outside_srf.sh, run_rsa_own.sh, run_fu_footprint_fumask.sh, run_fu_replication.sh (the hull85 grating
# controls), run_mei_grating_centre_phase.sh, run_nat_top20_pscr.sh and the hand-run steps (natural_top20_pscr.py,
# merge_peak_outpaint.py, the figure-side summaries), with the logs. Every stimulus is scored on the seed sibling
# (<scan>_fu_top75_n150_slope_mrf_gsf_seedsib) unless named "paper".
#
#   GPU=0 [SCANS="..."] [STEPS="..."] setsid nohup bash run/mouse_controls.sh > /dev/null 2>&1 &
#
# Per scan (needs run/mouse_sizes.sh):
#   blanking  G: surrounds with the part inside each field set to grey (surround_outside_gsf.py, as optimised and
#             --rescale'd), on the paper model and on the evaluator
#   profile   G: distance profiles in units of sRF_low, facilitatory and suppressive, Fu's stimuli on the evaluator
#             (distance_profile.py; null models A and B of 26865-5-17 alongside, read from stage L's results)
#   reopt     H: surrounds re-optimised beyond 1 x and 1.25 x sRF_low (reopt_outside_srf.py; paper model, scored on both)
#   alone     I: surrounds alone (surround_alone.py)
#   gratings  J: grating centre + grating surrounds (grating_surrounds.py), MEI + grating in Fu's surround mask
#             (mei_grating_surrounds.py --region fu), orientation content, the optimal grating in the MEI mask
#             continued into the 85% energy hull (grating_centre_footprint.py), MEI + grating in that hull
#             (mei_grating_surrounds.py --region hull85; ortho of Fig. 1h) and at the centre's phase
#             (mei_grating_centre_phase.py; iso of Fig. 1h)
#   natural   K: natural-image RSA beyond sRF_low, each re-optimised surround in its own region (natural_rsa.py
#             --region-mode own, 20 random images; Fig. 1i)
# Then over all scans (STEPS "pooled"):
#   I: surround_alone_vs_centre.py; K: image sets of the best natural surrounds with phase scrambles and of full-field
#   gratings (natural_top20_pscr.py, SI >= 0.1 first, then 0.05 <= SI < 0.1 as in the original run), each scored
#   by natural_rsa.py --outpaint-from, merged into the peak files (merge_peak_outpaint.py), the surround-modulation
#   numbers (surround_modulation.py) and Fig. 1i's example neuron (natural_surround_example.py).
# Default STEPS="blanking profile reopt alone gratings natural pooled".
# Log: $FU26_ROOT/logs/mouse_controls_<date>.log ("SCAN DONE <scan>", "ALL DONE").
main() {
  set -uo pipefail
  cd "$(dirname "$0")/.."
  if [ -z "${PY:-}" ]; then PY=python; [ -x .venv/bin/python ] && PY=.venv/bin/python; fi
  export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH} HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export CUDA_VISIBLE_DEVICES=${GPU:-0}
  SCANS=${SCANS:-$($PY -c 'from fu2026_letter_reply.config import FU_SCANS; print(" ".join(FU_SCANS))')}
  STEPS=${STEPS:-"blanking profile reopt alone gratings natural pooled"}
  log=$($PY -c 'from fu2026_letter_reply.paths import logs; print(logs())')/mouse_controls_$(date +%Y%m%d_%H%M).log
  say() { echo "[$(date '+%F %T')] $*" >> "$log"; }
  run() { local t=$(date +%s); say "START $*"; "$@" 2>&1 | grep -v "INFO\|Ignoring\|HAMI\|^Iter \|^Final" >> "$log"; local rc=${PIPESTATUS[0]}; say "END rc=$rc ($(( $(date +%s) - t )) s) $1 ${2:-} ${3:-}"; return $rc; }
  has() { [[ " $STEPS " == *" $1 "* ]]; }
  say "GPU $CUDA_VISIBLE_DEVICES; scans: $SCANS; steps: $STEPS"
  for S in $SCANS; do
    DS=${S}_fu_top75_n150_slope_mrf_gsf; A=(--species mouse --dataset "$DS"); SA=(--species mouse --dataset "${DS}_seedsib")
    if has blanking; then
      for D in "$DS" "${DS}_seedsib"; do
        run $PY -W ignore pipeline/shared/surround_outside_gsf.py --species mouse --dataset "$D"
        run $PY -W ignore pipeline/shared/surround_outside_gsf.py --species mouse --dataset "$D" --rescale
      done
    fi
    if has profile; then
      NULL=(--null); [ "$S" = 26865-5-17 ] && NULL=(--null gauss gauss_norm)  # the null twins exist for 26865-5-17 only
      for K in facilitatory suppressive; do SUF=$([ $K = facilitatory ] && echo "" || echo "_sup")
        run $PY -W ignore pipeline/mouse/distance_profile.py --dataset "$DS" --n 0 --si-min -1 --stages 0 --kinds $K \
          "${NULL[@]}" --field slope --sibling seedsib --out distance_profile_top75_slope_seedsib${SUF}_$S
      done
    fi
    if has reopt; then
      for X in 1 1.25; do run $PY -W ignore pipeline/mouse/reopt_outside_srf.py --scans "$S" --scale "$X" || say "FAILED reopt $S x$X"; done
    fi
    has alone && run $PY -W ignore pipeline/shared/surround_alone.py "${SA[@]}"
    if has gratings; then
      run $PY -W ignore pipeline/shared/grating_surrounds.py "${SA[@]}"
      run $PY -W ignore pipeline/shared/mei_grating_surrounds.py "${SA[@]}" --region fu
      run $PY -W ignore pipeline/shared/orientation_content.py "${SA[@]}"
      run $PY -W ignore pipeline/shared/grating_centre_footprint.py "${SA[@]}"
      run $PY -W ignore pipeline/shared/mei_grating_surrounds.py "${SA[@]}" --region hull85
      run $PY -W ignore pipeline/shared/mei_grating_centre_phase.py "${SA[@]}"
    fi
    if has natural; then
      run $PY -W ignore pipeline/shared/natural_rsa.py "${SA[@]}" --pool all --conditions kept/total/energy kept/region/energy \
        --random 20 --outside-srf --srf-scale 1 --surrounds-from reopt_outside_srf --region-mode own || say "FAILED natural RSA $S"
    fi
    say "SCAN DONE $S"
  done
  if has pooled; then
    run $PY pipeline/mouse/surround_alone_vs_centre.py
    # the peak group's image sets as the original made them: SI >= 0.1, then 0.05 <= SI < 0.1 with its
    # own runs (natural_rsa's "other" control draws among the neurons of one file), merged into the _peak files
    for R in "" "--si-range 0.05 0.1"; do
      T=$([ -z "$R" ] && echo "" || echo "_si050")
      run $PY pipeline/mouse/natural_top20_pscr.py $R || say "FAILED scrambled naturals $R"
      run $PY pipeline/mouse/natural_top20_pscr.py --gratings $R || say "FAILED gratings $R"
      for S in $SCANS; do B=${S}_fu_top75_n150_slope_mrf_gsf
        for SET in nat_top20_pscr$T gratings$T; do
          run $PY -W ignore pipeline/shared/natural_rsa.py --species mouse --dataset "${B}_seedsib" --conditions kept/total/energy \
            --outside-srf --srf-scale 1 --surrounds-from reopt_outside_srf --region-mode own --outpaint-from "${B}_$SET" \
            --tag "${B}_$SET" || say "FAILED $SET $S"
        done
      done
    done
    run $PY pipeline/shared/merge_peak_outpaint.py
    run $PY pipeline/mouse/surround_modulation.py
    run $PY pipeline/mouse/natural_surround_example.py --key 28340-2-18:u6393 --pick mod --n-show 2
  fi
  say "ALL DONE"
}
main "$@"
exit $?
