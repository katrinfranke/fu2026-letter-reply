#!/usr/bin/env bash
# Train the macaque V1 twin architecture (dualneuron v1/convnext: ConvNeXtV2-atto fine-tuned + Gaussian readout, 5 members, its
# published two-phase recipe) on the synthetic sessions of one ground truth (null_sessions.py).
#
#   analysis/6_macaque/null_train.sh model_a [--seeds 1,2,3,4,5] [other dualneuron.training.run options]
#
# The letter's null twins (model_a, model_b) are loaded, not retrained, by this repository: paths.models finds them
# under FU26_DATA/models/null_macaque/<tag>/trained/v1/convnext (member_{1..5}.pth.tar, correlations.npy). This script is the
# training recipe, smoke-tested only (`--help`; the trainer needs the experiment folder, the lab's GPUs and, for the full
# training, the dualneuron training code, which is private in its original form: dualneuron-blocks, branch v1-full-frame).
#
# Inputs: the experiment folder $FU26_LINK_ROOT/<tag>/v1/{trials,images} (links made by null_sessions.py to the synthetic trials and
# the real stimuli; the lab share does not support links; default FU26_LINK_ROOT ~/.cache/fu2026_letter_reply/macaque_null).
# The transformed-image cache is shared by every ground truth (same stimuli): $FU26_ROOT/data/macaque_null/features. Output:
# $FU26_ROOT/models/null_macaque/<tag>/trained/v1/convnext/. Logs: $FU26_ROOT/logs/null_macaque/<tag>/.
set -euo pipefail
TAG=$1; shift
cd "$(dirname "$0")/../.."
PY=${PY:-.venv-macaque/bin/python}
R=$($PY -c 'from fu2026_letter_reply.paths import ROOT; print(ROOT)')
LINKS=${FU26_LINK_ROOT:-$HOME/.cache/fu2026_letter_reply/macaque_null}
# numpy_shim: sitecustomize for numpy 2.4; DUALNEURON_BLOCKS: the private training code, when it is not the installed package
export PYTHONPATH=src:$PWD/analysis/6_macaque/numpy_shim${DUALNEURON_BLOCKS:+:$DUALNEURON_BLOCKS}${PYTHONPATH:+:$PYTHONPATH}
export DATA_DIR=$R/data/macaque_null/$TAG EXPERIMENT_DIR=$LINKS/$TAG
export FEATURES_DIR=$R/data/macaque_null/features TRAINED_MODELS_DIR=$R/models/null_macaque/$TAG/trained
export LOGS_DIR=$R/logs/null_macaque/$TAG ANALYSIS_DIR=$R/results/null_macaque/$TAG/dualneuron
export HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$FEATURES_DIR" "$TRAINED_MODELS_DIR" "$LOGS_DIR"
echo "[$(date +%T)] train $TAG -> $TRAINED_MODELS_DIR"
$PY -m dualneuron.training.run --area v1 --backbone convnext "$@"
echo "[$(date +%T)] TRAINED $TAG"
