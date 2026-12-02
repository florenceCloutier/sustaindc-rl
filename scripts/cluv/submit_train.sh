#!/bin/bash
# Train the diffusion router on GPU (diffusion/train.py supervised, diffusion/cado.py fine-tuning) through cluv.
# The label files must be on the training cluster (Mila: `cluv sync` fetches the DRAC results there). GPU jobs use
# the opt-in CUDA environment (.venv-cu118, scripts/cluv/gpu_env.sh) automatically.
#
#   NAME=sup_v1 bash scripts/cluv/submit_train.sh                                   # supervised, default model
#   NAME=sup_small ARGS="--hidden 128 --layers 6" bash scripts/cluv/submit_train.sh  # smaller-model ablation
#   NAME=cado_v1 MODULE=diffusion.cado ARGS="--init results_cluv/diffusion/models/sup_v1" bash scripts/cluv/submit_train.sh
# Settings: CLUSTER (mila), PARTITION (long), GPU (gpu:1), HOURS (12), MEM (48), CPUS (6),
#           DATA (results_cluv/diffusion/labels/v1), MODELS (results_cluv/diffusion/models)
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=${NAME:?set NAME}
MODULE=${MODULE:-diffusion.train}
DATA=${DATA:-results_cluv/diffusion/labels/v1}
MODELS=${MODELS:-results_cluv/diffusion/models}
cmd=(cluv submit "${CLUSTER:-mila}" --no-fetch-results --no-sync-datasets --job-name="dif-$NAME"
     --partition="${PARTITION:-long}" --gres="${GPU:-gpu:1}" --time="${HOURS:-12}:00:00" --mem="${MEM:-48}G"
     --cpus-per-task="${CPUS:-6}" -- python -m "$MODULE" --data "$DATA" --out "$MODELS/$NAME" ${ARGS:-})
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
