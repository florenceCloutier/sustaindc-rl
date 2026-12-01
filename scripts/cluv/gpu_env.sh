#!/bin/bash
# Build the opt-in CUDA environment (.venv-cu118: torch 2.0.0+cu118, everything else as uv.lock) next to the default
# CPU one, on every cluster's login node (internet needed; DRAC compute nodes are offline). GPU jobs then use it
# automatically (scripts/cluv/job.sh). Run after `cluv sync`, from the project root:
#   bash scripts/cluv/gpu_env.sh narval nibi mila
set -euo pipefail
for c in "$@"; do
  if [ "$c" = mila ]; then
    (cd "$(dirname "$0")/../.." && UV_PROJECT_ENVIRONMENT=.venv-cu118 uv sync --frozen --extra cu118 --no-default-groups --quiet)
  else
    ssh "$c" 'bash --login -c "cd ~/sustaindc-rl-cluv && UV_PROJECT_ENVIRONMENT=.venv-cu118 uv sync --frozen --extra cu118 --no-default-groups --quiet"'
  fi
  echo "$c: .venv-cu118 ready"
done
