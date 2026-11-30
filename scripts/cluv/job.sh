#!/bin/bash
# cluv job script: links the gitignored data from $SCRATCH/sustaindc_data (pushed by `cluv sync --sync-datasets`)
# into data/, keeps every process single-threaded (the geo planners parallelize with --workers), then runs
# `uv run <command>`. Resources come from the submit command, e.g.
#   cluv submit first --cpus-per-task=32 --mem=64G --time=08:00:00 -- python geo_scaling.py ... --workers 32
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:10:00
set -euo pipefail
DATA=${SDC_DATA:-$SCRATCH/sustaindc_data}
for d in CarbonIntensity Weather Jobs; do
  mkdir -p "data/$d"
  for f in "$DATA/$d"/*; do ln -sfn "$f" "data/$d/$(basename "$f")"; done
done
[ -f data/Jobs/alibaba2020_jobs.npz ] || { echo "no data in $DATA: run cluv sync --sync-datasets"; exit 1; }
export OMP_NUM_THREADS=${GEO_THREADS:-1} OPENBLAS_NUM_THREADS=${GEO_THREADS:-1} MKL_NUM_THREADS=${GEO_THREADS:-1}
echo "[$(date)] ${SLURM_JOB_NAME:-job} (${SLURM_JOB_ID:-}) on $(hostname), ${SLURM_CPUS_PER_TASK:-1} cpus, $(git rev-parse --short HEAD 2>/dev/null): $*"
srun uv run "$@"
echo "[$(date)] done"
