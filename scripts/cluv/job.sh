#!/bin/bash
# cluv job script. Runs `uv run <command>` in a private clone of the project at the submitted commit ($GIT_COMMIT,
# set by `cluv submit`), so later syncs of the shared checkout don't change the code under pending jobs. The clone
# (in $SLURM_TMPDIR) reuses the project's venv (built by `cluv sync`), gets the gitignored data from
# $SCRATCH/sustaindc_data (pushed by `cluv sync --sync-datasets`) linked into data/, and results_cluv -> the results
# dir, so relative --out_dir results_cluv/... paths land in $SCRATCH/sustaindc-rl_results. Every process is
# single-threaded (the geo planners parallelize with --workers). Resources come from the submit command, e.g.
#   cluv submit first --cpus-per-task=32 --mem=64G --time=08:00:00 -- python geo_scaling.py ... --workers 32
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:10:00
set -euo pipefail
: "${GIT_COMMIT:?GIT_COMMIT is not set: submit with cluv submit}"
PROJECT=$(pwd)
DATA=${SDC_DATA:-$SCRATCH/sustaindc_data}
RESULTS=$SCRATCH/sustaindc-rl_results
[ -f "$DATA/Jobs/alibaba2020_jobs.npz" ] || { echo "no data in $DATA: run cluv sync --sync-datasets"; exit 1; }
[ -d "$PROJECT/.venv" ] || { echo "no venv in $PROJECT: run cluv sync"; exit 1; }
WORK=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/sdc-$GIT_COMMIT-${SLURM_JOB_ID:-$$}
git clone -q --shared --no-checkout "$PROJECT" "$WORK"   # --shared: every object of the project, any ref
git -C "$WORK" checkout -q --detach "$GIT_COMMIT"
for d in CarbonIntensity Weather Jobs; do
  mkdir -p "$WORK/data/$d"
  for f in "$DATA/$d"/*; do ln -sfn "$f" "$WORK/data/$d/$(basename "$f")"; done
done
mkdir -p "$RESULTS"
ln -sfn "$RESULTS" "$WORK/results_cluv"
export UV_PROJECT_ENVIRONMENT=$PROJECT/.venv
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ -d "$PROJECT/.venv-cu118" ]; then   # GPU job: the opt-in CUDA build
  export UV_PROJECT_ENVIRONMENT=$PROJECT/.venv-cu118                         # (scripts/cluv/gpu_env.sh)
fi
export OMP_NUM_THREADS=${GEO_THREADS:-1} OPENBLAS_NUM_THREADS=${GEO_THREADS:-1} MKL_NUM_THREADS=${GEO_THREADS:-1}
echo "[$(date)] ${SLURM_JOB_NAME:-job} (${SLURM_JOB_ID:-}) on $(hostname), ${SLURM_CPUS_PER_TASK:-1} cpus, commit ${GIT_COMMIT:0:7}: $*"
cd "$WORK"
uv run --frozen --no-sync "$@"   # one task: no srun (srun would chdir before $SLURM_TMPDIR exists for the step)
echo "[$(date)] done"
