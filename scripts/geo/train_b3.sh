#!/bin/bash
# Submit B3 (PPO job router, train_geo_job_ppo.py) training runs restricted to the training period (--train_weeks:
# whole episodes inside days 1-21 of each month, geo_protocol.py), so the test weeks of geo_scaling.py
# --protocol test_weeks are never seen. One job per seed. B3's design is unchanged: sites start their queues earliest
# deadline first with battery and cooling idle (NOOP) during training.
#
# Usage (from anywhere):
#   scripts/geo/train_b3.sh EXP_NAME TIME "SEEDS"
# e.g.
#   scripts/geo/train_b3.sh b3_tw_v1 08:00:00 "0"
#
# Settings (environment variables):
#   SCENARIO   geo_scenarios name (default dccluster5)
#   DAYS       episode length in days (default 2)
#   ITERS      PPO iterations (default 300), EPISODES per iteration (default 2)
#   N_EVAL     greedy evaluation episodes every 10 iterations (default 4; seeds 10000+k, also in days 1-21)
#   EXTRA      extra train_geo_job_ppo.py arguments
#   CODE, PYTHON, SDC_RUNS, SBATCH_ARGS, DRY_RUN as for scripts/mpc/launch.sh
#
# Each job: 4 CPUs (torch uses 2 threads), 4 GB (measured peak RSS 0.44 GB), TIME. Measured on dccluster5 with 2-day
# episodes: ~60 s per iteration (2 episodes + PPO update) + ~80 s per evaluation, i.e. ~6 h for 300 iterations.
# Outputs: $SDC_RUNS/EXP_NAME/{jobs,slurm}, runs in $SDC_RUNS/EXP_NAME/b3/<scenario>_s<seed> (config.json, best.pt,
# last.pt, curve.json with every episode's start). Use the run directory as  --methods ppo:<run_dir>  in geo_scaling.py.
set -euo pipefail
if [ $# -ne 3 ]; then sed -n '2,25p' "$0"; exit 1; fi
EXP=$1; TIME=$2; SEEDS=$3

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CODE=$(cd "${CODE:-$SCRIPT_DIR/../..}" && pwd)
PY=${PYTHON:-$(command -v python || true)}
[ -n "$PY" ] || { echo "No python on PATH: activate your environment or set PYTHON=..."; exit 1; }
PY=$(command -v "$PY")
OUT=${SDC_RUNS:-$CODE/results/marl_runs}/$EXP
SCENARIO=${SCENARIO:-dccluster5}
ARGS="--scenario $SCENARIO --days ${DAYS:-2} --iters ${ITERS:-300} --episodes ${EPISODES:-2} --eval_every 10 --n_eval ${N_EVAL:-4} --threads 2 --train_weeks"

mkdir -p "$OUT/jobs" "$OUT/slurm" "$OUT/b3"
echo "EXP $EXP | B3 train_weeks | $SCENARIO | code $CODE @ $(git -C "$CODE" rev-parse --short HEAD 2>/dev/null || echo '?') | python $PY | out $OUT"
for seed in $SEEDS; do
  name=b3_${SCENARIO}_s${seed}
  cat > "$OUT/jobs/$name.sh" <<JOB
#!/bin/bash
cd "$CODE"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "host \$(hostname)  start \$(date)  code \$(git rev-parse --short HEAD 2>/dev/null)  restart \${SLURM_RESTART_COUNT:-0}"
"$PY" -u train_geo_job_ppo.py $ARGS --seed $seed --out_dir "$OUT/b3/$name" ${EXTRA:-}
echo "exit \$?  end \$(date)"
JOB
  chmod +x "$OUT/jobs/$name.sh"
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "(dry run) $OUT/jobs/$name.sh"; cat "$OUT/jobs/$name.sh"; continue; fi
  sbatch --job-name="$name" -c 4 --mem=4G -t "$TIME" -o "$OUT/slurm/$name-%j.out" ${SBATCH_ARGS:-} "$OUT/jobs/$name.sh"
done
