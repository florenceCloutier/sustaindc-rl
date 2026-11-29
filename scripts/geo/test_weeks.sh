#!/bin/bash
# Submit the geo test protocol (geo_scaling.py --protocol test_weeks: the last week of each month, 12 one-week
# episodes, seed 90000 + month index for every method) to Slurm: one array job per method group, one task per week.
# Each group writes to its own subfolder (no two jobs write the same case file); combine with
#   python geo_scaling.py --combine $SDC_RUNS/EXP_NAME/geo
#
# Usage (from anywhere):
#   scripts/geo/test_weeks.sh EXP_NAME "GROUPS"
# e.g.
#   scripts/geo/test_weeks.sh tw_v1 "base jmpc lp dual bounds"
#   B3_RUN=<b3 run dir> scripts/geo/test_weeks.sh tw_v1 "ppo"
#
# Groups (methods; time per task for dccluster5, 7-day weeks):
#   base    origin, greedy_ci, merit (EDF + NOOP)                                      1 h
#   jmpc    greedy_ci+jmpc, merit+jmpc (value=naive, H=16, arrivals=yesterday)         JMPC_TIME (set from the benchmark)
#   lp      index, screen, index_full, mpc (B1)                                       LP_TIME (default 12 h)
#   dual    DUAL_METHODS (default dual, dual_screen, dual_full)                        LP_TIME
#   bounds  hindsight LP bounds battery+cooling and battery@15 (matches jmpc)          4 h
#   ppo     ppo:$B3_RUN (EDF + NOOP) and ppo:$B3_RUN+jmpc (needs B3_RUN, a run trained with --train_weeks)  JMPC_TIME
#   ppo_sample  ppo_sample:$B3_RUN: B3 with sampled routes (EDF + NOOP; needs B3_RUN)                   1 h
# Settings (environment variables):
#   SCENARIO (dccluster5), WEEKS (array range, 0-11), JMPC (jmpc spec, default ''), JMPC_TIME (04:00:00),
#   LP_TIME (12:00:00), DUAL_METHODS, B3_RUN, EXTRA (extra geo_scaling.py arguments),
#   CODE, PYTHON, SDC_RUNS, SBATCH_ARGS, DRY_RUN as for scripts/mpc/launch.sh
# Every task: 1 CPU (the methods are single-threaded), 8 GB.
# Outputs: $SDC_RUNS/EXP_NAME/geo/<group>/case_*.json (+ *_jmpc_log.csv), $SDC_RUNS/EXP_NAME/{jobs,slurm}.
set -euo pipefail
if [ $# -ne 2 ]; then sed -n '2,28p' "$0"; exit 1; fi
EXP=$1; GROUPS_=$2

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CODE=$(cd "${CODE:-$SCRIPT_DIR/../..}" && pwd)
PY=${PYTHON:-$(command -v python || true)}
[ -n "$PY" ] || { echo "No python on PATH: activate your environment or set PYTHON=..."; exit 1; }
PY=$(command -v "$PY")
OUT=${SDC_RUNS:-$CODE/results/marl_runs}/$EXP
SCENARIO=${SCENARIO:-dccluster5}
WEEKS=${WEEKS:-0-11}
JMPC_TIME=${JMPC_TIME:-04:00:00}
LP_TIME=${LP_TIME:-12:00:00}
DUAL_METHODS=${DUAL_METHODS:-dual,dual_screen,dual_full}

mkdir -p "$OUT/jobs" "$OUT/slurm" "$OUT/geo"
echo "EXP $EXP | test_weeks | $SCENARIO | weeks $WEEKS | code $CODE @ $(git -C "$CODE" rev-parse --short HEAD 2>/dev/null || echo '?') | python $PY | out $OUT/geo"
for g in $GROUPS_; do
  ARGS=""
  case $g in
    base)   METHODS=origin,greedy_ci,merit; TIME=01:00:00 ;;
    jmpc)   METHODS=greedy_ci+jmpc,merit+jmpc; TIME=$JMPC_TIME ;;
    lp)     METHODS=index,screen,index_full,mpc; TIME=$LP_TIME ;;
    dual)   METHODS=$DUAL_METHODS; TIME=$LP_TIME ;;
    bounds) METHODS=""; ARGS="--bounds battery+cooling,battery@15"; TIME=04:00:00 ;;
    ppo)    [ -n "${B3_RUN:-}" ] || { echo "group ppo needs B3_RUN=<run dir trained with --train_weeks>"; exit 1; }
            grep -q '"train_weeks": true' "$B3_RUN/config.json" || { echo "$B3_RUN was not trained with --train_weeks"; exit 1; }
            METHODS="ppo:$B3_RUN,ppo:$B3_RUN+jmpc"; TIME=$JMPC_TIME ;;
    ppo_sample) [ -n "${B3_RUN:-}" ] || { echo "group ppo_sample needs B3_RUN"; exit 1; }
            grep -q '"train_weeks": true' "$B3_RUN/config.json" || { echo "$B3_RUN was not trained with --train_weeks"; exit 1; }
            METHODS="ppo_sample:$B3_RUN"; TIME=01:00:00 ;;
    *) echo "Unknown group $g (base jmpc lp dual bounds ppo ppo_sample)"; exit 1 ;;
  esac
  name=tw_${SCENARIO}_${g}
  cat > "$OUT/jobs/$name.sh" <<JOB
#!/bin/bash
cd "$CODE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "host \$(hostname)  start \$(date)  code \$(git rev-parse --short HEAD 2>/dev/null)  week \$SLURM_ARRAY_TASK_ID"
"$PY" -u geo_scaling.py --scenario $SCENARIO --protocol test_weeks --week \$SLURM_ARRAY_TASK_ID \\
    --methods "$METHODS" --jmpc "${JMPC:-}" $ARGS --out_dir "$OUT/geo/$g" ${EXTRA:-}
echo "exit \$?  end \$(date)"
JOB
  chmod +x "$OUT/jobs/$name.sh"
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "(dry run) array $WEEKS, $TIME: $OUT/jobs/$name.sh"; tail -3 "$OUT/jobs/$name.sh" | head -2; continue; fi
  sbatch --job-name="$name" --array="$WEEKS" -c 1 --mem=8G -t "$TIME" -o "$OUT/slurm/$name-%A_%a.out" \
    ${SBATCH_ARGS:-} "$OUT/jobs/$name.sh"
done
echo "Combine when done: $PY $CODE/geo_scaling.py --combine $OUT/geo"
