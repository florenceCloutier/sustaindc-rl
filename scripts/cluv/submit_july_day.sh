#!/bin/bash
# The jmpc rows and the older baselines on the scaling runs' episodes (scripts/slurm/submit_scaling_runs.sh): one
# 1-day episode near July 2023 (--month 6), util 0.5, seeds 1-3, fleets n5 / n20 / n100 / n500, so every row compares
# with the forecast-only planners case by case. Every job also runs origin (deterministic: it must equal the scaling
# runs' origin for the same case).
#
# Groups (methods; all single-process, 1 CPU):
#   base         origin, greedy_ci, merit (EDF + NOOP)
#   jmpc_greedy  greedy_ci+jmpc_plan  \  jmpc with the same information as the forecast-only planners:
#   jmpc_merit   merit+jmpc_plan      /  CI forecaster (forecast=model), step-median workload forecast (arrivals)
#   index        index, screen, index_full       (perfect CI forecasts, sigma24 = 0)
#   mpc          mpc (B1, joint LP; not at n500, as the scaling runs' MPCs)
#   dual         dual, dual_screen, dual_full    (perfect CI forecasts)
#   bound_bc     hindsight LP bound battery+cooling (27 min at n5; not at n500: one LP over the whole fleet)
#   bound_b15    hindsight LP bound battery@15 (matches jmpc: cooling held at 15 C; 3 min at n5)
# LP methods get --time_limit 900 (as the scaling runs). Each group writes its own folder (no concurrent writes):
#   results_cluv/geo_july_day/v1/<group>/case_<size>_m6_u0.5_n0.0_s<seed>.json
# Combine with the scaling runs:  python geo_scaling.py --combine <dir>
#
#   bash scripts/cluv/submit_july_day.sh             # submit, round-robin over CLUSTERS (plain cluv submit <cluster>:
#                                                    # returns at once; `cluv submit first` blocks until the job starts)
#   DRY_RUN=1 bash scripts/cluv/submit_july_day.sh   # print the jobs only
#   CLUSTERS="mila", SIZES="n5 n20", GROUPS_="base bound_b15", SEEDS="1 2 3" to restrict
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=results_cluv/geo_july_day/v1
CLUSTERS=(${CLUSTERS:-narval nibi mila})
SIZES=${SIZES:-"n5 n20 n100 n500"}
GROUPS_=${GROUPS_:-"base jmpc_greedy jmpc_merit index mpc dual bound_bc bound_b15"}
SEEDS=${SEEDS:-"1 2 3"}
JMPC='forecast=model,arrivals=fc:step_median'

# size group hours memory_GB
PLAN="
n5   base         1  4
n5   jmpc_greedy  2  4
n5   jmpc_merit   2  4
n5   index        2  4
n5   mpc          2  4
n5   dual         2  4
n5   bound_bc     3  8
n5   bound_b15    1  8
n20  base         1  4
n20  jmpc_greedy  3  8
n20  jmpc_merit   3  8
n20  index        6  8
n20  mpc          8  8
n20  dual         6  8
n20  bound_bc     16 16
n20  bound_b15    3  16
n100 base         1  8
n100 jmpc_greedy  8  16
n100 jmpc_merit   8  16
n100 index        16 16
n100 mpc          36 32
n100 dual         16 16
n100 bound_bc     72 64
n100 bound_b15    16 48
n500 base         2  32
n500 jmpc_greedy  20 32
n500 jmpc_merit   20 32
n500 index        60 48
n500 dual         60 48
n500 bound_b15    48 128
"
n=0
while read -r size group hours mem; do
  [ -z "$size" ] && continue
  [[ " $SIZES " == *" $size "* && " $GROUPS_ " == *" $group "* ]] || continue
  extra=()
  case $group in
    base)        methods=origin,greedy_ci,merit ;;
    jmpc_greedy) methods=origin,greedy_ci+jmpc_plan; extra=(--jmpc "$JMPC") ;;
    jmpc_merit)  methods=origin,merit+jmpc_plan; extra=(--jmpc "$JMPC") ;;
    index)       methods=origin,index,screen,index_full; extra=(--time_limit 900) ;;
    mpc)         methods=origin,mpc; extra=(--time_limit 900) ;;
    dual)        methods=origin,dual,dual_screen,dual_full; extra=(--time_limit 900) ;;
    bound_bc)    methods=origin; extra=(--bounds battery+cooling) ;;
    bound_b15)   methods=origin; extra=(--bounds battery@15) ;;
  esac
  for seed in $SEEDS; do
    cmd=(cluv submit "${CLUSTERS[$((n % ${#CLUSTERS[@]}))]}" --job-name="jd-$size-$group-s$seed" --time="$hours:00:00" --mem="${mem}G"
         --cpus-per-task=1 -- python geo_scaling.py --scenario "$size" --year 2023 --month 6 --days 1 --util 0.5
         --seed "$seed" --methods "$methods" "${extra[@]}" --out_dir "$ROOT/$group")
    n=$((n + 1))
    if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
  done
done <<< "$PLAN"
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run, nothing submitted)'); results in $ROOT/<group>/"
