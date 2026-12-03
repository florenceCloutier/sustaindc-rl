#!/bin/bash
# The scaling runs of scripts/slurm/submit_scaling_runs.sh (same jobs, same arguments) through cluv, spread
# round-robin over CLUSTERS with `cluv submit <cluster>` (returns at once; `cluv submit first` would block until each
# job starts). Results go under results_cluv/ (= $SCRATCH/sustaindc-rl_results on each cluster).
#
# Before: `cluv login narval nibi` (2FA), then `cluv sync --sync-datasets` once (code, venv and data on every
# cluster; DRAC clones the pushed branch from GitHub, so commit and push first).
#   bash scripts/cluv/submit_scaling_runs.sh                    # submit all
#   ONLY=mpc_region bash ...                                     # only the rows whose planners match this regex
#   CLUSTERS="mila" bash ...                                     # where to submit (default: narval nibi mila)
#   SKIP='n500-dual_fc_class_med-s[12]' bash ...                 # leave out jobs already done / running elsewhere
#   DRY_RUN=1 bash scripts/cluv/submit_scaling_runs.sh          # print the commands only
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=${ROOT:-results_cluv/geo_scaling_runs/v1}
SEEDS=${SEEDS:-"1 2 3"}
SKIP=${SKIP:-'^$'}
CLUSTERS=(${CLUSTERS:-narval nibi mila})

# size planner hours memory_GB cpus   (as scripts/slurm/submit_scaling_runs.sh)
PLAN="
n5   origin,mpc_fc_step_med          4  16  4
n5   mpc_fc_step_med_nobundle        10 16  4
n5   mpc_fc_class_med                4  16  4
n5   dual_fc_class_med               4  16  4
n20  mpc_fc_step_med                 6  16  32
n20  mpc_fc_class_med                6  16  32
n20  origin,dual_fc_class_med        6  16  32
n100 mpc_fc_step_med                 36 64  32
n100 mpc_fc_class_med                10 64  32
n100 origin,dual_fc_class_med        8  64  32
n500 origin,dual_fc_class_med        12 128 32
n5   mpc_region_fc_class_med         4  16  4
n20  mpc_region_fc_class_med         6  16  32
n100 mpc_region_fc_class_med         10 64  32
n500 mpc_region_fc_class_med         16 128 32
"
n=0
while read -r size methods hours mem cpus; do
  [ -z "$size" ] && continue
  [ -n "${ONLY:-}" ] && ! [[ $methods =~ $ONLY ]] && continue
  tagm=${methods##*,}
  for seed in $SEEDS; do
    name="run-$size-$tagm-s$seed"
    if [[ "$name" =~ $SKIP ]]; then echo "skip $name"; continue; fi
    cmd=(cluv submit "${CLUSTERS[$((n % ${#CLUSTERS[@]}))]}" --job-name="$name" --time="$hours:00:00" --mem="${mem}G" --cpus-per-task="$cpus"
         -- python geo_scaling.py --scenario "$size" --year 2023 --month 6 --days 1 --util 0.5 --seed "$seed"
         --methods "$methods" --workers "$cpus" --time_limit 900 --trace --out_dir "$ROOT/$tagm")
    n=$((n + 1))
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
  done
done <<< "$PLAN"
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run, nothing submitted)')"
