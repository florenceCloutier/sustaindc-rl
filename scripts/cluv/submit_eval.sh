#!/bin/bash
# Phase 7: the diffusion router variants on the July-day test episodes, matching the scaling runs exactly
# (scripts/slurm/submit_scaling_runs.sh / scripts/cluv/submit_scaling_runs.sh): geo_scaling.py --year 2023 --month 6
# --days 1 --util 0.5 --seed 1|2|3 --workers <cpus> --time_limit 900 --trace, scenario definitions from
# geo_scenarios.py (n5, n20, n50, n500), the forecast-only loop's forecasters and per-site LP stage 2, metrics and
# case-file format from geo_scaling.py. Only the methods differ (diffusion variants, models from DIFF / CADO); no
# baselines are run here. One job per (size, variant group, seed); n50 / n500 use top-k edge pruning (K).
#
#   DIFF=results_cluv/diffusion/models/sup_v1 CADO=results_cluv/diffusion/models/cado_v1 bash scripts/cluv/submit_eval.sh
# Settings: SIZES (n5 n20 n50 n500), SEEDS (1 2 3), K (8), OUT (results_cluv/geo_scaling_runs/diffusion_v1),
#           CLUSTERS (narval nibi mila), GROUPS_ (sup cado)
set -euo pipefail
cd "$(dirname "$0")/../.."
DIFF=${DIFF:?set DIFF (supervised run dir)}
CADO=${CADO:-}
OUT=${OUT:-results_cluv/geo_scaling_runs/diffusion_v1}
SIZES=${SIZES:-"n5 n20 n50 n500"}
SEEDS=${SEEDS:-"1 2 3"}
K=${K:-8}
CLUSTERS=(${CLUSTERS:-narval nibi mila})
GROUPS_=${GROUPS_:-"sup cado"}
# size cpus hours memory_GB   (cpus = the scaling runs' --workers for that size)
PLAN="
n5   4  6  16
n20  32 8  32
n50  32 12 64
n500 32 24 128
"
n=0
while read -r size cpus hours mem; do
  [ -z "$size" ] && continue
  [[ " $SIZES " == *" $size "* ]] || continue
  kk=""; [[ "$size" == "n50" || "$size" == "n500" ]] && kk="_k$K"
  for grp in $GROUPS_; do
    if [ "$grp" = sup ]; then methods="diffusion_s1$kk,diffusion_s2$kk"; models=(--diffusion_model "$DIFF")
    else [ -n "$CADO" ] || continue; methods="diffusion_cado_s1$kk,diffusion_cado_s2$kk"; models=(--diffusion_model "$DIFF" --diffusion_model_cado "$CADO"); fi
    for seed in $SEEDS; do
      cmd=(cluv submit "${CLUSTERS[$((n % ${#CLUSTERS[@]}))]}" --no-fetch-results --no-sync-datasets
           --job-name="eval-$size-$grp-s$seed" --time="$hours:00:00" --mem="${mem}G" --cpus-per-task="$cpus"
           -- python geo_scaling.py --scenario "$size" --year 2023 --month 6 --days 1 --util 0.5 --seed "$seed"
           --methods "$methods" --workers "$cpus" --time_limit 900 --trace "${models[@]}" --out_dir "$OUT/$grp")
      n=$((n + 1))
      if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
    done
  done
done <<< "$PLAN"
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run)'); results in $OUT/<group>/"
