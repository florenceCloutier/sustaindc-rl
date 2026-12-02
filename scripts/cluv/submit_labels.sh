#!/bin/bash
# Label generation for the diffusion router (diffusion/labels.py): B1 forecast-only per-job drives 1-day training
# episodes (diffusion/split.py: guard-free, no overlap with the July-day test episodes or their 49-day block days)
# and records every epoch's instance, B1's routing (b1_fallback flags solve-limit fallbacks), its LP objective and
# the evaluator costs of B1 and merit. One cluv job per (scenario, seed), 1 CPU, round-robin over CLUSTERS.
#
#   PLAN="n5:1-6:4:8" bash scripts/cluv/submit_labels.sh                    # the pilot
#   PLAN="n5:7-106:4:8 v5eu:1-34:12:12 v4us:1-34:12:12 v5za:1-34:12:12" OUT=... bash scripts/cluv/submit_labels.sh
#   DRY_RUN=1 ...                                                          # print only
# CLUV_FLAGS (default --no-fetch-results --no-sync-datasets: submit without the slow pre-submit sync of results / data).
# PLAN: space-separated <scenario>:<first>-<last seed>:<hours>:<mem GB>. OUT (results_cluv/diffusion/labels/pilot),
# CLUSTERS (narval nibi mila).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-results_cluv/diffusion/labels/pilot}
CLUSTERS=(${CLUSTERS:-narval nibi mila})
PLAN=${PLAN:-"n5:1-6:4:8"}
n=0
for item in $PLAN; do
  IFS=: read -r sc range hours mem <<< "$item"
  for s in $(seq "${range%-*}" "${range#*-}"); do
    cmd=(cluv submit "${CLUSTERS[$((n % ${#CLUSTERS[@]}))]}" ${CLUV_FLAGS:---no-fetch-results --no-sync-datasets} --job-name="lab-$sc-s$s" --time="$hours:00:00"
         --mem="${mem}G" --cpus-per-task=1 -- python -m diffusion.labels --scenario "$sc" --seeds "$s"
         --out_dir "$OUT/$sc")
    n=$((n + 1))
    if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
  done
done
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run)'); results in $OUT/<scenario>/"
