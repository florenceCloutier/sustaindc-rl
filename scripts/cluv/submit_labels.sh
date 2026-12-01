#!/bin/bash
# Label generation for the diffusion router (diffusion/labels.py): B1 forecast-only per-job drives 1-day training
# episodes (diffusion/split.py: guard-free, no overlap with the July-day test episodes or their 49-day block days)
# and records every epoch's instance, B1's routing, its LP objective and the evaluator costs of B1 and merit.
# One cluv job per (scenario, seed), single process on 1 CPU, round-robin over CLUSTERS (`cluv submit <cluster>`).
#
#   N5_SEEDS="1 2 3 4 5 6" DCC15_SEEDS="1 2" bash scripts/cluv/submit_labels.sh        # the pilot
#   DRY_RUN=1 ... bash scripts/cluv/submit_labels.sh                                    # print only
# Settings: OUT (results_cluv/diffusion/labels/pilot), N5_SEEDS, DCC15_SEEDS, CLUSTERS (narval nibi mila),
#           N5_HOURS (4), DCC15_HOURS (24)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-results_cluv/diffusion/labels/pilot}
CLUSTERS=(${CLUSTERS:-narval nibi mila})
N5_SEEDS=${N5_SEEDS:-"1 2 3 4 5 6"}
DCC15_SEEDS=${DCC15_SEEDS:-"1 2"}
n=0
submit() {   # scenario seed hours mem_GB
  local cmd=(cluv submit "${CLUSTERS[$((n % ${#CLUSTERS[@]}))]}" --job-name="lab-$1-s$2" --time="$3:00:00" --mem="$4G"
             --cpus-per-task=1 -- python -m diffusion.labels --scenario "$1" --seeds "$2" --out_dir "$OUT/$1")
  n=$((n + 1))
  if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
}
for s in $N5_SEEDS; do submit n5 "$s" "${N5_HOURS:-4}" 8; done
for s in $DCC15_SEEDS; do submit dcc15 "$s" "${DCC15_HOURS:-24}" 16; done
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run)'); results in $OUT/<scenario>/"
