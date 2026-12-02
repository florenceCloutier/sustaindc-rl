#!/bin/bash
# Reward check (diffusion/reward_check.py): per sampled epoch of a label episode, B1 / merit / router / CADO-sample
# routings replayed in the real simulator (merit and router continuations, 12 h); rewards are scored offline
# afterwards (diffusion/reward_check_report.py). One cluv job per (scenario, seed, epoch chunk), 1 CPU.
#
#   bash scripts/cluv/submit_reward_check.sh          DRY_RUN=1 bash scripts/cluv/submit_reward_check.sh
# Settings: OUT (results_cluv/diffusion/reward_check/v1), MODEL (results_cluv/diffusion/models/sup_v1, CADO's init),
#   PLAN (scenario:seeds entries), CHUNKS (epoch chunks, one job each), CLUSTERS (nibi mila), HOURS (wall time),
#   REPLAY_H (12), N_SAMPLES (5)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-results_cluv/diffusion/reward_check/v1}
MODEL=${MODEL:-results_cluv/diffusion/models/sup_v1}
CLUSTERS=(${CLUSTERS:-nibi mila})
PLAN=(${PLAN:-n5:1,2,3,4 v5eu:1,2 v4us:1,2 v5za:1,2})
CHUNKS=("${CHUNK1:-6 30}" "${CHUNK2:-18 42}")
REPLAY_H=${REPLAY_H:-12}
n=0
for entry in "${PLAN[@]}"; do
  sc=${entry%%:*}
  for s in $(echo "${entry#*:}" | tr ',' ' '); do
    for c in "${CHUNKS[@]}"; do
      tag=$(echo "$c" | tr ' ' '-')
      cmd=(cluv submit "${CLUSTERS[$((n % ${#CLUSTERS[@]}))]}" ${CLUV_FLAGS:---no-fetch-results --no-sync-datasets}
           --job-name="rc-$sc-s$s-$tag" --time="${HOURS:-10}:00:00" --mem=8G --cpus-per-task=1 --
           python -m diffusion.reward_check --scenario "$sc" --seed "$s" --epochs $c --hours "$REPLAY_H"
           --n_samples "${N_SAMPLES:-5}" --model "$MODEL" --out "$OUT")
      n=$((n + 1))
      if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
    done
  done
done
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run)'); results in $OUT/"
