#!/bin/bash
# Label-quality check (diffusion/replay.py): replay B1's vs merit's routing of sampled pilot epochs in the real
# simulator (real stage 2, merit and B1 continuations), 3 / 6 / 12 h after the epoch. One cluv job per (seed, epoch
# chunk): the pilot's n5 seeds 1-6, epochs t = 0, 3, ..., 48 (17 per seed, ~100 in all), 4 chunks per seed.
#
#   bash scripts/cluv/submit_replay.sh          DRY_RUN=1 bash scripts/cluv/submit_replay.sh
# Settings: OUT (results_cluv/diffusion/replay/v1), SEEDS (1..6), CLUSTERS (narval nibi mila), HOURS (8),
#   EPOCHS (one chunk of epochs instead of the 4 default ones), REPLAY_H (12: hours replayed after each epoch)
# Whole day, B1 vs merit routing at every step (same stage 2):
#   EPOCHS=0 REPLAY_H=24 OUT=results_cluv/diffusion/replay/day_v1 bash scripts/cluv/submit_replay.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-results_cluv/diffusion/replay/v1}
LABELS=${LABELS:-results_cluv/diffusion/labels/pilot/n5}
CLUSTERS=(${CLUSTERS:-narval nibi mila})
SEEDS=${SEEDS:-"1 2 3 4 5 6"}
CHUNKS=("0 12 24 36 48" "3 15 27 39" "6 18 30 42" "9 21 33 45")
if [ -n "${EPOCHS:-}" ]; then CHUNKS=("$EPOCHS"); fi           # e.g. EPOCHS=0 REPLAY_H=24: whole-day comparison
REPLAY_H=${REPLAY_H:-12}
n=0
for s in $SEEDS; do
  for c in "${CHUNKS[@]}"; do
    tag=$(echo "$c" | tr ' ' '-')
    cmd=(cluv submit "${CLUSTERS[$((n % ${#CLUSTERS[@]}))]}" ${CLUV_FLAGS:---no-fetch-results --no-sync-datasets} --job-name="rep-n5-s$s-$tag" --time="${HOURS:-8}:00:00"
         --mem=8G --cpus-per-task=1 -- python -m diffusion.replay --scenario n5 --seed "$s" --epochs $c --hours "$REPLAY_H" --out "$OUT"
         --label_dir "$LABELS")
    n=$((n + 1))
    if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
  done
done
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run)'); results in $OUT/"
