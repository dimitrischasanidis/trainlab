#!/usr/bin/env bash
# The three follow-up experiments, back to back, then the report.
#
#   bash scripts/gpu/run_followup.sh                 # all three: search, init, long  (about 9 to 10 hours on an RTX PRO 4000)
#   bash scripts/gpu/run_followup.sh search init     # only some of them, in the order given
#   bash scripts/gpu/run_followup.sh long-m          # optional extra: the 400M budget at size m (about 13 hours)
#
#   search   the same automatic recipe search for every architecture (size m, 100M)   ~1.5 h
#   init     LSTM and CNN re-trained from the transformer's starting weights          ~2.5 h
#   long     a third budget, 400M token-gradients, on the size-s models               ~5.5 h
#
# Everything is resumable: finished runs and finished searches are skipped, so after an
# interruption just run the same command again. Output goes to the screen and to followup.log.
#
# Environment variables (optional): VENV=.venv  OUT=results_gpu  LOG=followup.log

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
VENV="${VENV:-.venv}"
OUT="${OUT:-results_gpu}"
LOG="${LOG:-followup.log}"
# shellcheck disable=SC1091
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(search init long)
for s in "${steps[@]}"; do
  case "$s" in search|init|long|long-m) ;; *) echo "unknown step '$s' (choose from: search init long long-m)" >&2; exit 2 ;; esac
done

failed=()
{
  echo "=== follow-up started $(date '+%F %T'): ${steps[*]}"
  for s in "${steps[@]}"; do
    echo; echo "=== step: $s   $(date '+%F %T')"
    if [ "$s" = search ]; then
      python scripts/gpu/search_lm.py --arch transformer lstm tcn --size m --out "$OUT" || failed+=("$s")
    else
      python scripts/gpu/run_lm.py --preset "$s" --out "$OUT" || failed+=("$s")
    fi
  done
  echo; echo "=== report   $(date '+%F %T')"
  python scripts/gpu/make_lm_report.py --out "$OUT" || failed+=(report)
  if [ ${#failed[@]} -eq 0 ]; then
    echo "=== follow-up finished $(date '+%F %T'); results in $OUT/LM_RESULTS.md"
  else
    echo "=== follow-up finished $(date '+%F %T') with problems in: ${failed[*]}  (run the same command again to retry)"
  fi
} 2>&1 | tee -a "$LOG"
