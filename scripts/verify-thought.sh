#!/usr/bin/env bash
# Only disposable inputs produced by scripts/verify-autobiography.sh.
set -euo pipefail
root=$(realpath "${1:?new test directory}")
legacy=$(realpath "${2:?verify-autobiography output}")
reviewed=$(realpath "${3:?clean bc47814 checkout with builds}")
mkdir "$root"
inputs=(--foundation "$legacy/data/foundation" --cache "$legacy/data/cache"
        --bayes "$legacy/data/bayes" --temporal "$legacy/data/temporal")
common=("${inputs[@]}" --skip-diagnostics --threads 1 --train-every 2 --optimizer-steps 1
        --stage282 --mechanics both --decisions 1750 --trace-every 1)
run_arm() {
  local arm=$1
  shift
  node scripts/continual-lifetime.mjs "${common[@]}" --output "$root/$arm" \
    --paper-decisions 500 --stage31 full --social --invitations-disabled "$@"
}
# Give a new synthetic fork a finite test plan, including contiguous episodes.
(
  cd "$reviewed"
  python -m worldmodel.fork_lifetime execute --source "$legacy/newfull" --destination "$root/parent" \
    --backup "$root/backup" --parent-checkout "$reviewed" --anchor-generation 3 --anchor-decisions 750 \
    "${inputs[@]}" > "$root/fork.log"
  for op in authorize-extension authorize-paper-lifetime; do
    opts=(--from-decisions 750)
    if [[ $op == authorize-paper-lifetime ]]; then opts+=(--paper-decisions 500); fi
    node scripts/continual-lifetime.mjs "${common[@]}" --output "$root/parent" --"$op" "${opts[@]}" > "$root/$op.log"
  done
)
for arm in reference absent shadow full comparison retry; do cp -R "$root/parent" "$root/$arm"; done
(cd "$reviewed"; run_arm reference)
run_arm absent
for arm in shadow full comparison; do
  run_arm "$arm" --stage33 "$arm" --thought-archive-mib 8
done
# Crash after sealing episode five. Regenerate after losing the first activation.
if CLYDIE_TEST_INTERRUPT_GENERATION=5 run_arm retry --stage33 full --thought-archive-mib 8 > "$root/retry.log" 2>&1; then exit 1; fi
grep 'code 86' "$root/retry.log"
printf 'fixture damage' > "$root/retry/generations/00000004.pt"
for opts in '' '--stage33 comparison'; do
  if run_arm retry $opts > "$root/reject.log" 2>&1; then exit 1; fi
  grep 'Stage 3.3' "$root/reject.log"
done
if CLYDIE_TEST_INTERRUPT_GENERATION=5 run_arm retry --stage33 full --thought-archive-mib 8 > "$root/recover.log" 2>&1; then exit 1; fi
grep 'code 86' "$root/recover.log"
run_arm retry --stage33 full --thought-archive-mib 8
python -m worldmodel.verify33 "$root"
# Generation six ends in a live thread. Lose generation seven and replay.
cp -R "$root/full" "$root/active"
printf 'fixture damage' > "$root/active/generations/00000007.pt"
run_arm active --stage33 full --thought-archive-mib 8
python - "$root" <<'PY'
from pathlib import Path
import sys
from worldmodel.verify33 import history
root=Path(sys.argv[1])
history(root/"full",root/"active",True)
PY
node scripts/export-autobiography.mjs --input "$root/full" --output "$root/offline.html"
python -m worldmodel.report33 export "$root/full" --out "$root/roundtrip" > "$root/result.json"
node scripts/test-thought.mjs "$root/offline.html" "$root/roundtrip/report.json"
python -m worldmodel.calibrate33 "$root/parent" > "$root/calibration.json"
python -m worldmodel.report33 freeze "$root/parent" --out "$root/withheld"
for arm in full shadow comparison; do
  cp -R "$root/parent" "$root/held-$arm"
  run_arm "held-$arm" --stage33 "$arm" --thought-exclusions "$root/withheld/exclusions.json"
  python -m worldmodel.report33 report "$root/held-$arm" --held "$root/withheld" > "$root/held-$arm.json"
done
