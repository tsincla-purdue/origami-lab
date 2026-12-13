#!/usr/bin/env bash
# Run in the repository with a fresh disposable directory as the only argument.
set -euo pipefail
root=${1:?supply a new directory}
mkdir "$root"
root=$(cd "$root" && pwd)
python -m worldmodel.fixture31 "$root/data"
run() {
  local arm=$1
  shift
  node scripts/continual-lifetime.mjs --foundation "$root/data/foundation" --cache "$root/data/cache" \
    --bayes "$root/data/bayes" --temporal "$root/data/temporal" --skip-diagnostics --threads 1 \
    --train-every 2 --optimizer-steps 1 --stage282 --mechanics both --decisions 750 --trace-every 1 \
    --output "$root/$arm" "$@"
}
interrupt() {
  local generation=$1
  shift
  if CLYDIE_TEST_INTERRUPT_GENERATION=$generation run "$@" >"$root/interrupt-$generation.log" 2>&1; then
    echo "Expected interruption" >&2
    exit 1
  fi
  grep 'code 86' "$root/interrupt-$generation.log"
}
interrupt 2 parent
for arm in base absent newcontrol newmotor newfull interrupt; do cp -R "$root/parent" "$root/$arm"; done
if [[ -n ${REVIEWED_CHECKOUT:-} ]]; then
  (cd "$REVIEWED_CHECKOUT" && run base)
else
  run base
fi
run absent
for arm in control motor full; do run "new$arm" --stage31 "$arm"; done
interrupt 3 interrupt --stage31 full
run interrupt --stage31 full
python -m worldmodel.verify31 "$root"
node scripts/export-autobiography.mjs --input "$root/newfull" --output "$root/full.html"
python -m worldmodel.example31 "$root/newfull" "$root/examples"
node scripts/test-autobiography.mjs "$root/full.html" "$root/examples/"*.html
node scripts/test-autobiography-flip.mjs
# Only damage a new disposable copy. Both generations must still be present.
cp -R "$root/newfull" "$root/fallback"
printf 'damaged fixture' >"$root/fallback/generations/00000003.pt"
run fallback --stage31 full
cp -R "$root/newfull" "$root/missing"
mv "$root/missing/autobiography" "$root/omitted"
python - "$root" <<'PY'
from pathlib import Path
import sys
from worldmodel.report31 import report
from worldmodel.verify31 import verify
root = Path(sys.argv[1])
verify(root/"newfull",root/"fallback",True)
full,missing = (report(root/name) for name in ("newfull","missing"))
assert full.pop("viewer")["detailed"] > 0
assert missing.pop("viewer")["missing"]
assert full == missing
PY
