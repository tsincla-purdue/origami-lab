#!/usr/bin/env bash
# Only fresh, listener-free synthetic fixtures. Run from the implementation checkout.
set -euo pipefail
mkdir "${1:?new directory}"
root=$(realpath "$1")
base=$(realpath "${2:?clean built 1e83568 checkout}")
[[ $(git -C "$base" rev-parse HEAD) == 1e83568aa164f68c3b48fabd62049c12b19a9d79 ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m worldmodel.fixture31 "$root/data"
inputs=(--foundation "$root/data/foundation" --cache "$root/data/cache"
        --bayes "$root/data/bayes" --temporal "$root/data/temporal")
common=("${inputs[@]}" --skip-diagnostics --threads 1 --train-every 2 --optimizer-steps 1
        --stage282 --mechanics both --trace-every 1)
full=(--paper-decisions 500 --stage31 full --social --invitations-disabled --stage33 full --thought-archive-mib 32)
parent() (
  cd "$base"
  local dir=$1 seed=$2 stop=$3
  mkdir "$dir"
  local initial=(node scripts/continual-lifetime.mjs "${common[@]}" --seed "$seed" --decisions 750 --output "$dir/history")
  if CLYDIE_TEST_INTERRUPT_GENERATION=2 "${initial[@]}" > "$dir/log" 2>&1; then exit 1; fi
  grep 'code 86' "$dir/log"
  "${initial[@]}" --stage31 full
  python -m worldmodel.fork_lifetime execute --source "$dir/history" --destination "$dir/parent" \
    --backup "$dir/backup" --parent-checkout "$base" --anchor-generation 3 --anchor-decisions 750 \
    "${inputs[@]}" > "$dir/fork.log"
  local plan=(node scripts/continual-lifetime.mjs "${common[@]}" --seed "$seed" --output "$dir/parent"
              --decisions "$stop" --from-decisions 750)
  "${plan[@]}" --authorize-extension
  "${plan[@]}" --authorize-paper-lifetime --paper-decisions 500
)
parent "$root/cal" 17 1750
for arm in reference off observe resume; do cp -R "$root/cal/parent" "$root/$arm"; done
run() {
  local arm=$1
  shift
  node scripts/continual-lifetime.mjs "${common[@]}" "${full[@]}" --output "$root/$arm" --decisions 1750 "$@"
}
(cd "$base"; run reference)
run off
run observe --stage34 observe
if CLYDIE_TEST_INTERRUPT_GENERATION=5 run resume --stage34 observe > "$root/crash.log" 2>&1; then exit 1; fi
grep 'code 86' "$root/crash.log"
if run resume > "$root/omit.log" 2>&1; then exit 1; fi
grep 'Cannot disable Stage 3.4' "$root/omit.log"
run resume --stage34 observe
python - "$root" <<'PY'
import sys
from pathlib import Path
import torch
from worldmodel.verify31 import compare
from worldmodel.verify33 import history
root = Path(sys.argv[1])
for arm in ('off', 'observe'):
    history(root/'reference', root/arm)
history(root/'observe', root/'resume', True)
for i in (6, 7):
    def load(name):
        return torch.load(root/name/'generations'/f'{i:08}.pt', weights_only=True)
    compare(load('observe')['stage34'], load('resume')['stage34'])
    for name in ('off','observe'):
        a,b = [load(path)['stage33'] for path in ('reference',name)]
        del a['detail'],b['detail']
        compare(a,b)
PY
python -m worldmodel.report34 viewer "$root/observe" --out "$root/timeline.html"
python -m worldmodel.report34 calibrate "$root/observe" --out "$root/calibration.json"
parent "$root/test" 19 1250
python -m worldmodel.trial34 "$root/test/parent" "$root/arms" "$root/calibration.json" 750 \
  "${common[@]}" "${full[@]}" --seed 19 --decisions 1250
python -m worldmodel.report34 compare "$root/arms" --out "$root/pairs.json"
