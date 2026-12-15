#!/usr/bin/env bash
# Dedicated fresh copies only, with synthetic prior dates.
set -euo pipefail
root=$(realpath "${1:?verify-thought directory}")
legacy=$(realpath "${2:?verify-autobiography directory}")
wrapper="$root/instrument"
cat >"$wrapper" <<'EOF'
#!/usr/bin/env bash
if [[ $1 == -u && $2 == -m && $3 == worldmodel.continual_lifetime ]]; then
  shift 3
  exec python -u -m worldmodel.benchmark33 "$@"
fi
exec python "$@"
EOF
chmod +x "$wrapper"
for size in 0 1024; do
  for arm in absent shadow; do
    dest="$root/bench-$size-$arm"
    mkdir "$dest"
    cp -R "$root/parent/." "$dest/"
    touch "$dest/synthetic-stress"
    opts=()
    if [[ $arm == shadow ]]; then opts+=(--stage33 shadow --thought-archive-mib 8); fi
    SYNTHETIC_POOL=$size node scripts/continual-lifetime.mjs --foundation "$legacy/data/foundation" \
      --cache "$legacy/data/cache" --bayes "$legacy/data/bayes" --temporal "$legacy/data/temporal" \
      --skip-diagnostics --threads 1 --train-every 2 --optimizer-steps 1 --stage282 --mechanics both \
      --decisions 1750 --trace-every 1 --output "$dest" --paper-decisions 500 --stage31 full --social \
      --invitations-disabled --python "$wrapper" "${opts[@]}"
    cat "$dest/bench.json"
  done
done
