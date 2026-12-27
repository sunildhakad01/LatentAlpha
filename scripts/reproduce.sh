#!/usr/bin/env bash
# Repeat the published pipeline from the raw download, without touching artifacts/.
#
#   bash scripts/reproduce.sh demo       30 stocks, about 2 minutes: shows that everything runs
#   bash scripts/reproduce.sh research   200 stocks, about 15 minutes: compares with the published tables
#
# Results go to data/runs/<profile>/, which Git ignores. The holdout is never opened.
set -euo pipefail
cd "$(dirname "$0")/.."

profile=${1:-demo}
case $profile in demo | research) ;; *) echo "usage: $0 [demo|research]" >&2; exit 2 ;; esac
out=data/runs/$profile
config=$out/run/config.yaml
results=$out/public
rm -rf "$out"

step() { printf '\n== %s\n' "$*"; uv run "$@"; }

step latentalpha-release plan --profile "$profile" --out "$out/run"
step latentalpha-data acquire
step latentalpha-data factors
step latentalpha-data build --config "$config"
step latentalpha-factors --config "$config" --publish "$results/factors"
step latentalpha-models split --config "$config" --publish "$results/models"
step latentalpha-models run --config "$config" --publish "$results/models"
step latentalpha-discover --config "$config" --models "$results/models" --publish "$results/discovery"
step latentalpha-backtest --config "$config" --results "$results" --publish "$results/portfolio"
step latentalpha-release bundle --source "$results" --run "$out/run" --version "local-$profile" --out "$out"

compare=()
if [ "$profile" = research ]; then compare=(--compare artifacts/public); fi
step latentalpha-release verify "$out/latentalpha-local-$profile.zip" "${compare[@]}"
