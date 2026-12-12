#!/usr/bin/env bash
# Full M2 RTLS dispersion campaign in release mode. Exits 3 if the landing
# target is not met.
set -euo pipefail

cd "$(dirname "$0")/.."

cargo build --release -p sim-runner
"${CARGO_TARGET_DIR:-target}/release/sim-runner" campaign \
    --vehicle vehicles/booster.toml \
    --campaign scenarios/m2_rtls_campaign.toml \
    --require-pass \
    --out out/m2-rtls "$@"
