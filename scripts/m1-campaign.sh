#!/usr/bin/env bash
# Full M1 Monte Carlo campaign in release mode. Exits 3 if the M1 targets are not met.
set -euo pipefail

cd "$(dirname "$0")/.."

cargo build --release -p sim-runner
"${CARGO_TARGET_DIR:-target}/release/sim-runner" campaign \
    --vehicle vehicles/booster.toml \
    --campaign scenarios/m1_campaign.toml \
    --require-pass \
    --out out/m1
