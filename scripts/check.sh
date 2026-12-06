#!/usr/bin/env bash
# Quality gate: runs the checks in order, stopping at the first error.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> cargo fmt --check"
cargo fmt --check

echo "==> cargo clippy"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> cargo test"
cargo test --workspace

echo "==> cargo build (msgs, aarch64-unknown-none)"
cargo build -p msgs --target aarch64-unknown-none

echo "==> cargo build (fsw, aarch64-unknown-none)"
cargo build -p fsw --target aarch64-unknown-none

echo "==> dependency boundaries"
bash scripts/check-boundaries.sh

echo "OK: all checks passed"
