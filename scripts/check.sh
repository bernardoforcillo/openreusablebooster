#!/usr/bin/env bash
# Quality gate: esegue i controlli in ordine, fermandosi al primo errore.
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

echo "OK: tutti i controlli superati"
