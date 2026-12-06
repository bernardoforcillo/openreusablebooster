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

echo "==> confini delle dipendenze"
# Dipendenze normali (non dev) di un pacchetto, un nome per riga.
deps() {
    cargo tree -p "$1" -e normal --prefix none --format '{p}' | cut -d' ' -f1 | sort -u
}
# forbid PKG DEP...: fallisce se PKG dipende (anche indirettamente) da un DEP.
forbid() {
    local pkg=$1
    shift
    local d
    d=$(deps "$pkg")
    for bad in "$@"; do
        if grep -qx "$bad" <<<"$d"; then
            echo "ERRORE: $pkg dipende da $bad"
            exit 1
        fi
    done
}
# Il contratto non dipende da nulla.
[ "$(deps msgs)" = "msgs" ] || { echo "ERRORE: msgs ha dipendenze"; exit 1; }
# Lo schema della telemetria non dipende dal simulatore.
forbid telemetry msgs sim-models sim-core nalgebra rand
# Il nucleo fisico non dipende da arrow/parquet ne' dalla grafica.
forbid sim-core arrow parquet wgpu winit
forbid sim-models arrow parquet telemetry sim-core
# Piani successivi: il FSW dipende solo da msgs; viewer legge solo la
# telemetria, senza simulatore.
if [ -d crates/fsw ]; then
    [ "$(deps fsw | grep -vx -e fsw -e msgs)" = "" ] || {
        echo "ERRORE: fsw dipende da crate diversi da msgs"
        exit 1
    }
fi
if [ -d crates/viewer ]; then
    forbid viewer sim-core sim-models fsw
fi

echo "OK: tutti i controlli superati"
