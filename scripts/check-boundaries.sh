#!/usr/bin/env bash
# Confini delle dipendenze tra i crate: unica definizione delle regole.
# Esce con 0 e stampa "OK: confini rispettati" se tutte le regole valgono,
# altrimenti stampa la violazione ("ERRORE: ...") ed esce con 1.
set -euo pipefail

cd "$(dirname "$0")/.."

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

# Il FSW dipende solo dal contratto e da libm.
fsw_deps=$(deps fsw | tr '\n' ' ')
[ "$fsw_deps" = "fsw libm msgs " ] || {
    echo "ERRORE: fsw deve dipendere solo da libm e msgs, trovato: $fsw_deps"
    exit 1
}
# Nessun crate del simulatore o della telemetria dipende dal FSW: solo
# sim-runner (la composition root) li collega.
forbid sim-core fsw
forbid sim-models fsw
forbid telemetry fsw
# Il FSW resta no_std senza alloc.
if grep -rn "extern crate alloc\|extern crate std" crates/fsw/src; then
    echo "ERRORE: fsw usa alloc o std"
    exit 1
fi

# Il visualizzatore legge solo la telemetria, senza simulatore.
if [ -d crates/viewer ]; then
    forbid viewer sim-core sim-models fsw
fi

echo "OK: confini rispettati"
