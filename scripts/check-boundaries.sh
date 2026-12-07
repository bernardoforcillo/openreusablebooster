#!/usr/bin/env bash
# Dependency boundaries between crates: the single definition of the rules.
# Exits 0 and prints "OK: boundaries respected" if all rules hold,
# otherwise prints the violation ("ERROR: ...") and exits 1.
set -euo pipefail

cd "$(dirname "$0")/.."

# No Python anywhere in ORB (user decision). This script is excluded because it
# names the patterns it bans.
if git ls-files | grep -E '\.py$|(^|/)pyproject\.toml$|(^|/)setup\.py$|(^|/)requirements[^/]*\.txt$'; then
    echo "ERROR: Python files in the repository"
    exit 1
fi
if git ls-files -z -- ':(exclude)scripts/check-boundaries.sh' |
    xargs -0 grep -nI -i -E 'python|pyo3|maturin|numpy' --; then
    echo "ERROR: Python code, bindings or references in tracked files"
    exit 1
fi

# Normal (non-dev) dependencies of a package, one name per line.
deps() {
    cargo tree -p "$1" -e normal --prefix none --format '{p}' | cut -d' ' -f1 | sort -u
}
# forbid PKG DEP...: fails if PKG depends (even indirectly) on any DEP.
forbid() {
    local pkg=$1
    shift
    local d
    d=$(deps "$pkg")
    for bad in "$@"; do
        if grep -qx "$bad" <<<"$d"; then
            echo "ERROR: $pkg depends on $bad"
            exit 1
        fi
    done
}

# The contract depends on nothing.
[ "$(deps msgs)" = "msgs" ] || { echo "ERROR: msgs has dependencies"; exit 1; }
# The telemetry schema does not depend on the simulator.
forbid telemetry msgs sim-models sim-core nalgebra rand
# The physics core depends on neither arrow/parquet nor graphics.
forbid sim-core arrow parquet wgpu winit
forbid sim-models arrow parquet telemetry sim-core

# The FSW depends only on the contract and libm.
fsw_deps=$(deps fsw | tr '\n' ' ')
[ "$fsw_deps" = "fsw libm msgs " ] || {
    echo "ERROR: fsw must depend only on libm and msgs, found: $fsw_deps"
    exit 1
}
# No simulator or telemetry crate depends on the FSW: only
# sim-runner (the composition root) links them.
forbid sim-core fsw
forbid sim-models fsw
forbid telemetry fsw
# The FSW stays no_std without alloc.
if grep -rn "extern crate alloc\|extern crate std" crates/fsw/src; then
    echo "ERROR: fsw uses alloc or std"
    exit 1
fi

# The viewer reads only the telemetry, without the simulator.
if [ -d crates/viewer ]; then
    forbid viewer sim-core sim-models fsw
fi

# ORB Lab GPU core: may use the simulator models, never the FSW or I/O/graphics stacks.
if [ -d crates/orb-lab-gpu ]; then
    forbid orb-lab-gpu fsw arrow parquet winit egui
    for p in msgs fsw sim-models sim-core telemetry; do forbid "$p" orb-lab-gpu; done
    [ -d crates/viewer ] && forbid viewer orb-lab-gpu
fi
forbid sim-models wgpu rayon

# ORB Lab task API: over the GPU core, never the FSW, I/O/graphics stacks or a trainer.
if [ -d crates/orb-lab ]; then
    forbid orb-lab fsw sim-runner arrow parquet winit egui burn cubecl
    for p in msgs fsw sim-models sim-core telemetry orb-lab-gpu; do forbid "$p" orb-lab; done
    [ -d crates/viewer ] && forbid viewer orb-lab
fi

echo "OK: boundaries respected"
