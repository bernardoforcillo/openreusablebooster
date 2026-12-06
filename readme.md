# ORB — Open Reusable Booster

**ORB is a source-available Rust platform for developing the flight software of reusable rocket boosters.** It pairs a deterministic 6-DOF flight simulator with a flight-software (GNC) stack, so landing algorithms can be written, stressed and validated on a virtual booster before they ever touch hardware.

> **Status: milestone M1 passed.** The 6-DOF simulator, the flight software (EKF navigation, landing-burn guidance, gimbal attitude control, a mode state machine, and fault detection with safe abort), sensor and thrust fault injection, the Monte Carlo campaign and the 3D viewer are in place. The M1 campaign meets all its targets (see [M1 results](#m1-results)). See the [roadmap](#roadmap) for what comes next.

## Why

The hard part of a reusable booster is not the rocket. It is the software that brings it back: it has to light the engine at exactly the right moment, steer through the atmosphere and touch down at near-zero speed on a pad. ORB is a place to build that software in the open, with a simulator honest enough to break it.

## Design principles

- **The flight software never knows it is in a simulation.** It only receives sensor messages (IMU, GNSS, radar altimeter) and only sends actuator commands (engine on/off, throttle, gimbal). The same code is meant to run on a real flight computer.
- **Embedded-ready.** The contract crate (`msgs`) and the flight software are `#![no_std]` and build for `aarch64-unknown-none`.
- **Deterministic.** The same scenario, seed and build produce bit-identical telemetry, so a failure can be replayed exactly.
- **Verified physics.** Each model is tested against analytic cases: free fall, the Tsiolkovsky rocket equation, conservation of angular momentum and the US Standard Atmosphere.
- **Extensible.** Engines, aerodynamics, atmosphere, gravity, sensors and faults sit behind traits, so a new model can be added without touching the core.

## What's in the simulator today

| Area | Model |
|---|---|
| Dynamics | 6-DOF rigid body with variable mass, center of gravity and inertia; RK4 integration; quaternion attitude |
| Earth | Rotating spherical Earth, point-mass + J2 gravity, ECI / ECEF / local ENU frames |
| Atmosphere | US Standard Atmosphere 1976 (0–86 km), constant wind |
| Propulsion | Throttleable engine with back-pressure losses, minimum throttle, ignition delay and first-order throttle lag; gimbal with angle and rate limits and first-order lag |
| Aerodynamics | Mach × angle-of-attack coefficient tables (0–180°, including engine-first descent, which is passively stable) |
| Sensors | IMU (noise, turn-on bias, random-walk bias drift), GNSS, radar altimeter (range-limited); configurable rate and delivery latency, each with its own seeded RNG stream |
| Loop | Multi-rate scheduler on integer ticks (physics 1 kHz, flight software 100 Hz), zero-order-hold commands, guards against invalid commands; ground contact is interpolated and detected when the nozzle exit plane (the vehicle base), not the CG, reaches the ground, including at tilt |
| Faults | Seeded fault injection: stuck and noisy sensors (IMU accelerometer and gyro, GNSS, radar altimeter) and thrust loss |
| Output | Columnar telemetry in Parquet (truth, commands, actuator response, sensor readings, flight-software status and estimate), versioned schema (v4; `altitude` is the CG, `base_altitude` the nozzle exit plane). The viewer reads older files by column name and warns about an unrecognised schema version |

## Flight software

The `fsw` crate is `#![no_std]`, allocates nothing and depends only on `msgs` and `libm`. It runs at 100 Hz and sees only sensor messages.

| Area | Implementation |
|---|---|
| Navigation | Error-state extended Kalman filter fusing IMU, GNSS and radar altimeter, with latency compensation and innovation gating |
| Guidance | Landing-burn ignition and vertical guidance; lateral law selectable between a cascade law (default) and ZEM/ZEV |
| Control | Gimbal attitude control and throttle commands |
| Modes | Mode state machine: coast, ignition, landing burn, touchdown, abort |
| FDIR | Fault detection (stuck and noisy sensors, thrust deficit, infeasible guidance, navigation divergence, sensor timeout) with safe abort |

The reference vehicle (`vehicles/booster.toml`) is a generic single-engine first stage, sized from public data for a Falcon 9–class booster. It is approximate and is not a replica of any real vehicle.

## Quick start

Requirements: [Rust](https://rustup.rs). The toolchain (1.98.1) and the `aarch64-unknown-none` target install automatically from `rust-toolchain.toml`.

```bash
git clone https://github.com/bernardoforcillo/openreusablebooster.git
cd openreusablebooster

# Run a 5 km unpowered drop through the atmosphere
cargo run --release -p sim-runner -- run \
  --vehicle vehicles/booster.toml \
  --scenario scenarios/drop_5km.toml \
  --out out/drop.parquet

# Light the engine at full throttle until the propellant runs out
cargo run --release -p sim-runner -- run \
  --vehicle vehicles/booster.toml \
  --scenario scenarios/full_burn.toml \
  --fsw const:1.0 \
  --out out/full_burn.parquet
```

Each run prints a summary (end reason, time, touchdown speed, tilt, horizontal offset, propellant left) and writes the full telemetry to Parquet, ready for Python, Polars or DuckDB:

```python
import polars as pl
df = pl.read_parquet("out/drop.parquet")
print(df.select("t", "altitude", "mach", "thrust", "prop_mass").tail())
```

Options: `--seed <u64>` overrides the scenario seed, and `--fsw null|const:<throttle>|gnc|gnc:zem_zev` picks the flight computer: `null` and `const` are stand-ins, `gnc` is the real flight software with the cascade lateral law and `gnc:zem_zev` the same with the ZEM/ZEV lateral law.

```bash
# Powered landing with the flight software
cargo run --release -p sim-runner -- run   --vehicle vehicles/booster.toml   --scenario scenarios/landing_nominal.toml   --fsw gnc   --out out/landing.parquet
```

### Monte Carlo campaigns

```bash
cargo run --release -p sim-runner -- campaign   --vehicle vehicles/booster.toml   --campaign scenarios/m1_campaign.toml   --out out/m1   [--require-pass]
```

The `campaign` subcommand runs the dispersed runs in parallel and writes `summary.csv`, `metrics.txt` and, under `failures/`, a scenario file for each failed run so it can be replayed with `run`. `--runs`, `--seed`, `--threads` and `--lateral cascade|zem_zev` override the campaign file; `--require-pass` exits with code 3 if the M1 targets are not met.

## M1 results

Campaign `scenarios/m1_campaign.toml`: 1000 runs, seed 2026, cascade lateral law.

| Metric | Result | Target |
|---|---|---|
| Landing rate (nominal runs) | 97.40 % (675/693) | ≥ 95 % |
| Fault detection (fault runs) | 100 % (307/307) | ≥ 95 % |
| False aborts (nominal runs) | 0 % | ≤ 1 % |
| Aborts on the wrong fault | 0 | |

Verdict: **passed**. A landing counts as successful when, at touchdown, vertical speed ≤ 3 m/s, horizontal speed ≤ 1.5 m/s, tilt ≤ 5°, angular rate ≤ 5°/s and offset from the pad ≤ 10 m (the `[success]` section of the campaign file).

To reproduce:

```bash
bash scripts/m1-campaign.sh   # writes out/m1/, exits 3 if the targets are not met
```

## 3D viewer

```bash
cargo run --release -p viewer -- out/drop.parquet
# Headless frame, same drawing code as the window (exit code 3 without a GPU)
cargo run --release -p viewer -- out/drop.parquet   --screenshot out/drop.png --t 15 --size 1280x720 [--camera orbit] [--no-ui]
```

| Key / mouse | Action |
|---|---|
| `Space` | play / pause |
| `Left` / `Right` | seek -1 s / +1 s (`Shift`: 10 s) |
| `Home` / `End` | jump to start / end |
| `[` `-` / `]` `+` | slower / faster playback |
| `c` | switch orbit and follow camera |
| `t` / `e` / `v` | toggle trajectories / estimate / vectors |
| `h` | hide or show the panels |
| Left drag / wheel | rotate / zoom the camera |

Legend: true trajectory yellow, estimated trajectory magenta, velocity cyan, thrust red. The engine plume is drawn only while thrust is above zero (even with `engine_on`); velocity and thrust vectors start at the center of mass and are drawn on top of the scene.

## Repository layout

```
crates/
  msgs/        # no_std contract between flight software and simulator
  fsw/         # no_std flight software: navigation, guidance, control, modes, FDIR
  sim-models/  # environment, vehicle and sensor models (traits + implementations)
  sim-core/    # dynamics, integrator, simulation loop with pluggable models, scenarios
  telemetry/   # telemetry schema and Parquet I/O (no simulator dependency)
  sim-runner/  # command-line runner
  viewer/      # 3D flight viewer (wgpu, egui), reads telemetry only
vehicles/      # vehicle definitions (TOML)
scenarios/     # simulation scenarios and the M1 campaign (TOML)
scripts/       # quality gate, M1 campaign
```

## Development

```bash
bash scripts/check.sh
```

This runs formatting, clippy (`-D warnings`), the full test suite, the `no_std` builds of `msgs` and `fsw` for `aarch64-unknown-none` and `scripts/check-boundaries.sh`, which enforces the dependency boundaries between crates, stopping at the first failure. On Windows, run it from Git Bash.

## Roadmap

1. **Simulator foundation**: monorepo, 6-DOF simulator, telemetry, CLI. *(done)*
2. **Flight software for milestone M1**: an EKF navigation filter, landing-burn guidance, gimbal attitude control, a mode state machine, fault detection with safe abort, sensor and thrust fault injection, and a Monte Carlo campaign that measures landing rate, fault detection and false aborts. *(done, M1 passed)*
3. **3D viewer**: a native renderer written from scratch on `wgpu`. *(done)*
4. **Python bindings** for scenarios and analysis. *(next)*

Later milestones: convex-optimization landing guidance (G-FOLD style), active grid fins, a moving drone-ship target, ascent and staging, and hardware-in-the-loop.

## Contributing

Issues and pull requests are welcome, especially from anyone with GNC, flight-software or rocketry experience. Please run `bash scripts/check.sh` before opening a pull request. By contributing, you agree that your contribution is licensed under the same terms as the project.

## License

ORB is **source-available** under the [PolyForm Noncommercial License 1.0.0](license.md).

- **Allowed for free:** personal study, research, hobby and amateur projects, and use by universities, schools, public research organizations, charities and government institutions. You may read, modify and redistribute the code for these purposes.
- **Not allowed without a separate agreement:** any commercial use. For a commercial license, contact the author through [GitHub](https://github.com/bernardoforcillo).

This summary is for convenience only. The [license text](license.md) is what applies.
