# ORB — Open Reusable Booster

**ORB is a source-available Rust platform for developing the flight software of reusable rocket boosters.** It pairs a deterministic 6-DOF flight simulator with a flight-software (GNC) stack, so landing algorithms can be written, stressed and validated on a virtual booster before they ever touch hardware.

> **Status: early development.** The simulator foundation is in place (6-DOF dynamics, environment, vehicle, sensors, telemetry, CLI). The flight software (navigation, guidance, control, fault detection) and Monte Carlo campaigns are next. See the [roadmap](#roadmap).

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
| Loop | Multi-rate scheduler on integer ticks (physics 1 kHz, flight software 100 Hz), zero-order-hold commands, interpolated ground contact, guards against invalid commands |
| Output | Columnar telemetry in Parquet (truth, commands, actuator response, sensor readings, flight-software status and estimate), versioned schema |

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

Options: `--seed <u64>` overrides the scenario seed, and `--fsw null|const:<throttle>` picks a stand-in flight computer until the real flight software lands.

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
  sim-models/  # environment, vehicle and sensor models (traits + implementations)
  sim-core/    # dynamics, integrator, simulation loop with pluggable models, scenarios
  telemetry/   # telemetry schema and Parquet I/O (no simulator dependency)
  sim-runner/  # command-line runner
  viewer/      # 3D flight viewer (wgpu, egui), reads telemetry only
vehicles/      # vehicle definitions (TOML)
scenarios/     # simulation scenarios (TOML)
scripts/       # quality gate
```

## Development

```bash
bash scripts/check.sh
```

This runs formatting, clippy (`-D warnings`), the full test suite and the `no_std` build of `msgs` for `aarch64-unknown-none`, stopping at the first failure. On Windows, run it from Git Bash.

## Roadmap

1. **Simulator foundation**: monorepo, 6-DOF simulator, telemetry, CLI. *(done)*
2. **Flight software for milestone M1**: an EKF navigation filter, landing-burn guidance, gimbal attitude control, a mode state machine, fault detection with safe abort, sensor and thrust fault injection, and a Monte Carlo campaign that measures landing rate, fault detection and false aborts.
3. **3D viewer**: a native renderer written from scratch on `wgpu`.
4. **Python bindings** for scenarios and analysis.

Later milestones: convex-optimization landing guidance (G-FOLD style), active grid fins, a moving drone-ship target, ascent and staging, and hardware-in-the-loop.

## Contributing

Issues and pull requests are welcome, especially from anyone with GNC, flight-software or rocketry experience. Please run `bash scripts/check.sh` before opening a pull request. By contributing, you agree that your contribution is licensed under the same terms as the project.

## License

ORB is **source-available** under the [PolyForm Noncommercial License 1.0.0](license.md).

- **Allowed for free:** personal study, research, hobby and amateur projects, and use by universities, schools, public research organizations, charities and government institutions. You may read, modify and redistribute the code for these purposes.
- **Not allowed without a separate agreement:** any commercial use. For a commercial license, contact the author through [GitHub](https://github.com/bernardoforcillo).

This summary is for convenience only. The [license text](license.md) is what applies.
