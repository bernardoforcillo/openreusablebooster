# ORB — Open Reusable Booster

**ORB is a source-available Rust platform for developing the flight software of reusable rocket boosters.** It pairs a deterministic 6-DOF flight simulator with a flight-software (GNC) stack, so landing algorithms can be written, stressed and validated on a virtual booster before they ever touch hardware.

> **Status: milestone M1 passed, with contact physics.** The 6-DOF simulator, the flight software (EKF navigation, landing-burn guidance, gimbal attitude control, a mode state machine, landing-gear deployment, and fault detection with safe abort), sensor and thrust fault injection, ground contact on spring-damper landing legs, the Monte Carlo campaign and the 3D viewer are in place. A landing is judged on the booster standing on its legs after the contact phase, and the M1 campaign meets all its targets (see [M1 results](#m1-results)). Next is ORB Lab, GPU-parallel simulation for reinforcement learning (see the [roadmap](#roadmap)).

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
| Landing gear | Four deployable and stowable legs with deploy and stow times, a gear position and lock report to the flight software, and extra drag and centre-of-pressure shift while deployed |
| Ground contact | The ground reference is the foot plane, below the nozzle exit. Each foot is a spring-damper with regularized Coulomb friction, and the run keeps going after the first contact until an end reason: `Settled` (at rest on the legs), `TippedOver` (tilt above 30°), `LegFailure` (a leg load above its limit), `StructuralImpact` (the body or an unlocked foot hits the ground) or `SettleTimeout` (not settled 15 s after the first contact); `Timeout` if the scenario duration runs out. Physics is sub-stepped during contact for stability |
| Loop | Multi-rate scheduler on integer ticks (physics 1 kHz, flight software 100 Hz), zero-order-hold commands, guards against invalid commands |
| Faults | Seeded fault injection: stuck and noisy sensors (IMU accelerometer and gyro, GNSS, radar altimeter) and thrust loss |
| Output | Columnar telemetry in Parquet (truth, commands, actuator response, sensor readings, flight-software status and estimate), versioned schema v5: `altitude` is the CG and `base_altitude` the foot plane; the gear and contact columns are `gear_cmd`, `gear_pos`, `gear_locked`, `leg_load_n_1..4`, `leg_stroke_m_1..4`, `leg_failed_1..4`, `contact_count`, `foot_altitude` and `end_reason` (set on the last row). The viewer reads older files by column name and warns about an unrecognised schema version |

## Flight software

The `fsw` crate is `#![no_std]`, allocates nothing and depends only on `msgs` and `libm`. It runs at 100 Hz and sees only sensor messages.

| Area | Implementation |
|---|---|
| Navigation | Error-state extended Kalman filter fusing IMU, GNSS and radar altimeter, with latency compensation and innovation gating |
| Guidance | Landing-burn ignition and vertical guidance that bring the foot plane to the pad; lateral law selectable between a cascade law (default) and ZEM/ZEV; drag model with in-flight calibration, including the deployed gear |
| Control | Gimbal attitude control and throttle commands |
| Modes | Mode state machine: coast, ignition, landing burn, touchdown, abort; touchdown detected from the leg loads in the measured acceleration, engine cut on contact |
| Landing gear | Latched deploy command during the landing burn (below 300 m or 8 s to go); legs already out are never stowed close to the ground |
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

Each run prints a summary (end reason, final mode and fault code, first-contact time, touchdown speed, tilt, horizontal offset, propellant left, and the end state on the legs: tilt, foot offset, failed legs, peak leg load) and writes the full telemetry to Parquet, ready for Python, Polars or DuckDB:

```python
import polars as pl
df = pl.read_parquet("out/drop.parquet")
print(df.select("t", "altitude", "mach", "thrust", "prop_mass").tail())
```

After an abort the end reason carries a note, for example `end reason: Settled (after abort)`, so it does not read as a nominal landing.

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

Campaign `scenarios/m1_campaign.toml`: 1000 runs, seed 2026, cascade lateral law (693 nominal runs, 307 with an injected fault).

| Metric | Result | Target |
|---|---|---|
| Landing rate (nominal runs) | 98.70 % (684/693) | ≥ 95 % |
| Fault detection (fault runs) | 100 % (307/307) | ≥ 95 % |
| False aborts (nominal runs) | 0 % (0/693) | ≤ 1 % |
| Aborts on the wrong fault | 0 | |
| *Reported only:* first contact within the first-contact thresholds | 97.98 % (679/693) | |

Verdict: **passed**. A nominal run counts as landed when it ends `Settled` (at rest on its legs with the engine off), upright (end tilt < 10°), with all four legs intact, with the foot-plane centre ≤ 10 m from the pad, and with propellant left at first contact. The first-contact thresholds of the `[success]` section of the campaign file (vertical speed ≤ 3 m/s, horizontal speed ≤ 1.5 m/s, tilt ≤ 5°, angular rate ≤ 5°/s, offset ≤ 10 m) are still computed and reported, but no longer decide the verdict. End reasons of the nominal runs: 692 `Settled`, 1 `LegFailure`; the 9 nominal runs that did not land are 8 that settled upright more than 10 m from the pad and the leg failure.

To reproduce:

```bash
bash scripts/m1-campaign.sh   # writes out/m1/, exits 3 if the targets are not met
```

## ORB Lab GPU core

`crates/orb-lab-gpu` steps N independent boosters in parallel, either with WGSL compute kernels on the GPU (`wgpu`, f32) or with a rayon CPU backend (f64) behind the same Rust batch API. It is the simulation core of ORB Lab; the task API and Python bindings come next.

```rust
let config = BatchConfig::booster_default()?;
let mut sim = BatchSim::new(&config, 65536, Backend::Auto)?; // Gpu | Cpu | Auto
sim.set_actions(&actions)?;                                  // [n][ACT_DIM], row-major
sim.step(20)?;                                               // 20 physics ticks at 1 kHz
let obs = sim.read_obs()?;                                   // 32 floats per env
```

`Backend::Auto` uses the GPU and falls back to the CPU backend when no usable adapter exists. Software adapters (WARP, lavapipe) are rejected unless `ORB_ALLOW_SOFTWARE_GPU=1`.

- **Frame and precision.** The frame is the pad-centred ENU frame (x East, y North, z Up, rotating with the Earth). The GPU computes in f32 with compensated (TwoSum) sums for position, velocity and propellant; the CPU backend and the reference simulator use f64.
- **Guarantees.** Every physics model has a GPU-vs-CPU parity test, and the rollouts are cross-validated against `sim-core` on randomized scenarios. The same machine, build, config, seeds and actions give bit-identical buffers, and the CPU backend gives the same results whatever the rayon thread count. The tolerances are pinned in the tests.
- **Landing gear.** The gear and contact model mirrors Piano 4 (S1-S9).

Benchmark (`--readback none` still waits for the GPU to finish, so it is synchronized GPU-bound throughput without readback; the `obs` rows include the observation readback):

```
cargo run --release -p orb-lab-gpu --bin orb-lab-bench -- --backend gpu
cargo run --release -p orb-lab-gpu --bin orb-lab-bench -- --backend cpu --n 1024,4096 --steps 20
```

Measured on an RTX 5050 Laptop GPU (Vulkan, driver 610.71) and a 16-thread CPU, 20 physics ticks per policy step, 200 steps, actions uploaded (`set_actions`) in every policy step, free flight (no contact sub-steps):

| Backend | Readback | N | env-steps/s | physics steps/s |
|---|---|---|---|---|
| gpu | obs | 1024 | 2.09 M | 42 M |
| gpu | obs | 4096 | 5.09 M | 102 M |
| gpu | obs | 16384 | 5.47 M | 109 M |
| gpu | obs | 65536 | 6.28 M | 126 M |
| gpu | none | 65536 | 19.6 M | 392 M |
| gpu | state | 65536 | 3.04 M | 61 M |
| cpu | obs | 1024 | 0.22 M | 4.4 M |
| cpu | obs | 4096 | 0.24 M | 4.8 M |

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

Legend: true trajectory yellow, estimated trajectory magenta, velocity cyan, thrust red. The engine plume is drawn only while thrust is above zero (even with `engine_on`); velocity and thrust vectors start at the center of mass and are drawn on top of the scene. The landing legs open and close with `gear_pos` and are coloured by load (warning from 50 % of the failure load, overload from 90 %, failed), and the panel shows the run's end reason.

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
  orb-lab-gpu/ # ORB Lab batch simulator (wgpu compute and rayon), throughput benchmark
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
4. **Contact physics**: deployable landing gear, spring-damper legs with friction, structural impacts, end reasons after contact, and the M1 verdict judged on the settled vehicle. *(done, M1 passed)*
5. **ORB Lab**: GPU-parallel booster simulation for reinforcement learning, with thousands of boosters stepped in parallel on `wgpu` compute shaders, a task API with Python bindings, training examples, and export of a trained policy back into the `no_std` flight software, where it flies the M1 campaign next to the classical GNC. *(next)*
6. **Milestone M2**: the full return, from liftoff through boostback to a return to the launch site (RTLS) or a landing on a moving drone ship.

Later: convex-optimization landing guidance (G-FOLD style), active grid fins, ascent and staging, and hardware-in-the-loop.

## Contributing

Issues and pull requests are welcome, especially from anyone with GNC, flight-software or rocketry experience. Please run `bash scripts/check.sh` before opening a pull request. By contributing, you agree that your contribution is licensed under the same terms as the project.

## License

ORB is **source-available** under the [PolyForm Noncommercial License 1.0.0](license.md).

- **Allowed for free:** personal study, research, hobby and amateur projects, and use by universities, schools, public research organizations, charities and government institutions. You may read, modify and redistribute the code for these purposes.
- **Not allowed without a separate agreement:** any commercial use. For a commercial license, contact the author through [GitHub](https://github.com/bernardoforcillo).

This summary is for convenience only. The [license text](license.md) is what applies.
