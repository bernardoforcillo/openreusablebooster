# ORB — Open Reusable Booster

**ORB is a source-available Rust platform for developing the flight software of reusable rocket boosters.** It pairs a deterministic 6-DOF flight simulator with a flight-software (GNC) stack, so landing algorithms can be written, stressed and validated on a virtual booster before they ever touch hardware.

> **Status: milestone M1 passed, with contact physics.** The 6-DOF simulator, the flight software (EKF navigation, landing-burn guidance, gimbal attitude control, a mode state machine, landing-gear deployment, and fault detection with safe abort), sensor and thrust fault injection, ground contact on spring-damper landing legs, the Monte Carlo campaign and the 3D viewer are in place. A landing is judged on the booster standing on its legs after the contact phase, and the M1 campaign meets all its targets (see [M1 results](#m1-results)). Next is ORB Lab, GPU-parallel simulation for reinforcement learning (see the [roadmap](#roadmap)).

## Why

The hard part of a reusable booster is not the rocket. It is the software that brings it back: it has to light the engine at exactly the right moment, steer through the atmosphere and touch down at near-zero speed on a pad. ORB is a place to build that software in the open, with a simulator honest enough to break it.

## Design principles

- **The flight software never knows it is in a simulation.** It only receives sensor messages (IMU, GNSS, radar altimeter) and only sends actuator commands (engine on/off, engine set, throttle, gimbal, landing gear, RCS valves, grid-fin deploy and the 4 fin deflections). The same code is meant to run on a real flight computer.
- **Embedded-ready.** The contract crate (`msgs`) and the flight software are `#![no_std]` and build for `aarch64-unknown-none`.
- **Deterministic.** The same scenario, seed and build produce bit-identical telemetry, so a failure can be replayed exactly.
- **Verified physics.** Each model is tested against analytic cases: free fall, the Tsiolkovsky rocket equation, conservation of angular momentum and the US Standard Atmosphere.
- **Extensible.** Engines, aerodynamics, atmosphere, gravity, sensors and faults sit behind traits, so a new model can be added without touching the core.

## What's in the simulator today

| Area | Model |
|---|---|
| Dynamics | 6-DOF rigid body with variable mass, center of gravity and inertia; RK4 integration; quaternion attitude |
| Earth | Rotating spherical Earth, point-mass + J2 gravity, ECI / ECEF / local ENU frames |
| Atmosphere | US Standard Atmosphere 1976 to 86 km with an isothermal exponential tail above (approximate), constant wind |
| Propulsion | Throttleable engines with back-pressure losses, minimum throttle, ignition delay and first-order throttle lag; gimbal on the centre engine with angle and rate limits and first-order lag |
| Cluster, RCS and grid fins | 9-engine cluster: the gimballed centre engine and 8 fixed engines on an outer ring, lit as the engine set the flight software commands, with a shared throttle (one engine for landing). Cold-gas RCS: 8 on/off thrusters near the top with a gas budget. 4 grid fins near the top: deploy-only latch, deflection limit, rate limit and first-order lag, drag when deployed and an effectiveness that drops in the transonic range. The M1 runs use the centre engine only, with the fins stowed and the RCS off |
| Aerodynamics | Mach × angle-of-attack coefficient tables (0–180°, including engine-first descent, which is passively stable) |
| Sensors | IMU (noise, turn-on bias, random-walk bias drift), GNSS, radar altimeter (range-limited); configurable rate and delivery latency, each with its own seeded RNG stream |
| Landing gear | Four deployable and stowable legs with deploy and stow times, a gear position and lock report to the flight software, and extra drag and centre-of-pressure shift while deployed |
| Ground contact | The ground reference is the foot plane, below the nozzle exit. Each foot is a spring-damper with regularized Coulomb friction, and the run keeps going after the first contact until an end reason: `Settled` (at rest on the legs), `TippedOver` (tilt above 30°), `LegFailure` (a leg load above its limit), `StructuralImpact` (the body or an unlocked foot hits the ground) or `SettleTimeout` (not settled 15 s after the first contact); `Timeout` if the scenario duration runs out. Physics is sub-stepped during contact for stability |
| Loop | Multi-rate scheduler on integer ticks (physics 1 kHz, flight software 100 Hz), zero-order-hold commands, guards against invalid commands |
| Faults | Seeded fault injection (`kind` in the scenario file): stuck and noisy sensors (`sensor_stuck`, `sensor_noise`: IMU accelerometer and gyro, GNSS, radar altimeter), thrust loss on the centre engine (`thrust_loss`), engine out (`engine_out`, one engine of the cluster), RCS stuck off (`rcs_stuck_off`) and grid fin stuck (`fin_stuck`) |
| Output | Columnar telemetry in Parquet (truth, commands, actuator response, sensor readings, flight-software status and estimate), versioned schema v6 (v6 adds the M2 RTLS columns, see [M2 RTLS](#m2-rtls)): `altitude` is the CG and `base_altitude` the foot plane; the gear and contact columns are `gear_cmd`, `gear_pos`, `gear_locked`, `leg_load_n_1..4`, `leg_stroke_m_1..4`, `leg_failed_1..4`, `contact_count`, `foot_altitude` and `end_reason` (set on the last row). The viewer reads older files by column name and warns about an unrecognised schema version |

## Flight software

The `fsw` crate is `#![no_std]`, allocates nothing and depends only on `msgs` and `libm`. It runs at 100 Hz and sees only sensor messages.

| Area | Implementation |
|---|---|
| Navigation | Error-state extended Kalman filter fusing IMU, GNSS and radar altimeter, with latency compensation and innovation gating |
| Guidance | Landing-burn ignition and vertical guidance that bring the foot plane to the pad; lateral law selectable between a cascade law (default) and ZEM/ZEV; drag model with in-flight calibration, including the deployed gear |
| Control | Gimbal attitude control and throttle commands |
| Modes | Mode state machine: `Coast`, `Ignition`, `LandingBurn`, `Touchdown`, `Abort`; touchdown detected from the leg loads in the measured acceleration, engine cut on contact. The RTLS profile adds `Separation`, `Flip`, `Boostback`, `BallisticCoast`, `EntryBurn` and `AeroDescent` before the landing burn (see [M2 RTLS](#m2-rtls)) |
| Landing gear | Latched deploy command during the landing burn (below 300 m or 8 s to go); legs already out are never stowed close to the ground |
| FDIR | Fault detection, latched in the `fault_code` bitmask, with safe abort: stuck and noisy sensors (`imu_accel_stuck`, `imu_gyro_stuck`, `gnss_stuck`, `radar_stuck`, `imu_noisy`, `gnss_noisy`, `radar_noisy`), `thrust_deficit`, `guidance_infeasible`, `nav_divergence` and `sensor_timeout`. The RTLS monitors add `engine_out`, `rcs_fault`, `fin_fault`, `boostback_underperf` and `predictor_divergence` (for the RTLS response to a fault, see [M2 RTLS](#m2-rtls)) |

The reference vehicle (`vehicles/booster.toml`) is a generic first stage with a 9-engine cluster (one engine lit for landing), cold-gas RCS and 4 grid fins, sized from public data for a Falcon 9–class booster. It is approximate and is not a replica of any real vehicle.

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

Each run prints a summary (end reason, final mode and fault code, first-contact time, touchdown speed, tilt, horizontal offset, propellant left, and the end state on the legs: tilt, foot offset, failed legs, peak leg load) and writes the full telemetry to Parquet, ready for Polars, DuckDB or any Parquet reader:

```sh
duckdb -c "SELECT t, altitude, mach, thrust, prop_mass FROM 'out/drop.parquet' ORDER BY t DESC LIMIT 5"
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

## M2 RTLS

M2 Piano A adds a return to the launch site (RTLS) that starts at stage separation. The booster has a 9-engine cluster (3 engines for the boostback and the entry burn, 1 for landing), a cold-gas RCS of 8 thrusters, 4 grid fins with deploy, angle limit, rate limit and lag, and an atmosphere extended above 86 km. A scenario with `[mission] profile = "rtls"` runs the RTLS flight software:

- **Vacuum branch** (separation at high altitude): separation, an RCS flip at low dynamic pressure, a 3-engine boostback cut off on the predicted miss, a ballistic coast, a steered entry burn, an aero descent on the grid fins, and then the M1 ignition, landing burn and touchdown on the centre engine.
- **Aero branch** (low, dense-air hops): no flip. The fins hold the aerodynamically stable engine-first attitude, a retrograde burn on the way up moves the impact, and the landing follows the aero descent.
- **Pad commit**: the vehicle aims at a sea point 1 km offshore and retargets the pad only after the on-board reach estimate commits, before the entry burn. A fault before commit diverts to the sea; a fault after commit uses the remaining authority.

Telemetry is schema v6, which adds the engine-set, RCS and grid-fin columns, the dynamic pressure, angle of attack and heating proxy, and the FSW target, predicted impact and commit flag. The viewer follows the whole arc on a curved ground, colours the trail by phase and draws the grid fins and the RCS puffs.

Three regression scenarios (approximate, run with `--fsw gnc`):

```bash
# From separation: 62 km, 50 km downrange, 1100 m/s east and 900 m/s up
cargo run --release -p sim-runner -- run --vehicle vehicles/booster.toml \
  --scenario scenarios/rtls_nominal.toml --fsw gnc --out out/m2a/rtls_nominal.parquet
# The parabolic throw (3 km, 80 m/s east and 150 m/s up, 5830 kg), started engine-first
cargo run --release -p sim-runner -- run --vehicle vehicles/booster.toml \
  --scenario scenarios/parabola_hop.toml --fsw gnc --out out/m2a/parabola_hop.parquet
# The same throw started nose-up, as in the original demo file
cargo run --release -p sim-runner -- run --vehicle vehicles/booster.toml \
  --scenario scenarios/parabola_user_demo.toml --fsw gnc --out out/m2a/parabola_user_demo.parquet
cargo run --release -p viewer -- out/m2a/rtls_nominal.parquet
```

| Scenario | End | Foot offset from the pad | Propellant at contact | Max q |
|---|---|---|---|---|
| `rtls_nominal` | `Settled`, 337.7 s | 4.4 m | 4651 kg | 90.3 kPa |
| `parabola_hop` | `Settled`, 48.9 s | 23.5 m (target 10 m, open) | 2141 kg | 17.1 kPa |
| `parabola_user_demo` | `Settled`, 56.6 s | 1984 m (the pad is out of reach) | 3066 kg | 18.6 kPa |

The RTLS dispersion campaign (`scenarios/m2_rtls_campaign.toml`: 100 runs, seed 2027, separation states around `rtls_nominal` dispersed in altitude, downrange, crossrange, speed, flight-path angle, propellant, aero and thrust scale and wind, no injected faults) reports the landing rate, the diverts, the false faults, the propellant at contact, the peak dynamic pressure and the peak heating proxy:

```bash
bash scripts/m2-rtls-campaign.sh   # writes out/m2-rtls/, exits 3 if fewer than 90 % land
```

Measured once: **`RTLS: NOT PASSED`**, 26 % landed against a 90 % target. Every run committed to the pad. 6 runs diverted to the sea after a false GNSS fault, 21 settled upright more than 10 m from the pad, 46 broke a leg at contact and 1 did not settle in time. 17 of the runs that missed the pad without a divert ended more than 200 m away, 11 of them with an aero scale of 1.1 or more. Landing accuracy and touchdown across the envelope are the open work of M2.

Limits:

- **The nose-up demo.** Nose-first flight is aerodynamically unstable for this vehicle, and no actuator can hold it at 13 kPa: the fins need about 36 s to turn the vehicle engine-first. `parabola_user_demo` therefore never ignites while tumbling and lands on its engine, but about 2 km from the pad. `parabola_hop` flies the same arc engine-first. It lands upright, but 23.5 m from the pad, and its pad test is still open.
- **ORB Lab GPU twin.** `orb-lab-gpu` and `orb-lab` are not updated for M2. They keep the single-engine vehicle and the US Standard Atmosphere to 86 km, with no RCS or grid fins. The M2 models will be mirrored on the GPU in a later plan.
- M1 runs are unchanged: the M1 campaign reproduces the same 1000 runs byte for byte.

## ORB Lab GPU core

`crates/orb-lab-gpu` steps N independent boosters in parallel, either with WGSL compute kernels on the GPU (`wgpu`, f32) or with a rayon CPU backend (f64) behind the same Rust batch API. It is the simulation core of ORB Lab; the task API on top of it is described in [ORB Lab task API](#orb-lab-task-api). The whole stack is Rust only.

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
- **Kernel options.** `BatchConfig.kernel` (`KernelOpts { stage_contact_gate, split_schedule }`, both on by default) switches the two speed levers below. Both are bit-identical: every per-env result is the same with them on or off, and tests prove it on both backends.

**Split scheduling and the stage gate.** Near the ground, a booster with its gear locked runs contact sub-steps, which cost many times a free-flight tick. In a steady-state batch about a fifth of the envs are near or on the ground, spread at random over the env ids, so a few percent of near-ground envs already put contact sub-steps into most 32-lane warps, and every lane of such a warp waits for the slowest one (warp divergence). Split scheduling runs a small `classify` kernel before each step chunk: it lists the envs that may need contact sub-steps within the chunk (gear deployed or commanded, and the lowest foot within a speed and spin bound of the 1 m contact gate), and one ordered step dispatch runs the listed envs first and the rest after them, so both groups fill uniform warps. Every env still runs the same step code; the atomics only choose which thread runs which env. The stage gate skips the locked-gear contact in the four RK4 stages when a speed and spin bound proves the foot cannot reach the ground within the tick, where the contact force is exactly zero. Measured with `orb-lab bench --profile` (heuristic flight, N = 65536, stationary window), the GPU `step` pass went from 67.7 ms per policy step without them to 14.7 ms with both (15.4 ms with the split alone); `classify` costs 0.015 ms. In the all-contact scenario every env is listed, and the step stays within 2 % of the unsplit time.

Benchmark (`--readback none` still waits for the GPU to finish, so it is synchronized GPU-bound throughput without readback; the `obs` rows include the observation readback; `--scenario contact` starts every env gear-locked with its feet 0.3 m above the ground, so every tick runs the contact sub-steps; `--profile` times the GPU passes of the timed steps and prints a `# gpu passes` line per row, and since each timed step waits for its timestamps, a profiled row is not a throughput number):

```
cargo run --release -p orb-lab-gpu --bin orb-lab-bench -- --backend gpu
cargo run --release -p orb-lab-gpu --bin orb-lab-bench -- --backend gpu --scenario contact --n 65536
cargo run --release -p orb-lab-gpu --bin orb-lab-bench -- --backend gpu --n 65536 --profile
cargo run --release -p orb-lab-gpu --bin orb-lab-bench -- --backend cpu --n 1024,4096 --steps 20
```

Measured on an RTX 5050 Laptop GPU (Vulkan, driver 610.71) and a 16-thread CPU, 20 physics ticks per policy step, 200 steps, actions uploaded (`set_actions`) in every policy step, free flight (no contact sub-steps) unless the scenario says contact:

| Backend | Readback | N | env-steps/s | physics steps/s |
|---|---|---|---|---|
| gpu | obs | 1024 | 2.09 M | 42 M |
| gpu | obs | 4096 | 5.09 M | 102 M |
| gpu | obs | 16384 | 5.47 M | 109 M |
| gpu | obs | 65536 | 6.28 M | 126 M |
| gpu | none | 65536 | 19.6 M | 392 M |
| gpu | state | 65536 | 3.04 M | 61 M |
| gpu | obs (contact) | 65536 | 1.06 M | 21 M |
| cpu | obs | 1024 | 0.22 M | 4.4 M |
| cpu | obs | 4096 | 0.24 M | 4.8 M |

The contact row runs every env in contact sub-steps in every tick; it is the median of 3 unprofiled runs (1.055 M, 1.062 M and 1.086 M env-steps/s).

## ORB Lab task API

`crates/orb-lab` turns the batch simulator into vectorized reinforcement-learning environments: a task file, managers for actions, observations, rewards, terminations, events and a curriculum, same-step auto-reset and per-episode records. It is Rust only, like the rest of ORB.

```rust
use orb_lab::{Backend, Policy, RandomPolicy, StepBuffers, TaskConfig, VecEnv};

let mut env = VecEnv::new(TaskConfig::builtin("Landing-v0")?, 4096, Backend::Auto, 7)?;
let mut policy = RandomPolicy::new(env.n_envs(), env.act_dim(), 7);
let mut out = StepBuffers::new(&env);                      // obs, reward, terminated, truncated, info
let mut actions = vec![0.0f32; env.n_envs() * env.act_dim()];
env.reset_all(&mut out)?;
for _ in 0..1000 {
    policy.act(&out.obs, &mut actions)?;                   // [N·obs_dim] -> [N·act_dim]
    env.step(&actions, &mut out)?;                         // ended envs are reset in this same step
    for record in env.ended() { /* reason, landed, return, length, per-term sums */ }
}
```

**Tasks.** `orb-lab tasks` lists the built-in tasks; any other task is a TOML file (`--task-file`).

| Task | Envelope | Observation | Faults |
|---|---|---|---|
| `Landing-v0` | the M1 campaign envelope (3-6 km, 200-350 m/s descent, 500 m offset, tilt ≤ 10°), sampled the M1 way, with the M1 parameter randomization | history 1, no latency | none |
| `Landing-Hard-v0` | 2-8 km, 150-400 m/s, 1 km offset, up to 20 m/s lateral speed, tilt ≤ 15°, stronger randomization and sensor noise | history 3, latency up to 2 policy steps | 30 % of the episodes: thrust loss, sensor noise or a gear that fails to lock |

Both run at 1 kHz physics with a 50 Hz policy (decimation 20). The curriculum starts from an easy envelope and widens it as the landing rate rises; `--no-curriculum` samples the full envelope.

**Auto-reset contract.** `step` resets every env whose episode ended in that step, in the same step. `out.obs` is then the first observation of the new episode, and the terminal observation is in `out.info.final_obs`, valid only in the rows where `out.info.final_mask` is 1. `terminated` marks an end by the dynamics (every end reason but Timeout), `truncated` marks the timeout. The flags, the mask and `info.end_reason` are rewritten in every step, so they never carry over. `env.ended()` returns the `EpisodeRecord`s of the episodes that ended in the last step, in env-id order. `reset(mask)` drops the masked envs' episodes without recording them.

| Code | End reason | Kind |
|---|---|---|
| 1 | Timeout | truncated |
| 2 | Settled | terminated (landed when upright, near the pad, legs intact and with propellant left) |
| 3 | TippedOver | terminated, crash |
| 4 | LegFailure | terminated, crash |
| 5 | StructuralImpact | terminated, crash |
| 6 | SettleTimeout | terminated |
| 7 | OutOfBounds | terminated |
| 8 | NonFinite | terminated |

Codes 1-6 are the simulator's end reasons. The simulator's end monitor runs at every physics tick; an env that ends freezes at its end tick, so the terminal observation and the landed verdict use the end-tick state. OutOfBounds (horizontal offset above `oob_offset_m`, altitude above the start plus `oob_alt_margin_m`, or climbing faster than `oob_climb_mps`) and the timeout are checked once per policy step.

**Reward.** Weighted terms (progress, fuel, attitude, angular rate, action rate, invalid observations, touchdown, landed, crash, settle timeout). Progress is potential-based shaping towards a reference descent `vz_ref(h) = min(v_max, v_td + sqrt(2·a_ref·h))`, with the braking law of the scripted baseline, `a_ref = a_ref_frac·(thrust_vac/m − g0)` and `a_ref_frac = 0.7`.

**Where the managers run.** `VecEnvOptions` (passed to `VecEnv::with_options`) chooses `managers`: `Auto` (the default) runs actions, terminations, rewards and observations (scale, clip, history, latency) in WGSL on the GPU backend and in rayon on the CPU backend; `Host` runs the CPU managers on either backend. On the GPU, the host then reads back only the policy observation, the reward and one status word per env. The host managers stay the reference: every device output has a parity test against them on the same physics. `read_signals` (default `true`) also reads the 24 noise-free signals per env every step (`env.signals()`); trainers and the benchmark turn it off. `kernel` holds the `KernelOpts` above. The device verdicts equal the host's f64 threshold comparisons, with two documented residuals: OutOfBounds can differ from the host for an offset within a few ulps of `oob_offset_m`, because WGSL `sqrt` is not correctly rounded, and for an altitude within about `2^-40` relative of the limit when `oob_alt_margin_m` has more than 48 significant bits.

**Command line.**

```bash
cargo run --release -p orb-lab -- tasks
cargo run --release -p orb-lab -- rollout [--task Landing-v0 | --task-file <toml>] [--policy heuristic|random] \
    [--backend gpu|cpu|auto] [--n 1024] [--seed 7] [--no-curriculum] [--max-steps 20000]
cargo run --release -p orb-lab -- bench [--task Landing-v0] [--policy heuristic|random] [--scenario flight|contact] \
    [--backend gpu|cpu|auto] [--n 1024,4096,16384,65536] [--warmup auto|<steps>] [--steps 200] [--seed 7] \
    [--profile] [--managers auto|host|device] [--no-split] [--no-stage-gate] [--read-signals]
```

`rollout` runs one episode per env and prints the landing rate, the mean return and length, the mean reward terms and the end reasons. `bench` measures env-steps per second through the full `VecEnv` (managers, physics, events, auto-reset and readback; the policy runs outside the timer), with `read_signals` off.

**Measured throughput.** The bench measures steady state. With `--warmup auto` it first steps until every env has ended one episode, then staggers the episode starts uniformly over one mean episode length, so ends arrive at a constant rate during the 200 timed steps. After each row it prints a `# steady state` line with the warmup length, the mean episode length, the expected resets `N·steps/mean_len` and the expected contact share (the share of env-steps after first ground contact, from the first episodes). A row counts as steady state only when its `resets` lie within 0.5-1.5 times the expected resets; the contact share is shown next to its expectation.

The spec target (decision 8) is at least 2 M env-steps/s for `Landing-v0` at N = 65536 on the RTX 5050. Three runs of `orb-lab bench --backend gpu --task Landing-v0 --policy heuristic --scenario flight --n 65536`, back to back, give a median of **2.31 M env-steps/s**:

```
gpu,Landing-v0,heuristic,flight,65536,20,200,5.8477,2241440,7252,0.217
# steady state n=65536: warmup 4802 steps, mean_len 1796.0, expected resets 7298, expected contact_share 0.215
gpu,Landing-v0,heuristic,flight,65536,20,200,5.6734,2310288,7252,0.217
# steady state n=65536: warmup 4802 steps, mean_len 1796.0, expected resets 7298, expected contact_share 0.215
gpu,Landing-v0,heuristic,flight,65536,20,200,5.6291,2328479,7252,0.217
# steady state n=65536: warmup 4802 steps, mean_len 1796.0, expected resets 7298, expected contact_share 0.215
```

Every row is steady state: 7252 resets against 7298 expected (0.99), a mean episode length of 1796.0 steps against 1802.8 from `orb-lab rollout --backend gpu --n 1024 --no-curriculum` (0.4 % apart), and a contact share of 0.217 against 0.215. The gate is a slow test (about ten minutes, release build and GPU only):

```bash
ORB_REQUIRE_GPU=1 cargo test --release -p orb-lab --test throughput -- --include-ignored
```

The RTX 5050 Laptop GPU is power-capped (`nvidia-smi` reports a 24 W limit), so its SM clock moves from run to run: the `nvidia-smi` samples taken between these runs read from 180 MHz to 2145 MHz, against a 3090 MHz maximum. The tables below are medians where they say so, and single runs otherwise.

Per-lever A/B at N = 65536, heuristic flight: each config is the median of 3 runs, interleaved round-robin (round 1 runs every config once, then rounds 2 and 3). The second round ran slower for every config (the reference measured 1.67 M in it, against 2.25 M and 2.22 M in rounds 1 and 3), so the medians mostly come from rounds 1 and 3. Every row is steady state, with the gate rows' resets, mean length and contact share.

| Config | Flags | env-steps/s (median of 3) | vs full |
|---|---|---|---|
| full | (default) | 2.22 M | 1.00 |
| no gate | `--no-stage-gate` | 2.24 M | 1.01 |
| no split | `--no-split` | 1.10 M | 0.50 |
| neither | `--no-split --no-stage-gate` | 1.06 M | 0.48 |
| host managers | `--managers host` | 2.09 M | 0.94 |
| 5b baseline | `--managers host --no-split --no-stage-gate` | 1.11 M | 0.50 |
| signals | `--read-signals` | 1.97 M | 0.89 |

Split scheduling doubles the throughput. With the split on, the stage gate makes no measurable difference here, since the split already keeps the contact sub-steps out of the free-flight warps. The device managers gain 6 % over the host managers, and reading the 24 signals every step costs 11 %. In the all-contact scenario (`--scenario contact --n 65536`) the median of 3 is 1.08 M env-steps/s (1081875, 1092994 and 1056258), above the 1.02 M of Piano 5b.

All N, one run each (the 65536 heuristic rows are single runs too, next to the medians above). Expected resets and contact share come from each row's `# steady state` line:

| Policy | Scenario | N | env-steps/s | resets (expected) | contact share (expected) |
|---|---|---|---|---|---|
| heuristic | flight | 1024 | 0.23 M | 105 (114) | 0.208 (0.215) |
| heuristic | flight | 4096 | 0.66 M | 438 (455) | 0.215 (0.215) |
| heuristic | flight | 16384 | 1.69 M | 1784 (1823) | 0.215 (0.216) |
| heuristic | flight | 65536 | 2.14 M | 7252 (7298) | 0.217 (0.215) |
| heuristic | contact | 1024 | 0.21 M | 2048 (2048) | 0.923 (0.923) |
| heuristic | contact | 4096 | 0.63 M | 8192 (8192) | 0.923 (0.923) |
| heuristic | contact | 16384 | 0.88 M | 32768 (32768) | 0.923 (0.923) |
| heuristic | contact | 65536 | 1.07 M | 131072 (131072) | 0.923 (0.923) |
| random | flight | 1024 | 0.53 M | 175 (173) | 0.001 (0.001) |
| random | flight | 4096 | 0.90 M | 653 (696) | 0.001 (0.001) |
| random | flight | 16384 | 2.16 M | 2732 (2794) | 0.001 (0.001) |
| random | flight | 65536 | 3.51 M | 10802 (11163) | 0.001 (0.001) |
| random | contact | 1024 | 0.18 M | 18949 (19065) | 0.144 (0.147) |
| random | contact | 4096 | 0.58 M | 75929 (75876) | 0.145 (0.146) |
| random | contact | 16384 | 0.81 M | 303846 (303882) | 0.145 (0.145) |
| random | contact | 65536 | 1.05 M | 1215373 (1214930) | 0.145 (0.145) |

The random policy crashes early (mean length about 1175 steps in flight, 10.8 in contact) and hardly ever reaches contact sub-steps in flight, so its flight rows run faster. On the CPU backend (16 threads, one run each) heuristic flight measures 38,482 env-steps/s at N = 1024 and 38,945 at N = 4096.

**Heuristic baseline.** The scripted heuristic policy (`--policy heuristic`, a stateless PD controller with a constant-deceleration braking law and a lateral position loop) lands `Landing-v0` in 0.608 of the episodes (623/1024) and `Landing-Hard-v0` in 0.080 (82/1024), on the GPU, N = 1024, seed 7, curriculum off (`orb-lab rollout --backend gpu --n 1024 --no-curriculum`). The slow tests that check the CPU backend's rate and its agreement with the GPU (within 0.05) take about five minutes and are left out of the default gate:

```bash
ORB_REQUIRE_GPU=1 cargo test --release -p orb-lab --test heuristic -- --include-ignored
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
  orb-lab/     # ORB Lab task API: vectorized environments, managers, rollouts and the orb-lab CLI
vehicles/      # vehicle definitions (TOML)
scenarios/     # simulation scenarios, the M1 campaign and the M2 RTLS campaign (TOML)
tasks/         # ORB Lab task definitions (TOML)
scripts/       # quality gate, M1 and M2 RTLS campaigns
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
5. **ORB Lab**: GPU-parallel booster simulation for reinforcement learning, with thousands of boosters stepped in parallel on `wgpu` compute shaders, a Rust task API with vectorized environments, training, and export of a trained policy back into the `no_std` flight software, where it flies the M1 campaign next to the classical GNC. *(5a, 5b done; training next)*
   - **5c**: PPO in Rust with `burn` on `wgpu`, sharing the simulator's device; a training run on `Landing-v0` to at least 95 % landings; export of the trained MLP to the `no_std` flight software (`fsw::policy`, `--fsw policy:<file>`), flown on the M1 campaign next to the classical GNC.
6. **Milestone M2**: the full return, from liftoff through boostback to a return to the launch site (RTLS) or a landing on a moving drone ship.

Later: convex-optimization landing guidance (G-FOLD style), ascent and staging, and hardware-in-the-loop.

## Contributing

Issues and pull requests are welcome, especially from anyone with GNC, flight-software or rocketry experience. Please run `bash scripts/check.sh` before opening a pull request. By contributing, you agree that your contribution is licensed under the same terms as the project.

## License

ORB is **source-available** under the [PolyForm Noncommercial License 1.0.0](license.md).

- **Allowed for free:** personal study, research, hobby and amateur projects, and use by universities, schools, public research organizations, charities and government institutions. You may read, modify and redistribute the code for these purposes.
- **Not allowed without a separate agreement:** any commercial use. For a commercial license, contact the author through [GitHub](https://github.com/bernardoforcillo).

This summary is for convenience only. The [license text](license.md) is what applies.
