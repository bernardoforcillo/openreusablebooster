//! M1 bit-identity guard for the M2 work.
//!
//! The values in `GOLDEN` were recorded on commit
//! 4cf7e96886f0a51d0ffb906bbec7c23c2f9ec65e (the unmodified M1 tree) and
//! never change: a change that moves any of them changes M1 behaviour.
//! The cases cover the fault-free runs and the M1 fault paths (thrust
//! monitor, NAV-class abort through navigation health, GNSS NIS monitor).
//!
//! With `ORB_GOLDEN_PRINT=1` the test prints the measured values as Rust
//! literals and passes.

use sim_core::scenario::Scenario;
use sim_core::sim::{RunResult, Simulation};
use sim_models::faults::{FaultSpec, SensorId};
use sim_models::vehicle::VehicleConfig;
use sim_runner::fsw_stubs::FswChoice;
use std::path::{Path, PathBuf};

/// Recorded end of one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Golden {
    name: &'static str,
    end_code: u32,
    t_bits: u64,
    foot_offset_bits: u64,
    tilt_bits: u64,
    touchdown_t_bits: Option<u64>,
    fault_code: u64,
    fingerprint: u64,
}

const GOLDEN: [Golden; 6] = [
    Golden {
        name: "landing_nominal_gnc",
        end_code: 2,
        t_bits: 0x403d6ccccccccccd,
        foot_offset_bits: 0x3fdbaa3ef99c8c3d,
        tilt_bits: 0x3f8c6dfd5dbf8e9e,
        touchdown_t_bits: Some(0x4039f3f8eca4267b),
        fault_code: 0x0000,
        fingerprint: 0x232453a9654e208b,
    },
    Golden {
        name: "landing_6km_gnc",
        end_code: 2,
        t_bits: 0x40412c8b43958106,
        foot_offset_bits: 0x3fe0f142877cfcfb,
        tilt_bits: 0x3f99916cfe006eeb,
        touchdown_t_bits: Some(0x403ed8a52fc775b9),
        fault_code: 0x0000,
        fingerprint: 0xc4de836596ba4f25,
    },
    Golden {
        name: "drop_5km_null",
        end_code: 5,
        t_bits: 0x4040ef5c28f5c28f,
        foot_offset_bits: 0x402f470e5d54adce,
        tilt_bits: 0x3fcaf5c03d93bb4f,
        touchdown_t_bits: Some(0x4040ef51eb880359),
        fault_code: 0x0000,
        fingerprint: 0x14f2034886289c2f,
    },
    Golden {
        name: "landing_nominal_gnc_thrust_loss",
        end_code: 5,
        t_bits: 0x4030533333333333,
        foot_offset_bits: 0x401433a0ff449d2f,
        tilt_bits: 0x3fbd045eaf5674fb,
        touchdown_t_bits: Some(0x403052f282fe19f3),
        fault_code: 0x0080,
        fingerprint: 0x756373c6ae856c45,
    },
    Golden {
        name: "landing_nominal_gnc_imu_stuck",
        end_code: 5,
        t_bits: 0x403032f1a9fbe76d,
        foot_offset_bits: 0x4013ce802a017e1f,
        tilt_bits: 0x3fbcf0d4e3ea0c4f,
        touchdown_t_bits: Some(0x403032eaafe3ec7a),
        fault_code: 0x006b,
        fingerprint: 0x6af72a2c3cd527bd,
    },
    Golden {
        name: "landing_nominal_gnc_gnss_noise",
        end_code: 5,
        t_bits: 0x403032f1a9fbe76d,
        foot_offset_bits: 0x4013ce802a017e1f,
        tilt_bits: 0x3fbcf0d4e3ea0c4f,
        touchdown_t_bits: Some(0x403032eaafe3ec7a),
        fault_code: 0x0060,
        fingerprint: 0x9b04b52c37942e36,
    },
];

/// One golden case: scenario file, flight software and an optional fault.
struct Case {
    name: &'static str,
    scenario: &'static str,
    fsw: &'static str,
    fault: Option<FaultSpec>,
}

fn cases() -> [Case; 6] {
    [
        Case {
            name: "landing_nominal_gnc",
            scenario: "scenarios/landing_nominal.toml",
            fsw: "gnc",
            fault: None,
        },
        Case {
            name: "landing_6km_gnc",
            scenario: "scenarios/landing_6km.toml",
            fsw: "gnc",
            fault: None,
        },
        Case {
            name: "drop_5km_null",
            scenario: "scenarios/drop_5km.toml",
            fsw: "null",
            fault: None,
        },
        Case {
            name: "landing_nominal_gnc_thrust_loss",
            scenario: "scenarios/landing_nominal.toml",
            fsw: "gnc",
            fault: Some(FaultSpec::ThrustLoss {
                onset_s: 2.0,
                factor: 0.75,
            }),
        },
        Case {
            name: "landing_nominal_gnc_imu_stuck",
            scenario: "scenarios/landing_nominal.toml",
            fsw: "gnc",
            fault: Some(FaultSpec::SensorStuck {
                sensor: SensorId::Imu,
                onset_s: 5.0,
            }),
        },
        Case {
            name: "landing_nominal_gnc_gnss_noise",
            scenario: "scenarios/landing_nominal.toml",
            fsw: "gnc",
            fault: Some(FaultSpec::SensorNoise {
                sensor: SensorId::Gnss,
                onset_s: 5.0,
                factor: 10.0,
            }),
        },
    ]
}

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn run_case(c: &Case) -> RunResult {
    let vehicle = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
    let mut scenario = Scenario::load(&repo(c.scenario)).unwrap();
    if let Some(f) = &c.fault {
        scenario.faults.push(f.clone());
    }
    let mut sim = Simulation::new(vehicle.clone(), scenario).unwrap();
    let choice: FswChoice = c.fsw.parse().unwrap();
    let mut fsw = choice.build(&vehicle, &sim).unwrap();
    sim.run(fsw.as_mut())
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// FNV-1a 64 over the little-endian bytes of the kinematic, propellant and
/// actuator columns (`to_bits`) and the mode, fault and gear codes, row by row.
fn fingerprint(r: &RunResult) -> u64 {
    let mut h = FNV_OFFSET;
    for row in &r.telemetry.rows {
        for x in [
            row.t,
            row.pos_e,
            row.pos_n,
            row.pos_u,
            row.vel_e,
            row.vel_n,
            row.vel_u,
            row.q_w,
            row.q_x,
            row.q_y,
            row.q_z,
            row.omega_x,
            row.omega_y,
            row.omega_z,
            row.prop_mass,
            row.throttle_act,
            row.gimbal_pitch_act,
            row.gimbal_yaw_act,
        ] {
            h = fnv1a(h, &x.to_bits().to_le_bytes());
        }
        for x in [row.mode, row.fault_code, row.gear_cmd] {
            h = fnv1a(h, &x.to_le_bytes());
        }
    }
    h
}

fn measure(c: &Case) -> Golden {
    let r = run_case(c);
    assert!(!r.telemetry.rows.is_empty(), "{}: no telemetry", c.name);
    Golden {
        name: c.name,
        end_code: r.end.code(),
        t_bits: r.end_state.t.to_bits(),
        foot_offset_bits: r.end_state.foot_offset_m.to_bits(),
        tilt_bits: r.end_state.tilt_deg.to_bits(),
        touchdown_t_bits: r.touchdown.map(|t| t.t.to_bits()),
        fault_code: u64::from(r.final_status.fault_code),
        fingerprint: fingerprint(&r),
    }
}

fn literal(g: &Golden) -> String {
    let td = match g.touchdown_t_bits {
        Some(b) => format!("Some({b:#018x})"),
        None => "None".to_string(),
    };
    format!(
        "    Golden {{\n        name: {:?},\n        end_code: {},\n        t_bits: {:#018x},\n        \
         foot_offset_bits: {:#018x},\n        tilt_bits: {:#018x},\n        touchdown_t_bits: {td},\n        \
         fault_code: {:#06x},\n        fingerprint: {:#018x},\n    }},",
        g.name, g.end_code, g.t_bits, g.foot_offset_bits, g.tilt_bits, g.fault_code, g.fingerprint
    )
}

#[test]
fn m1_golden_end_states_are_bit_identical() {
    let cases = cases();
    let measured: Vec<Golden> = std::thread::scope(|sc| {
        let handles: Vec<_> = cases.iter().map(|c| sc.spawn(move || measure(c))).collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("golden run panicked"))
            .collect()
    });
    if std::env::var_os("ORB_GOLDEN_PRINT").is_some_and(|v| v == "1") {
        println!("const GOLDEN: [Golden; 6] = [");
        for g in &measured {
            println!("{}", literal(g));
        }
        println!("];");
        return;
    }
    assert_eq!(measured.len(), GOLDEN.len());
    for (m, g) in measured.iter().zip(GOLDEN.iter()) {
        assert_eq!(m, g, "M1 run {} is no longer bit-identical", g.name);
    }
}
