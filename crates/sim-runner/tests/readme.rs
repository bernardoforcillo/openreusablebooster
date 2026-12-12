//! The readme names every flight-software mode, every fault bit and every
//! injectable fault kind, so it cannot fall back to describing a subset of
//! the vehicle (M2 final review: the readme still described the M1 vehicle).

use msgs::fault;
use msgs::flight_computer::FswMode;
use sim_models::faults::{FaultSpec, SensorId};

fn readme() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../readme.md");
    std::fs::read_to_string(path).expect("readme.md at the workspace root")
}

fn assert_named(readme: &str, name: &str, what: &str) {
    let quoted = format!("`{name}`");
    assert!(
        readme.contains(&quoted),
        "readme does not name {what} {quoted}"
    );
}

#[test]
fn readme_names_every_fsw_mode() {
    let readme = readme();
    let modes = [
        FswMode::Coast,
        FswMode::Ignition,
        FswMode::LandingBurn,
        FswMode::Touchdown,
        FswMode::Abort,
        FswMode::Separation,
        FswMode::Flip,
        FswMode::Boostback,
        FswMode::BallisticCoast,
        FswMode::EntryBurn,
        FswMode::AeroDescent,
    ];
    for (i, m) in modes.iter().enumerate() {
        // Exhaustive: a new mode fails to compile here until it is listed.
        match m {
            FswMode::Coast
            | FswMode::Ignition
            | FswMode::LandingBurn
            | FswMode::Touchdown
            | FswMode::Abort
            | FswMode::Separation
            | FswMode::Flip
            | FswMode::Boostback
            | FswMode::BallisticCoast
            | FswMode::EntryBurn
            | FswMode::AeroDescent => {}
        }
        assert_eq!(m.code(), i as u32);
        assert_named(&readme, &format!("{m:?}"), "the mode");
    }
}

#[test]
fn readme_names_every_fault_bit() {
    let readme = readme();
    for (_, name) in fault::ALL {
        assert_named(&readme, name, "the fault bit");
    }
}

#[test]
fn readme_names_every_fault_kind() {
    let readme = readme();
    let specs = [
        FaultSpec::SensorStuck {
            sensor: SensorId::Imu,
            onset_s: 1.0,
        },
        FaultSpec::SensorNoise {
            sensor: SensorId::Gnss,
            onset_s: 1.0,
            factor: 2.0,
        },
        FaultSpec::ThrustLoss {
            onset_s: 1.0,
            factor: 0.5,
        },
        FaultSpec::EngineOut {
            engine: 1,
            onset_s: 1.0,
        },
        FaultSpec::RcsStuckOff { onset_s: 1.0 },
        FaultSpec::FinStuck {
            fin: 0,
            onset_s: 1.0,
        },
    ];
    for spec in &specs {
        // Exhaustive: a new fault kind fails to compile here until it is listed.
        match spec {
            FaultSpec::SensorStuck { .. }
            | FaultSpec::SensorNoise { .. }
            | FaultSpec::ThrustLoss { .. }
            | FaultSpec::EngineOut { .. }
            | FaultSpec::RcsStuckOff { .. }
            | FaultSpec::FinStuck { .. } => {}
        }
        let text = toml::to_string(spec).expect("fault spec serializes");
        let value: toml::Table = text.parse().expect("fault spec is a TOML table");
        let kind = value["kind"].as_str().expect("tagged with kind");
        assert_named(&readme, kind, "the fault kind");
    }
}

#[test]
fn readme_describes_the_m2_vehicle() {
    let readme = readme();
    for phrase in [
        "9-engine cluster",
        "cold-gas RCS",
        "4 grid fins",
        "isothermal exponential tail",
        "engine set",
        "RCS valves",
        "grid-fin deploy",
    ] {
        assert!(readme.contains(phrase), "readme lacks {phrase:?}");
    }
    assert!(
        !readme.contains("single-engine first stage"),
        "readme still calls the reference vehicle single-engine"
    );
    assert!(
        !readme.contains("active grid fins"),
        "readme still lists grid fins as later work"
    );
}
