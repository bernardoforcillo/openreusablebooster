//! Cross-check of the on-board atmosphere (`fsw::env::atmosphere`, geometric
//! altitude) against the simulator `Us76Extended` (geopotential altitude) from
//! the ground to 200 km, across all the US76 layers and the isothermal tail.

use fsw::env::atmosphere;
use sim_models::env::atmosphere::{Atmosphere, Us76Extended};
use sim_models::env::earth::geometric_to_geopotential;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn fsw_atmosphere_matches_us76_extended() {
    let mut worst = [0.0f64; 4];
    for k in 0..=800 {
        // Integer steps of 250 m: no float accumulation.
        let z = f64::from(k) * 250.0;
        let a = atmosphere(z);
        let s = Us76Extended.sample(geometric_to_geopotential(z));
        let d = [
            rel(a.pressure, s.pressure),
            rel(a.density, s.density),
            rel(a.temperature, s.temperature),
            rel(a.speed_of_sound, s.speed_of_sound),
        ];
        assert!(d[0] < 1e-9, "p at {z}: {} vs {}", a.pressure, s.pressure);
        assert!(d[1] < 1e-9, "rho at {z}: {} vs {}", a.density, s.density);
        assert!(
            d[2] < 1e-12,
            "T at {z}: {} vs {}",
            a.temperature,
            s.temperature
        );
        assert!(
            d[3] < 1e-12,
            "a at {z}: {} vs {}",
            a.speed_of_sound,
            s.speed_of_sound
        );
        for (w, x) in worst.iter_mut().zip(d) {
            *w = w.max(x);
        }
    }
    println!("worst relative difference p, rho, T, a: {worst:?}");
    for z in [50_000.0, 86_000.0, 100_000.0, 200_000.0] {
        let a = atmosphere(z);
        println!(
            "z = {z} m: p = {:e} Pa, rho = {:e} kg/m^3, T = {} K, a = {} m/s",
            a.pressure, a.density, a.temperature, a.speed_of_sound
        );
    }
}
