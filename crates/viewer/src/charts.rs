//! Time series shown in the chart panel, computed once per flight.

use crate::flight::Flight;

/// Chart points `[t, value]`, decimated and without non-finite values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChartSeries {
    /// `altitude` column, in metres.
    pub altitude: Vec<[f64; 2]>,
    /// `|vel|`, in m/s.
    pub speed: Vec<[f64; 2]>,
    /// Commanded throttle.
    pub throttle: Vec<[f64; 2]>,
    /// Engine response (`throttle_act`), when the column is present.
    pub throttle_act: Option<Vec<[f64; 2]>>,
    /// Estimate position error in metres, only on rows with a valid
    /// estimate (Decision 2).
    pub est_error: Option<Vec<[f64; 2]>>,
    /// `3·dbg_pos_sigma`, in metres, when the column is present.
    pub pos_sigma3: Option<Vec<[f64; 2]>>,
    /// Dynamic pressure `q_dyn`, in kPa, when the column is present (v6).
    pub q_dyn_kpa: Option<Vec<[f64; 2]>>,
    /// Total angle of attack `aoa_deg`, in degrees, when present (v6).
    pub aoa_deg: Option<Vec<[f64; 2]>>,
    /// Heating proxy `heat_proxy`, in kW/m^2, when present (v6).
    pub heat_kw_m2: Option<Vec<[f64; 2]>>,
}

impl ChartSeries {
    /// Number of charts shown: the four of M1 plus one per v6 series
    /// present.
    pub fn chart_count(&self) -> usize {
        4 + [&self.q_dyn_kpa, &self.aoa_deg, &self.heat_kw_m2]
            .iter()
            .filter(|s| s.is_some())
            .count()
    }
}

/// Rows kept by the decimation: every `ceil(len / max_points)`-th row, plus
/// the last one.
fn decimated_rows(len: usize, max_points: usize) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    let step = len.div_ceil(max_points.max(1)).max(1);
    let mut rows: Vec<usize> = (0..len).step_by(step).collect();
    if rows.last() != Some(&(len - 1)) {
        rows.push(len - 1);
    }
    rows
}

/// `Some(points)` unless `points` is empty.
fn non_empty(points: Vec<[f64; 2]>) -> Option<Vec<[f64; 2]>> {
    (!points.is_empty()).then_some(points)
}

/// Estimate error on row `i` (Decision 2): against the true position at
/// `est_t` when that column exists, otherwise against the same row.
/// `None` without a valid estimate, with `est_t` not finite or outside the
/// flight, or with a non-finite result.
fn est_error_at(flight: &Flight, i: usize) -> Option<f64> {
    let est = flight.est_pos.as_ref()?[i]?;
    let truth = match &flight.est_t {
        Some(est_t) => {
            let et = est_t[i];
            let (t0, t1) = flight.t_range();
            if !et.is_finite() || et < t0 || et > t1 {
                return None;
            }
            flight.sample(et).pos
        }
        None => flight.pos[i],
    };
    let err = (est - truth).length();
    err.is_finite().then_some(err)
}

/// Decimated chart series of `flight`, with at most about `max_points`
/// points each.
pub fn chart_series(flight: &Flight, max_points: usize) -> ChartSeries {
    let rows = decimated_rows(flight.len(), max_points);
    let series = |value: &dyn Fn(usize) -> Option<f64>| -> Vec<[f64; 2]> {
        rows.iter()
            .filter_map(|&i| {
                let t = flight.t[i];
                let v = value(i)?;
                (t.is_finite() && v.is_finite()).then_some([t, v])
            })
            .collect()
    };
    ChartSeries {
        altitude: series(&|i| Some(flight.altitude[i])),
        speed: series(&|i| Some(flight.vel[i].length())),
        throttle: series(&|i| Some(flight.throttle[i])),
        throttle_act: flight
            .throttle_act
            .as_ref()
            .and_then(|v| non_empty(series(&|i| Some(v[i])))),
        est_error: non_empty(series(&|i| est_error_at(flight, i))),
        pos_sigma3: flight
            .pos_sigma
            .as_ref()
            .and_then(|v| non_empty(series(&|i| Some(3.0 * v[i])))),
        q_dyn_kpa: flight
            .q_dyn
            .as_ref()
            .and_then(|v| non_empty(series(&|i| Some(v[i] / 1000.0)))),
        aoa_deg: flight
            .aoa_deg
            .as_ref()
            .and_then(|v| non_empty(series(&|i| Some(v[i])))),
        heat_kw_m2: flight
            .heat_proxy
            .as_ref()
            .and_then(|v| non_empty(series(&|i| Some(v[i] / 1000.0)))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{Col, SynthFlight};

    #[test]
    fn chart_series_decimates_and_gates_estimate() {
        let s = SynthFlight::descent(1001);
        let c = chart_series(&s.flight(), 200);
        assert!(c.altitude.len() <= 201, "{}", c.altitude.len());
        assert_eq!(c.altitude[0], [0.0, 1000.0]);
        let last = *c.altitude.last().unwrap();
        assert!(
            (last[0] - 100.0).abs() < 1e-9 && (last[1] + 4000.0).abs() < 1e-6,
            "{last:?}"
        );
        assert_eq!(c.speed.len(), c.altitude.len());
        assert!(c.speed.iter().all(|p| (p[1] - 50.0).abs() < 1e-9));
        assert!(c.throttle.iter().all(|p| (p[1] - 0.7).abs() < 1e-12));
        assert!(c.throttle_act.is_some());
        let est = c.est_error.expect("estimate error");
        assert!(!est.is_empty());
        assert!(est.iter().all(|p| (p[1] - 3.0).abs() < 1e-9), "{est:?}");
        assert!(c.pos_sigma3.is_none(), "no dbg_pos_sigma column");

        // Estimate columns present but never valid: no fictitious error.
        let mut s = SynthFlight::descent(1001);
        s.set("est_valid", Col::Bool(vec![false; 1001]));
        assert!(chart_series(&s.flight(), 200).est_error.is_none());

        // 3σ from the debug column.
        let mut s = SynthFlight::descent(1001);
        s.set("dbg_pos_sigma", Col::F64(vec![2.0; 1001]));
        let sigma = chart_series(&s.flight(), 200).pos_sigma3.expect("3σ");
        assert!(!sigma.is_empty());
        assert!(sigma.iter().all(|p| (p[1] - 6.0).abs() < 1e-12));

        // Exact but late estimate: compared with the truth at est_t, the
        // error is zero; row 0 (est_t before the flight) has no point.
        let mut s = SynthFlight::descent(1001);
        let t: Vec<f64> = (0..1001).map(|i| 0.1 * i as f64).collect();
        s.set("est_t", Col::F64(t.iter().map(|&x| x - 0.1).collect()))
            .set("est_pos_e", Col::F64(vec![0.0; 1001]))
            .set(
                "est_pos_u",
                Col::F64(t.iter().map(|&x| 1000.0 - 50.0 * (x - 0.1)).collect()),
            );
        let est = chart_series(&s.flight(), 200)
            .est_error
            .expect("estimate error");
        assert!(!est.is_empty());
        assert!(est.iter().all(|p| p[0] > 0.0), "row 0 has a point: {est:?}");
        assert!(est.iter().all(|p| p[1].abs() < 1e-9), "{est:?}");
    }

    #[test]
    fn chart_series_skips_non_finite_and_nan_sigma() {
        let mut s = SynthFlight::descent(11);
        let mut alt: Vec<f64> = (0..11).map(|i| 1000.0 - 5.0 * i as f64).collect();
        alt[3] = f64::NAN;
        alt[4] = f64::INFINITY;
        s.set("altitude", Col::F64(alt))
            .set("dbg_pos_sigma", Col::F64(vec![f64::NAN; 11]));
        let c = chart_series(&s.flight(), 100);
        assert_eq!(c.altitude.len(), 9);
        assert!(c.altitude.iter().all(|p| p[1].is_finite()));
        assert!(c.pos_sigma3.is_none(), "all-NaN sigma column");
    }

    #[test]
    fn v6_aero_series_in_display_units() {
        let c = chart_series(&SynthFlight::descent(11).flight(), 100);
        assert!(c.q_dyn_kpa.is_none() && c.aoa_deg.is_none() && c.heat_kw_m2.is_none());
        assert_eq!(c.chart_count(), 4);

        let mut s = SynthFlight::descent(11);
        s.set("q_dyn", Col::F64(vec![25_000.0; 11]))
            .set("aoa_deg", Col::F64(vec![172.0; 11]))
            .set("heat_proxy", Col::F64(vec![f64::NAN; 11]));
        let c = chart_series(&s.flight(), 100);
        assert!(c.q_dyn_kpa.as_ref().unwrap().iter().all(|p| p[1] == 25.0));
        assert!(c.aoa_deg.as_ref().unwrap().iter().all(|p| p[1] == 172.0));
        assert!(c.heat_kw_m2.is_none(), "all-NaN column");
        assert_eq!(c.chart_count(), 6);
        s.set("heat_proxy", Col::F64(vec![1.5e5; 11]));
        let c = chart_series(&s.flight(), 100);
        assert!(c.heat_kw_m2.unwrap().iter().all(|p| p[1] == 150.0));
    }

    #[test]
    fn decimation_keeps_first_and_last_rows() {
        assert_eq!(decimated_rows(0, 10), Vec::<usize>::new());
        assert_eq!(decimated_rows(1, 10), [0]);
        assert_eq!(decimated_rows(5, 10), [0, 1, 2, 3, 4]);
        assert_eq!(decimated_rows(10, 3), [0, 4, 8, 9]);
        assert_eq!(decimated_rows(9, 3), [0, 3, 6, 8]);
        assert_eq!(decimated_rows(4, 0), [0, 3]);
    }

    #[test]
    fn single_row_flight_has_one_point() {
        let c = chart_series(&SynthFlight::descent(1).flight(), 2000);
        assert_eq!(c.altitude, [[0.0, 1000.0]]);
    }
}
