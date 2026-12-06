//! Playback timeline: current time, play/pause and speed.

/// Playback speeds offered by the UI (multiples of real time).
pub const SPEEDS: [f64; 7] = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0];

/// Position and state of the playback over `[t_start, t_end]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Playback {
    pub t: f64,
    pub t_start: f64,
    pub t_end: f64,
    pub playing: bool,
    pub speed: f64,
}

impl Playback {
    /// Paused at `t_start`, speed 1. An end before the start (or not a
    /// number) collapses the range to the single instant `t_start`.
    pub fn new(t_start: f64, t_end: f64) -> Playback {
        let t_end = if t_end >= t_start { t_end } else { t_start };
        Playback {
            t: t_start,
            t_start,
            t_end,
            playing: false,
            speed: 1.0,
        }
    }

    /// Moves forward by `wall_dt_s · speed` while playing; at `t_end` it
    /// stops there and pauses. Non-finite or negative wall times are ignored.
    pub fn advance(&mut self, wall_dt_s: f64) {
        if !self.playing || !wall_dt_s.is_finite() || wall_dt_s < 0.0 {
            return;
        }
        let t = self.t + wall_dt_s * self.speed;
        if t >= self.t_end || !t.is_finite() {
            self.t = self.t_end;
            self.playing = false;
        } else {
            self.t = t.max(self.t_start);
        }
    }

    /// Play/pause. Starting from the end restarts from `t_start`.
    pub fn toggle(&mut self) {
        if self.playing {
            self.playing = false;
        } else {
            if self.t >= self.t_end {
                self.t = self.t_start;
            }
            self.playing = true;
        }
    }

    /// Jumps to `t`, limited to `[t_start, t_end]`; NaN is ignored.
    pub fn seek(&mut self, t: f64) {
        if t.is_nan() {
            return;
        }
        // `max`/`min` rather than `clamp`, which panics on a bad range.
        self.t = t.max(self.t_start).min(self.t_end);
    }

    /// `seek(t + dt)`.
    pub fn nudge(&mut self, dt: f64) {
        self.seek(self.t + dt);
    }

    /// Next value in `SPEEDS` above the current speed (unchanged at the top).
    pub fn faster(&mut self) {
        if let Some(&s) = SPEEDS.iter().find(|&&s| s > self.speed) {
            self.speed = s;
        }
    }

    /// Previous value in `SPEEDS` below the current speed (unchanged at the
    /// bottom).
    pub fn slower(&mut self) {
        if let Some(&s) = SPEEDS.iter().rev().find(|&&s| s < self.speed) {
            self.speed = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_advances_and_stops_at_end() {
        let mut p = Playback::new(0.0, 10.0);
        assert_eq!((p.t, p.playing, p.speed), (0.0, false, 1.0));
        p.advance(1.0);
        assert_eq!(p.t, 0.0, "paused playback must not move");
        p.toggle();
        assert!(p.playing);
        p.advance(1.0);
        assert_eq!(p.t, 1.0);
        p.speed = 2.0;
        p.advance(1.0);
        assert_eq!(p.t, 3.0);
        p.advance(100.0);
        assert_eq!(p.t, 10.0);
        assert!(!p.playing);
        p.toggle();
        assert_eq!(p.t, 0.0);
        assert!(p.playing);
        p.toggle();
        assert!(!p.playing);
    }

    #[test]
    fn seek_clamps_and_ignores_nan() {
        let mut p = Playback::new(0.0, 10.0);
        p.seek(-5.0);
        assert_eq!(p.t, 0.0);
        p.seek(50.0);
        assert_eq!(p.t, 10.0);
        p.seek(f64::NAN);
        assert_eq!(p.t, 10.0);
        p.seek(0.5);
        p.nudge(-1.0);
        assert_eq!(p.t, 0.0);
        p.nudge(2.5);
        assert_eq!(p.t, 2.5);
    }

    #[test]
    fn speed_steps() {
        let mut p = Playback::new(0.0, 10.0);
        let mut seen = Vec::new();
        for _ in 0..3 {
            p.faster();
            seen.push(p.speed);
        }
        assert_eq!(seen, [2.0, 5.0, 10.0]);
        p.faster();
        assert_eq!(p.speed, 10.0);

        let mut p = Playback::new(0.0, 10.0);
        p.slower();
        assert_eq!(p.speed, 0.5);
        for _ in 0..10 {
            p.slower();
        }
        assert_eq!(p.speed, 0.1);

        // A speed that is not in the list steps to its neighbours.
        p.speed = 3.0;
        p.faster();
        assert_eq!(p.speed, 5.0);
        p.speed = 3.0;
        p.slower();
        assert_eq!(p.speed, 2.0);
    }

    #[test]
    fn single_instant_playback() {
        let mut p = Playback::new(0.0, 0.0);
        p.toggle();
        p.advance(1.0);
        assert_eq!(p.t, 0.0);
        assert!(!p.playing);
        assert!(p.t.is_finite());
        p.seek(3.0);
        assert_eq!(p.t, 0.0);
    }

    #[test]
    fn advance_ignores_bad_wall_time() {
        let mut p = Playback::new(0.0, 10.0);
        p.toggle();
        p.advance(1.0);
        for dt in [f64::NAN, -1.0, f64::INFINITY] {
            p.advance(dt);
            assert_eq!(p.t, 1.0, "dt = {dt}");
        }
    }
}
