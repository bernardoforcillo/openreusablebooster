//! Episode statistics, folded record by record in the order they are added.

use crate::env::EpisodeRecord;

/// Sums over the added episodes. Every mean is 0 with no episode.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeStats {
    pub term_names: Vec<&'static str>,
    pub episodes: u64,
    pub landed: u64,
    pub return_sum: f64,
    pub length_sum: u64,
    /// Episodes per `EndReason` code.
    pub reasons: [u64; 9],
    /// Episodes per `Fault` code.
    pub faults: [u64; 4],
    /// Per-term sums of the episodes' weighted term sums.
    pub term_sums: Vec<f64>,
}

impl EpisodeStats {
    pub fn new(term_names: Vec<&'static str>) -> EpisodeStats {
        let n = term_names.len();
        EpisodeStats {
            term_names,
            episodes: 0,
            landed: 0,
            return_sum: 0.0,
            length_sum: 0,
            reasons: [0; 9],
            faults: [0; 4],
            term_sums: vec![0.0; n],
        }
    }

    pub fn add(&mut self, r: &EpisodeRecord) {
        self.episodes += 1;
        self.landed += u64::from(r.landed);
        self.return_sum += r.ret;
        self.length_sum += u64::from(r.len);
        self.reasons[usize::from(r.reason.code())] += 1;
        self.faults[r.fault as usize] += 1;
        for (s, t) in self.term_sums.iter_mut().zip(&r.terms) {
            *s += t;
        }
    }

    fn mean(&self, sum: f64) -> f64 {
        if self.episodes == 0 {
            0.0
        } else {
            sum / self.episodes as f64
        }
    }

    /// Landed share of the episodes.
    pub fn landing_rate(&self) -> f64 {
        self.mean(self.landed as f64)
    }

    pub fn mean_return(&self) -> f64 {
        self.mean(self.return_sum)
    }

    /// Mean episode length, policy steps.
    pub fn mean_length(&self) -> f64 {
        self.mean(self.length_sum as f64)
    }

    /// Mean per-episode sum of term `i` (in `term_names` order).
    pub fn mean_term(&self, i: usize) -> f64 {
        self.mean(self.term_sums[i])
    }
}
