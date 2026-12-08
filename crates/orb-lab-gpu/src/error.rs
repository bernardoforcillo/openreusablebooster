//! Batch API errors.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum BatchError {
    NoAdapter(String),
    Device(String),
    InvalidConfig(String),
    LengthMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    EnvCount {
        n: u32,
        max: u32,
    },
    Readback(String),
    Unsupported(String),
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(s) => write!(f, "no GPU adapter: {s}"),
            Self::Device(s) => write!(f, "GPU device error: {s}"),
            Self::InvalidConfig(s) => write!(f, "invalid config: {s}"),
            Self::LengthMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} values, got {got}"),
            Self::EnvCount { n, max } => write!(f, "n_envs {n} outside 1..={max}"),
            Self::Readback(s) => write!(f, "readback failed: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for BatchError {}
