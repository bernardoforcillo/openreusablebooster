//! Errors of the task API.

use orb_lab_gpu::BatchError;
use std::fmt;

/// Every failure the task API reports.
#[derive(Debug)]
pub enum LabError {
    /// Error from the batch simulator.
    Batch(BatchError),
    /// Invalid or unparsable task configuration.
    Config(String),
    /// A caller-provided slice has the wrong length.
    LengthMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// `step` called before the first `reset`.
    NotReset,
    /// Policy construction or evaluation failed.
    Policy(String),
    /// File I/O failed.
    Io(String),
}

impl fmt::Display for LabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LabError::Batch(e) => write!(f, "batch simulator: {e}"),
            LabError::Config(m) => write!(f, "task config: {m}"),
            LabError::LengthMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected length {expected}, got {got}"),
            LabError::NotReset => write!(f, "step called before reset"),
            LabError::Policy(m) => write!(f, "policy: {m}"),
            LabError::Io(m) => write!(f, "io: {m}"),
        }
    }
}

impl std::error::Error for LabError {}

impl From<BatchError> for LabError {
    fn from(e: BatchError) -> Self {
        LabError::Batch(e)
    }
}
