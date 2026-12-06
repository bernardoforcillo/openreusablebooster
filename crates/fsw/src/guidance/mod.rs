//! Landing guidance: polynomial vertical channel, stop prediction
//! (ignition logic), drag calibration and lateral channel
//! (cascade or ZEM/ZEV) with the thrust direction.

pub mod drag;
pub mod lateral;
pub mod predictor;
pub mod vertical;
