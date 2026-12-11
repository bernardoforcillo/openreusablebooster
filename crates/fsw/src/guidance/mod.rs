//! Landing guidance: polynomial vertical channel, stop prediction
//! (ignition logic), drag calibration and lateral channel
//! (cascade or ZEM/ZEV) with the thrust direction; RTLS arc prediction,
//! boostback, entry-burn steering and glide.

pub mod boostback;
pub mod drag;
pub mod entry;
pub mod glide;
pub mod impact;
pub mod lateral;
pub mod predictor;
pub mod vertical;
