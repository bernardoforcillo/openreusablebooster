//! Monte Carlo campaigns: configuration, ballistic aiming, per-run sampling,
//! parallel execution and the M1 report; the RTLS dispersion campaign.

pub mod ballistic;
pub mod config;
pub mod report;
pub mod rtls;
pub mod runner;
pub mod sampler;

use std::path::Path;

/// Kind of a campaign file, from its top-level `kind` key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CampaignKind {
    /// `kind` absent or `"m1"`: the M1 landing campaign.
    M1,
    /// `kind = "rtls"`: the RTLS dispersion campaign.
    Rtls,
}

/// Reads the top-level `kind` key of a campaign file.
pub fn campaign_kind(path: &Path) -> Result<CampaignKind, String> {
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| at(&e))?;
    let table: toml::Table = toml::from_str(&text).map_err(|e| at(&e))?;
    match table.get("kind") {
        None => Ok(CampaignKind::M1),
        Some(toml::Value::String(k)) if k == "m1" => Ok(CampaignKind::M1),
        Some(toml::Value::String(k)) if k == "rtls" => Ok(CampaignKind::Rtls),
        Some(other) => Err(at(&format!(
            "kind: expected \"m1\" or \"rtls\", found {other}"
        ))),
    }
}
