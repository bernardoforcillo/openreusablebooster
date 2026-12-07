//! Observation manager: terms, scale, clip, frame history and latency.
//!
//! Each policy step builds one frame per env from the raw 32-float obs row,
//! the 24-float signal row and the clipped policy action of that step. Every
//! term goes through: source, scale, clip to `[-clip, clip]`, then non-finite
//! becomes 0 (a non-finite source value is zeroed before scaling, so `±inf`
//! never turns into `±clip`). Frames are pushed into a per-env ring of
//! `history + latency_max_steps` entries; the delivered frame `j` (`j = 0` is
//! the newest) is ring entry `newest - latency - j`.

use crate::LabError;
use crate::action::POLICY_ACT_DIM;
use crate::config::{ObsConfig, ObsTerm};
use rayon::prelude::*;

/// Re-declares `orb_lab_gpu::layout` constants (`u32`) as `usize` for indexing.
macro_rules! usize_layout {
    ($($name:ident),* $(,)?) => {
        $(const $name: usize = orb_lab_gpu::layout::$name as usize;)*
    };
}

usize_layout!(
    OBS_POS,
    OBS_VEL,
    OBS_Q,
    OBS_OMEGA,
    OBS_SPEC_FORCE,
    OBS_PROP,
    OBS_THROTTLE,
    OBS_GIMBAL,
    OBS_GEAR_POS,
    OBS_FOOT_ALT,
    OBS_ALT,
    OBS_TILT,
    OBS_LEG_LOAD,
    OBS_CONTACT_COUNT,
    OBS_T,
    OBS_DIM,
    SIG_FIRST_CONTACT_T,
    SIG_T,
    SIG_DIM,
);

/// Where one term sits inside a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermSlot {
    pub term: ObsTerm,
    pub offset: usize,
    pub len: usize,
    pub scale: f32,
}

/// Layout of the policy observation: `history` frames of `frame_dim` floats,
/// newest first.
#[derive(Debug, Clone, PartialEq)]
pub struct ObsLayout {
    pub frame_dim: usize,
    pub history: usize,
    pub slots: Vec<TermSlot>,
}

impl ObsLayout {
    /// Slot of a term inside the newest frame (frame 0).
    pub fn slot(&self, t: ObsTerm) -> Option<TermSlot> {
        self.slots.iter().copied().find(|s| s.term == t)
    }

    /// Floats per env: `frame_dim * history`.
    pub fn obs_dim(&self) -> usize {
        self.frame_dim * self.history
    }
}

/// Inputs of one observation update.
///
/// In `update`, `raw` is `[N*32]`, `sig` is `[N*24]`, `prev_action` is `[N*4]`
/// (the action manager's `current()`) and `fill` is `[N]` (1 = env just reset,
/// fill every history and latency slot with this frame). In `update_rows` the
/// first three are compact `[k*dim]` and `fill` is ignored (treated as all 1).
#[derive(Debug, Clone, Copy)]
pub struct ObsInput<'a> {
    pub raw: &'a [f32],
    pub sig: &'a [f32],
    pub prev_action: &'a [f32],
    pub fill: &'a [u8],
}

/// Per-env observation state: term layout, frame rings and latencies.
pub struct ObservationManager {
    layout: ObsLayout,
    clip: f32,
    n_envs: usize,
    latency_max: u32,
    ring_len: usize,
    /// `[N][ring_len][frame_dim]`.
    ring: Vec<f32>,
    /// Ring index of the newest frame, per env.
    head: Vec<u32>,
    /// Delivery latency in policy steps, per env.
    latency: Vec<u32>,
}

/// One env's input rows.
#[derive(Clone, Copy)]
struct Row<'a> {
    raw: &'a [f32],
    sig: &'a [f32],
    prev: &'a [f32],
}

impl<'a> Row<'a> {
    fn at(inp: &ObsInput<'a>, i: usize) -> Self {
        Row {
            raw: &inp.raw[i * OBS_DIM..(i + 1) * OBS_DIM],
            sig: &inp.sig[i * SIG_DIM..(i + 1) * SIG_DIM],
            prev: &inp.prev_action[i * POLICY_ACT_DIM..(i + 1) * POLICY_ACT_DIM],
        }
    }
}

/// Shared, read-only geometry of the frame rings.
#[derive(Clone, Copy)]
struct Frames<'a> {
    layout: &'a ObsLayout,
    clip: f32,
    ring_len: usize,
}

impl Frames<'_> {
    /// Writes the frame of `row` into an env's ring (`fill` overwrites every entry).
    fn push(&self, ring: &mut [f32], head: &mut u32, fill: bool, row: Row<'_>) {
        let fd = self.layout.frame_dim;
        let h = if fill {
            0
        } else {
            (*head as usize + 1) % self.ring_len
        };
        *head = h as u32;
        build_frame(self.layout, self.clip, row, &mut ring[h * fd..(h + 1) * fd]);
        if fill {
            let (first, rest) = ring.split_at_mut(fd);
            for slot in rest.chunks_exact_mut(fd) {
                slot.copy_from_slice(first);
            }
        }
    }

    /// Copies the delivered frames, newest first, into an env's output row.
    fn emit(&self, ring: &[f32], head: u32, latency: u32, out: &mut [f32]) {
        let fd = self.layout.frame_dim;
        let rl = self.ring_len;
        for (j, dst) in out.chunks_exact_mut(fd).enumerate() {
            // latency + j <= latency_max + history - 1 = ring_len - 1.
            let idx = (head as usize + rl - latency as usize - j) % rl;
            dst.copy_from_slice(&ring[idx * fd..(idx + 1) * fd]);
        }
    }
}

impl ObservationManager {
    pub fn new(cfg: &ObsConfig, n_envs: usize) -> Result<Self, LabError> {
        if cfg.history == 0 {
            return Err(LabError::Config(
                "invalid \"observations.history\": must be >= 1".into(),
            ));
        }
        if cfg.terms.is_empty() {
            return Err(LabError::Config(
                "invalid \"observations.terms\": needs at least one term".into(),
            ));
        }
        let mut slots = Vec::with_capacity(cfg.terms.len());
        let mut offset = 0;
        for t in &cfg.terms {
            let len = t.name.width();
            slots.push(TermSlot {
                term: t.name,
                offset,
                len,
                scale: t.scale,
            });
            offset += len;
        }
        let history = cfg.history as usize;
        let ring_len = history + cfg.latency_max_steps as usize;
        Ok(Self {
            layout: ObsLayout {
                frame_dim: offset,
                history,
                slots,
            },
            clip: cfg.clip,
            n_envs,
            latency_max: cfg.latency_max_steps,
            ring_len,
            ring: vec![0.0; n_envs * ring_len * offset],
            head: vec![0; n_envs],
            latency: vec![0; n_envs],
        })
    }

    pub fn layout(&self) -> &ObsLayout {
        &self.layout
    }

    /// Sets an env's delivery latency, clamped to `latency_max_steps`.
    pub fn set_latency(&mut self, env: usize, steps: u32) {
        self.latency[env] = steps.min(self.latency_max);
    }

    /// Pushes one frame for every env and writes `out` (`[N*obs_dim]`).
    pub fn update(&mut self, inp: ObsInput<'_>, out: &mut [f32]) -> Result<(), LabError> {
        let n = self.n_envs;
        check("raw", inp.raw.len(), n * OBS_DIM)?;
        check("sig", inp.sig.len(), n * SIG_DIM)?;
        check("prev_action", inp.prev_action.len(), n * POLICY_ACT_DIM)?;
        check("fill", inp.fill.len(), n)?;
        let od = self.layout.obs_dim();
        check("obs", out.len(), n * od)?;
        let frames = Frames {
            layout: &self.layout,
            clip: self.clip,
            ring_len: self.ring_len,
        };
        self.ring
            .par_chunks_mut(self.ring_len * self.layout.frame_dim)
            .zip(self.head.par_iter_mut())
            .zip(self.latency.par_iter())
            .zip(out.par_chunks_mut(od))
            .enumerate()
            .for_each(|(i, (((ring, head), &lat), o))| {
                frames.push(ring, head, inp.fill[i] != 0, Row::at(&inp, i));
                frames.emit(ring, *head, lat, o);
            });
        Ok(())
    }

    /// Pushes a filling frame for the envs in `ids` only (compact inputs) and
    /// writes their rows of `out` (`[N*obs_dim]`); other rows are untouched.
    pub fn update_rows(
        &mut self,
        ids: &[u32],
        inp: ObsInput<'_>,
        out: &mut [f32],
    ) -> Result<(), LabError> {
        let k = ids.len();
        check("raw", inp.raw.len(), k * OBS_DIM)?;
        check("sig", inp.sig.len(), k * SIG_DIM)?;
        check("prev_action", inp.prev_action.len(), k * POLICY_ACT_DIM)?;
        let od = self.layout.obs_dim();
        check("obs", out.len(), self.n_envs * od)?;
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.n_envs) {
            return Err(LabError::Config(format!(
                "env id {bad} out of range (n_envs = {})",
                self.n_envs
            )));
        }
        let frames = Frames {
            layout: &self.layout,
            clip: self.clip,
            ring_len: self.ring_len,
        };
        let rs = self.ring_len * self.layout.frame_dim;
        for (j, &id) in ids.iter().enumerate() {
            let e = id as usize;
            let ring = &mut self.ring[e * rs..(e + 1) * rs];
            frames.push(ring, &mut self.head[e], true, Row::at(&inp, j));
            frames.emit(
                ring,
                self.head[e],
                self.latency[e],
                &mut out[e * od..(e + 1) * od],
            );
        }
        Ok(())
    }
}

fn check(what: &'static str, got: usize, expected: usize) -> Result<(), LabError> {
    if got == expected {
        Ok(())
    } else {
        Err(LabError::LengthMismatch {
            what,
            expected,
            got,
        })
    }
}

/// Non-finite becomes 0.
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Scale, clip, then non-finite becomes 0.
fn shape(v: f32, scale: f32, clip: f32) -> f32 {
    finite_or_zero((finite_or_zero(v) * scale).clamp(-clip, clip))
}

fn build_frame(l: &ObsLayout, clip: f32, row: Row<'_>, frame: &mut [f32]) {
    for s in &l.slots {
        let dst = &mut frame[s.offset..s.offset + s.len];
        let raw = |at: usize| &row.raw[at..at + s.len];
        let src: &[f32] = match s.term {
            ObsTerm::Pos => raw(OBS_POS),
            ObsTerm::Vel => raw(OBS_VEL),
            ObsTerm::Quat => raw(OBS_Q),
            ObsTerm::Omega => raw(OBS_OMEGA),
            ObsTerm::SpecForce => raw(OBS_SPEC_FORCE),
            ObsTerm::Prop => raw(OBS_PROP),
            ObsTerm::Throttle => raw(OBS_THROTTLE),
            ObsTerm::Gimbal => raw(OBS_GIMBAL),
            ObsTerm::GearPos => raw(OBS_GEAR_POS),
            ObsTerm::FootAlt => raw(OBS_FOOT_ALT),
            ObsTerm::Alt => raw(OBS_ALT),
            ObsTerm::Tilt => raw(OBS_TILT),
            ObsTerm::LegLoad => raw(OBS_LEG_LOAD),
            ObsTerm::ContactCount => raw(OBS_CONTACT_COUNT),
            ObsTerm::Time => raw(OBS_T),
            ObsTerm::PrevAction => row.prev,
            ObsTerm::TimeSinceContact => {
                // SIG_FIRST_CONTACT_T is -1 until the first contact.
                let fc = row.sig[SIG_FIRST_CONTACT_T];
                let v = if fc >= 0.0 { row.sig[SIG_T] - fc } else { 0.0 };
                dst[0] = shape(v, s.scale, clip);
                continue;
            }
        };
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = shape(v, s.scale, clip);
        }
    }
}
