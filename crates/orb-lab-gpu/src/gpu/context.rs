//! wgpu device selection and buffer readback.

use crate::error::BatchError;
use std::sync::{Arc, Mutex, PoisonError};

/// How to pick the adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextRequest {
    pub backends: wgpu::Backends,
    pub force_fallback_adapter: bool,
    /// Accept a software adapter (`DeviceType::Cpu`, e.g. WARP or lavapipe).
    pub allow_software: bool,
}

impl ContextRequest {
    /// Every backend, narrowed by `WGPU_BACKEND`; software adapters only with
    /// `ORB_ALLOW_SOFTWARE_GPU=1`.
    pub fn from_env() -> ContextRequest {
        ContextRequest {
            backends: wgpu::Backends::all().with_env(),
            force_fallback_adapter: false,
            allow_software: std::env::var("ORB_ALLOW_SOFTWARE_GPU").as_deref() == Ok("1"),
        }
    }
}

type ErrorLog = Arc<Mutex<Vec<String>>>;

/// Device, queue and the log of uncaptured device errors.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    errors: ErrorLog,
}

impl GpuContext {
    /// The context of `ContextRequest::from_env()`.
    pub fn new() -> Result<GpuContext, BatchError> {
        Self::request(&ContextRequest::from_env())
    }

    /// The context on exactly `backends` (`WGPU_BACKEND` is not consulted).
    pub fn with_backends(backends: wgpu::Backends) -> Result<GpuContext, BatchError> {
        Self::request(&ContextRequest {
            backends,
            ..ContextRequest::from_env()
        })
    }

    pub fn request(r: &ContextRequest) -> Result<GpuContext, BatchError> {
        // The explicit backends are set after the env is applied, so
        // `WGPU_BACKEND` never overrides them.
        let mut d = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
        d.backends = r.backends;
        let instance = wgpu::Instance::new(d);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: r.force_fallback_adapter,
            apply_limit_buckets: false,
            ..Default::default()
        }))
        .map_err(|e| BatchError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu && !r.allow_software {
            return Err(BatchError::NoAdapter(format!(
                "software adapter {} rejected (set ORB_ALLOW_SOFTWARE_GPU=1 to use it)",
                info.name
            )));
        }
        let limits = adapter.limits();
        if limits.max_storage_buffers_per_shader_stage < 8 {
            return Err(BatchError::NoAdapter(format!(
                "adapter {}: {} storage buffers per shader stage, 8 needed",
                info.name, limits.max_storage_buffers_per_shader_stage
            )));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("orb-lab-gpu"),
            // Timestamp queries only feed the opt-in pass timing
            // (`GpuBackend::enable_pass_timing`); requested when available.
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| BatchError::Device(e.to_string()))?;
        let errors: ErrorLog = Arc::new(Mutex::new(Vec::new()));
        let log = errors.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            log.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(e.to_string());
        }));
        Ok(GpuContext {
            device,
            queue,
            adapter_info: info,
            errors,
        })
    }

    /// Every device error recorded since the last call, joined, or `None`.
    pub fn take_error(&self) -> Option<String> {
        let mut log = self.errors.lock().unwrap_or_else(PoisonError::into_inner);
        if log.is_empty() {
            None
        } else {
            let msg = log.join("; ");
            log.clear();
            Some(msg)
        }
    }

    /// Copies `bytes` bytes of `src` from `offset` into a fresh staging
    /// buffer and maps it. Both must be multiples of 4.
    pub fn read_buffer(
        &self,
        src: &wgpu::Buffer,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<u8>, BatchError> {
        let align = wgpu::COPY_BUFFER_ALIGNMENT;
        if !offset.is_multiple_of(align) || !bytes.is_multiple_of(align) {
            return Err(BatchError::Readback(format!(
                "offset {offset} and size {bytes} must be multiples of {align}"
            )));
        }
        if offset.checked_add(bytes).is_none_or(|end| end > src.size()) {
            return Err(BatchError::Readback(format!(
                "range {offset}+{bytes} outside a buffer of {} bytes",
                src.size()
            )));
        }
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orb-lab-gpu readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("orb-lab-gpu readback"),
            });
        enc.copy_buffer_to_buffer(src, offset, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let polled = self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| BatchError::Device(e.to_string()));
        if let Some(e) = self.take_error() {
            return Err(BatchError::Device(e));
        }
        polled?;
        rx.recv()
            .map_err(|_| BatchError::Readback("map_async callback not called".into()))?
            .map_err(|e| BatchError::Readback(e.to_string()))?;
        let out = slice
            .get_mapped_range()
            .map_err(|e| BatchError::Readback(e.to_string()))?
            .to_vec();
        staging.unmap();
        Ok(out)
    }
}
