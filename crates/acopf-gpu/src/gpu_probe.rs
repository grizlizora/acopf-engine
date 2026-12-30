use crate::gpu_calibrate::GpuCalibration;
use serde::{Deserialize, Serialize};

/// Honest cross-vendor hardware GPU capability report (Metal / Vulkan / DX12 / WebGPU).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcopfGpuInfo {
    pub available: bool,
    pub vendor: String,
    pub backend: String,
    pub device_name: String,
    pub has_f64: bool,
    pub is_unified_mem: bool,
    pub max_buffer_mb: u64,
    pub calibrated_n_threshold: usize,
    #[serde(default)]
    pub calibration: Option<GpuCalibration>,
}

impl AcopfGpuInfo {
    pub fn cpu_only() -> Self {
        Self {
            available: false,
            vendor: "none".into(),
            backend: "cpu-rayon".into(),
            device_name: "CPU fallback (no compatible GPU adapter)".into(),
            has_f64: true,
            is_unified_mem: true,
            max_buffer_mb: 0,
            calibrated_n_threshold: usize::MAX,
            calibration: Some(GpuCalibration::default()),
        }
    }
}

#[cfg(feature = "wgpu-gpu")]
fn vendor_name(id: u32, device_name: &str) -> String {
    match id {
        0x10DE => "NVIDIA".into(),
        0x1002 | 0x1022 => "AMD".into(),
        0x8086 => "Intel".into(),
        0x106B => "Apple".into(),
        0x5143 => "Qualcomm".into(),
        0x13B5 => "ARM".into(),
        0x1414 => "Microsoft".into(),
        0 if device_name.contains("Apple") => "Apple".into(),
        0 if device_name.contains("NVIDIA") => "NVIDIA".into(),
        0 if device_name.contains("AMD") || device_name.contains("Radeon") => "AMD".into(),
        0 if device_name.contains("Intel") => "Intel".into(),
        other => format!("0x{other:04X}"),
    }
}

#[cfg(feature = "wgpu-gpu")]
fn adapter_rank(info: &wgpu::AdapterInfo, feat: wgpu::Features, lim: &wgpu::Limits) -> (u8, u8, u64) {
    let tier = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => 3,
        wgpu::DeviceType::IntegratedGpu => 2,
        wgpu::DeviceType::VirtualGpu => 1,
        _ => 0,
    };
    (tier, u8::from(feat.contains(wgpu::Features::SHADER_F64)), u64::from(lim.max_storage_buffer_binding_size))
}

/// Enumerates `Backends::PRIMARY` on a single `wgpu::Instance`, excludes software `DeviceType::Cpu`
/// (llvmpipe/lavapipe/WARP), and ranks `(tier, SHADER_F64, max_storage_buffer_binding_size)`.
#[cfg(feature = "wgpu-gpu")]
pub(crate) fn request_best_adapter() -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let mut best: Option<((u8, u8, u64), wgpu::Adapter)> = None;
    for adapter in instance.enumerate_adapters(wgpu::Backends::PRIMARY) {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu { continue; }
        let key = adapter_rank(&info, adapter.features(), &adapter.limits());
        if best.as_ref().map_or(true, |(bk, _)| key > *bk) { best = Some((key, adapter)); }
    }
    best.map(|(_, a)| a)
}

#[cfg(feature = "wgpu-gpu")]
pub(crate) fn info_from_adapter(adapter: &wgpu::Adapter) -> AcopfGpuInfo {
    let info = adapter.get_info();
    let vendor = vendor_name(info.vendor, &info.name);
    let backend = format!("{:?}", info.backend);
    let has_f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
    let is_unified_mem = info.device_type == wgpu::DeviceType::IntegratedGpu || vendor == "Apple";
    let max_buffer_mb = u64::from(adapter.limits().max_storage_buffer_binding_size) / (1024 * 1024);
    AcopfGpuInfo {
        available: true,
        vendor,
        backend,
        device_name: info.name,
        has_f64,
        is_unified_mem,
        max_buffer_mb,
        calibrated_n_threshold: usize::MAX,
        calibration: None,
    }
}

/// Parses `ACOPF_GPU_PRECISION` (`auto` | `f64` | `df64`), defaulting to `"auto"`.
pub fn parse_gpu_precision(raw: Option<&str>) -> &'static str {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("df64") | Some("f32") => "df64",
        Some("f64") => "f64",
        _ => "auto",
    }
}

/// Reads `ACOPF_GPU_PRECISION` from the environment (`auto` | `f64` | `df64`).
pub fn gpu_precision_env() -> &'static str {
    let val = std::env::var("ACOPF_GPU_PRECISION").ok();
    parse_gpu_precision(val.as_deref())
}

/// Probes real host GPU capabilities across NVIDIA, AMD, Intel, Apple Silicon, Adreno & Mali.
pub fn probe_gpu_info() -> AcopfGpuInfo {
    #[cfg(feature = "wgpu-gpu")]
    if let Some(adapter) = request_best_adapter() { return info_from_adapter(&adapter); }
    AcopfGpuInfo::cpu_only()
}
