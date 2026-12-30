mod gpu_branch_kernel;
pub mod gpu_calibrate;
pub mod gpu_dispatch;
pub mod gpu_kernels;
mod gpu_kernels_f64;
mod gpu_kernels_f64_ac;
pub mod gpu_n1_kernel;
mod gpu_n1_phi_f64_kernel;
pub mod gpu_n1_phi_kernel;
mod gpu_pool;
pub mod gpu_probe;
pub mod gpu_spmv_cache;
mod gpu_spmv_sell;
mod gpu_stage;
mod gpu_td_f64_kernel;
pub mod gpu_td_kernel;
mod gpu_wgpu_batch;
mod gpu_wgpu_branch;
mod gpu_wgpu_exec;
mod gpu_wgpu_n1_phi;
mod gpu_wgpu_td;

pub use gpu_calibrate::{median3_ns, payoff_threshold_est, GpuCalibration, GpuOp};
pub use gpu_dispatch::{
    calibrate_compute_gate, calibrated_gpu_info, gpu_batch_branch_flows,
    gpu_batch_branch_flows_series, gpu_batch_branch_flows_series_into, gpu_batch_dots_df64,
    gpu_batch_n1_lodf, gpu_batch_n1_lodf_phi, gpu_batch_td_fbs, gpu_batch_td_fbs_keyed,
    gpu_dot_df64, gpu_spmv_sym_csc, gpu_spmv_sym_csc_hashed_into, gpu_spmv_sym_csc_into,
    gpu_telemetry_stats, GpuBackendContext, GpuTelemetryStats,
};
pub use gpu_kernels::{df64_to_f64, f64_to_df64};
pub use gpu_n1_phi_kernel::cpu_batch_n1_lodf_phi;
pub use gpu_probe::{gpu_precision_env, parse_gpu_precision, probe_gpu_info, AcopfGpuInfo};
pub use gpu_spmv_cache::fast_hash_f64_slice;
pub use gpu_td_kernel::TdFeederMeta;
