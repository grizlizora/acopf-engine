use crate::{gpu_calibrate::{GpuCalibration, GpuOp}, gpu_n1_kernel::cpu_batch_n1_lodf, gpu_n1_phi_kernel::cpu_batch_n1_lodf_phi, gpu_probe::AcopfGpuInfo, gpu_td_f64_kernel::cpu_batch_td_fbs, gpu_td_kernel::TdFeederMeta, gpu_wgpu_branch::cpu_batch_branch_flows_series_into};
#[cfg(feature = "wgpu-gpu")] use crate::gpu_wgpu_exec::WgpuRuntime;
use acopf_core::{BranchFlow, GpuMode, GridNetwork};
use rayon::prelude::*;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, Default)]
pub struct GpuTelemetryStats {
    pub pool_allocs: usize, pub spmv_cache_hits: usize, pub spmv_index_uploads: usize, pub spmv_vals_skips: usize,
}

/// Lazy GPU runtime + per-op calibration (`#27`): 0 calibration in `GpuMode::Gpu`, on-demand `OP_CALS`.
pub struct GpuBackendContext {
    pub info: AcopfGpuInfo, pub cold_init_ms: f64,
    #[cfg(feature = "wgpu-gpu")]
    rt: Option<WgpuRuntime>,
    op_cals: [OnceLock<(usize, f64)>; 5],
}

static GLOBAL_GPU: OnceLock<GpuBackendContext> = OnceLock::new();

impl GpuBackendContext {
    pub fn global() -> &'static Self { GLOBAL_GPU.get_or_init(Self::init_lazy) }
    pub fn init_lazy() -> Self {
        let t0 = std::time::Instant::now();
        #[cfg(feature = "wgpu-gpu")]
        if let Some(adapter) = crate::gpu_probe::request_best_adapter() {
            let mut info = crate::gpu_probe::info_from_adapter(&adapter);
            if let Some(rt) = WgpuRuntime::from_adapter(adapter, info.is_unified_mem) {
                info.has_f64 = rt.has_f64;
                return Self { info, cold_init_ms: t0.elapsed().as_secs_f64() * 1e3, rt: Some(rt), op_cals: Default::default() };
            }
        }
        Self { info: AcopfGpuInfo::cpu_only(), cold_init_ms: t0.elapsed().as_secs_f64() * 1e3, #[cfg(feature = "wgpu-gpu")] rt: None, op_cals: Default::default() }
    }
    pub fn cal_for(&self, op: GpuOp) -> (usize, f64) {
        *self.op_cals[op.index()].get_or_init(|| {
            #[cfg(feature = "wgpu-gpu")]
            if let Some(rt) = &self.rt { return crate::gpu_calibrate::calibrate_single_op(rt, op); }
            (usize::MAX, 0.0)
        })
    }
    pub fn full_calibration(&self) -> GpuCalibration {
        let ((td, sd), (ts, ss), (tb, sb), (tn, sn), (tt, st)) = (
            self.cal_for(GpuOp::Dot), self.cal_for(GpuOp::Spmv), self.cal_for(GpuOp::BranchBatch),
            self.cal_for(GpuOp::N1Lodf), self.cal_for(GpuOp::TdFbs),
        );
        GpuCalibration {
            thresh_dot: td, thresh_spmv: ts, thresh_branch_batch: tb, thresh_n1_lodf: tn, thresh_td_fbs: tt,
            dot_best_speedup: sd, spmv_best_speedup: ss, branch_best_speedup: sb, n1_best_speedup: sn, td_best_speedup: st,
        }
    }
    pub fn should_use_gpu_for(&self, op: GpuOp, work: usize, mode: GpuMode) -> bool {
        if !self.info.available || work == 0 { return false; }
        match mode { GpuMode::Cpu => false, GpuMode::Gpu => true, GpuMode::Auto => work >= self.cal_for(op).0 }
    }
    pub fn telemetry(&self) -> GpuTelemetryStats {
        #[cfg(feature = "wgpu-gpu")]
        if let Some(rt) = &self.rt {
            let (pool_allocs, spmv_cache_hits, spmv_index_uploads, spmv_vals_skips) = rt.stats();
            return GpuTelemetryStats { pool_allocs, spmv_cache_hits, spmv_index_uploads, spmv_vals_skips };
        }
        GpuTelemetryStats::default()
    }
}

pub fn calibrated_gpu_info() -> AcopfGpuInfo {
    let ctx = GpuBackendContext::global();
    let cal = ctx.full_calibration();
    let mut info = ctx.info.clone();
    info.calibrated_n_threshold = cal.min_threshold(); info.calibration = Some(cal); info
}
pub fn gpu_telemetry_stats() -> GpuTelemetryStats { GpuBackendContext::global().telemetry() }
pub fn calibrate_compute_gate(op: GpuOp, work_items: usize, mode: GpuMode) -> bool {
    if mode == GpuMode::Cpu || work_items == 0 { return false; }
    if mode == GpuMode::Auto && GLOBAL_GPU.get().is_none() {
        let min_probe = match op { GpuOp::Dot | GpuOp::Spmv => 65_536, GpuOp::BranchBatch | GpuOp::N1Lodf | GpuOp::TdFbs => 16_384 };
        if work_items < min_probe { return false; }
    }
    GpuBackendContext::global().should_use_gpu_for(op, work_items, mode)
}
fn cpu_sym_csc_matvec_into(n: usize, col_ptr: &[usize], row_idx: &[usize], values: &[f64], x: &[f64], y: &mut [f64]) {
    y[..n].fill(0.0);
    for j in 0..n { let xj = x[j]; for p in col_ptr[j]..col_ptr[j + 1] { let (i, v) = (row_idx[p], values[p]); y[i] += v * xj; if i != j { y[j] += v * x[i]; } } }
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_spmv_sym_csc_hashed_into(n: usize, col_ptr: &[usize], row_idx: &[usize], values: &[f64], x: &[f64], pat_hash: Option<u64>, vals_hash: Option<u64>, y: &mut [f64], mode: GpuMode) {
    #[cfg(feature = "wgpu-gpu")]
    if calibrate_compute_gate(GpuOp::Spmv, values.len(), mode) {
        if let Some(rt) = &GpuBackendContext::global().rt { if rt.spmv_sym_csc_cached_into(n, col_ptr, row_idx, values, x, pat_hash, vals_hash, y) { return; } }
    }
    let _ = (pat_hash, vals_hash); cpu_sym_csc_matvec_into(n, col_ptr, row_idx, values, x, y);
}
pub fn gpu_spmv_sym_csc_into(n: usize, col_ptr: &[usize], row_idx: &[usize], values: &[f64], x: &[f64], y: &mut [f64], mode: GpuMode) { gpu_spmv_sym_csc_hashed_into(n, col_ptr, row_idx, values, x, None, None, y, mode); }
pub fn gpu_spmv_sym_csc(n: usize, col_ptr: &[usize], row_idx: &[usize], values: &[f64], x: &[f64], mode: GpuMode) -> Vec<f64> { let mut y = vec![0.0; n]; gpu_spmv_sym_csc_into(n, col_ptr, row_idx, values, x, &mut y, mode); y }
pub fn gpu_dot_df64(a: &[f64], b: &[f64], mode: GpuMode) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(feature = "wgpu-gpu")]
    if calibrate_compute_gate(GpuOp::Dot, n, mode) { if let Some(rt) = &GpuBackendContext::global().rt { if let Some(s) = rt.dot_df64(a, b) { return s; } } }
    if n >= 65_536 && rayon::current_num_threads() > 1 { a[..n].par_iter().zip(&b[..n]).map(|(x, y)| x * y).sum() } else { a[..n].iter().zip(&b[..n]).map(|(x, y)| x * y).sum() }
}
pub fn gpu_batch_dots_df64(pairs: &[(&[f64], &[f64])], mode: GpuMode) -> Vec<f64> {
    #[cfg(feature = "wgpu-gpu")]
    if !pairs.is_empty() && calibrate_compute_gate(GpuOp::Dot, pairs.iter().map(|(a, b)| a.len().min(b.len())).sum(), mode) { if let Some(rt) = &GpuBackendContext::global().rt { if let Some(out) = rt.batch_dots_df64(pairs) { return out; } } }
    pairs.iter().map(|(a, b)| a.iter().zip(*b).map(|(x, y)| x * y).sum()).collect()
}
pub fn gpu_batch_branch_flows(net: &GridNetwork, vm: &[f64], va: &[f64], mode: GpuMode) -> Vec<BranchFlow> { gpu_batch_branch_flows_series(net, &[vm], &[va], mode) }
pub fn gpu_batch_branch_flows_series_into(net: &GridNetwork, vms: &[&[f64]], vas: &[&[f64]], out: &mut [BranchFlow], mode: GpuMode) {
    let nt = vms.len().min(vas.len());
    #[cfg(feature = "wgpu-gpu")]
    if !net.branches.is_empty() && calibrate_compute_gate(GpuOp::BranchBatch, net.branches.len() * nt, mode) { if let Some(rt) = &GpuBackendContext::global().rt { if rt.branch_flows_series_df64_into(net, vms, vas, out) { return; } } }
    cpu_batch_branch_flows_series_into(net, vms, vas, out);
}
pub fn gpu_batch_branch_flows_series(net: &GridNetwork, vms: &[&[f64]], vas: &[&[f64]], mode: GpuMode) -> Vec<BranchFlow> {
    let mut out = vec![BranchFlow { p_f: 0.0, q_f: 0.0, p_t: 0.0, q_t: 0.0 }; net.branches.len() * vms.len().min(vas.len())];
    gpu_batch_branch_flows_series_into(net, vms, vas, &mut out, mode); out
}
pub fn gpu_batch_n1_lodf(base_pf: &[f64], lodf_rows: &[f64], inv_rate: &[f64], out_pf: &[f64], mode: GpuMode) -> Vec<(f64, usize)> {
    #[cfg(feature = "wgpu-gpu")]
    if calibrate_compute_gate(GpuOp::N1Lodf, base_pf.len() * out_pf.len(), mode) { if let Some(rt) = &GpuBackendContext::global().rt { if let Some(out) = rt.n1_lodf_batch_df64(base_pf, lodf_rows, inv_rate, out_pf) { return out; } } }
    cpu_batch_n1_lodf(base_pf, lodf_rows, inv_rate, out_pf)
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_batch_n1_lodf_phi(base_pf: &[f64], w_f: &[f64], inv_rate: &[f64], from_idx: &[usize], to_idx: &[usize], nb: usize, phi_flat: &[f64], scales: &[f64], out_edges: &[usize], mode: GpuMode) -> Vec<(f64, usize)> {
    #[cfg(feature = "wgpu-gpu")]
    if calibrate_compute_gate(GpuOp::N1Lodf, base_pf.len() * scales.len(), mode) { if let Some(rt) = &GpuBackendContext::global().rt { if let Some(out) = rt.n1_lodf_phi_batch_df64(base_pf, w_f, inv_rate, from_idx, to_idx, nb, phi_flat, scales, out_edges) { return out; } } }
    cpu_batch_n1_lodf_phi(base_pf, w_f, inv_rate, from_idx, to_idx, nb, phi_flat, scales, out_edges)
}
pub fn gpu_batch_td_fbs_keyed(metas: &[TdFeederMeta], nodes: &[(f64, f64, f64, f64)], roots: &[(f64, f64)], static_hash: Option<u64>, mode: GpuMode) -> Vec<(f64, f64)> {
    let work: usize = if mode == GpuMode::Gpu { metas.len() } else { metas.iter().map(|m| (m.node_len as usize) * (m.max_iters as usize)).sum() };
    #[cfg(feature = "wgpu-gpu")]
    if calibrate_compute_gate(GpuOp::TdFbs, work, mode) { if let Some(rt) = &GpuBackendContext::global().rt { if let Some(out) = rt.td_fbs_batch_df64(metas, nodes, roots, static_hash) { return out; } } }
    let _ = static_hash; cpu_batch_td_fbs(metas, nodes, roots)
}
pub fn gpu_batch_td_fbs(metas: &[TdFeederMeta], nodes: &[(f64, f64, f64, f64)], roots: &[(f64, f64)], mode: GpuMode) -> Vec<(f64, f64)> { gpu_batch_td_fbs_keyed(metas, nodes, roots, None, mode) }
