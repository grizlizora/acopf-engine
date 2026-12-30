use serde::{Deserialize, Serialize};

/// Per-kernel GPU operation tag for independent lazy calibration (`#27`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuOp { Dot = 0, Spmv = 1, BranchBatch = 2, N1Lodf = 3, TdFbs = 4 }
impl GpuOp { #[inline] pub const fn index(self) -> usize { self as usize } }

/// Per-kernel analytical payoff calibration (`W_min = ceil(1.2 * L0 / (1/B_cpu - 1.2/B_gpu))`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuCalibration {
    pub thresh_dot: usize, pub thresh_spmv: usize, pub thresh_branch_batch: usize,
    pub thresh_n1_lodf: usize, pub thresh_td_fbs: usize,
    pub dot_best_speedup: f64, pub spmv_best_speedup: f64, pub branch_best_speedup: f64,
    pub n1_best_speedup: f64, pub td_best_speedup: f64,
}
impl Default for GpuCalibration {
    fn default() -> Self {
        Self { thresh_dot: usize::MAX, thresh_spmv: usize::MAX, thresh_branch_batch: usize::MAX, thresh_n1_lodf: usize::MAX, thresh_td_fbs: usize::MAX, dot_best_speedup: 0.0, spmv_best_speedup: 0.0, branch_best_speedup: 0.0, n1_best_speedup: 0.0, td_best_speedup: 0.0 }
    }
}
impl GpuCalibration {
    pub fn threshold_for(&self, op: GpuOp) -> usize {
        match op { GpuOp::Dot => self.thresh_dot, GpuOp::Spmv => self.thresh_spmv, GpuOp::BranchBatch => self.thresh_branch_batch, GpuOp::N1Lodf => self.thresh_n1_lodf, GpuOp::TdFbs => self.thresh_td_fbs }
    }
    pub fn min_threshold(&self) -> usize { self.thresh_dot.min(self.thresh_spmv).min(self.thresh_branch_batch).min(self.thresh_n1_lodf).min(self.thresh_td_fbs) }
}

/// Honest 1-warmup + median-of-3 timing helper (`#27`).
pub fn median3_ns(mut f: impl FnMut() -> u128) -> f64 {
    let _ = f();
    let mut s = [f().max(1), f().max(1), f().max(1)];
    s.sort_unstable();
    s[1] as f64
}

/// Honest 2-point analytical payoff threshold `W_min = ceil(1.2 * L0 / (1/B_cpu - 1.2/B_gpu))` (`#27`).
pub fn payoff_threshold_est(w1: usize, c1: f64, g1: f64, w2: usize, c2: f64, g2: f64) -> (usize, f64) {
    let sp = (c1 / g1.max(1.0)).max(c2 / g2.max(1.0));
    let dw = (w2.saturating_sub(w1)).max(1) as f64;
    let inv_b_cpu = if c2 > c1 { ((c2 - c1) / dw).min(c2 / (w2.max(1) as f64)) } else { c2 / (w2.max(1) as f64) };
    let inv_b_gpu = if g2 > g1 { ((g2 - g1) / dw).min(g2 / (w2.max(1) as f64)) } else { 0.0 };
    let l0 = (g1 - inv_b_gpu * (w1 as f64)).max(0.0);
    let margin = inv_b_cpu - 1.2 * inv_b_gpu;
    let w_min = if margin <= 0.0 || c2 <= c1 { usize::MAX } else {
        let est = (1.2 * l0 / margin).ceil();
        if !est.is_finite() || est >= (usize::MAX as f64) { usize::MAX } else { (est as usize).max(w1) }
    };
    (w_min, sp)
}

/// Lazy per-op calibration (`#27`): benchmarks only the requested `GpuOp` on demand.
#[cfg(feature = "wgpu-gpu")]
pub(crate) fn calibrate_single_op(rt: &crate::gpu_wgpu_exec::WgpuRuntime, op: GpuOp) -> (usize, f64) {
    use crate::gpu_n1_phi_kernel::cpu_batch_n1_lodf_phi;
    use crate::gpu_td_f64_kernel::cpu_batch_td_fbs;
    use crate::gpu_td_kernel::TdFeederMeta;
    use acopf_core::{Branch, Bus, BusType, GridNetwork};
    use rayon::prelude::*;
    use std::collections::HashMap;
    use std::time::Instant;

    match op {
        GpuOp::Dot => {
            let bench = |n: usize| {
                let (a, b): (Vec<f64>, Vec<f64>) = ((0..n).map(|i| 1.0 + 1e-4 * (i as f64)).collect(), (0..n).map(|i| 0.5 + 1e-5 * (i as f64)).collect());
                let (mut ok, c) = (true, median3_ns(|| { let t = Instant::now(); std::hint::black_box(a.par_iter().zip(&b).map(|(x, y)| x * y).sum::<f64>()); t.elapsed().as_nanos() }));
                let g = median3_ns(|| { let t = Instant::now(); ok &= rt.dot_df64(&a, &b).is_some(); t.elapsed().as_nanos() });
                (ok, c, g)
            };
            let ((o1, c1, g1), (o2, c2, g2)) = (bench(65_536), bench(524_288));
            if !(o1 && o2) { (usize::MAX, 0.0) } else { payoff_threshold_est(65_536, c1, g1, 524_288, c2, g2) }
        }
        GpuOp::Spmv => {
            let bench = |n: usize| {
                let (mut cp, mut ri, mut vs) = (Vec::with_capacity(n + 1), Vec::with_capacity(n * 3), Vec::with_capacity(n * 3));
                cp.push(0);
                for j in 0..n { if j > 0 { ri.push(j - 1); vs.push(-0.25); } if j >= 8 { ri.push(j - 8); vs.push(-0.125); } ri.push(j); vs.push(4.0); cp.push(ri.len()); }
                let (x, mut y, nnz) = ((0..n).map(|i| ((i % 19) as f64) * 0.1).collect::<Vec<_>>(), vec![0.0; n], vs.len());
                let (mut ok, c) = (true, median3_ns(|| { let t = Instant::now(); y.fill(0.0); for j in 0..n { let xj = x[j]; for p in cp[j]..cp[j + 1] { let (i, v) = (ri[p], vs[p]); y[i] += v * xj; if i != j { y[j] += v * x[i]; } } } std::hint::black_box(y[0]); t.elapsed().as_nanos() }));
                let g = median3_ns(|| { let t = Instant::now(); ok &= rt.spmv_sym_csc_cached_into(n, &cp, &ri, &vs, &x, Some(n as u64), Some(1), &mut y); t.elapsed().as_nanos() });
                (ok, nnz, c, g)
            };
            let ((o1, w1, c1, g1), (o2, w2, c2, g2)) = (bench(16_384), bench(500_000));
            if !(o1 && o2) { (usize::MAX, 0.0) } else { payoff_threshold_est(w1, c1, g1, w2, c2, g2) }
        }
        GpuOp::BranchBatch => {
            let (nb, (g_ser, b_ser)) = (512usize, Branch::series_admittance(0.01, 0.05));
            let buses: Vec<Bus> = (0..nb).map(|i| Bus { id: (i + 1) as u32, bus_type: if i == 0 { BusType::Ref } else { BusType::Pq }, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0 }).collect();
            let branches: Vec<Branch> = (0..nb * 2).map(|e| Branch { from_idx: e % nb, to_idx: (e + 1) % nb, from_id: (e % nb + 1) as u32, to_id: ((e + 1) % nb + 1) as u32, r: 0.01, x: 0.05, b: 0.02, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 1.0, angmin_rad: -0.5, angmax_rad: 0.5, status: true }).collect();
            let net = GridNetwork { name: "cal".into(), base_mva: 100.0, ref_bus_idx: 0, buses, generators: Vec::new(), branches, bus_id_to_idx: HashMap::new() };
            let bench = |nt: usize| {
                let vms: Vec<Vec<f64>> = (0..nt).map(|t| (0..nb).map(|i| 1.0 + 1e-4 * ((i + t) as f64)).collect()).collect();
                let vas: Vec<Vec<f64>> = (0..nt).map(|t| (0..nb).map(|i| -1e-4 * ((i + t) as f64)).collect()).collect();
                let (vr, va): (Vec<&[f64]>, Vec<&[f64]>) = (vms.iter().map(Vec::as_slice).collect(), vas.iter().map(Vec::as_slice).collect());
                let mut out = vec![acopf_core::BranchFlow { p_f: 0.0, q_f: 0.0, p_t: 0.0, q_t: 0.0 }; nt * net.branches.len()];
                let (mut ok, c) = (true, median3_ns(|| { let t = Instant::now(); crate::gpu_wgpu_branch::cpu_batch_branch_flows_series_into(&net, &vr, &va, &mut out); std::hint::black_box(out[0].p_f); t.elapsed().as_nanos() }));
                let g = median3_ns(|| { let t = Instant::now(); ok &= rt.branch_flows_series_df64_into(&net, &vr, &va, &mut out); std::hint::black_box(out[0].p_f); t.elapsed().as_nanos() });
                (ok, nt * net.branches.len(), c, g)
            };
            let ((o1, w1, c1, g1), (o2, w2, c2, g2)) = (bench(32), bench(256));
            if !(o1 && o2) { (usize::MAX, 0.0) } else { payoff_threshold_est(w1, c1, g1, w2, c2, g2) }
        }
        GpuOp::N1Lodf => {
            let bench = |kc: usize, nb: usize, ne: usize| {
                let (bp, wf, ir) = (vec![0.4; ne], vec![12.0; ne], vec![1.0; ne]);
                let (fr, to): (Vec<usize>, Vec<usize>) = ((0..ne).map(|l| l % nb).collect(), (0..ne).map(|l| (l + 1) % nb).collect());
                let (phi, sc, oe): (Vec<f64>, Vec<f64>, Vec<usize>) = ((0..kc * nb).map(|i| ((i % 97) as f64) * 1e-3).collect(), vec![0.5; kc], (0..kc).map(|k| k % ne).collect());
                let (mut ok, c) = (true, median3_ns(|| { let t = Instant::now(); std::hint::black_box(cpu_batch_n1_lodf_phi(&bp, &wf, &ir, &fr, &to, nb, &phi, &sc, &oe)); t.elapsed().as_nanos() }));
                let g = median3_ns(|| { let t = Instant::now(); ok &= rt.n1_lodf_phi_batch_df64(&bp, &wf, &ir, &fr, &to, nb, &phi, &sc, &oe).is_some(); t.elapsed().as_nanos() });
                (ok, kc * ne, c, g)
            };
            let ((o1, w1, c1, g1), (o2, w2, c2, g2)) = (bench(64, 2_048, 4_096), bench(256, 8_192, 16_384));
            if !(o1 && o2) { (usize::MAX, 0.0) } else { payoff_threshold_est(w1, c1, g1, w2, c2, g2) }
        }
        GpuOp::TdFbs => {
            let bench = |nf: usize| {
                let metas: Vec<TdFeederMeta> = (0..nf).map(|f| TdFeederMeta { node_start: (f * 4) as u32, node_len: 4, max_iters: 8, pad: 0 }).collect();
                let (nodes, roots) = (vec![(0.004, 0.006, 0.005, 0.002); nf * 4], vec![(1.0, 0.0); nf]);
                let (mut ok, c) = (true, median3_ns(|| { let t = Instant::now(); std::hint::black_box(cpu_batch_td_fbs(&metas, &nodes, &roots)); t.elapsed().as_nanos() }));
                let g = median3_ns(|| { let t = Instant::now(); ok &= rt.td_fbs_batch_df64(&metas, &nodes, &roots, None).is_some(); t.elapsed().as_nanos() });
                (ok, nf * 4 * 8, c, g)
            };
            let ((o1, w1, c1, g1), (o2, w2, c2, g2)) = (bench(4_096), bench(65_536));
            if !(o1 && o2) { (usize::MAX, 0.0) } else { payoff_threshold_est(w1, c1, g1, w2, c2, g2) }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test] fn payoff_threshold_flat_gpu_slope_does_not_explode() { assert!(super::payoff_threshold_est(262_144, 160_000.0, 1_320_000.0, 4_194_304, 1_700_000.0, 1_300_000.0).0 < 8_388_608); }
}
