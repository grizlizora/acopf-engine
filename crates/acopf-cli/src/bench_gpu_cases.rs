use acopf_core::{Branch, Bus, BusType, GpuMode, GridNetwork};
use acopf_gpu::{
    fast_hash_f64_slice, gpu_batch_branch_flows_series, gpu_batch_n1_lodf, gpu_batch_n1_lodf_phi,
    gpu_batch_td_fbs, gpu_dot_df64, gpu_spmv_sym_csc_hashed_into, TdFeederMeta,
};
use serde::Serialize;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct TimingStats {
    pub median_ms: f64, pub min_ms: f64, pub max_ms: f64, pub iqr_ms: f64, pub cv_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityRow {
    pub kernel: String, pub precision: String, pub max_abs_err: f64,
    pub false_negatives: usize, pub threshold: f64, pub passed: bool,
}

pub fn compute_stats(samples: &[f64]) -> TimingStats {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let m = s.len().max(1);
    let median_ms = if m % 2 == 1 { s[m / 2] } else { 0.5 * (s[m / 2 - 1] + s[m / 2]) };
    let (q1, q3) = (s[m / 4], s[(3 * m) / 4]);
    let mean = s.iter().sum::<f64>() / (m as f64);
    let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (m as f64);
    let cv_pct = if mean > 0.0 { 100.0 * var.sqrt() / mean } else { 0.0 };
    TimingStats { median_ms, min_ms: s[0], max_ms: s[m - 1], iqr_ms: q3 - q1, cv_pct }
}

pub fn time_ms(iters: usize, mut f: impl FnMut()) -> TimingStats {
    let samples: Vec<f64> = (0..iters.max(1)).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).collect();
    compute_stats(&samples)
}

pub fn make_dot_vecs(n: usize) -> (Vec<f64>, Vec<f64>) {
    let s = 1.0 / (n.max(1) as f64).sqrt();
    ((0..n).map(|i| s * (1.0 + 1e-4 * ((i % 997) as f64))).collect(), (0..n).map(|i| s * (0.5 - 2e-4 * ((i % 509) as f64))).collect())
}

pub fn make_sym_csc(target_nnz: usize) -> (usize, Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, u64, u64) {
    let n = ((target_nnz + 9) / 3).max(16);
    let (mut cp, mut ri, mut vs) = (Vec::with_capacity(n + 1), Vec::with_capacity(n * 3), Vec::with_capacity(n * 3));
    cp.push(0);
    for j in 0..n {
        if j > 0 { ri.push(j - 1); vs.push(-0.25); }
        if j >= 8 { ri.push(j - 8); vs.push(-0.125); }
        ri.push(j); vs.push(4.0 + 1e-3 * ((j % 31) as f64));
        cp.push(ri.len());
    }
    let x: Vec<f64> = (0..n).map(|i| 0.1 * ((i % 19) as f64) - 0.9).collect();
    let pat_hash = ((n as u64) << 32) ^ (vs.len() as u64) ^ 0x517c_c1b7_2722_0a95;
    let vals_hash = fast_hash_f64_slice(&vs);
    (n, cp, ri, vs, x, pat_hash, vals_hash)
}

pub fn make_branch_net(ne: usize) -> (GridNetwork, usize) {
    let (nb, (g_ser, b_ser)) = ((ne / 2).max(16), Branch::series_admittance(0.01, 0.05));
    let buses: Vec<Bus> = (0..nb).map(|i| Bus { id: (i + 1) as u32, bus_type: if i == 0 { BusType::Ref } else { BusType::Pq }, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0 }).collect();
    let branches: Vec<Branch> = (0..ne).map(|e| {
        let (u, v) = (e % nb, (e + 1 + (e / nb)) % nb);
        Branch { from_idx: u, to_idx: v, from_id: (u + 1) as u32, to_id: (v + 1) as u32, r: 0.01, x: 0.05, b: 0.02, g_ser, b_ser, tap: 1.02, shift_rad: 0.01, rate_a: 1.5, angmin_rad: -0.5, angmax_rad: 0.5, status: true }
    }).collect();
    (GridNetwork { name: format!("gpu_br_{ne}"), base_mva: 100.0, ref_bus_idx: 0, buses, generators: Vec::new(), branches, bus_id_to_idx: HashMap::new() }, nb)
}

pub fn make_vm_va(nb: usize, nt: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let vms = (0..nt).map(|t| (0..nb).map(|i| 0.98 + 1e-4 * (((i + t) % 500) as f64)).collect()).collect();
    let vas = (0..nt).map(|t| (0..nb).map(|i| -0.05 + 2e-4 * (((i + 3 * t) % 400) as f64)).collect()).collect();
    (vms, vas)
}

#[allow(clippy::type_complexity)]
pub fn make_n1_phi(kc: usize, ne: usize) -> (usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, Vec<usize>) {
    let nb = (ne / 2).max(16);
    let bp: Vec<f64> = (0..ne).map(|l| 0.35 + 0.002 * ((l % 100) as f64)).collect();
    let (wf, ir) = (vec![10.0; ne], vec![1.0; ne]);
    let (fr, to): (Vec<usize>, Vec<usize>) = ((0..ne).map(|l| l % nb).collect(), (0..ne).map(|l| (l + 1) % nb).collect());
    let phi: Vec<f64> = (0..kc * nb).map(|i| (((i % 89) as f64) - 44.0) * 5e-4).collect();
    (nb, bp, wf, ir, fr, to, phi, vec![0.45; kc], (0..kc).map(|k| k % ne).collect())
}

pub fn make_td_fbs(nf: usize) -> (Vec<TdFeederMeta>, Vec<(f64, f64, f64, f64)>, Vec<(f64, f64)>) {
    let metas = (0..nf).map(|f| TdFeederMeta { node_start: (f * 4) as u32, node_len: 4, max_iters: 8, pad: 0 }).collect();
    let nodes = vec![(0.004, 0.006, 0.005, 0.002); nf * 4];
    let roots = (0..nf).map(|f| (1.0 + 1e-4 * ((f % 17) as f64), -1e-4 * ((f % 13) as f64))).collect();
    (metas, nodes, roots)
}

pub fn run_parity_checks(has_f64: bool) -> Vec<ParityRow> {
    let prec = if has_f64 { "f64" } else { "df64" };
    let (a, b) = make_dot_vecs(8_192);
    let dot_err = (gpu_dot_df64(&a, &b, GpuMode::Gpu) - gpu_dot_df64(&a, &b, GpuMode::Cpu)).abs();

    let (n, cp, ri, vs, x, ph, vh) = make_sym_csc(4_096);
    let (mut yc, mut yg) = (vec![0.0; n], vec![0.0; n]);
    gpu_spmv_sym_csc_hashed_into(n, &cp, &ri, &vs, &x, Some(ph), Some(vh), &mut yc, GpuMode::Cpu);
    gpu_spmv_sym_csc_hashed_into(n, &cp, &ri, &vs, &x, Some(ph), Some(vh), &mut yg, GpuMode::Gpu);
    let spmv_err = yc.iter().zip(&yg).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max);

    let (net, nb_b) = make_branch_net(186);
    let (vms, vas) = make_vm_va(nb_b, 4);
    let (vr, va): (Vec<&[f64]>, Vec<&[f64]>) = (vms.iter().map(Vec::as_slice).collect(), vas.iter().map(Vec::as_slice).collect());
    let (bc, bg) = (gpu_batch_branch_flows_series(&net, &vr, &va, GpuMode::Cpu), gpu_batch_branch_flows_series(&net, &vr, &va, GpuMode::Gpu));
    let br_err = bc.iter().zip(&bg).map(|(u, v)| (u.p_f - v.p_f).abs().max((u.q_f - v.q_f).abs()).max((u.p_t - v.p_t).abs()).max((u.q_t - v.q_t).abs())).fold(0.0f64, f64::max);

    let (ne_n1, kc_n1) = (256usize, 32usize);
    let (bp0, ir0, out0) = (vec![0.4; ne_n1], vec![1.0; ne_n1], vec![0.35; kc_n1]);
    let lodf: Vec<f64> = (0..kc_n1 * ne_n1).map(|i| if (i % ne_n1) == (i / ne_n1) { -1.0 } else { 0.05 * (((i % 11) as f64) - 5.0) }).collect();
    let (n1c, n1g) = (gpu_batch_n1_lodf(&bp0, &lodf, &ir0, &out0, GpuMode::Cpu), gpu_batch_n1_lodf(&bp0, &lodf, &ir0, &out0, GpuMode::Gpu));
    let n1_err = n1c.iter().zip(&n1g).map(|(u, v)| (u.0 - v.0).abs()).fold(0.0f64, f64::max);

    let (nb_p, bp, wf, ir, fr, to, phi, sc, oe) = make_n1_phi(32, 512);
    let (pc, pg) = (gpu_batch_n1_lodf_phi(&bp, &wf, &ir, &fr, &to, nb_p, &phi, &sc, &oe, GpuMode::Cpu), gpu_batch_n1_lodf_phi(&bp, &wf, &ir, &fr, &to, nb_p, &phi, &sc, &oe, GpuMode::Gpu));
    let phi_err = pc.iter().zip(&pg).map(|(u, v)| (u.0 - v.0).abs()).fold(0.0f64, f64::max);
    let phi_fn = pc.iter().zip(&pg).filter(|(u, v)| v.0 + 1e-12 < u.0).count();
    let (phi_prec, phi_thr, phi_ok) = if has_f64 { ("f64", 1e-11, phi_err < 1e-11 && phi_fn == 0) } else { ("f32-conservative", 3e-5, phi_fn == 0 && phi_err <= 3e-5) };

    let (metas, nodes, roots) = make_td_fbs(256);
    let (tc, tg) = (gpu_batch_td_fbs(&metas, &nodes, &roots, GpuMode::Cpu), gpu_batch_td_fbs(&metas, &nodes, &roots, GpuMode::Gpu));
    let td_err = tc.iter().zip(&tg).map(|(u, v)| (u.0 - v.0).abs().max((u.1 - v.1).abs())).fold(0.0f64, f64::max);

    vec![
        ParityRow { kernel: "dot".into(), precision: prec.into(), max_abs_err: dot_err, false_negatives: 0, threshold: 1e-11, passed: dot_err < 1e-11 },
        ParityRow { kernel: "spmv_sym_csc".into(), precision: prec.into(), max_abs_err: spmv_err, false_negatives: 0, threshold: 1e-11, passed: spmv_err < 1e-11 },
        ParityRow { kernel: "branch_batch".into(), precision: prec.into(), max_abs_err: br_err, false_negatives: 0, threshold: 1e-11, passed: br_err < 1e-11 },
        ParityRow { kernel: "n1_lodf".into(), precision: prec.into(), max_abs_err: n1_err, false_negatives: 0, threshold: 1e-11, passed: n1_err < 1e-11 },
        ParityRow { kernel: "n1_lodf_phi".into(), precision: phi_prec.into(), max_abs_err: phi_err, false_negatives: phi_fn, threshold: phi_thr, passed: phi_ok },
        ParityRow { kernel: "td_fbs".into(), precision: prec.into(), max_abs_err: td_err, false_negatives: 0, threshold: 1e-11, passed: td_err < 1e-11 },
    ]
}
