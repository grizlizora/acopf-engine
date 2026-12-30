use acopf_core::{parse_matpower_file, GpuMode};
use acopf_gpu::{
    calibrate_compute_gate, calibrated_gpu_info, gpu_batch_branch_flows_series, gpu_batch_dots_df64,
    gpu_batch_n1_lodf, gpu_batch_n1_lodf_phi, gpu_batch_td_fbs, gpu_dot_df64, gpu_spmv_sym_csc,
    gpu_telemetry_stats, GpuOp, TdFeederMeta,
};
use acopf_linalg::TripletBuilder;
use std::path::PathBuf;

fn pglib_path(name: &str) -> PathBuf { acopf_core::pglib_case_path(name) }

#[test]
fn phase9c_calibration_pool_spmv_cache_and_batched_df64_kernels() {
    let info = calibrated_gpu_info();
    let cal = info.calibration.as_ref().expect("GpuCalibration must be populated");
    assert!(cal.dot_best_speedup.is_finite() && cal.spmv_best_speedup.is_finite() && cal.branch_best_speedup.is_finite() && cal.n1_best_speedup.is_finite() && cal.td_best_speedup.is_finite());
    assert!(!calibrate_compute_gate(GpuOp::Dot, 1024, GpuMode::Cpu));
    let _ = calibrate_compute_gate(GpuOp::N1Lodf, 16_384, GpuMode::Auto);
    let _ = calibrate_compute_gate(GpuOp::TdFbs, 4096, GpuMode::Auto);
    eprintln!(
        "[gpu-cal] vendor={} backend={} thresh=(dot={},spmv={},br={},n1={},td={}) speedup=(dot={:.2}x,spmv={:.2}x,br={:.2}x,n1={:.2}x,td={:.2}x)",
        info.vendor, info.backend, cal.thresh_dot, cal.thresh_spmv, cal.thresh_branch_batch, cal.thresh_n1_lodf, cal.thresh_td_fbs,
        cal.dot_best_speedup, cal.spmv_best_speedup, cal.branch_best_speedup, cal.n1_best_speedup, cal.td_best_speedup
    );

    // #12: Persistent GrowBuf pool -> 0 reallocations on steady-state repeated calls
    let a: Vec<f64> = (0..2048).map(|i| (i as f64 * 0.03).sin() + 0.5).collect();
    let b: Vec<f64> = (0..2048).map(|i| (i as f64 * 0.05).cos() - 0.25).collect();
    let d1 = gpu_dot_df64(&a, &b, GpuMode::Gpu);
    let st_before = gpu_telemetry_stats();
    let d2 = gpu_dot_df64(&a, &b, GpuMode::Gpu);
    let st_after = gpu_telemetry_stats();
    assert_eq!(d1.to_bits(), d2.to_bits(), "GPU dot must be bit-deterministic");
    assert_eq!(st_before.pool_allocs, st_after.pool_allocs, "Steady-state dot must not reallocate buffers");

    // #12b / 10C.2: Multi-dispatch GpuBatchEncoder (K=3 in 1 submit -> 1 poll) bit-exact vs 3 single dispatches
    let c_vec: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.11).sin() + 0.3).collect();
    let d_vec: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.07).cos() - 0.1).collect();
    let batch_out = gpu_batch_dots_df64(&[(&a, &b), (&c_vec, &d_vec), (&b[..512], &a[..512])], GpuMode::Gpu);
    let single_out = [
        gpu_dot_df64(&a, &b, GpuMode::Gpu),
        gpu_dot_df64(&c_vec, &d_vec, GpuMode::Gpu),
        gpu_dot_df64(&b[..512], &a[..512], GpuMode::Gpu),
    ];
    for k in 0..3 { assert_eq!(batch_out[k].to_bits(), single_out[k].to_bits(), "batch_dots[{k}] != single dot"); }
    let auto_dot = gpu_dot_df64(&a, &b, GpuMode::Auto);
    assert!((auto_dot - d1).abs() < 1e-11);

    // #13: GpuSymCscCache -> 0 index re-uploads, vals_skips increments, max_err < 1e-12
    let n = 512usize;
    let mut tb = TripletBuilder::new(n);
    for i in 0..n {
        tb.add(i, i, 5.0 + 0.01 * (i as f64));
        if i + 1 < n { tb.add(i, i + 1, -1.125); }
        if i + 11 < n { tb.add(i, i + 11, 0.25); }
    }
    let mat = tb.build();
    let x1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.11).sin()).collect();
    let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.17).cos()).collect();
    let _ = gpu_spmv_sym_csc(n, &mat.col_ptr, &mat.row_idx, &mat.values, &x1, GpuMode::Gpu);
    let c0 = gpu_telemetry_stats();
    let y_gpu = gpu_spmv_sym_csc(n, &mat.col_ptr, &mat.row_idx, &mat.values, &x2, GpuMode::Gpu);
    let c1 = gpu_telemetry_stats();
    let y_cpu = gpu_spmv_sym_csc(n, &mat.col_ptr, &mat.row_idx, &mat.values, &x2, GpuMode::Cpu);
    let spmv_err = y_gpu.iter().zip(&y_cpu).map(|(u, v)| (u - v).abs()).fold(0.0f64, f64::max);
    assert!(spmv_err < 1e-12, "Cached SpMV max_err={spmv_err:.3e} >= 1e-12");
    if info.available {
        assert_eq!(c1.spmv_index_uploads, c0.spmv_index_uploads, "Pattern index must not re-upload");
        assert!(c1.spmv_cache_hits > c0.spmv_cache_hits && c1.spmv_vals_skips > c0.spmv_vals_skips);
    }

    // #14a: Batched df64 N-1 LODF screening (32 outages x 256 monitored lines) <= 1e-11
    let (ne, kc) = (256usize, 32usize);
    let base_pf: Vec<f64> = (0..ne).map(|l| 0.4 * ((l as f64 * 0.13).sin())).collect();
    let inv_rate: Vec<f64> = (0..ne).map(|l| if l % 17 == 0 { 0.0 } else { 1.0 / (0.8 + 0.01 * (l % 10) as f64) }).collect();
    let out_pf: Vec<f64> = (0..kc).map(|k| 0.5 + 0.02 * (k as f64)).collect();
    let mut lodf = vec![0.0; kc * ne];
    for k in 0..kc { for l in 0..ne { lodf[k * ne + l] = 0.3 * (((k * 31 + l * 7) as f64) * 0.09).cos(); } }
    let n1_cpu = gpu_batch_n1_lodf(&base_pf, &lodf, &inv_rate, &out_pf, GpuMode::Cpu);
    let n1_gpu = gpu_batch_n1_lodf(&base_pf, &lodf, &inv_rate, &out_pf, GpuMode::Gpu);
    for k in 0..kc {
        assert_eq!(n1_cpu[k].1, n1_gpu[k].1, "N-1 worst line mismatch at k={k}");
        assert!((n1_cpu[k].0 - n1_gpu[k].0).abs() <= 1e-11, "N-1 ratio mismatch: {} vs {}", n1_cpu[k].0, n1_gpu[k].0);
    }

    // #14b: 24-period case118 branch flows (static BrStatic uploaded once) <= 1e-11
    let net118 = parse_matpower_file(pglib_path("pglib_opf_case118_ieee.m")).unwrap();
    let nb = net118.buses.len();
    let vms: Vec<Vec<f64>> = (0..24).map(|t| (0..nb).map(|i| 1.0 + 0.02 * (((i + t) as f64) * 0.1).sin()).collect()).collect();
    let vas: Vec<Vec<f64>> = (0..24).map(|t| (0..nb).map(|i| 0.05 * (((i + 2 * t) as f64) * 0.07).cos()).collect()).collect();
    let vm_r: Vec<&[f64]> = vms.iter().map(Vec::as_slice).collect();
    let va_r: Vec<&[f64]> = vas.iter().map(Vec::as_slice).collect();
    let fl_cpu = gpu_batch_branch_flows_series(&net118, &vm_r, &va_r, GpuMode::Cpu);
    let fl_gpu = gpu_batch_branch_flows_series(&net118, &vm_r, &va_r, GpuMode::Gpu);
    assert_eq!(fl_cpu.len(), 24 * net118.branches.len());
    let br_err = fl_cpu.iter().zip(&fl_gpu)
        .map(|(a, b)| (a.p_f - b.p_f).abs().max((a.q_f - b.q_f).abs()).max((a.p_t - b.p_t).abs()).max((a.q_t - b.q_t).abs()))
        .fold(0.0f64, f64::max);
    assert!(br_err <= 1e-11, "24-period case118 branch flow err={br_err:.3e} > 1e-11");

    // #14c: 4096-feeder T&D FBS batch (1 thread = 1 feeder, 16 B/feeder I/O) <= 1e-11
    let nf = 4096usize;
    let mut metas = Vec::with_capacity(nf);
    let mut nodes = Vec::with_capacity(nf * 4);
    let mut roots = Vec::with_capacity(nf);
    for f in 0..nf {
        metas.push(TdFeederMeta { node_start: (f * 4) as u32, node_len: 4, max_iters: 10, pad: 0 });
        let ang = -0.02 + 1e-5 * (f as f64);
        let vm = 1.01 - 1e-5 * ((f % 100) as f64);
        roots.push((vm * ang.cos(), vm * ang.sin()));
        for d in 0..4 {
            nodes.push((0.004 + 1e-4 * (d as f64), 0.006, 0.005 * (1.0 + 0.01 * (f % 11) as f64), 0.002));
        }
    }
    let td_cpu = gpu_batch_td_fbs(&metas, &nodes, &roots, GpuMode::Cpu);
    let td_gpu = gpu_batch_td_fbs(&metas, &nodes, &roots, GpuMode::Gpu);
    let td_err = td_cpu.iter().zip(&td_gpu).map(|(a, b)| (a.0 - b.0).abs().max((a.1 - b.1).abs())).fold(0.0f64, f64::max);
    assert!(td_err <= 1e-11, "4096-feeder T&D FBS err={td_err:.3e} > 1e-11");
    // Exercise td_fbs_gen16 (node_len = 12, 16 KB smem entry point)
    let m12: Vec<TdFeederMeta> = (0..128).map(|f| TdFeederMeta { node_start: (f * 12) as u32, node_len: 12, max_iters: 12, pad: 0 }).collect();
    let n12: Vec<(f64, f64, f64, f64)> = (0..128 * 12).map(|k| (0.002 + 1e-4 * ((k % 12) as f64), 0.004, 0.002, 0.001)).collect();
    let r12: Vec<(f64, f64)> = (0..128).map(|f| (1.01 - 1e-4 * (f as f64), -0.01)).collect();
    let e12 = gpu_batch_td_fbs(&m12, &n12, &r12, GpuMode::Cpu).iter().zip(gpu_batch_td_fbs(&m12, &n12, &r12, GpuMode::Gpu)).map(|(a, b)| (a.0 - b.0).abs().max((a.1 - b.1).abs())).fold(0.0f64, f64::max);
    assert!(e12 <= 1e-11, "td_fbs_gen16 (node_len=12) err={e12:.3e} > 1e-11");

    // WP-G: Native f32 conservative upper bound (0 false negatives!) / native f64 exact parity
    let (nb_p, ne_p, kc_p) = (64usize, 128usize, 24usize);
    let phi: Vec<f64> = (0..kc_p * nb_p).map(|i| 0.05 * ((i as f64) * 0.13).sin()).collect();
    let from_i: Vec<usize> = (0..ne_p).map(|e| e % nb_p).collect();
    let to_i: Vec<usize> = (0..ne_p).map(|e| (e * 7 + 3) % nb_p).collect();
    let w_f: Vec<f64> = (0..ne_p).map(|e| 10.0 + (e % 5) as f64).collect();
    let out_e: Vec<usize> = (0..kc_p).map(|k| k * 3).collect();
    let pf_p: Vec<f64> = (0..ne_p).map(|e| 0.3 * ((e as f64) * 0.19).cos()).collect();
    let ir_p: Vec<f64> = (0..ne_p).map(|e| if e % 13 == 0 { 0.0 } else { 1.0 / 0.9 }).collect();
    let sc_p: Vec<f64> = (0..kc_p).map(|k| 0.4 + 0.02 * (k as f64)).collect();
    let phi_cpu = gpu_batch_n1_lodf_phi(&pf_p, &w_f, &ir_p, &from_i, &to_i, nb_p, &phi, &sc_p, &out_e, GpuMode::Cpu);
    let phi_gpu = gpu_batch_n1_lodf_phi(&pf_p, &w_f, &ir_p, &from_i, &to_i, nb_p, &phi, &sc_p, &out_e, GpuMode::Gpu);
    for k in 0..kc_p {
        assert_eq!(phi_cpu[k].1, phi_gpu[k].1, "n1_lodf_phi worst line mismatch at k={k}");
        if info.available && !info.has_f64 {
            assert!(phi_gpu[k].0 >= phi_cpu[k].0, "false negative at k={k}: gpu={} < cpu={}", phi_gpu[k].0, phi_cpu[k].0);
            assert!(phi_gpu[k].0 - phi_cpu[k].0 <= 3e-5 * phi_cpu[k].0 + 3e-5, "over-bound at k={k}");
        } else {
            assert!((phi_cpu[k].0 - phi_gpu[k].0).abs() <= 1e-11, "n1_lodf_phi ratio mismatch at k={k}");
        }
    }
}
