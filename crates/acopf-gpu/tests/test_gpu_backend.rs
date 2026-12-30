use acopf_core::{parse_matpower_file, verify_solution, GpuMode, SolverConfig, VerificationConfig};
use acopf_gpu::{
    df64_to_f64, f64_to_df64, gpu_batch_branch_flows, gpu_dot_df64, gpu_spmv_sym_csc,
    probe_gpu_info, GpuBackendContext,
};
use acopf_linalg::TripletBuilder;
use acopf_solver::solve_acopf;
use std::ffi::CStr;
use std::path::PathBuf;

fn pglib_case14() -> PathBuf {
    acopf_core::pglib_case_path("pglib_opf_case14_ieee.m")
}

#[test]
fn gpu_probe_df64_kernels_branch_flows_solve_and_ffi_capabilities() {
    let info = probe_gpu_info();
    assert!(!info.vendor.is_empty() && !info.backend.is_empty());

    // FFI acopf_gpu_capabilities() JSON matches probe_gpu_info()
    let raw_ptr = acopf::acopf_gpu_capabilities();
    assert!(!raw_ptr.is_null());
    let json_str = unsafe { CStr::from_ptr(raw_ptr).to_str().unwrap().to_string() };
    acopf::acopf_free_string(raw_ptr);
    let ffi_val: serde_json::Value = serde_json::from_str(&json_str).unwrap();
    assert_eq!(ffi_val["ok"], true);
    assert_eq!(ffi_val["gpu"]["available"], info.available);
    assert_eq!(ffi_val["gpu"]["backend"], info.backend);
    assert!(ffi_val["gpu"]["calibration"]["thresh_dot"].is_number());
    assert!(ffi_val["gpu"]["calibration"]["thresh_n1_lodf"].is_number());
    assert!(ffi_val["gpu"]["calibration"]["thresh_td_fbs"].is_number());

    // Exact df64 encode/decode roundtrip precision
    let val = std::f64::consts::PI * 1e3;
    assert!((df64_to_f64(f64_to_df64(val)) - val).abs() < 1e-11);

    // Guard nnz == 0 in GPU SpMV
    let y_empty = gpu_spmv_sym_csc(4, &[0, 0, 0, 0, 0], &[], &[], &[1.0, 2.0, 3.0, 4.0], GpuMode::Gpu);
    assert_eq!(y_empty, vec![0.0; 4]);

    // Symmetric 256x256 matrix SpMV: GPU df64 vs CPU f64 < 1e-11
    let n = 256usize;
    let mut tb = TripletBuilder::new(n);
    for i in 0..n {
        tb.add(i, i, 4.0 + 0.01 * (i as f64));
        if i + 1 < n { tb.add(i, i + 1, -1.25); }
        if i + 7 < n { tb.add(i, i + 7, 0.375); }
    }
    let mat = tb.build();
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() + 0.5).collect();
    let y_cpu = gpu_spmv_sym_csc(mat.n, &mat.col_ptr, &mat.row_idx, &mat.values, &x, GpuMode::Cpu);
    let y_gpu = gpu_spmv_sym_csc(mat.n, &mat.col_ptr, &mat.row_idx, &mat.values, &x, GpuMode::Gpu);
    let y_auto = gpu_spmv_sym_csc(mat.n, &mat.col_ptr, &mat.row_idx, &mat.values, &x, GpuMode::Auto);
    let max_err_gpu = y_cpu.iter().zip(&y_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let max_err_auto = y_cpu.iter().zip(&y_auto).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    assert!(max_err_gpu < 1e-11, "GPU df64 SpMV mismatch: {max_err_gpu:.3e}");
    assert!(max_err_auto < 1e-11, "Auto SpMV mismatch: {max_err_auto:.3e}");

    // Multi-workgroup (1024 = 4 x 256) shared-memory reduced df64 dot product < 1e-11
    let a1k: Vec<f64> = (0..1024).map(|i| ((i as f64) * 0.07).sin() - 0.15).collect();
    let b1k: Vec<f64> = (0..1024).map(|i| ((i as f64) * 0.19).cos() + 0.25).collect();
    let d_cpu = gpu_dot_df64(&a1k, &b1k, GpuMode::Cpu);
    let d_gpu = gpu_dot_df64(&a1k, &b1k, GpuMode::Gpu);
    assert!((d_cpu - d_gpu).abs() / d_cpu.abs().max(1.0) < 1e-11, "GPU WG dot mismatch: {d_cpu} vs {d_gpu}");

    // Real WGSL_BRANCH_FLOWS compute shader matches CPU branch_flows to < 1e-11 (including tap & shift!)
    let mut net = parse_matpower_file(pglib_case14()).unwrap();
    net.branches[0].shift_rad = 11.5_f64.to_radians();
    let vm: Vec<f64> = (0..net.buses.len()).map(|i| 1.02 - 0.004 * (i as f64)).collect();
    let va: Vec<f64> = (0..net.buses.len()).map(|i| -0.04 * (i as f64)).collect();
    let fl_gpu = gpu_batch_branch_flows(&net, &vm, &va, GpuMode::Gpu);
    let fl_cpu = gpu_batch_branch_flows(&net, &vm, &va, GpuMode::Cpu);
    let max_br_err = fl_gpu.iter().zip(&fl_cpu)
        .map(|(a, b)| (a.p_f - b.p_f).abs().max((a.q_f - b.q_f).abs()).max((a.p_t - b.p_t).abs()).max((a.q_t - b.q_t).abs()))
        .fold(0.0f64, f64::max);
    assert!(max_br_err < 1e-11, "WGSL_BRANCH_FLOWS df64 mismatch: {max_br_err:.3e}");

    // End-to-end solve_acopf with GpuMode::Cpu, Auto, and Gpu: GS-1 feasible & identical cost < 1e-8
    let net14 = parse_matpower_file(pglib_case14()).unwrap();
    let vcfg = VerificationConfig::default();
    let mut cfg_cpu = SolverConfig::default(); cfg_cpu.gpu_mode = GpuMode::Cpu;
    let mut cfg_auto = SolverConfig::default(); cfg_auto.gpu_mode = GpuMode::Auto;
    let mut cfg_gpu = SolverConfig::default(); cfg_gpu.gpu_mode = GpuMode::Gpu;
    let (s_cpu, s_auto, s_gpu) = (
        solve_acopf(&net14, &cfg_cpu).unwrap(),
        solve_acopf(&net14, &cfg_auto).unwrap(),
        solve_acopf(&net14, &cfg_gpu).unwrap(),
    );
    let (v_cpu, v_auto, v_gpu) = (
        verify_solution(&net14, &s_cpu, vcfg),
        verify_solution(&net14, &s_auto, vcfg),
        verify_solution(&net14, &s_gpu, vcfg),
    );
    assert!(v_cpu.feasible && v_auto.feasible && v_gpu.feasible);
    assert!((v_cpu.total_cost - v_auto.total_cost).abs() < 1e-8);
    assert!((v_cpu.total_cost - v_gpu.total_cost).abs() < 1e-8);
    let ctx = GpuBackendContext::global();
    eprintln!("[gpu] vendor={} backend={} has_f64={} unified={} max_br_err={max_br_err:.2e} cost={:.4}",
        ctx.info.vendor, ctx.info.backend, ctx.info.has_f64, ctx.info.is_unified_mem, v_gpu.total_cost);
}
