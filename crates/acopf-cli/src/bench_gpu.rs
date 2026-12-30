use crate::bench_gpu_cases::{
    make_branch_net, make_dot_vecs, make_n1_phi, make_sym_csc, make_td_fbs, make_vm_va,
    run_parity_checks, time_ms, ParityRow, TimingStats,
};
use crate::prove_util::git_sha_short;
use crate::sha256_lite::sha256_hex;
use acopf_core::{BranchFlow, GpuMode};
use acopf_gpu::{
    gpu_batch_branch_flows_series_into, gpu_batch_n1_lodf_phi, gpu_batch_td_fbs_keyed, gpu_dot_df64,
    gpu_precision_env, gpu_spmv_sym_csc_hashed_into, gpu_telemetry_stats, GpuBackendContext,
    GpuCalibration,
};
use serde::Serialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct AdapterMeta {
    pub available: bool, pub name: String, pub vendor: String, pub backend: String,
    pub has_f64: bool, pub is_unified_mem: bool, pub max_buffer_mb: u64, pub precision_env: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SweepRow {
    pub kernel: String, pub label: String, pub work_items: usize,
    pub cpu: TimingStats, pub gpu: TimingStats, pub speedup: f64, pub pool_allocs_delta: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryHygiene {
    pub pool_allocs_delta: usize, pub spmv_cache_hits: usize, pub spmv_vals_skips: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuBenchReport {
    pub engine: String, pub git_sha: String, pub zero_posthoc_offset: bool, pub iters: usize,
    pub cold_init_ms: f64, pub adapter: AdapterMeta, pub all_parity_passed: bool,
    pub parity: Vec<ParityRow>, pub sweep: Vec<SweepRow>, pub memory_hygiene: MemoryHygiene,
    pub calibration: GpuCalibration, pub report_sha256: String,
}

fn measure_pair(
    kernel: &str, label: String, work_items: usize, iters: usize,
    mut cpu_fn: impl FnMut(), mut gpu_fn: impl FnMut(),
) -> SweepRow {
    cpu_fn(); gpu_fn();
    let t0 = gpu_telemetry_stats();
    let (cpu, gpu) = (time_ms(iters, &mut cpu_fn), time_ms(iters, &mut gpu_fn));
    let t1 = gpu_telemetry_stats();
    SweepRow {
        kernel: kernel.into(), label, work_items, speedup: cpu.median_ms / gpu.median_ms.max(1e-9),
        cpu, gpu, pool_allocs_delta: t1.pool_allocs.saturating_sub(t0.pool_allocs),
    }
}

pub fn run_bench_gpu_report(iters: usize, compact: bool) -> Result<GpuBenchReport, String> {
    let (iters, ctx) = (iters.max(1), GpuBackendContext::global());
    let info = &ctx.info;
    let adapter = AdapterMeta {
        available: info.available, name: info.device_name.clone(), vendor: info.vendor.clone(),
        backend: info.backend.clone(), has_f64: info.has_f64, is_unified_mem: info.is_unified_mem,
        max_buffer_mb: info.max_buffer_mb, precision_env: gpu_precision_env().into(),
    };
    let parity = run_parity_checks(info.has_f64);
    let all_parity_passed = parity.iter().all(|p| p.passed);
    let mut sweep = Vec::new();

    for &n in if compact { &[4_096usize][..] } else { &[65_536, 524_288, 4_194_304] } {
        let (a, b) = make_dot_vecs(n);
        sweep.push(measure_pair("dot", format!("n={n}"), n, iters,
            || { std::hint::black_box(gpu_dot_df64(&a, &b, GpuMode::Cpu)); },
            || { std::hint::black_box(gpu_dot_df64(&a, &b, GpuMode::Gpu)); }));
    }
    for &nnz_t in if compact { &[4_096usize][..] } else { &[16_384, 262_144, 1_500_000] } {
        let (n, cp, ri, vs, x, ph, vh) = make_sym_csc(nnz_t);
        let (mut yc, mut yg, nnz) = (vec![0.0; n], vec![0.0; n], vs.len());
        sweep.push(measure_pair("spmv_sym_csc", format!("nnz={nnz}"), nnz, iters,
            || { gpu_spmv_sym_csc_hashed_into(n, &cp, &ri, &vs, &x, Some(ph), Some(vh), &mut yc, GpuMode::Cpu); std::hint::black_box(yc[0]); },
            || { gpu_spmv_sym_csc_hashed_into(n, &cp, &ri, &vs, &x, Some(ph), Some(vh), &mut yg, GpuMode::Gpu); std::hint::black_box(yg[0]); }));
    }
    for &(ne, nt) in if compact { &[(186usize, 4usize)][..] } else { &[(186, 24), (3_206, 24), (12_706, 24)] } {
        let (net, nb) = make_branch_net(ne);
        let (vms, vas) = make_vm_va(nb, nt);
        let (vr, va): (Vec<&[f64]>, Vec<&[f64]>) = (vms.iter().map(Vec::as_slice).collect(), vas.iter().map(Vec::as_slice).collect());
        let (mut out_c, mut out_g) = (vec![BranchFlow { p_f: 0.0, q_f: 0.0, p_t: 0.0, q_t: 0.0 }; ne * nt], vec![BranchFlow { p_f: 0.0, q_f: 0.0, p_t: 0.0, q_t: 0.0 }; ne * nt]);
        sweep.push(measure_pair("branch_batch", format!("{ne}x{nt}"), ne * nt, iters,
            || { gpu_batch_branch_flows_series_into(&net, &vr, &va, &mut out_c, GpuMode::Cpu); std::hint::black_box(out_c[0].p_f); },
            || { gpu_batch_branch_flows_series_into(&net, &vr, &va, &mut out_g, GpuMode::Gpu); std::hint::black_box(out_g[0].p_f); }));
    }
    for &(kc, ne) in if compact { &[(16usize, 256usize)][..] } else { &[(64, 4_096), (256, 8_192), (512, 16_384)] } {
        let (nb, bp, wf, ir, fr, to, phi, sc, oe) = make_n1_phi(kc, ne);
        sweep.push(measure_pair("n1_lodf_phi", format!("{kc}x{ne}"), kc * ne, iters,
            || { std::hint::black_box(gpu_batch_n1_lodf_phi(&bp, &wf, &ir, &fr, &to, nb, &phi, &sc, &oe, GpuMode::Cpu).len()); },
            || { std::hint::black_box(gpu_batch_n1_lodf_phi(&bp, &wf, &ir, &fr, &to, nb, &phi, &sc, &oe, GpuMode::Gpu).len()); }));
    }
    for &nf in if compact { &[256usize][..] } else { &[3_072, 24_576, 249_549] } {
        let (metas, nodes, roots) = make_td_fbs(nf);
        let key = Some((nf as u64) ^ 0x7D_FB50_0000);
        sweep.push(measure_pair("td_fbs", format!("{nf}_feeders"), nf * 4 * 8, iters,
            || { std::hint::black_box(gpu_batch_td_fbs_keyed(&metas, &nodes, &roots, key, GpuMode::Cpu).len()); },
            || { std::hint::black_box(gpu_batch_td_fbs_keyed(&metas, &nodes, &roots, key, GpuMode::Gpu).len()); }));
    }

    let t_end = gpu_telemetry_stats();
    let memory_hygiene = MemoryHygiene {
        pool_allocs_delta: sweep.iter().map(|r| r.pool_allocs_delta).sum(),
        spmv_cache_hits: t_end.spmv_cache_hits, spmv_vals_skips: t_end.spmv_vals_skips,
    };
    let calibration = if compact { GpuCalibration::default() } else { ctx.full_calibration() };
    let mut rep = GpuBenchReport {
        engine: "acopf-engine".into(), git_sha: git_sha_short(), zero_posthoc_offset: true, iters,
        cold_init_ms: ctx.cold_init_ms, adapter, all_parity_passed, parity, sweep, memory_hygiene,
        calibration, report_sha256: String::new(),
    };
    rep.report_sha256 = sha256_hex(serde_json::to_string(&rep).map_err(|e| e.to_string())?.as_bytes());
    Ok(rep)
}

pub fn run_bench_gpu_cmd(out: Option<&Path>, iters: usize) -> Result<(), String> {
    let rep = run_bench_gpu_report(iters, false)?;
    let pretty = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
    if let Some(p) = out {
        if let Some(parent) = p.parent() { if !parent.as_os_str().is_empty() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; } }
        fs::write(p, &pretty).map_err(|e| e.to_string())?;
        println!("[bench-gpu] adapter={} ({}/{}) has_f64={} cold_init={:.2} ms parity={} alloc_delta={} sha256={}",
            rep.adapter.name, rep.adapter.vendor, rep.adapter.backend, rep.adapter.has_f64,
            rep.cold_init_ms, rep.all_parity_passed, rep.memory_hygiene.pool_allocs_delta, &rep.report_sha256[..12]);
    } else { println!("{pretty}"); }
    if !rep.all_parity_passed { return Err("GPU-vs-CPU parity check FAILED".into()); }
    Ok(())
}
