mod bench_cmd;
mod bench_gpu;
mod bench_gpu_cases;
#[cfg(test)] mod bench_gpu_tests;
mod prove_cmd; mod prove_util; mod series_cmd; mod sha256_lite; mod td_bench_gen;

use acopf_core::{
    load_grid, solution_to_csv, verify_solution, AcOpfSolution, GpuMode, SolverConfig,
    VerificationConfig,
};
use acopf_server::{serve_grpc, serve_http};
use acopf_solver::{certify_acopf_solution, solve_acopf};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "acopf", version, about = "Deterministic Rust CPU AC-OPF Solver with Kirchhoff Verification & Dual Certificates")]
struct Cli { #[command(subcommand)] cmd: Commands }

#[derive(Subcommand)]
enum Commands {
    /// Solve an AC-OPF grid (.m, .json, .raw, or `-` for stdin) and verify GS-1 Kirchhoff physics
    Solve {
        grid: String,
        #[arg(long)] no_warmstart: bool, #[arg(long)] no_td: bool, #[arg(long)] no_pdas: bool,
        #[arg(long)] certify: bool, #[arg(long)] no_flows: bool,
        #[arg(long, default_value = "auto")] gpu_mode: String,
        #[arg(long, default_value = "json")] format: String,
        #[arg(long)] out: Option<PathBuf>,
    },
    /// Independently verify a candidate solution JSON against a grid (.m, .json, .raw, or `-`)
    Verify { grid: String, solution: PathBuf },
    /// Compute Plugin P1+H1 rigorous Neumaier-Shcherbina dual certificate for a solution
    Certify { grid: String, solution: PathBuf },
    /// Solve a multi-period AC-OPF series with optional storage dispatch JSON
    Series { grids: Vec<String>, #[arg(long)] storage: Option<PathBuf>, #[arg(long)] undamped: bool },
    /// Run PGLib-OPF or 1M T&D benchmark suite and emit atomic JSON metrics
    Bench {
        #[arg(long, default_value = "pglib-fast")] suite: String,
        #[arg(long)] pglib_dir: Option<PathBuf>,
        #[arg(long, default_value = "auto")] gpu_mode: String,
    },
    /// Run GPU-vs-CPU parity and warm scaling benchmark suite with SHA-256 signed JSON report
    BenchGpu { #[arg(long)] out: Option<PathBuf>, #[arg(long, default_value_t = 5)] iters: usize },
    /// Run 14-case official PGLib-OPF external proof suite on CPU and emit SHA-256 signed JSON report
    ProveExternal {
        #[arg(long)] pglib_dir: Option<PathBuf>,
        #[arg(long, default_value = "benchmarks/external_proof_report.json")] out: PathBuf,
        #[arg(long, default_value_t = 1400)] certify_max_buses: usize,
        #[arg(long)] check_determinism: bool,
        #[arg(long)] dump_solutions_dir: Option<PathBuf>,
        #[arg(long)] max_cases: Option<usize>,
    },
    /// Screen N-1 line outages on a grid
    ScreenN1 { grid: String, #[arg(long, default_value_t = 5)] limit: usize, #[arg(long, default_value = "auto")] gpu_mode: String },
    /// Probe cross-vendor hardware GPU capabilities (Metal / Vulkan / DX12 / WebGPU)
    GpuInfo,
    /// Start headless REST/WS/SSE + optional binary gRPC server
    Serve { #[arg(long, default_value = "127.0.0.1:8080")] http: String, #[arg(long)] grpc: Option<String> },
}

fn parse_gpu_mode(s: &str) -> Result<GpuMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(GpuMode::Auto), "cpu" => Ok(GpuMode::Cpu), "gpu" => Ok(GpuMode::Gpu),
        other => Err(format!("invalid --gpu-mode '{other}' (expected auto|cpu|gpu)")),
    }
}

fn run_cli(cmd: Commands) -> Result<(), String> {
    match cmd {
        Commands::Solve { grid, no_warmstart, no_td, no_pdas, certify, no_flows, gpu_mode, format, out } => {
            let (net, mut cfg) = (load_grid(&grid)?, SolverConfig::default());
            if no_warmstart { cfg.enable_fas_warmstart = false; }
            if no_td { cfg.enable_td_envelope = false; }
            if no_pdas { cfg.enable_pdas_polish = false; }
            if certify { cfg.enable_p1_certificate = true; }
            if no_flows { cfg.include_branch_flows = Some(false); }
            cfg.gpu_mode = parse_gpu_mode(&gpu_mode)?;
            let sol = solve_acopf(&net, &cfg)?;
            let ver = verify_solution(&net, &sol, VerificationConfig::default());
            let body = match format.to_ascii_lowercase().as_str() {
                "csv" => { if !ver.feasible { eprintln!("acopf warning: GS-1 verification failed ({:?})", ver.failure_reasons); } solution_to_csv(&net, &sol) }
                "json" => serde_json::to_string_pretty(&serde_json::json!({ "ok": true, "case": net.name, "solution": sol, "verification": ver })).map_err(|e| e.to_string())?,
                other => return Err(format!("invalid --format '{other}' (expected json|csv)")),
            };
            if let Some(p) = out { fs::write(&p, &body).map_err(|e| e.to_string())?; }
            print!("{body}{}", if body.ends_with('\n') { "" } else { "\n" });
            Ok(())
        }
        Commands::Verify { grid, solution } => {
            let (net, raw) = (load_grid(&grid)?, fs::read_to_string(&solution).map_err(|e| e.to_string())?);
            let sol: AcOpfSolution = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            let ver = verify_solution(&net, &sol, VerificationConfig::default());
            println!("{}", serde_json::to_string_pretty(&ver).map_err(|e| e.to_string())?);
            if !ver.feasible { return Err("GS-1 physics verification FAILED".into()); }
            Ok(())
        }
        Commands::Certify { grid, solution } => {
            let (net, raw) = (load_grid(&grid)?, fs::read_to_string(&solution).map_err(|e| e.to_string())?);
            let sol: AcOpfSolution = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            let cert = certify_acopf_solution(&net, &sol);
            println!("{}", serde_json::to_string_pretty(&cert).map_err(|e| e.to_string())?);
            if !cert.valid_lower_bound { return Err("P1+H1 dual certificate invalid".into()); }
            Ok(())
        }
        Commands::Series { grids, storage, undamped } => { println!("{}", series_cmd::run_series_cmd(&grids, storage.as_deref(), !undamped, &SolverConfig::default())?); Ok(()) }
        Commands::Bench { suite, pglib_dir, gpu_mode } => {
            let (dir, mut cfg) = (prove_util::resolve_pglib_dir(pglib_dir.as_deref())?, SolverConfig::default());
            cfg.gpu_mode = parse_gpu_mode(&gpu_mode)?;
            println!("{}", serde_json::to_string_pretty(&bench_cmd::run_bench_suite(&dir, &suite, &cfg)?).map_err(|e| e.to_string())?);
            Ok(())
        }
        Commands::BenchGpu { out, iters } => bench_gpu::run_bench_gpu_cmd(out.as_deref(), iters),
        Commands::ProveExternal { pglib_dir, out, certify_max_buses, check_determinism, dump_solutions_dir, max_cases } => {
            prove_cmd::run_prove_external(pglib_dir.as_deref(), &out, certify_max_buses, check_determinism, dump_solutions_dir.as_deref(), max_cases).map(|_| ())
        }
        Commands::ScreenN1 { grid, limit, gpu_mode } => {
            let mut cfg = SolverConfig::default(); cfg.gpu_mode = parse_gpu_mode(&gpu_mode)?;
            println!("{}", serde_json::to_string_pretty(&bench_cmd::screen_n1_contingencies(std::path::Path::new(&grid), limit, &cfg)?).map_err(|e| e.to_string())?);
            Ok(())
        }
        Commands::GpuInfo => { println!("{}", serde_json::to_string_pretty(&acopf_gpu::calibrated_gpu_info()).map_err(|e| e.to_string())?); Ok(()) }
        Commands::Serve { http, grpc } => {
            let rt = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
            rt.block_on(async move { if let Some(g) = grpc { tokio::try_join!(serve_http(&http), serve_grpc(&g)).map(|_| ()) } else { serve_http(&http).await } })
        }
    }
}

fn main() { if let Err(e) = run_cli(Cli::parse().cmd) { eprintln!("acopf error: {e}"); std::process::exit(1); } }
