use crate::{cstr_to_str, ffi_guard, load_grid_no_stdin, parse_cfg, to_c_json};
use acopf_core::{AcOpfSolution, DualCertificate, GridNetwork, StorageUnit};
use acopf_solver::{
    certify_acopf_solution, screen_n1_three_tier, solve_acopf_series,
    solve_acopf_series_with_storage,
};
use serde::{Deserialize, Serialize};
use std::os::raw::c_char;

#[derive(Deserialize)]
struct SeriesRequest { paths: Vec<String>, storages: Option<Vec<StorageUnit>>, damped_kolafa: Option<bool> }
#[derive(Serialize)] struct ErrOut<'a> { ok: bool, error: &'a str }
#[derive(Serialize)] struct GpuOut { ok: bool, gpu: acopf_gpu::AcopfGpuInfo }
#[derive(Serialize)] struct CertOut<'a> { ok: bool, certificate: &'a DualCertificate }
#[derive(Serialize)]
struct N1ItemOut {
    branch_idx: usize, from_id: u32, to_id: u32, is_bridge: bool, leverage_score: f64,
    predicted_max_loading: f64, n_islands_post: usize, feasible: bool, cost: f64,
    voll_cost: f64, max_pq_mismatch: f64, wall_time_ms: f64,
}
#[derive(Serialize)] struct N1Out<'a> { ok: bool, case: &'a str, results: Vec<N1ItemOut> }
#[derive(Serialize)] struct SeriesOut<'a> { ok: bool, solutions: &'a [AcOpfSolution] }
#[derive(Serialize)]
struct StorageSeriesOut<'a> {
    ok: bool, converged: bool, outer_iters: usize, max_soc_violation: f64,
    p_dispatch: &'a [Vec<f64>], soc: &'a [Vec<f64>], solutions: &'a [AcOpfSolution],
}

/// C ABI: Honest cross-vendor GPU capability probe (zero-DOM typed `Serialize`, `#34`).
#[no_mangle]
pub extern "C" fn acopf_gpu_capabilities() -> *mut c_char {
    ffi_guard(|| to_c_json(&GpuOut { ok: true, gpu: acopf_gpu::calibrated_gpu_info() }))
}

/// C ABI: Compute Plugin P1+H1 rigorous dual certificate for a candidate solution JSON.
#[no_mangle]
pub extern "C" fn acopf_certify_file(path_utf8: *const c_char, solution_json: *const c_char) -> *mut c_char {
    ffi_guard(|| {
        let res = (|| -> Result<DualCertificate, String> {
            let net = load_grid_no_stdin(cstr_to_str(path_utf8)?)?;
            let sol: AcOpfSolution = serde_json::from_str(cstr_to_str(solution_json)?)
                .map_err(|e| format!("invalid AcOpfSolution JSON: {e}"))?;
            Ok(certify_acopf_solution(&net, &sol))
        })();
        match res {
            Ok(cert) => to_c_json(&CertOut { ok: true, certificate: &cert }),
            Err(e) => to_c_json(&ErrOut { ok: false, error: &e }),
        }
    })
}

/// C ABI: 3-tier O(N+E) N-1 contingency screening on any supported grid file (.m/.json/.raw).
#[no_mangle]
pub extern "C" fn acopf_screen_n1_file(path_utf8: *const c_char, limit: usize, config_json: *const c_char) -> *mut c_char {
    ffi_guard(|| {
        let res = (|| -> Result<(String, Vec<N1ItemOut>), String> {
            let net = load_grid_no_stdin(cstr_to_str(path_utf8)?)?;
            let cfg = parse_cfg(config_json)?;
            let items = screen_n1_three_tier(&net, limit.max(1), &cfg, 10_000.0)?;
            let rows = items.into_iter().map(|it| N1ItemOut {
                branch_idx: it.branch_idx, from_id: it.from_id, to_id: it.to_id, is_bridge: it.is_bridge,
                leverage_score: it.leverage_score, predicted_max_loading: it.predicted_max_loading,
                n_islands_post: it.n_islands_post, feasible: it.feasible, cost: it.cost, voll_cost: it.voll_cost,
                max_pq_mismatch: it.max_pq_mismatch, wall_time_ms: it.wall_time_ms,
            }).collect();
            Ok((net.name, rows))
        })();
        match res {
            Ok((case, results)) => to_c_json(&N1Out { ok: true, case: &case, results }),
            Err(e) => to_c_json(&ErrOut { ok: false, error: &e }),
        }
    })
}

/// C ABI: Solve multi-period AC-OPF series with optional coupled storage units.
#[no_mangle]
pub extern "C" fn acopf_solve_series_json(request_json: *const c_char, config_json: *const c_char) -> *mut c_char {
    ffi_guard(|| {
        let parsed = (|| -> Result<(SeriesRequest, acopf_core::SolverConfig, Vec<GridNetwork>), String> {
            let req: SeriesRequest = serde_json::from_str(cstr_to_str(request_json)?)
                .map_err(|e| format!("invalid series request JSON: {e}"))?;
            let cfg = parse_cfg(config_json)?;
            let grids: Vec<GridNetwork> = req.paths.iter().map(|p| load_grid_no_stdin(p)).collect::<Result<_, _>>()?;
            Ok((req, cfg, grids))
        })();
        let (req, cfg, grids) = match parsed { Ok(v) => v, Err(e) => return to_c_json(&ErrOut { ok: false, error: &e }) };
        let damped = req.damped_kolafa.unwrap_or(true);
        if let Some(st) = req.storages.filter(|s| !s.is_empty()) {
            match solve_acopf_series_with_storage(&grids, &st, &cfg, damped) {
                Ok(tr) => to_c_json(&StorageSeriesOut { ok: true, converged: tr.converged, outer_iters: tr.outer_iters, max_soc_violation: tr.max_soc_violation, p_dispatch: &tr.p_dispatch, soc: &tr.soc, solutions: &tr.solutions }),
                Err(e) => to_c_json(&ErrOut { ok: false, error: &e }),
            }
        } else {
            match solve_acopf_series(&grids, &cfg, damped) {
                Ok(sols) => to_c_json(&SeriesOut { ok: true, solutions: &sols }),
                Err(e) => to_c_json(&ErrOut { ok: false, error: &e }),
            }
        }
    })
}
