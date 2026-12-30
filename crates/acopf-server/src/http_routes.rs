use crate::grpc_bridge::validate_input_path;
use acopf_core::{
    from_json_str, load_grid, load_grid_str, solution_to_csv, verify_solution, AcOpfSolution,
    DualCertificate, GridNetwork, SolverConfig, StorageUnit, VerificationConfig, VerificationReport,
};
use acopf_solver::{
    certify_acopf_solution, screen_n1_three_tier, solve_acopf, solve_acopf_series,
    solve_acopf_series_with_storage,
};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

#[derive(Deserialize)]
struct SolveReq<'a> {
    path: Option<String>,
    matpower: Option<String>,
    psse_raw: Option<String>,
    #[serde(borrow)]
    network_json: Option<&'a RawValue>,
    config: Option<SolverConfig>,
}
#[derive(Deserialize)]
struct VerifyOrCertifyReq { path: String, solution: AcOpfSolution }
#[derive(Deserialize)]
struct N1Req { path: String, limit: Option<usize>, config: Option<SolverConfig> }
#[derive(Deserialize)]
struct SeriesReq {
    paths: Vec<String>, storages: Option<Vec<StorageUnit>>,
    damped_kolafa: Option<bool>, config: Option<SolverConfig>,
}

#[derive(Serialize)] struct ErrResp<'a> { ok: bool, error: &'a str }
#[derive(Serialize)] struct SimpleErr<'a> { error: &'a str }
#[derive(Serialize)] struct SolveResp<'a> { ok: bool, solution: &'a AcOpfSolution, verification: &'a VerificationReport }
#[derive(Serialize)] struct VerifyResp<'a> { ok: bool, verification: &'a VerificationReport }
#[derive(Serialize)] struct CertResp<'a> { ok: bool, certificate: &'a DualCertificate }
#[derive(Serialize)]
struct N1ItemOut {
    branch_idx: usize, from_id: u32, to_id: u32, is_bridge: bool, leverage_score: f64,
    predicted_max_loading: f64, n_islands_post: usize, feasible: bool, cost: f64,
    voll_cost: f64, max_pq_mismatch: f64, wall_time_ms: f64,
}
#[derive(Serialize)] struct N1Resp { ok: bool, results: Vec<N1ItemOut> }
#[derive(Serialize)] struct SeriesResp<'a> { ok: bool, solutions: &'a [AcOpfSolution] }
#[derive(Serialize)]
struct StorageSeriesResp<'a> {
    ok: bool, converged: bool, outer_iters: usize, max_soc_violation: f64,
    p_dispatch: &'a [Vec<f64>], soc: &'a [Vec<f64>], solutions: &'a [AcOpfSolution],
}

fn json_ok<T: Serialize>(val: &T) -> (&'static str, &'static str, String) { ("200 OK", "application/json", serde_json::to_string(val).unwrap_or_else(|e| serde_json::json!({ "ok": false, "error": e.to_string() }).to_string())) }
fn json_err(status: &'static str, msg: &str) -> (&'static str, &'static str, String) { (status, "application/json", serde_json::to_string(&ErrResp { ok: false, error: msg }).unwrap_or_default()) }
fn bad_req(msg: &str) -> (&'static str, &'static str, String) { ("400 Bad Request", "application/json", serde_json::to_string(&SimpleErr { error: msg }).unwrap_or_default()) }
fn load_grid_no_stdin(path: &str) -> Result<GridNetwork, String> { let p = validate_input_path(path)?; load_grid(p.to_str().ok_or_else(|| "non-UTF-8 input path".to_string())?) }
fn load_from_req(req: &SolveReq<'_>) -> Result<GridNetwork, String> {
    if let Some(p) = &req.path { load_grid_no_stdin(p) }
    else if let Some(m) = &req.matpower { load_grid_str(m, Some("matpower")) }
    else if let Some(r) = &req.psse_raw { load_grid_str(r, Some("raw")) }
    else if let Some(raw) = req.network_json { from_json_str(raw.get()) }
    else { Err("provide `path`, `matpower`, `psse_raw`, or `network_json`".into()) }
}

/// Zero-roundtrip `RawValue` + zero-DOM typed `Serialize` + CSV status headers (`#33`, `#34`).
pub fn route_solve(body: &str, sse: bool, accept_csv: bool) -> (&'static str, &'static str, String) { let (s, ct, _, b) = route_solve_meta(body, sse, accept_csv); (s, ct, b) }
pub fn route_solve_meta(body: &str, sse: bool, accept_csv: bool) -> (&'static str, &'static str, String, String) {
    let w = |(s, ct, b): (&'static str, &'static str, String)| (s, ct, String::new(), b);
    let req: SolveReq<'_> = match serde_json::from_str(body) { Ok(r) => r, Err(e) => return w(bad_req(&e.to_string())) };
    let cfg = req.config.clone().unwrap_or_default();
    let net = match load_from_req(&req) { Ok(n) => n, Err(e) => return w(json_err("422 Unprocessable Entity", &e)) };
    let sol = match solve_acopf(&net, &cfg) { Ok(s) => s, Err(e) => return w(json_err("422 Unprocessable Entity", &e)) };
    let ver = verify_solution(&net, &sol, VerificationConfig::default());
    if accept_csv { return ("200 OK", "text/csv; charset=utf-8", format!("X-Acopf-Status: {:?}\r\nX-Acopf-Feasible: {}\r\n", sol.metrics.status, ver.feasible), solution_to_csv(&net, &sol)); }
    let payload = serde_json::to_string(&SolveResp { ok: true, solution: &sol, verification: &ver }).unwrap_or_default();
    if sse { ("200 OK", "text/event-stream", String::new(), format!("event: solution\ndata: {payload}\n\n")) }
    else { ("200 OK", "application/json", String::new(), payload) }
}

pub fn route_verify(body: &str) -> (&'static str, &'static str, String) {
    let req: VerifyOrCertifyReq = match serde_json::from_str(body) { Ok(r) => r, Err(e) => return bad_req(&e.to_string()) };
    match load_grid_no_stdin(&req.path) {
        Ok(net) => json_ok(&VerifyResp { ok: true, verification: &verify_solution(&net, &req.solution, VerificationConfig::default()) }),
        Err(e) => json_err("422 Unprocessable Entity", &e),
    }
}

pub fn route_certify(body: &str) -> (&'static str, &'static str, String) {
    let req: VerifyOrCertifyReq = match serde_json::from_str(body) { Ok(r) => r, Err(e) => return bad_req(&e.to_string()) };
    match load_grid_no_stdin(&req.path) {
        Ok(net) => json_ok(&CertResp { ok: true, certificate: &certify_acopf_solution(&net, &req.solution) }),
        Err(e) => json_err("422 Unprocessable Entity", &e),
    }
}

pub fn route_n1(body: &str) -> (&'static str, &'static str, String) {
    let req: N1Req = match serde_json::from_str(body) { Ok(r) => r, Err(e) => return bad_req(&e.to_string()) };
    let cfg = req.config.unwrap_or_default();
    match load_grid_no_stdin(&req.path).and_then(|net| screen_n1_three_tier(&net, req.limit.unwrap_or(5).max(1), &cfg, 10_000.0)) {
        Ok(items) => {
            let results = items.into_iter().map(|it| N1ItemOut {
                branch_idx: it.branch_idx, from_id: it.from_id, to_id: it.to_id, is_bridge: it.is_bridge,
                leverage_score: it.leverage_score, predicted_max_loading: it.predicted_max_loading,
                n_islands_post: it.n_islands_post, feasible: it.feasible, cost: it.cost, voll_cost: it.voll_cost,
                max_pq_mismatch: it.max_pq_mismatch, wall_time_ms: it.wall_time_ms,
            }).collect();
            json_ok(&N1Resp { ok: true, results })
        }
        Err(e) => json_err("422 Unprocessable Entity", &e),
    }
}

pub fn route_series(body: &str) -> (&'static str, &'static str, String) {
    let req: SeriesReq = match serde_json::from_str(body) { Ok(r) => r, Err(e) => return bad_req(&e.to_string()) };
    let (cfg, damped) = (req.config.unwrap_or_default(), req.damped_kolafa.unwrap_or(true));
    let gs = match req.paths.iter().map(|p| load_grid_no_stdin(p)).collect::<Result<Vec<_>, _>>() {
        Ok(g) => g, Err(e) => return json_err("422 Unprocessable Entity", &e),
    };
    if let Some(st) = req.storages.filter(|s| !s.is_empty()) {
        for u in &st { if let Err(e) = u.validate() { return json_err("422 Unprocessable Entity", &e); } }
        match solve_acopf_series_with_storage(&gs, &st, &cfg, damped) {
            Ok(tr) => json_ok(&StorageSeriesResp { ok: true, converged: tr.converged, outer_iters: tr.outer_iters, max_soc_violation: tr.max_soc_violation, p_dispatch: &tr.p_dispatch, soc: &tr.soc, solutions: &tr.solutions }),
            Err(e) => json_err("422 Unprocessable Entity", &e),
        }
    } else {
        match solve_acopf_series(&gs, &cfg, damped) {
            Ok(sols) => json_ok(&SeriesResp { ok: true, solutions: &sols }),
            Err(e) => json_err("422 Unprocessable Entity", &e),
        }
    }
}
