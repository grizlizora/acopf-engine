use acopf_core::{verify_solution, AcOpfSolution, SolverConfig, VerificationConfig, VerificationReport};
use acopf_solver::solve_acopf;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use serde::Serialize;

#[derive(Serialize)]
struct PySolveOut<'a> {
    ok: bool,
    solution: &'a AcOpfSolution,
    verification: &'a VerificationReport,
}

#[pyfunction]
#[pyo3(signature = (path, config_json=None))]
fn solve_matpower_json(py: Python<'_>, path: &str, config_json: Option<&str>) -> PyResult<String> {
    let cfg: SolverConfig = match config_json {
        Some(s) if !s.trim().is_empty() => serde_json::from_str(s)
            .map_err(|e| PyRuntimeError::new_err(format!("invalid config: {e}")))?,
        _ => SolverConfig::default(),
    };
    let path_owned = path.to_string();
    // Release Python GIL during heavy Rust grid loading, AC-OPF solve, verification, and JSON serialization (`#35`)
    py.allow_threads(move || {
        let net = crate::load_grid_no_stdin(&path_owned)?;
        let sol = solve_acopf(&net, &cfg)?;
        let ver = verify_solution(&net, &sol, VerificationConfig::default());
        serde_json::to_string(&PySolveOut { ok: true, solution: &sol, verification: &ver }).map_err(|e| e.to_string())
    }).map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn verify_matpower_json(py: Python<'_>, path: &str, solution_json: &str) -> PyResult<String> {
    let (path_owned, sol_owned) = (path.to_string(), solution_json.to_string());
    py.allow_threads(move || {
        let net = crate::load_grid_no_stdin(&path_owned)?;
        let sol: AcOpfSolution = serde_json::from_str(&sol_owned).map_err(|e| e.to_string())?;
        let ver = verify_solution(&net, &sol, VerificationConfig::default());
        serde_json::to_string(&ver).map_err(|e| e.to_string())
    }).map_err(PyRuntimeError::new_err)
}

#[pymodule]
fn _acopf_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_matpower_json, m)?)?;
    m.add_function(wrap_pyfunction!(verify_matpower_json, m)?)?;
    Ok(())
}
