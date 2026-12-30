pub mod extra_abi;
pub use extra_abi::*;
#[cfg(feature = "python")]
pub mod py_bindings;

use acopf_core::{
    load_grid, load_grid_str, verify_solution, AcOpfSolution, GridNetwork, SolverConfig,
    VerificationConfig,
};
use acopf_solver::solve_acopf;
use serde::Serialize;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;

#[derive(Serialize)]
struct SolvePayload {
    ok: bool,
    error: Option<String>,
    solution: Option<AcOpfSolution>,
    verification: Option<acopf_core::VerificationReport>,
}

/// Zero-copy `to_writer` + `CString::from_vec_with_nul` (`#35`).
pub(crate) fn to_c_json<T: Serialize>(val: &T) -> *mut c_char {
    let mut buf = Vec::with_capacity(256);
    if let Err(e) = serde_json::to_writer(&mut buf, val) {
        buf.clear();
        let fallback = serde_json::json!({ "ok": false, "error": e.to_string() }).to_string();
        buf.extend_from_slice(fallback.as_bytes());
    }
    for b in &mut buf { if *b == 0 { *b = b' '; } }
    buf.push(0);
    CString::from_vec_with_nul(buf).map(CString::into_raw).unwrap_or(std::ptr::null_mut())
}

pub(crate) fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err("null C string pointer".into());
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|e| format!("invalid UTF-8: {e}"))
}

pub(crate) fn parse_cfg(cfg_ptr: *const c_char) -> Result<SolverConfig, String> {
    if cfg_ptr.is_null() {
        return Ok(SolverConfig::default());
    }
    let s = cstr_to_str(cfg_ptr)?;
    if s.trim().is_empty() {
        return Ok(SolverConfig::default());
    }
    serde_json::from_str(s).map_err(|e| format!("invalid SolverConfig JSON: {e}"))
}

fn solve_and_wrap(net: &GridNetwork, cfg: &SolverConfig) -> SolvePayload {
    match solve_acopf(net, cfg) {
        Ok(sol) => {
            let ver = verify_solution(net, &sol, VerificationConfig::default());
            SolvePayload { ok: true, error: None, solution: Some(sol), verification: Some(ver) }
        }
        Err(e) => SolvePayload { ok: false, error: Some(e), solution: None, verification: None },
    }
}

pub(crate) fn load_grid_no_stdin(path: &str) -> Result<GridNetwork, String> {
    if path.trim() == "-" { return Err("stdin path '-' is not permitted over FFI".into()); }
    load_grid(path)
}

/// Panic-safe C ABI guard: prevents Rust panics from unwinding across `extern "C"` boundaries (`WP5`).
pub(crate) fn ffi_guard<F: FnOnce() -> *mut c_char>(f: F) -> *mut c_char {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(ptr) => ptr,
        Err(_) => to_c_json(&ErrMsg { ok: false, error: "internal solver panic caught at FFI boundary" }),
    }
}

/// C ABI: Solve MATPOWER `.m` file from disk, returning heap-allocated JSON string.
#[no_mangle]
pub extern "C" fn acopf_solve_matpower_file(path_utf8: *const c_char, config_json: *const c_char) -> *mut c_char {
    ffi_guard(|| {
        let payload = match (cstr_to_str(path_utf8), parse_cfg(config_json)) {
            (Ok(path), Ok(cfg)) => match load_grid_no_stdin(path) {
                Ok(net) => solve_and_wrap(&net, &cfg),
                Err(e) => SolvePayload { ok: false, error: Some(e), solution: None, verification: None },
            },
            (Err(e), _) | (_, Err(e)) => SolvePayload { ok: false, error: Some(e), solution: None, verification: None },
        };
        to_c_json(&payload)
    })
}

/// C ABI: Solve MATPOWER `.m`, canonical/PowerModels JSON, or PSS/E `.raw` string.
#[no_mangle]
pub extern "C" fn acopf_solve_string(input_utf8: *const c_char, is_json: bool, config_json: *const c_char) -> *mut c_char {
    ffi_guard(|| {
        let payload = match (cstr_to_str(input_utf8), parse_cfg(config_json)) {
            (Ok(src), Ok(cfg)) => match load_grid_str(src, if is_json { Some("json") } else { None }) {
                Ok(net) => solve_and_wrap(&net, &cfg),
                Err(e) => SolvePayload { ok: false, error: Some(e), solution: None, verification: None },
            },
            (Err(e), _) | (_, Err(e)) => SolvePayload { ok: false, error: Some(e), solution: None, verification: None },
        };
        to_c_json(&payload)
    })
}

#[derive(Serialize)] struct VerOut<'a> { ok: bool, verification: &'a acopf_core::VerificationReport }
#[derive(Serialize)] struct ErrMsg<'a> { ok: bool, error: &'a str }

/// C ABI: Independent GS-1 Kirchhoff physics verification of a candidate solution JSON.
#[no_mangle]
pub extern "C" fn acopf_verify_matpower_file(path_utf8: *const c_char, solution_json: *const c_char) -> *mut c_char {
    ffi_guard(|| {
        let res = (|| -> Result<acopf_core::VerificationReport, String> {
            let net = load_grid_no_stdin(cstr_to_str(path_utf8)?)?;
            let sol: AcOpfSolution = serde_json::from_str(cstr_to_str(solution_json)?).map_err(|e| format!("invalid AcOpfSolution JSON: {e}"))?;
            Ok(verify_solution(&net, &sol, VerificationConfig::default()))
        })();
        match res { Ok(ver) => to_c_json(&VerOut { ok: true, verification: &ver }), Err(e) => to_c_json(&ErrMsg { ok: false, error: &e }) }
    })
}

/// C ABI: Free strings allocated by `acopf_*` functions.
#[no_mangle]
pub extern "C" fn acopf_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe { drop(CString::from_raw(ptr)); }
    }
}
