use crate::gmres_ws::FactorBounds;
use crate::ordering::compute_fill_reducing_perm;
use crate::sparse::SymCscMatrix;
use crate::sqd_panel_solve::factorize_panel_range;
use crate::sqd_parallel::factorize_parallel_dispatch;
use crate::sqd_symbolic::{SqdSymbolic, SqdWorkspace};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inertia { pub pos: usize, pub neg: usize, pub zero: usize }

/// Sparse Symmetric Quasi-Definite (SQD) `P^T A P = L D L^T` factorization with compact `u32` indices (`#02`).
#[derive(Debug, Clone)]
pub struct SqdFactor {
    pub n: usize, pub perm: Vec<usize>, pub inv_perm: Vec<usize>, pub parent: Vec<usize>,
    pub l_p: Vec<usize>, pub l_i_u32: Vec<u32>, pub l_x: Vec<f64>, pub d: Vec<f64>,
    pub inertia: Inertia, pub bounds: FactorBounds,
}

impl SqdFactor {
    pub fn factorize(a: &SymCscMatrix, pivot_tol: f64) -> Result<Self, String> {
        Self::factorize_with_perm(a, compute_fill_reducing_perm(a), pivot_tol)
    }
    pub fn factorize_with_perm(a: &SymCscMatrix, perm: Vec<usize>, pivot_tol: f64) -> Result<Self, String> {
        let sym = SqdSymbolic::analyze_with_perm(a, perm);
        let mut ws = SqdWorkspace::new(&sym);
        sym.pattern.scatter_unscaled_into(&a.values, &mut ws.ap_vals);
        let inertia = factorize_numeric_in_place(&sym, &mut ws, pivot_tol)?;
        Ok(Self::from_symbolic_ws(&sym, &ws, inertia))
    }
    pub fn from_symbolic_ws(sym: &SqdSymbolic, ws: &SqdWorkspace, inertia: Inertia) -> Self {
        Self {
            n: sym.n, perm: sym.perm.clone(), inv_perm: sym.inv_perm.clone(), parent: sym.parent.clone(),
            l_p: sym.l_p.clone(), l_i_u32: sym.l_i_u32.clone(), l_x: ws.l_x.clone(), d: ws.d.clone(), inertia, bounds: ws.bounds,
        }
    }
}

/// Unified zero-allocation dispatch driven by precomputed symbolic FLOP model (`work_total` / `work_crit`).
pub fn factorize_dispatch(
    sym: &SqdSymbolic, ws: &mut SqdWorkspace, pivot_tol: f64,
    primal_guide: Option<(usize, f64)>, dual_start: Option<usize>, force_serial: bool,
) -> Result<(Inertia, usize), String> {
    ws.ensure_for(sym);
    ws.dirty = true;
    let par_worth = sym.leaf_count >= 2
        && sym.work_total >= 1_000_000
        && sym.work_total.saturating_mul(5) >= sym.work_crit.saturating_mul(6)
        && rayon::current_num_threads() > 1;
    let res = if !force_serial && par_worth {
        factorize_parallel_dispatch(sym, ws, pivot_tol, primal_guide, dual_start)?
    } else {
        ws.l_cur.copy_from_slice(&sym.l_p[..sym.n]);
        let (inh, pert, bnd) = factorize_panel_range(
            sym, 0, sym.n, 0, sym.n, &ws.ap_vals, &mut ws.l_x, &mut ws.d, &mut ws.l_cur,
            &mut ws.y, &mut ws.y4, &mut ws.pat, &mut ws.flag, &mut ws.flag_epoch, pivot_tol, primal_guide, dual_start,
        )?;
        ws.bounds = bnd;
        if ws.inv_d.len() != sym.n { ws.inv_d.resize(sym.n, 0.0); }
        for j in 0..sym.n { ws.inv_d[j] = 1.0 / ws.d[j]; }
        (inh, pert)
    };
    ws.dirty = false;
    Ok(res)
}

/// Zero-allocation numeric SQD LDL^T factorization over precomputed `SqdSymbolic`.
pub fn factorize_numeric_in_place(sym: &SqdSymbolic, ws: &mut SqdWorkspace, pivot_tol: f64) -> Result<Inertia, String> {
    Ok(factorize_dispatch(sym, ws, pivot_tol, None, None, false)?.0)
}

/// Numeric SQD LDL^T with structural-zero dual pivot guard (`orig_k >= nx_free`) for `delta_c == 0.0`.
pub fn factorize_numeric_sqd(sym: &SqdSymbolic, ws: &mut SqdWorkspace, nx_free: usize, pivot_tol: f64) -> Result<Inertia, String> {
    Ok(factorize_dispatch(sym, ws, pivot_tol, None, Some(nx_free), false)?.0)
}

/// Parallel-enabled Modified-Cholesky SQD factorization: perturbs non-positive primal & zero dual pivots.
pub fn factorize_numeric_sqd_guided(
    sym: &SqdSymbolic, ws: &mut SqdWorkspace, nx_free: usize, pivot_tol: f64, prim_floor: f64,
) -> Result<(Inertia, usize), String> {
    factorize_dispatch(sym, ws, pivot_tol, Some((nx_free, prim_floor)), Some(nx_free), false)
}

/// Shared inline pivot classifier used by serial, supernodal, and parallel rayon SQD factorizations.
#[inline]
pub fn classify_sqd_pivot(
    dk: f64, orig_k: usize, pivot_tol: f64, primal_guide: Option<(usize, f64)>, dual_start: Option<usize>,
) -> (f64, usize, usize, usize, usize) {
    if let Some((nx_free, pfloor)) = primal_guide {
        if orig_k < nx_free && dk <= pivot_tol { return (dk.abs().max(pfloor), 1, 0, 0, 1); }
        if orig_k >= nx_free && dk >= -pivot_tol { let v = -(dk.abs().max(1e-10)); return (v, 0, 1, 0, usize::from(v < -1e-9)); }
    }
    if let Some(nx_free) = dual_start {
        let dual_tol = pivot_tol.max(1e-10);
        if orig_k >= nx_free && dk.abs() <= dual_tol { return (-dual_tol, 0, 1, 0, 0); }
    }
    if dk.abs() <= pivot_tol { (if dk >= 0.0 { pivot_tol.max(1e-15) } else { -pivot_tol.max(1e-15) }, 0, 0, 1, 0) }
    else if dk > 0.0 { (dk, 1, 0, 0, 0) } else { (dk, 0, 1, 0, 0) }
}
