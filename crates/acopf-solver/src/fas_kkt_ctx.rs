use crate::kkt_condense::{build_condensed_kkt_triplets_from_map, KktCondenseMap};
use crate::nlp_eval::NlpEval;
use crate::nlp_hessian::HessianScratch;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use acopf_linalg::{
    factorize_numeric_in_place, PrecondSolve, SqdFactorView, SqdSymbolic, SqdWorkspace,
    SymCscMatrix,
};

/// Unified H4 Symbolic KKT Context (`#22`):
/// Analyzes the fine-grid condensed KKT pattern (`nx_free + me`, 0 expanded ineqs) ONCE
/// and reuses `(sym, ws, csc)` across:
/// 1) PF Dishonest Newton Smoother (`fas_pf_smooth.rs`)
/// 2) Schur-Condensed Free-Variable Dual-LS (`fas_dual_prolong.rs`)
/// 3) Fine-Grid Elastic IPM (`WarmStartResult.kkt_sym` -> `solve_from_state_with_sym`),
/// collapsing 3–4 separate ND analyses down to 1!
pub struct FasKktCtx {
    pub map: KktCondenseMap,
    pub csc: SymCscMatrix,
    pub sym: SqdSymbolic,
    pub ws: SqdWorkspace,
    pub diag_slots: Vec<usize>,
    pub rhs: Vec<f64>,
    pub sol: Vec<f64>,
    pub buf: Vec<f64>,
}

impl FasKktCtx {
    pub fn build(model: &AcOpfModel<'_>, st: &PrimalDualState, ev: &NlpEval) -> Self {
        let mut x_to_kkt = vec![None; model.nx];
        let mut free_to_x = Vec::with_capacity(model.nx);
        let mut fixed_x = Vec::new();
        for i in 0..model.nx {
            if !model.is_fixed[i] { x_to_kkt[i] = Some(free_to_x.len()); free_to_x.push(i); }
            else { fixed_x.push(i); }
        }
        let nx_free = free_to_x.len();
        let n_kkt = nx_free + model.me;
        let map = KktCondenseMap {
            nx_free, x_to_kkt, free_to_x, fixed_x, exp_ineqs: Vec::new(), n_kkt,
            ji_ptr: model.ji_ptr.clone(), sigma_i: vec![1.0; model.mi],
        };
        let ineq_condensed = vec![true; model.mi];
        let mut hs = HessianScratch::default();
        let tb = build_condensed_kkt_triplets_from_map(model, st, ev, &map, &ineq_condensed, &mut hs);
        let (csc, _) = tb.build_structural_with_map();
        let diag_slots = csc.diag_slots();
        let sym = SqdSymbolic::analyze(&csc);
        let ws = SqdWorkspace::new(&sym);
        Self {
            map, csc, sym, ws, diag_slots,
            rhs: vec![0.0; n_kkt], sol: vec![0.0; n_kkt], buf: vec![0.0; n_kkt],
        }
    }

    #[inline]
    pub fn zero_values(&mut self) { self.csc.values.fill(0.0); }

    /// Accumulates `val` into symmetric upper-triangular CSC slot `(min(r,c), max(r,c))`.
    #[inline]
    pub fn add_sym(&mut self, r: usize, c: usize, val: f64) {
        if val == 0.0 { return; }
        let (row, col) = if r <= c { (r, c) } else { (c, r) };
        let (lo, hi) = (self.csc.col_ptr[col], self.csc.col_ptr[col + 1]);
        if let Ok(off) = self.csc.row_idx[lo..hi].binary_search(&row) {
            self.csc.values[lo + off] += val;
        }
    }

    /// Numeric-only `LDL^T` factorization reusing `self.sym` (0 ND, 0 alloc).
    pub fn factor_numeric(&mut self) -> bool {
        self.ws.ensure_for(&self.sym);
        self.sym.pattern.scatter_unscaled_into(&self.csc.values, &mut self.ws.ap_vals);
        factorize_numeric_in_place(&self.sym, &mut self.ws, 1e-14).is_ok()
    }

    #[inline]
    pub fn solve_rhs(&mut self) {
        let view = SqdFactorView { sym: &self.sym, ws: &self.ws };
        view.solve_in_place(&self.rhs, &mut self.sol, &mut self.buf);
    }
}
