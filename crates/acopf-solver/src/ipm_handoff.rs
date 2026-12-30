use crate::ipm_scratch::IpmScratch;
use crate::kkt_assembly::KktSession;
use crate::kkt_reg::InertiaReg;
use crate::nlp_eval::NlpEval;
use crate::nlp_model::{AcOpfModel, PrimalDualState};
use crate::nlp_values::EvalBuf;
use crate::p7_ep3_landau::Ep3LandauDetector;

/// Single source of truth for the IPM -> PDAS local-convergence basin gate (zero-alloc hot path).
#[derive(Debug, Clone)]
pub struct PdasBasinGate {
    pub tol_b_feas: f64,
    pub tol_b_opt: f64,
    prev_mask: Vec<bool>,
    pub stable_mask_streak: usize,
}

impl PdasBasinGate {
    pub fn new(tol_feas: f64, tol_opt: f64) -> Self {
        Self {
            tol_b_feas: tol_feas.sqrt(),
            tol_b_opt: tol_opt.sqrt().min(1e-3),
            prev_mask: Vec::new(),
            stable_mask_streak: 0,
        }
    }

    pub fn check_ready_into(
        &mut self, model: &AcOpfModel<'_>, st: &PrimalDualState,
        mu: f64, feas: f64, dual: f64, comp: f64, cur_mask: &mut Vec<bool>,
    ) -> bool {
        infer_mask_into(model, st, cur_mask);
        if *cur_mask == self.prev_mask {
            self.stable_mask_streak += 1;
        } else {
            if self.prev_mask.len() != cur_mask.len() { self.prev_mask.resize(cur_mask.len(), false); }
            self.prev_mask.copy_from_slice(cur_mask);
            self.stable_mask_streak = 0;
        }
        mu <= self.tol_b_opt
            && feas <= self.tol_b_feas
            && dual <= self.tol_b_opt
            && comp <= self.tol_b_opt
            && self.stable_mask_streak >= 2
    }

    pub fn check_ready(
        &mut self, model: &AcOpfModel<'_>, st: &PrimalDualState,
        mu: f64, feas: f64, dual: f64, comp: f64,
    ) -> bool {
        let mut tmp = Vec::with_capacity(model.nx * 2 + model.mi);
        self.check_ready_into(model, st, mu, feas, dual, comp, &mut tmp)
    }
}

/// Persistent single-budget IPM session (preserves `SqdSymbolic` & zero-alloc `IpmScratch`).
pub struct IpmSession {
    pub kkt: KktSession,
    pub reg: InertiaReg,
    pub ev: NlpEval,
    pub eval_buf: EvalBuf,
    pub scratch: IpmScratch,
    pub gate: PdasBasinGate,
    pub p7_det: Ep3LandauDetector,
    pub p7_snb_activations: usize,
    pub p7_min_ipr: f64,
    pub p7_systemic_collapse: bool,
    pub total_iters: usize,
}

impl IpmSession {
    pub fn new(model: &AcOpfModel<'_>, tol_feas: f64, tol_opt: f64) -> Self {
        Self {
            kkt: KktSession::default(),
            reg: InertiaReg::default(),
            ev: NlpEval::empty(model),
            eval_buf: EvalBuf::new(model),
            scratch: IpmScratch::new(model),
            gate: PdasBasinGate::new(tol_feas, tol_opt),
            p7_det: Ep3LandauDetector::default(),
            p7_snb_activations: 0,
            p7_min_ipr: 1.0,
            p7_systemic_collapse: false,
            total_iters: 0,
        }
    }
}

pub fn infer_mask_into(model: &AcOpfModel<'_>, st: &PrimalDualState, out: &mut Vec<bool>) {
    out.clear();
    let (mut dual_l1, mut prim_l1) = (0.0f64, 0.0f64);
    for i in 0..model.nx {
        if model.is_fixed[i] { continue; }
        if model.has_lb[i] { dual_l1 += st.z_l[i].abs(); prim_l1 += (st.x[i] - model.lb[i]).max(0.0); }
        if model.has_ub[i] { dual_l1 += st.z_u[i].abs(); prim_l1 += (model.ub[i] - st.x[i]).max(0.0); }
    }
    for k in 0..model.mi { dual_l1 += st.lam_i[k].abs(); prim_l1 += st.s_i[k].max(0.0); }
    let c_pdas = (dual_l1 / prim_l1.max(1e-12)).clamp(1e-6, 1e6);
    for i in 0..model.nx {
        out.push(model.has_lb[i] && !model.is_fixed[i] && st.z_l[i] > c_pdas * (st.x[i] - model.lb[i]));
        out.push(model.has_ub[i] && !model.is_fixed[i] && st.z_u[i] > c_pdas * (model.ub[i] - st.x[i]));
    }
    for k in 0..model.mi { out.push(st.lam_i[k] > c_pdas * st.s_i[k]); }
}
