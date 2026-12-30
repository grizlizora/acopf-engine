use acopf_core::IpmCalib;
use acopf_linalg::Inertia;

/// Block-level pivot diagnostic extracted from a failed `LDL^T` factor `d` in Ruiz coordinates (`#18`).
#[derive(Debug, Clone, Copy, Default)]
pub struct PivotDiag {
    pub zero_prim: usize,
    pub zero_dual: usize,
    pub gen_bad: usize,
    pub spec_neg: f64,
}

/// Diagnoses zero-pivot blocks, generator-block negative pivots, and bounded negative primal pivot shift.
pub fn diagnose_pivots(
    d: &[f64], perm: &[usize], exps: &[i32], free_to_x: &[usize], v_end: usize, nx_free: usize, tol: f64,
) -> PivotDiag {
    let mut diag = PivotDiag::default();
    for (&dk, &orig) in d.iter().zip(perm.iter()) {
        if dk.abs() <= tol {
            if orig < nx_free {
                diag.zero_prim += 1;
                if free_to_x.get(orig).is_some_and(|&xi| xi >= v_end) { diag.gen_bad += 1; }
            } else { diag.zero_dual += 1; }
        } else if dk < 0.0 && orig < nx_free {
            if free_to_x.get(orig).is_some_and(|&xi| xi >= v_end) { diag.gen_bad += 1; }
            let raw = (-dk) * acopf_linalg::pow2_scale(1.0, -2 * exps[orig]);
            if raw <= 1.0 && raw > diag.spec_neg { diag.spec_neg = raw; }
        }
    }
    diag
}

/// IPOPT Algorithm IC inertia regularizer with hysteresis & geometric decay (`#18`).
#[derive(Debug, Clone, Default)]
pub struct InertiaReg {
    pub delta_w_last: f64,
    pub delta_c_last: f64,
    pub reg_streak: usize,
    pub clean_streak: usize,
    pub cal: IpmCalib,
}

impl InertiaReg {
    /// Warm-starts `dh` after `reg_streak >= 2` (and honors `delta_w_last >= reg_init_dh` even when `scale_mu < 1e-6`).
    pub fn init_attempt(&mut self, rho_prox: f64, scale_mu: f64) -> (f64, f64) {
        if self.reg_streak >= 2 && self.delta_w_last > rho_prox * 4.0 && (scale_mu >= 1e-6 || self.delta_w_last >= self.cal.reg_init_dh) {
            let warm = (self.delta_w_last * self.cal.reg_warm_decay).max(rho_prox).min(1e-2);
            (warm, 0.0)
        } else {
            (rho_prox, 0.0)
        }
    }

    pub fn next_attempt(
        &mut self, attempt: usize, inh: Inertia, want_pos: usize, want_neg: usize,
        delta_h: f64, delta_c: f64, rho_prox: f64, scale_mu: f64,
    ) -> (f64, f64) {
        self.next_attempt_diag(attempt, inh, None, want_pos, want_neg, delta_h, delta_c, rho_prox, scale_mu)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn next_attempt_diag(
        &mut self, attempt: usize, inh: Inertia, pdiag: Option<PivotDiag>, want_pos: usize, want_neg: usize,
        delta_h: f64, delta_c: f64, rho_prox: f64, scale_mu: f64,
    ) -> (f64, f64) {
        let (mut dh, mut dc) = (delta_h, delta_c);
        let dc_floor = (1e-8 * scale_mu.max(1e-16).powf(0.25)).clamp(1e-14, 1e-2);
        let need_dc = match pdiag {
            Some(p) => p.zero_dual > 0 || inh.neg < want_neg,
            None => inh.zero > 0 || inh.neg < want_neg,
        };
        if need_dc {
            dc = if dc == 0.0 { dc_floor.max(1e-10).max(self.delta_c_last * 0.25) } else { (dc * 10.0).min(1e-2) };
        }
        let deficit = want_pos.saturating_sub(inh.pos);
        let need_dh = match pdiag {
            Some(p) => p.zero_prim > 0 || (inh.zero == 0 && (inh.neg > want_neg || deficit > 0)) || (inh.zero > 0 && dc >= 1e-6),
            None => (inh.zero == 0 && (inh.neg > want_neg || deficit > 0)) || (inh.zero > 0 && dc >= 1e-6),
        };
        if need_dh {
            if dh <= rho_prox + 1e-15 {
                dh = if self.delta_w_last > 0.0 { (self.delta_w_last / self.cal.reg_div_last).max(1e-6) } else { self.cal.reg_init_dh };
            } else {
                let grow = if attempt >= 10 { 10.0 } else { self.cal.reg_grow_early };
                dh = (dh * grow).min(1e8);
            }
        }
        (dh, dc)
    }

    pub fn record_success(&mut self, delta_h: f64, rho_prox: f64) {
        if delta_h > rho_prox + 1e-12 {
            self.delta_w_last = delta_h;
            self.reg_streak = self.reg_streak.saturating_add(1);
            self.clean_streak = 0;
        } else {
            self.clean_streak = self.clean_streak.saturating_add(1);
            self.reg_streak = 0;
            self.delta_w_last = if self.clean_streak >= 2 { 0.0 } else { self.delta_w_last * self.cal.reg_clean_decay };
        }
    }

    pub fn record_dual_reg(&mut self, delta_c: f64) {
        if delta_c > 0.0 { self.delta_c_last = delta_c; } else { self.delta_c_last *= 0.25; }
    }
}
