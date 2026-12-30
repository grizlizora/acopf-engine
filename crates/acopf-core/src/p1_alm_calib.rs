//! Bounded calibration block for Plugin P1+H1 Chordal Shor Dual ALM (`WP-5` / `G5`, `0` unsafe).
use serde::{Deserialize, Serialize};

#[inline]
fn ok(v: f64, lo: f64, hi: f64) -> bool { v.is_finite() && v >= lo && v <= hi }

/// 8 dimensionless Chordal Shor Dual ALM parameters (`Default == baseline_wp3`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct P1AlmCalib {
    pub flow_thr: f64,
    pub ang_thr: f64,
    pub rho_init_scale: f64,
    pub eps_g_init: f64,
    pub eps_g_decay: f64,
    pub lbfgs_bt: f64,
    pub rho_grow_hi: f64,
    pub rho_grow_lo: f64,
}

impl P1AlmCalib {
    pub const fn baseline_wp3() -> Self {
        Self {
            flow_thr: 0.80, ang_thr: 0.65, rho_init_scale: 1.0, eps_g_init: 0.1,
            eps_g_decay: 0.7, lbfgs_bt: 0.4, rho_grow_hi: 2.0, rho_grow_lo: 1.2,
        }
    }
    pub fn is_valid(&self) -> bool {
        ok(self.flow_thr, 0.50, 0.99) && ok(self.ang_thr, 0.20, 0.99)
            && ok(self.rho_init_scale, 0.10, 10.0) && ok(self.eps_g_init, 0.01, 0.50)
            && ok(self.eps_g_decay, 0.40, 0.95) && ok(self.lbfgs_bt, 0.20, 0.70)
            && ok(self.rho_grow_hi, 1.20, 4.00) && ok(self.rho_grow_lo, 1.00, 2.00)
            && self.rho_grow_hi >= self.rho_grow_lo
    }
}

impl Default for P1AlmCalib { fn default() -> Self { Self::baseline_wp3() } }
