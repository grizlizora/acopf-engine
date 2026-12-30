use serde::{Deserialize, Serialize};

/// Energy storage unit with C^infinity strictly convex pseudo-Huber loss curve `h_{c,delta}(p)`.
/// Convention: `p > 0` = discharging into grid; `p < 0` = charging from grid.
/// Because a single scalar `p` encodes both charge and discharge with `h''(p) > 0`,
/// simultaneous charge/discharge is algebraically impossible even at negative LMP `pi_t < 0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageUnit {
    pub bus_idx: usize,
    pub p_min: f64, // <= 0 (max charge power magnitude)
    pub p_max: f64, // >= 0 (max discharge power)
    pub e_min: f64,
    pub e_max: f64,
    pub e_init: f64,
    pub eta_charge: f64,    // in (0, 1]
    pub eta_discharge: f64, // in (0, 1]
    pub delta_huber: f64,   // > 0 smoothing parameter
    pub dt_hours: f64,      // > 0 time step duration
}

#[derive(Debug, Clone, Copy)]
pub struct HuberEval {
    pub value: f64,
    pub grad: f64,
    pub hess: f64,
}

impl StorageUnit {
    /// Validates physical bounds and finiteness (safe for untrusted HTTP/CLI JSON).
    pub fn validate(&self) -> Result<(), String> {
        let vals = [self.p_min, self.p_max, self.e_min, self.e_max, self.e_init, self.eta_charge, self.eta_discharge, self.delta_huber, self.dt_hours];
        if !vals.iter().all(|v| v.is_finite()) { return Err("storage unit contains non-finite value".into()); }
        if self.p_min > self.p_max { return Err(format!("storage p_min ({}) > p_max ({})", self.p_min, self.p_max)); }
        if self.e_min > self.e_max { return Err(format!("storage e_min ({}) > e_max ({})", self.e_min, self.e_max)); }
        if !(self.eta_charge > 0.0 && self.eta_charge <= 1.0 && self.eta_discharge > 0.0 && self.eta_discharge <= 1.0) { return Err("storage efficiencies must lie in (0, 1]".into()); }
        if !(self.delta_huber > 0.0 && self.dt_hours > 0.0) { return Err("storage delta_huber and dt_hours must be > 0".into()); }
        Ok(())
    }

    /// Average efficiency slope `eta_bar = 0.5 * (1/eta_d + eta_c)`.
    #[inline]
    pub fn eta_bar(&self) -> f64 {
        let ec = self.eta_charge.clamp(0.1, 1.0);
        let ed = self.eta_discharge.clamp(0.1, 1.0);
        0.5 * (1.0 / ed + ec)
    }

    /// Convexity spread `kappa = 0.5 * (1/eta_d - eta_c) >= 0`.
    #[inline]
    pub fn kappa(&self) -> f64 {
        let ec = self.eta_charge.clamp(0.1, 1.0);
        let ed = self.eta_discharge.clamp(0.1, 1.0);
        (0.5 * (1.0 / ed - ec)).max(1e-6)
    }

    #[inline]
    fn eff_delta(&self) -> f64 {
        let p_scale = self.p_max.abs().max(self.p_min.abs()).max(1.0);
        self.delta_huber.max(1e-9 * p_scale)
    }

    /// Evaluates `h_{c,delta}(p) = eta_bar * p + kappa * (sqrt(p^2 + delta^2) - delta)`,
    /// its first derivative `h'(p)`, and strictly positive second derivative `h''(p) > 0`.
    #[inline]
    pub fn eval_huber(&self, p: f64) -> HuberEval {
        let delta = self.eff_delta();
        let eb = self.eta_bar();
        let kp = self.kappa();
        let rad = p.hypot(delta);
        // Cancellation-free `sqrt(p^2 + delta^2) - delta = p^2 / (sqrt(p^2 + delta^2) + delta)`
        let smooth_abs = (p * p) / (rad + delta);
        let value = eb * p + kp * smooth_abs;
        let grad = eb + kp * (p / rad);
        let hess = kp * (delta * delta) / (rad * rad * rad);
        HuberEval { value, grad, hess }
    }

    /// Exact SoC transition: `E_{t+1} = E_t - dt * h_{c,delta}(p_t)`.
    #[inline]
    pub fn next_soc(&self, e_curr: f64, p_t: f64) -> f64 {
        e_curr - self.dt_hours * self.eval_huber(p_t).value
    }

    /// Exact cancellation-free closed-form inverse `p = h_{c,delta}^{-1}(target_h)` (`#28`),
    /// solving `eta_bar * p + kappa * (sqrt(p^2 + delta^2) - delta) = target_h` clamped to `[p_min, p_max]`.
    #[inline]
    pub fn invert_huber(&self, target_h: f64) -> f64 {
        let delta = self.eff_delta();
        let (a, k) = (self.eta_bar(), self.kappa());
        let denom = (a * a - k * k).max(1e-12);
        let y = target_h + k * delta;
        let rad = (y * y + denom * delta * delta).max(0.0).sqrt();
        let p = if y >= 0.0 {
            // Citardauq cancellation-free form for y >= 0: (y^2 - k^2 d^2) / (a y + k rad)
            (target_h * (target_h + 2.0 * k * delta)) / (a * y + k * rad).max(1e-15)
        } else {
            (a * y - k * rad) / denom
        };
        let (lo, hi) = (self.p_min.min(self.p_max), self.p_max.max(self.p_min));
        p.clamp(lo, hi)
    }

    /// Exact closed-form optimal dispatch `p*(pi, mu_e)` minimizing `-pi * p + mu_e * dt * h(p)`
    /// over `[p_min, p_max]` (for any price `pi`, including `pi < 0`, and any `mu_e >= 0`).
    pub fn optimal_dispatch_for_price(&self, pi_lmp: f64, mu_soc: f64) -> f64 {
        let (lo, hi) = (self.p_min.min(self.p_max), self.p_max.max(self.p_min));
        if !pi_lmp.is_finite() { return 0.0f64.clamp(lo, hi); }
        let weight = mu_soc * self.dt_hours;
        if !weight.is_finite() { return 0.0f64.clamp(lo, hi); }
        if weight < 0.0 {
            return if pi_lmp * (hi - lo) > weight * (self.eval_huber(hi).value - self.eval_huber(lo).value) { hi } else { lo };
        }
        if weight == 0.0 {
            return if pi_lmp > 0.0 { hi } else if pi_lmp < 0.0 { lo } else { 0.0f64.clamp(lo, hi) };
        }
        let (eb, kp, delta) = (self.eta_bar(), self.kappa(), self.eff_delta());
        let (s_max, s_min) = (hi / hi.hypot(delta), lo / lo.hypot(delta));
        let s = (pi_lmp / weight - eb) / kp;
        if s >= s_max { return hi; }
        if s <= s_min { return lo; }
        let p_unc = delta * s / (1.0 - s * s).max(0.0).sqrt();
        p_unc.clamp(lo, hi)
    }
}
