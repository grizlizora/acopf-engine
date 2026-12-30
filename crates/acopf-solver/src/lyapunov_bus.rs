/// P8-Lite Zero-Conflict Lyapunov Bus:
/// Bounded log-EMA spectral `rho` (`[0.5, 200]`), adaptive `gamma_elastic`,
/// KKT-consistent Frenet-Serret Deadbeat proximal detector, and Wächter-Biegler Filter.
#[derive(Debug, Clone)]
pub struct LyapunovBus {
    pub rho: f64,
    pub gamma_elastic: f64,
    pub dwell_counter: usize,
    pub prev_dx: Option<Vec<f64>>,
    pub deadbeat_activations: usize,
    pub filter: Vec<(f64, f64)>, // (theta_infeas, phi_barrier)
}

impl Default for LyapunovBus {
    fn default() -> Self {
        Self {
            rho: 10.0,
            gamma_elastic: 10.0,
            dwell_counter: 0,
            prev_dx: None,
            deadbeat_activations: 0,
            filter: Vec::new(),
        }
    }
}

impl LyapunovBus {
    pub fn reset_filter(&mut self) { self.filter.clear(); }

    /// Evaluates unified P8-Lite Lyapunov / merit function `Psi_k` with GridSFM `log(1+s)` elasticity.
    pub fn evaluate_merit(&self, phi_barrier: f64, c_e: &[f64], r_i: &[f64]) -> f64 {
        let (mut l2_sq, mut log_el) = (0.0, 0.0);
        for &r in c_e.iter().chain(r_i.iter()) {
            let a = r.abs();
            l2_sq += a * a;
            log_el += a.ln_1p();
        }
        phi_barrier + self.gamma_elastic * log_el + 0.5 * self.rho * l2_sq
    }

    /// Bounded log-EMA spectral rho-balancing + exact-penalty `gamma_elastic` hysteresis (no 50.0 cap).
    pub fn update_spectral_rho(&mut self, norm_dlam: f64, norm_dx: f64, max_lam: f64, max_grad: f64) {
        let target = max_grad.max(1.25 * max_lam).max(1.0);
        if target > self.gamma_elastic {
            self.gamma_elastic = target;
        } else if max_lam < 0.5 * self.gamma_elastic {
            self.gamma_elastic = (0.85 * self.gamma_elastic + 0.15 * target).max(target);
        }
        self.dwell_counter += 1;
        if self.dwell_counter < 2 || !norm_dx.is_finite() || norm_dx <= 1e-14 || !norm_dlam.is_finite() { return; }
        let ratio = (norm_dlam / norm_dx).sqrt().clamp(0.5, 200.0);
        if ratio < self.rho * 0.5 || ratio > self.rho * 2.0 {
            let log_r = 0.7 * self.rho.ln() + 0.3 * ratio.ln();
            self.rho = log_r.exp().clamp(0.5, 200.0);
            self.dwell_counter = 0;
        }
    }

    /// KKT-consistent Frenet-Serret Deadbeat detector: when opposing oscillation `chi_k < -0.75`
    /// is detected, returns a proximal regularization floor `deadbeat_dh in [1e-2, 1e2]` for a
    /// 1-shot KKT re-solve (never mutating `dx` post-KKT).
    pub fn detect_frenet_deadbeat(&mut self, dx: &[f64], cur_dh: f64) -> Option<f64> {
        let Some(prev) = self.prev_dx.as_mut() else {
            self.prev_dx = Some(dx.to_vec());
            return None;
        };
        if prev.len() != dx.len() {
            prev.resize(dx.len(), 0.0);
            prev.copy_from_slice(dx);
            return None;
        }
        let (mut dot, mut n1, mut n2) = (0.0, 0.0, 0.0);
        for (&a, &b) in dx.iter().zip(prev.iter()) { dot += a * b; n1 += a * a; n2 += b * b; }
        let denom = (n1 * n2).sqrt();
        let out = if denom > 1e-24 && (dot / denom) < -0.75 {
            self.deadbeat_activations += 1;
            Some((cur_dh * 10.0).max(1e-2).clamp(1e-2, 1e2))
        } else {
            None
        };
        prev.copy_from_slice(dx);
        out
    }

    /// Wächter-Biegler non-dominated filter acceptance `(theta, phi)` with margin.
    pub fn is_acceptable(&self, theta: f64, phi: f64) -> bool {
        if !theta.is_finite() || !phi.is_finite() { return false; }
        for &(ft, fp) in &self.filter {
            if theta >= (1.0 - 1e-5) * ft && phi >= fp - 1e-5 * ft { return false; }
        }
        true
    }

    pub fn add_to_filter(&mut self, theta: f64, phi: f64) {
        self.filter.retain(|&(ft, fp)| !(theta <= ft && phi <= fp));
        self.filter.push((theta, phi));
    }
}
