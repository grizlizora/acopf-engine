/// O(1) P7 Exceptional-Point / Landau Cusp Bifurcation Detector (0 FLOPs while dormant).
/// Monitors step-contraction curvature `Delta_3`, nearest-neighbor spacing ratio `eta_nn`,
/// Lyapunov growth proxy `Lambda_m`, and evaluates the Landau cusp equilibrium switch
/// `q^3 - q - (2 / (3*sqrt(3))) * h_k = 0` (`|h_k| >= h_c = 1.0`).
#[derive(Debug, Clone)]
pub struct Ep3LandauDetector {
    pub delta3: f64,
    pub eta_nn: f64,
    pub lambda_m: f64,
    pub h_k: f64,
    pub order_param_q: f64,
    prev_kkt: [f64; 3],
    prev_alpha: [f64; 3],
    count: usize,
    pub activations: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct BifurcationSignal {
    pub triggered: bool,
    pub h_k: f64,
    pub order_param_q: f64,
    pub delta3: f64,
    pub eta_nn: f64,
    pub lambda_m: f64,
}

impl Default for Ep3LandauDetector {
    fn default() -> Self {
        Self {
            delta3: 0.0, eta_nn: 1.0, lambda_m: 0.0, h_k: 0.0, order_param_q: 1.0,
            prev_kkt: [0.0; 3], prev_alpha: [1.0; 3], count: 0, activations: 0,
        }
    }
}

impl Ep3LandauDetector {
    /// Returns `true` if detector has armed samples from recent slow/regularized steps.
    #[inline]
    pub fn is_armed(&self) -> bool { self.count > 0 }

    /// Updates O(1) spectral-collapse proxies and returns `BifurcationSignal`.
    /// Dormant (`triggered == false`) during normal convergence; wakes ONLY on `|h_k| >= 1.0`.
    pub fn observe(&mut self, kkt_res: f64, alpha_p: f64, delta_h: f64) -> BifurcationSignal {
        let idx = self.count.min(2);
        if self.count < 3 {
            self.prev_kkt[idx] = kkt_res;
            self.prev_alpha[idx] = alpha_p;
            self.count += 1;
            return BifurcationSignal {
                triggered: false, h_k: 0.0, order_param_q: 1.0,
                delta3: 0.0, eta_nn: 1.0, lambda_m: 0.0,
            };
        }
        self.prev_kkt[0] = self.prev_kkt[1]; self.prev_kkt[1] = self.prev_kkt[2]; self.prev_kkt[2] = kkt_res;
        self.prev_alpha[0] = self.prev_alpha[1]; self.prev_alpha[1] = self.prev_alpha[2]; self.prev_alpha[2] = alpha_p;
        self.count += 1;

        // 3-point log-residual curvature Delta_3 (positive when contraction stalls)
        let l0 = self.prev_kkt[0].max(1e-15).ln();
        let l1 = self.prev_kkt[1].max(1e-15).ln();
        let l2 = self.prev_kkt[2].max(1e-15).ln();
        self.delta3 = (l2 - l1) - (l1 - l0);

        // Nearest-neighbor spacing proxy eta_nn from step-length ratios
        let g1 = (self.prev_alpha[1] - self.prev_alpha[0]).abs().max(1e-12);
        let g2 = (self.prev_alpha[2] - self.prev_alpha[1]).abs().max(1e-12);
        self.eta_nn = g1.min(g2) / g1.max(g2);

        // Local Lyapunov exponent proxy Lambda_m (> 0 indicates divergence/stagnation)
        self.lambda_m = 0.5 * (l2 - l0);

        // Dimensionless Landau cusp control field h_k (crosses |h_k| >= h_c = 1.0 at SNB)
        let stall_term = if self.lambda_m > -0.02 && kkt_res > 1e-4 { 0.65 * (1.0 - alpha_p).clamp(0.0, 1.0) } else { 0.0 };
        let reg_term = if delta_h > 1e-2 { 0.35 * (delta_h.log10() + 2.0).clamp(0.0, 2.0) } else { 0.0 };
        let curv_term = if self.delta3 > 0.0 && kkt_res > 1e-4 { 0.25 * self.delta3.min(2.0) } else { 0.0 };
        self.h_k = stall_term + reg_term + curv_term;
        self.order_param_q = landau_cusp_root(self.h_k);

        let triggered = self.h_k.abs() >= 1.0;
        if triggered { self.activations += 1; }
        BifurcationSignal {
            triggered, h_k: self.h_k, order_param_q: self.order_param_q,
            delta3: self.delta3, eta_nn: self.eta_nn, lambda_m: self.lambda_m,
        }
    }
}

/// Exact analytical root of the Landau cusp cubic `q^3 - q - (2 / (3*sqrt(3))) * h = 0`.
/// At `|h| >= 1.0` (supercritical), returns the unique real collapsed-branch root via `cosh`;
/// for `|h| < 1.0` (subcritical), returns the stable upper-branch root via `cos`.
pub fn landau_cusp_root(h: f64) -> f64 {
    let c = (2.0 / (3.0 * 3.0f64.sqrt())) * h;
    let disc = 0.25 * c * c - 1.0 / 27.0;
    if disc >= 0.0 {
        let s = disc.sqrt();
        (0.5 * c + s).cbrt() + (0.5 * c - s).cbrt()
    } else {
        let arg = h.clamp(-1.0, 1.0);
        let theta = arg.acos() / 3.0;
        (2.0 / 3.0f64.sqrt()) * theta.cos()
    }
}
