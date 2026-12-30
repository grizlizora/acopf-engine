/// H4 Kolafa Always-Stable Predictor-Corrector (ASPC) & O(dt^5) time-series warm-start predictor
/// with automatic topology-hash reset (Wave 3 H4).
#[derive(Debug, Clone)]
pub struct KolafaAspcPredictor {
    history: Vec<Vec<f64>>,
    last_topology_hash: Option<u64>,
    max_history: usize,
    pub resets: usize,
}

impl KolafaAspcPredictor {
    pub fn new(max_history: usize) -> Self {
        Self {
            history: Vec::new(),
            last_topology_hash: None,
            max_history: max_history.clamp(2, 6),
            resets: 0,
        }
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Pushes a converged AC-OPF solution vector; resets history automatically if topology changed.
    pub fn push(&mut self, state: Vec<f64>, topology_hash: u64) {
        if let Some(prev_hash) = self.last_topology_hash {
            if prev_hash != topology_hash {
                self.history.clear();
                self.resets += 1;
            }
        }
        self.last_topology_hash = Some(topology_hash);
        if self.history.len() == self.max_history {
            self.history.remove(0);
        }
        self.history.push(state);
    }

    /// Exact O(dt^5) Lagrange-5 predictor (for 5+ history points) blended with Kolafa ASPC
    /// time-reversible stability weights `B_j` (Kolafa 2004, Eq. 17) when `damped == true`.
    pub fn predict(&self, topology_hash: u64, damped: bool) -> Option<Vec<f64>> {
        if self.last_topology_hash != Some(topology_hash) || self.history.is_empty() {
            return None;
        }
        let m = self.history.len();
        let n = self.history[0].len();
        let weights: &[f64] = if damped {
            kolafa_aspc_weights(m)
        } else {
            lagrange_weights(m)
        };
        let use_k = weights.len().min(m);
        let mut pred = vec![0.0; n];
        for (j, &w) in weights.iter().take(use_k).enumerate() {
            // history is chronological; j=0 corresponds to t_{n-1} (most recent)
            let src = &self.history[m - 1 - j];
            for i in 0..n {
                pred[i] += w * src[i];
            }
        }
        Some(pred)
    }

    /// Exact Kolafa relaxation factor `omega = (k+2)/(2k+3)` for predictor-corrector blend.
    pub fn relaxation_omega(history_len: usize) -> f64 {
        let k = history_len.saturating_sub(2).clamp(1, 4) as f64;
        (k + 2.0) / (2.0 * k + 3.0)
    }
}

/// Exact Kolafa (2004) Eq. (17) time-reversible ASPC weights (all odd moments identically 0).
pub fn kolafa_aspc_weights(m: usize) -> &'static [f64] {
    match m {
        1 => &[1.0],
        2 => &[2.0, -1.0],
        3 => &[2.5, -2.0, 0.5],
        4 => &[14.0 / 5.0, -14.0 / 5.0, 6.0 / 5.0, -1.0 / 5.0],
        5 => &[3.0, -24.0 / 7.0, 27.0 / 14.0, -4.0 / 7.0, 1.0 / 14.0],
        _ => &[22.0 / 7.0, -55.0 / 14.0, 55.0 / 21.0, -22.0 / 21.0, 5.0 / 21.0, -1.0 / 42.0],
    }
}

/// Exact O(dt^m) Lagrange extrapolation weights (exact O(dt^5) at m=5).
pub fn lagrange_weights(m: usize) -> &'static [f64] {
    match m {
        1 => &[1.0],
        2 => &[2.0, -1.0],
        3 => &[3.0, -3.0, 1.0],
        4 => &[4.0, -6.0, 4.0, -1.0],
        _ => &[5.0, -10.0, 10.0, -5.0, 1.0],
    }
}
