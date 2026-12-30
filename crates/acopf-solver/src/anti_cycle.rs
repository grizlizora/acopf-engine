use crate::nlp_model::PrimalDualState;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CycleDecision {
    Proceed,
    DampHysteresis,
    RollbackToPointA,
}

#[derive(Debug, Clone)]
pub struct PdasSnapshot {
    pub state: PrimalDualState,
    pub active_mask: Vec<bool>,
    pub zobrist_hash: u64,
    pub merit: f64,
}

/// P3 4-Level Anti-Cycling Shield:
/// Schmitt hysteresis + adaptive floor, tropical margin, persistent Zobrist `tabu_hashes`
/// (NEVER cleared on Point-A restore), Bland lexicographic freeze, and full-state CoW rollback.
#[derive(Debug, Clone)]
pub struct AntiCycleShield {
    zobrist_keys: Vec<u64>,
    tabu_hashes: HashSet<u64>,
    current_hash: u64,
    pub tau_hysteresis: f64,
    tau_floor: f64,
    pub damp_limit: usize,
    pub rollbacks: usize,
    frozen_until: Vec<usize>,
    pub iter_clock: usize,
    point_a: Option<PdasSnapshot>,
}

impl AntiCycleShield {
    pub fn new(n_constraints: usize, seed: u64) -> Self {
        let nc = n_constraints.max(1);
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut keys = Vec::with_capacity(nc);
        for _ in 0..nc { s = splitmix64(s); keys.push(s); }
        let mut tabu = HashSet::new();
        tabu.insert(0);
        let damp_limit = ((nc as f64).sqrt().ceil() as usize).max(8);
        Self {
            zobrist_keys: keys, tabu_hashes: tabu, current_hash: 0,
            tau_hysteresis: 1e-4, tau_floor: 0.0, damp_limit, rollbacks: 0,
            frozen_until: vec![0; nc], iter_clock: 0, point_a: None,
        }
    }

    pub fn snapshot_point_a(&mut self, state: &PrimalDualState, active_mask: &[bool], merit: f64) {
        if self.point_a.as_ref().map_or(true, |p| merit < p.merit) {
            self.point_a = Some(PdasSnapshot {
                state: state.clone(), active_mask: active_mask.to_vec(),
                zobrist_hash: self.current_hash, merit,
            });
        }
    }

    /// Restores full Point-A snapshot while preserving persistent `tabu_hashes` & Bland freezes!
    pub fn restore_point_a(&mut self) -> Option<(PrimalDualState, Vec<bool>)> {
        let snap = self.point_a.as_ref()?.clone();
        self.current_hash = snap.zobrist_hash;
        Some((snap.state, snap.active_mask))
    }

    pub fn note_accepted_progress(&mut self) {
        self.iter_clock += 1;
        self.tau_floor *= 0.8;
        if self.tau_floor < 1e-12 { self.tau_floor = 0.0; }
    }

    pub fn is_frozen(&self, idx: usize) -> bool { self.frozen_until.get(idx).copied().unwrap_or(0) > self.iter_clock }

    pub fn tropical_margin(scores: &[f64]) -> f64 {
        let (mut first, mut second) = (0.0f64, 0.0f64);
        for &v in scores { let a = v.abs(); if a > first { second = first; first = a; } else if a > second { second = a; } }
        first - second
    }

    pub fn gate_flips_by_tropical_margin(&self, scores: &[f64], flips: &[usize]) -> Vec<usize> {
        let mut allowed: Vec<usize> = flips.iter().copied().filter(|&i| !self.is_frozen(i)).collect();
        if allowed.len() <= 2 { return allowed; }
        let flip_scores: Vec<f64> = allowed.iter().map(|&i| scores[i]).collect();
        let top = flip_scores.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        if top > 1e-12 && Self::tropical_margin(&flip_scores) < 0.02 * top {
            let mut ranked: Vec<(usize, f64)> = allowed.iter().map(|&i| (i, scores[i].abs())).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            allowed = ranked.into_iter().take((allowed.len() / 2).max(1)).map(|(i, _)| i).collect();
        }
        allowed
    }

    /// Updates Zobrist hash in O(|flips|), applies persistent tabu + Bland lexicographic freeze.
    pub fn register_active_flips(
        &mut self, flipped_indices: &[usize], kkt_residual: f64, merit: f64,
    ) -> CycleDecision {
        self.iter_clock += 1;
        let base_tau = (0.05 * kkt_residual).clamp(1e-12, 1e-2);
        self.tau_hysteresis = self.tau_floor.max(base_tau);
        for &idx in flipped_indices {
            if let Some(&key) = self.zobrist_keys.get(idx) { self.current_hash ^= key; }
        }
        if !flipped_indices.is_empty() && !self.tabu_hashes.insert(self.current_hash) {
            self.rollbacks += 1;
            self.tau_hysteresis = (self.tau_hysteresis * 2.0).min(0.1);
            self.tau_floor = self.tau_hysteresis;
            if let Some(&hi) = flipped_indices.iter().max() {
                if hi < self.frozen_until.len() { self.frozen_until[hi] = self.iter_clock + 3; }
            }
            return CycleDecision::RollbackToPointA;
        }
        if self.point_a.as_ref().is_some_and(|pa| merit > pa.merit + 9.0 * pa.merit.abs() + 10.0) {
            self.rollbacks += 1;
            self.tau_hysteresis = (self.tau_hysteresis * 2.0).min(0.1);
            self.tau_floor = self.tau_hysteresis;
            return CycleDecision::RollbackToPointA;
        }
        if flipped_indices.len() > self.damp_limit { CycleDecision::DampHysteresis } else { CycleDecision::Proceed }
    }

    pub fn should_flip_with_hysteresis(&self, score: f64, prev_active: bool) -> bool {
        if prev_active { score > -self.tau_hysteresis } else { score > self.tau_hysteresis }
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
