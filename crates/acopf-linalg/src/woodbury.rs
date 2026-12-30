use crate::bunch_kaufman::BunchKaufman;
use crate::sqd_factor::{Inertia, SqdFactor};
use crate::sqd_solve::SqdRef;
use crate::sqd_symbolic::{SqdSymbolic, SqdWorkspace};

/// Sparse-reach Rank-k Woodbury SMW updater for `K = K_0 + U diag(c) U^T` (or border rows with `inv_c = 0`).
/// Uses zero-clone `SqdRef`, `O(|reach|)` Gilbert-Peierls `solve_sparse_l_epoch`, and scatter-gather `sr` (`#06` / `#23`).
#[derive(Clone)]
pub struct WoodburySolver<'a> {
    base: SqdRef<'a>,
    z_cols: Vec<Vec<(usize, f64)>>,
    sr_fac: BunchKaufman,
    k: usize,
    pub inertia: Inertia,
}

impl<'a> WoodburySolver<'a> {
    /// Dense-column entry point (backward-compatible).
    pub fn build(base: &'a SqdFactor, u_cols: Vec<Vec<f64>>, c_diag: &[f64]) -> Result<Self, String> {
        let sparse_cols: Vec<Vec<(usize, f64)>> = u_cols.iter().map(|col| {
            col.iter().enumerate().filter(|&(_, &v)| v != 0.0).map(|(r, &v)| (r, v)).collect()
        }).collect();
        let inv_c: Result<Vec<f64>, String> = c_diag.iter().enumerate().map(|(i, &c)| {
            if !c.is_finite() || c.abs() < 1e-15 { Err(format!("Woodbury c_diag[{i}] invalid or near zero")) }
            else { Ok(1.0 / c) }
        }).collect();
        Self::build_sparse_inv_c(base, &sparse_cols, &inv_c?)
    }

    /// Sparse-reach entry point on owned `SqdFactor`.
    pub fn build_sparse_inv_c(base: &'a SqdFactor, u_sparse: &[Vec<(usize, f64)>], inv_c: &[f64]) -> Result<Self, String> {
        Self::build_sparse_inv_c_ref(SqdRef::from_factor(base), u_sparse, inv_c)
    }

    /// Zero-clone sparse-reach entry point directly on `(SqdSymbolic, SqdWorkspace)` (`#23`).
    pub fn build_sparse_inv_c_view(
        sym: &'a SqdSymbolic, ws: &'a SqdWorkspace, inertia: Inertia,
        u_sparse: &[Vec<(usize, f64)>], inv_c: &[f64],
    ) -> Result<Self, String> {
        Self::build_sparse_inv_c_ref(SqdRef::from_view(sym, ws, inertia), u_sparse, inv_c)
    }

    pub fn build_sparse_inv_c_ref(base: SqdRef<'a>, u_sparse: &[Vec<(usize, f64)>], inv_c: &[f64]) -> Result<Self, String> {
        let k = u_sparse.len();
        if k != inv_c.len() { return Err("Woodbury sparse columns and inv_c length mismatch".into()); }
        let mut scratch = vec![0.0; base.n];
        let mut flag = vec![0usize; base.n];
        let mut epoch = 0usize;
        let mut stack = Vec::with_capacity(64);
        let mut z_cols = Vec::with_capacity(k);
        for u in u_sparse {
            z_cols.push(base.solve_sparse_l_epoch(u, &mut scratch, &mut flag, &mut epoch, &mut stack));
        }

        // Scatter-gather `S_r = diag(inv_c) + Z^T D^{-1} Z` using self-cleaning `scratch` (O(sum |z_j|) per row).
        let mut sr = vec![0.0; k * k];
        let (mut c_pos, mut c_neg) = (0usize, 0usize);
        for i in 0..k {
            if !inv_c[i].is_finite() { return Err(format!("Woodbury inv_c[{i}] non-finite")); }
            if inv_c[i] >= 0.0 { c_pos += 1; } else { c_neg += 1; }
            for &(r, zv) in &z_cols[i] { scratch[r] = zv / base.d[r]; }
            for j in 0..=i {
                let mut dot = 0.0;
                for &(r, zv) in &z_cols[j] { dot += scratch[r] * zv; }
                if i == j { dot += inv_c[i]; }
                sr[i * k + j] = dot;
                sr[j * k + i] = dot;
            }
            for &(r, _) in &z_cols[i] { scratch[r] = 0.0; }
        }
        let sr_fac = BunchKaufman::factorize(&sr, k, 1e-12)?;
        let (base_in, sr_in) = (base.inertia, sr_fac.inertia);
        let pos = (base_in.pos + sr_in.neg).checked_sub(c_neg)
            .ok_or_else(|| "Woodbury Sylvester inertia pos underflow".to_string())?;
        let neg = (base_in.neg + sr_in.pos).checked_sub(c_pos)
            .ok_or_else(|| "Woodbury Sylvester inertia neg underflow".to_string())?;
        Ok(Self { base, z_cols, sr_fac, k, inertia: Inertia { pos, neg, zero: base_in.zero + sr_in.zero } })
    }

    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let (mut out, mut buf) = (vec![0.0; self.base.n], vec![0.0; self.base.n]);
        self.solve_in_place(rhs, &mut out, &mut buf);
        out
    }

    pub fn solve_in_place(&self, rhs: &[f64], out: &mut [f64], w: &mut [f64]) {
        self.base.solve_l_forward(rhs, w);
        for j in 0..self.base.n { w[j] /= self.base.d[j]; }
        if self.k > 0 {
            let (mut ut_x0, mut alpha, mut bk_buf) = (vec![0.0; self.k], vec![0.0; self.k], vec![0.0; self.k]);
            for i in 0..self.k {
                let mut s = 0.0;
                for &(r, zv) in &self.z_cols[i] { s += zv * w[r]; }
                ut_x0[i] = s;
            }
            self.sr_fac.solve_in_place(&ut_x0, &mut alpha, &mut bk_buf);
            for i in 0..self.k {
                let ai = alpha[i];
                if ai != 0.0 {
                    for &(r, zv) in &self.z_cols[i] { w[r] -= (zv * ai) / self.base.d[r]; }
                }
            }
        }
        self.base.solve_lt_backward(w, out);
    }
}
