use crate::sparse::SymCscMatrix;
use crate::sqd_blas3::fma_f64;
use crate::sqd_factor::{Inertia, SqdFactor};
use crate::sqd_solve_par::solve_ldl_tree_par;
use crate::sqd_symbolic::{SqdSymbolic, SqdWorkspace};

/// Zero-allocation preconditioner solve trait implemented by FP64 and compact FP32 SQD factors.
pub trait PrecondSolve {
    fn n(&self) -> usize;
    fn scratch_len(&self) -> usize { self.n() }
    fn solve_in_place(&self, rhs: &[f64], out: &mut [f64], buf: &mut [f64]);
}

/// Borrowed zero-clone view of a factored `SqdSymbolic` + `SqdWorkspace`.
pub struct SqdFactorView<'a> { pub sym: &'a SqdSymbolic, pub ws: &'a SqdWorkspace }

impl<'a> PrecondSolve for SqdFactorView<'a> {
    fn n(&self) -> usize { self.sym.n }
    fn scratch_len(&self) -> usize { self.sym.n + self.sym.fwd_spill_len }
    fn solve_in_place(&self, rhs: &[f64], out: &mut [f64], buf: &mut [f64]) {
        solve_ldl_tree_par(self.sym, &self.ws.l_x, &self.ws.d, &self.ws.inv_d, rhs, out, buf);
    }
}

/// Borrowed zero-clone reference over either `SqdFactor` or `(SqdSymbolic, SqdWorkspace)` (`#23`).
#[derive(Clone, Copy)]
pub struct SqdRef<'a> {
    pub n: usize, pub perm: &'a [usize], pub inv_perm: &'a [usize], pub parent: &'a [usize],
    pub l_p: &'a [usize], pub l_i_u32: &'a [u32], pub l_x: &'a [f64], pub d: &'a [f64], pub inertia: Inertia,
}

impl<'a> SqdRef<'a> {
    pub fn from_factor(f: &'a SqdFactor) -> Self {
        Self { n: f.n, perm: &f.perm, inv_perm: &f.inv_perm, parent: &f.parent, l_p: &f.l_p, l_i_u32: &f.l_i_u32, l_x: &f.l_x, d: &f.d, inertia: f.inertia }
    }
    pub fn from_view(sym: &'a SqdSymbolic, ws: &'a SqdWorkspace, inertia: Inertia) -> Self {
        Self { n: sym.n, perm: &sym.perm, inv_perm: &sym.inv_perm, parent: &sym.parent, l_p: &sym.l_p, l_i_u32: &sym.l_i_u32, l_x: &ws.l_x, d: &ws.d, inertia }
    }
    pub fn solve_l_forward(&self, rhs: &[f64], x: &mut [f64]) {
        for (new_i, &old_i) in self.perm.iter().enumerate() { x[new_i] = rhs[old_i]; }
        for j in 0..self.n {
            let xj = x[j];
            if xj != 0.0 {
                for p in self.l_p[j]..self.l_p[j + 1] { let r = self.l_i_u32[p] as usize; x[r] = fma_f64(-self.l_x[p], xj, x[r]); }
            }
        }
    }
    pub fn solve_lt_backward(&self, x: &mut [f64], out: &mut [f64]) {
        for j in (0..self.n).rev() {
            let mut s = x[j];
            for p in self.l_p[j]..self.l_p[j + 1] { s = fma_f64(-self.l_x[p], x[self.l_i_u32[p] as usize], s); }
            x[j] = s;
        }
        for (new_i, &old_i) in self.perm.iter().enumerate() { out[old_i] = x[new_i]; }
    }

    /// `O(|reach|)` Gilbert-Peierls DFS postorder sparse forward solve `L z = P^T u` (`#06`).
    pub fn solve_sparse_l_epoch(
        &self, orig_entries: &[(usize, f64)], scratch: &mut [f64],
        flag: &mut [usize], epoch: &mut usize, stack: &mut Vec<usize>,
    ) -> Vec<(usize, f64)> {
        *epoch = epoch.wrapping_add(1);
        if *epoch == 0 { flag.fill(0); *epoch = 1; }
        let mark = *epoch;
        stack.clear();
        let mut top_nodes = Vec::with_capacity(orig_entries.len() * 8 + 8);
        for &(orig_r, val) in orig_entries {
            if val == 0.0 { continue; }
            let pr = self.inv_perm[orig_r];
            scratch[pr] += val;
            let mut cur = pr;
            while cur < self.n && flag[cur] != mark { flag[cur] = mark; stack.push(cur); cur = self.parent[cur]; }
            while let Some(node) = stack.pop() { top_nodes.push(node); }
        }
        let mut out = Vec::with_capacity(top_nodes.len());
        for &j in top_nodes.iter().rev() {
            let xj = scratch[j]; scratch[j] = 0.0;
            if xj != 0.0 {
                out.push((j, xj));
                for p in self.l_p[j]..self.l_p[j + 1] { let r = self.l_i_u32[p] as usize; scratch[r] = fma_f64(-self.l_x[p], xj, scratch[r]); }
            }
        }
        out
    }
}

impl PrecondSolve for SqdFactor {
    fn n(&self) -> usize { self.n }
    fn solve_in_place(&self, rhs: &[f64], out: &mut [f64], buf: &mut [f64]) {
        let r = SqdRef::from_factor(self);
        r.solve_l_forward(rhs, buf);
        for j in 0..self.n { buf[j] /= self.d[j]; }
        r.solve_lt_backward(buf, out);
    }
}

pub fn ldl_symbolic(a: &SymCscMatrix) -> (Vec<usize>, Vec<usize>) {
    let n = a.n;
    let (mut parent, mut flag, mut l_nz) = (vec![usize::MAX; n], vec![usize::MAX; n], vec![0usize; n]);
    for k in 0..n {
        flag[k] = k;
        for p in a.col_ptr[k]..a.col_ptr[k + 1] {
            let mut i = a.row_idx[p];
            while i < k && flag[i] != k {
                if parent[i] == usize::MAX { parent[i] = k; }
                l_nz[i] += 1; flag[i] = k; i = parent[i];
                if i == usize::MAX { break; }
            }
        }
    }
    let mut l_p = vec![0usize; n + 1];
    for i in 0..n { l_p[i + 1] = l_p[i] + l_nz[i]; }
    (parent, l_p)
}

impl SqdFactor {
    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> { let (mut out, mut buf) = (vec![0.0; self.n], vec![0.0; self.n]); self.solve_in_place(rhs, &mut out, &mut buf); out }
    pub fn solve_l_forward(&self, rhs: &[f64], x: &mut [f64]) { SqdRef::from_factor(self).solve_l_forward(rhs, x); }
    pub fn solve_lt_backward(&self, x: &mut [f64], out: &mut [f64]) { SqdRef::from_factor(self).solve_lt_backward(x, out); }
    pub fn solve_sparse_l(&self, orig_entries: &[(usize, f64)], scratch: &mut [f64]) -> Vec<(usize, f64)> {
        let (mut flag, mut ep, mut stack) = (vec![0usize; self.n], 0usize, Vec::new());
        SqdRef::from_factor(self).solve_sparse_l_epoch(orig_entries, scratch, &mut flag, &mut ep, &mut stack)
    }
}
