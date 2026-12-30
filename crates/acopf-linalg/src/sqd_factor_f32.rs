use crate::sqd_factor::Inertia;
use crate::sqd_solve::PrecondSolve;
use crate::sqd_symbolic::SqdSymbolic;

#[derive(Debug, Clone, Default)]
pub struct SqdF32Workspace {
    pub l_x: Vec<f32>, pub d: Vec<f32>, pub l_cur: Vec<usize>,
    pub y: Vec<f32>, pub pat: Vec<usize>, pub flag: Vec<usize>, pub epoch: usize, pub inertia: Inertia, pub dirty: bool,
}
impl SqdF32Workspace {
    pub fn ensure_for(&mut self, sym: &SqdSymbolic) {
        let (n, nnz_l) = (sym.n, sym.l_p[sym.n]);
        if self.l_x.len() != nnz_l { self.l_x.resize(nnz_l, 0.0); }
        if self.d.len() != n {
            self.d.resize(n, 0.0); self.l_cur.resize(n, 0); self.y.resize(n, 0.0); self.y.fill(0.0);
            self.pat.resize(n, 0); self.flag.resize(n, 0); self.flag.fill(0); self.epoch = 0; self.dirty = false;
        } else if self.dirty { self.y.fill(0.0); self.flag.fill(0); self.epoch = 0; self.dirty = false; }
    }

    /// Zero-alloc FP32 SQD factorization directly into `self` (`tol32 = 1e-6_f32` avoids FP32 false-positives).
    pub fn factorize_in_place(
        &mut self, sym: &SqdSymbolic, ap_vals: &[f64], dual_start: Option<usize>, pivot_tol: f64,
    ) -> Result<Inertia, String> {
        self.ensure_for(sym);
        let n = sym.n;
        self.l_cur.copy_from_slice(&sym.l_p[..n]);
        let (ap_p, ap_i, l_p, l_i) = (&sym.pattern.ap_col_ptr, &sym.pattern.ap_row_idx, &sym.l_p, &sym.l_i_u32);
        let (mut pos, mut neg, mut zero) = (0usize, 0usize, 0usize);
        let tol32 = (pivot_tol as f32).max(1e-6_f32);
        self.dirty = true;
        for k in 0..n {
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 { self.flag.fill(0); self.epoch = 1; }
            let (mark, mut top) = (self.epoch, n);
            self.y[k] = 0.0; self.flag[k] = mark;
            for p in ap_p[k]..ap_p[k + 1] {
                let mut i = ap_i[p];
                if i <= k {
                    self.y[i] += ap_vals[p] as f32;
                    let mut len = 0usize;
                    while self.flag[i] != mark {
                        self.pat[len] = i; len += 1; self.flag[i] = mark;
                        i = sym.parent[i];
                        if i == usize::MAX { break; }
                    }
                    while len > 0 { len -= 1; top -= 1; self.pat[top] = self.pat[len]; }
                }
            }
            let mut dk = self.y[k]; self.y[k] = 0.0;
            for &i in &self.pat[top..n] {
                let yi = self.y[i]; self.y[i] = 0.0;
                let mut cur_i = self.l_cur[i];
                while cur_i < l_p[i + 1] && (l_i[cur_i] as usize) < k { self.l_x[cur_i] = 0.0; cur_i += 1; }
                for p in l_p[i]..cur_i { self.y[l_i[p] as usize] -= self.l_x[p] * yi; }
                let l_ki = yi / self.d[i];
                dk -= l_ki * yi;
                self.l_x[cur_i] = l_ki; self.l_cur[i] = cur_i + 1;
            }
            if !dk.is_finite() { return Err(format!("SQD-f32 pivot {k} became non-finite")); }
            if let Some(nx_free) = dual_start {
                if sym.perm[k] >= nx_free && dk.abs() <= tol32 { neg += 1; self.d[k] = -tol32; continue; }
            }
            if dk.abs() <= tol32 { zero += 1; dk = if dk >= 0.0 { tol32 } else { -tol32 }; }
            else if dk > 0.0 { pos += 1; } else { neg += 1; }
            self.d[k] = dk;
        }
        self.inertia = Inertia { pos, neg, zero };
        self.dirty = false;
        Ok(self.inertia)
    }
}

pub struct SqdFactorF32View<'a> { pub sym: &'a SqdSymbolic, pub ws: &'a SqdF32Workspace }
impl PrecondSolve for SqdFactorF32View<'_> {
    fn n(&self) -> usize { self.sym.n }
    fn solve_in_place(&self, rhs: &[f64], out: &mut [f64], buf: &mut [f64]) {
        solve_f32_slices(&self.sym.perm, &self.sym.l_p, &self.sym.l_i_u32, &self.ws.l_x, &self.ws.d, rhs, out, buf);
    }
}

/// Owned compact FP32 SQD factor (`l_i: Vec<u32>`, `l_x: Vec<f32>`, `d: Vec<f32>` — 8 B/nnz).
#[derive(Debug, Clone)]
pub struct SqdFactorF32 {
    pub n: usize, pub perm: Vec<usize>, pub l_p: Vec<usize>,
    pub l_i: Vec<u32>, pub l_x: Vec<f32>, pub d: Vec<f32>, pub inertia: Inertia,
}

impl SqdFactorF32 {
    pub fn factorize_from_symbolic(sym: &SqdSymbolic, ap_vals: &[f64], pivot_tol: f64) -> Result<Self, String> {
        let mut ws = SqdF32Workspace::default();
        let inertia = ws.factorize_in_place(sym, ap_vals, None, pivot_tol)?;
        Ok(Self { n: sym.n, perm: sym.perm.clone(), l_p: sym.l_p.clone(), l_i: sym.l_i_u32.clone(), l_x: ws.l_x, d: ws.d, inertia })
    }
}

impl PrecondSolve for SqdFactorF32 {
    fn n(&self) -> usize { self.n }
    fn solve_in_place(&self, rhs: &[f64], out: &mut [f64], buf: &mut [f64]) {
        solve_f32_slices(&self.perm, &self.l_p, &self.l_i, &self.l_x, &self.d, rhs, out, buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_f32_slices(perm: &[usize], l_p: &[usize], l_i: &[u32], l_x: &[f32], d: &[f32], rhs: &[f64], out: &mut [f64], buf: &mut [f64]) {
    let n = perm.len();
    let scale = rhs.iter().fold(0.0f64, |m, &v| crate::sparse::nan_max(m, v.abs()));
    if !scale.is_finite() { out.fill(f64::NAN); return; }
    if scale == 0.0 { out.fill(0.0); return; }
    let inv_scale = 1.0 / scale;
    for (new_i, &old_i) in perm.iter().enumerate() { buf[new_i] = f64::from((rhs[old_i] * inv_scale) as f32); }
    for j in 0..n {
        let xj = buf[j] as f32;
        if xj != 0.0 {
            for p in l_p[j]..l_p[j + 1] {
                let row = l_i[p] as usize;
                buf[row] = f64::from((buf[row] as f32) - l_x[p] * xj);
            }
        }
    }
    for j in 0..n { buf[j] = f64::from((buf[j] as f32) / d[j]); }
    for j in (0..n).rev() {
        let mut s = buf[j] as f32;
        for p in l_p[j]..l_p[j + 1] { s -= l_x[p] * (buf[l_i[p] as usize] as f32); }
        buf[j] = f64::from(s);
    }
    for (new_i, &old_i) in perm.iter().enumerate() { out[old_i] = buf[new_i] * scale; }
}
