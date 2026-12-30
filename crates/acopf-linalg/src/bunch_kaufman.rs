use crate::sqd_factor::Inertia;

/// Dense symmetric Bunch-Kaufman `P^T A P = L D L^T` with scale-invariant 1x1 and 2x2 block pivots.
#[derive(Debug, Clone)]
pub struct BunchKaufman {
    k: usize,
    perm: Vec<usize>,
    l: Vec<f64>,
    blocks: Vec<PivotBlock>,
    pub inertia: Inertia,
}

#[derive(Debug, Clone, Copy)]
enum PivotBlock {
    One { idx: usize, d: f64 },
    Two { idx: usize, a: f64, b: f64, c: f64 },
}

impl BunchKaufman {
    pub fn factorize(a_in: &[f64], k: usize, tol: f64) -> Result<Self, String> {
        let mut a = a_in.to_vec();
        let a_norm = a.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-300);
        let tol_eff = (tol * a_norm).max(f64::EPSILON * a_norm);
        let mut l = vec![0.0; k * k];
        for i in 0..k { l[i * k + i] = 1.0; }
        let mut perm: Vec<usize> = (0..k).collect();
        let mut blocks = Vec::new();
        let (mut pos, mut neg, mut zero) = (0usize, 0usize, 0usize);
        let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;

        let mut j = 0usize;
        while j < k {
            let ajj = a[j * k + j].abs();
            if !ajj.is_finite() { return Err("non-finite BK diagonal entry".into()); }
            let (mut r, mut lambda) = (j, 0.0f64);
            for i in (j + 1)..k {
                let v = a[i * k + j].abs();
                if !v.is_finite() { return Err("non-finite BK off-diagonal entry".into()); }
                if v > lambda { lambda = v; r = i; }
            }
            if ajj.max(lambda) <= tol_eff {
                zero += 1;
                blocks.push(PivotBlock::One { idx: j, d: if a[j * k + j] >= 0.0 { tol_eff } else { -tol_eff } });
                j += 1; continue;
            }
            let mut use_1x1 = ajj >= alpha * lambda || j + 1 >= k;
            if !use_1x1 {
                let mut sigma = 0.0f64;
                for i in j..k { if i != r { sigma = sigma.max(a[i * k + r].abs()); } }
                if ajj * sigma >= alpha * lambda * lambda {
                    use_1x1 = true;
                } else if a[r * k + r].abs() >= alpha * sigma {
                    swap_sym(&mut a, &mut l, &mut perm, k, j, r, j);
                    use_1x1 = true;
                }
            }
            if use_1x1 {
                let dj = a[j * k + j];
                if !dj.is_finite() { return Err("non-finite BK 1x1 pivot".into()); }
                if dj > 0.0 { pos += 1; } else { neg += 1; }
                blocks.push(PivotBlock::One { idx: j, d: dj });
                for i in (j + 1)..k { l[i * k + j] = a[i * k + j] / dj; }
                for i in (j + 1)..k {
                    let lij_dj = a[i * k + j];
                    for m in i..k { let u = lij_dj * l[m * k + j]; a[m * k + i] -= u; a[i * k + m] = a[m * k + i]; }
                }
                j += 1;
            } else {
                if r != j + 1 { swap_sym(&mut a, &mut l, &mut perm, k, j + 1, r, j); }
                let (e00, e10, e11) = (a[j * k + j], a[(j + 1) * k + j], a[(j + 1) * k + (j + 1)]);
                let e_scale = e00.abs().max(e11.abs()).max(e10.abs()).max(tol_eff);
                let (s00, s10, s11) = (e00 / e_scale, e10 / e_scale, e11 / e_scale);
                let sdet = s00 * s11 - s10 * s10;
                if !sdet.is_finite() || sdet.abs() <= tol_eff / e_scale { return Err("singular 2x2 Bunch-Kaufman pivot".into()); }
                if sdet < 0.0 { pos += 1; neg += 1; } else if s00 + s11 > 0.0 { pos += 2; } else { neg += 2; }
                blocks.push(PivotBlock::Two { idx: j, a: e00, b: e10, c: e11 });
                let inv_det = 1.0 / (sdet * e_scale);
                for i in (j + 2)..k {
                    let (v0, v1) = (a[i * k + j], a[i * k + j + 1]);
                    l[i * k + j] = (s11 * v0 - s10 * v1) * inv_det;
                    l[i * k + j + 1] = (-s10 * v0 + s00 * v1) * inv_det;
                }
                for i in (j + 2)..k {
                    let (v0, v1) = (a[i * k + j], a[i * k + j + 1]);
                    for m in i..k { let u = v0 * l[m * k + j] + v1 * l[m * k + j + 1]; a[m * k + i] -= u; a[i * k + m] = a[m * k + i]; }
                }
                j += 2;
            }
        }
        Ok(Self { k, perm, l, blocks, inertia: Inertia { pos, neg, zero } })
    }

    /// Zero-allocation in-place solve using caller-provided `x` scratch (`len >= k`).
    pub fn solve_in_place(&self, rhs: &[f64], out: &mut [f64], x: &mut [f64]) {
        let k = self.k;
        for (i, &p) in self.perm.iter().enumerate() { x[i] = rhs[p]; }
        for j in 0..k {
            let xj = x[j];
            for i in (j + 1)..k { x[i] -= self.l[i * k + j] * xj; }
        }
        for &blk in &self.blocks {
            match blk {
                PivotBlock::One { idx, d } => x[idx] /= d,
                PivotBlock::Two { idx, a, b, c } => {
                    let sc = a.abs().max(c.abs()).max(b.abs()).max(1e-300);
                    let (sa, sb, sc2) = (a / sc, b / sc, c / sc);
                    let (inv, x0, x1) = (1.0 / ((sa * sc2 - sb * sb) * sc), x[idx], x[idx + 1]);
                    x[idx] = (sc2 * x0 - sb * x1) * inv; x[idx + 1] = (-sb * x0 + sa * x1) * inv;
                }
            }
        }
        for j in (0..k).rev() {
            let mut s = x[j];
            for i in (j + 1)..k { s -= self.l[i * k + j] * x[i]; }
            x[j] = s;
        }
        for (i, &p) in self.perm.iter().enumerate() { out[p] = x[i]; }
    }

    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let (mut out, mut x) = (vec![0.0; self.k], vec![0.0; self.k]);
        self.solve_in_place(rhs, &mut out, &mut x);
        out
    }
}

fn swap_sym(a: &mut [f64], l: &mut [f64], perm: &mut [usize], k: usize, p: usize, q: usize, cols: usize) {
    perm.swap(p, q);
    for col in 0..k { a.swap(p * k + col, q * k + col); }
    for row in 0..k { a.swap(row * k + p, row * k + q); }
    for col in 0..cols { l.swap(p * k + col, q * k + col); }
}
