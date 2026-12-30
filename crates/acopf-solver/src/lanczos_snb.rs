use acopf_linalg::{scale_vec_pow2, Pow2Scaling, PrecondSolve};

/// Shift-Invert Lanczos eigenpair & participation-ratio diagnosis for Saddle-Node Bifurcation (SNB).
#[derive(Debug, Clone)]
pub struct SnbEigenAnalysis {
    pub lambda_min: f64, pub eigenvector: Vec<f64>, pub bus_energy: Vec<f64>,
    pub ipr: f64, pub n_eff: f64, pub is_local_snb: bool, pub lanczos_steps: usize,
}
pub fn shift_invert_lanczos_snb<P: PrecondSolve>(precond: &P, n_buses: usize, k_steps: usize, seed: u64) -> SnbEigenAnalysis {
    shift_invert_lanczos_snb_mapped(precond, n_buses, None, k_steps, seed)
}
pub fn shift_invert_lanczos_snb_mapped<P: PrecondSolve>(
    precond: &P, n_buses: usize, kkt_to_bus: Option<&[Option<usize>]>, k_steps: usize, seed: u64,
) -> SnbEigenAnalysis {
    shift_invert_lanczos_snb_scaled(precond, n_buses, kkt_to_bus, None, k_steps, seed)
}

/// Shift-Invert Lanczos with optional `D_ruiz` unscaling of `v1` before bus-energy / IPR computation.
pub fn shift_invert_lanczos_snb_scaled<P: PrecondSolve>(
    precond: &P, n_buses: usize, kkt_to_bus: Option<&[Option<usize>]>,
    ruiz: Option<&Pow2Scaling>, k_steps: usize, seed: u64,
) -> SnbEigenAnalysis {
    let n = precond.n();
    let k_max = k_steps.clamp(4, 16).min(n.max(1));
    if n == 0 {
        return SnbEigenAnalysis {
            lambda_min: 0.0, eigenvector: Vec::new(), bus_energy: Vec::new(),
            ipr: 1.0, n_eff: 1.0, is_local_snb: true, lanczos_steps: 0,
        };
    }

    // Deterministic Rademacher-like normalized starting vector from `seed`
    let mut q_vecs: Vec<Vec<f64>> = Vec::with_capacity(k_max + 1);
    let mut q0 = vec![0.0; n];
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for v in &mut q0 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = if (s >> 63) == 0 { 1.0 } else { -1.0 };
    }
    let inv_n0 = 1.0 / (n as f64).sqrt();
    for v in &mut q0 { *v *= inv_n0; }
    q_vecs.push(q0);

    let (mut alpha, mut beta) = (Vec::with_capacity(k_max), Vec::with_capacity(k_max));
    let (mut w, mut buf) = (vec![0.0; n], vec![0.0; n]);

    for j in 0..k_max {
        precond.solve_in_place(&q_vecs[j], &mut w, &mut buf);
        let aj: f64 = q_vecs[j].iter().zip(&w).map(|(a, b)| a * b).sum();
        alpha.push(aj);
        for q_prev in &q_vecs {
            let h: f64 = q_prev.iter().zip(&w).map(|(a, b)| a * b).sum();
            for (wi, &qi) in w.iter_mut().zip(q_prev) { *wi -= h * qi; }
        }
        let bj = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        if bj <= 1e-14 || !bj.is_finite() { break; }
        beta.push(bj);
        let inv_b = 1.0 / bj;
        q_vecs.push(w.iter().map(|&v| v * inv_b).collect());
    }

    let m = alpha.len();
    let (ritz_vals, ritz_vecs) = jacobi_tridiag_eig(&alpha, &beta);
    let best = (0..m).max_by(|&a, &b| ritz_vals[a].abs().total_cmp(&ritz_vals[b].abs())).unwrap_or(0);
    let theta_max = ritz_vals[best];
    let lambda_min = if theta_max.abs() > 1e-30 { 1.0 / theta_max } else { f64::INFINITY };

    let mut v1 = vec![0.0; n];
    for j in 0..m {
        let cj = ritz_vecs[j * m + best];
        for (vi, &qj) in v1.iter_mut().zip(&q_vecs[j]) { *vi += cj * qj; }
    }
    if let Some(sc) = ruiz { if sc.exponents.len() == n { v1 = scale_vec_pow2(&v1, sc); } }
    let norm2: f64 = v1.iter().map(|v| v * v).sum();
    if norm2 > 0.0 { let inv = 1.0 / norm2.sqrt(); for v in &mut v1 { *v *= inv; } }

    let nb = n_buses.max(1);
    let mut bus_e = vec![0.0f64; nb];
    if let Some(map) = kkt_to_bus {
        for (idx, &val) in v1.iter().enumerate() {
            if let Some(b) = map.get(idx).copied().flatten() { if b < nb { bus_e[b] += val * val; } }
        }
    } else {
        for (idx, &val) in v1.iter().enumerate() { bus_e[idx % nb] += val * val; }
    }
    let sum_e: f64 = bus_e.iter().sum::<f64>().max(1e-30);
    let sum_e2: f64 = bus_e.iter().map(|&e| e * e).sum();
    let ipr = (sum_e2 / (sum_e * sum_e)).clamp(1.0 / (nb as f64), 1.0);
    let n_eff = 1.0 / ipr;
    let is_local_snb = n_eff.ln() / (nb as f64).max(2.0).ln() < 0.5;

    SnbEigenAnalysis { lambda_min, eigenvector: v1, bus_energy: bus_e, ipr, n_eff, is_local_snb, lanczos_steps: m }
}

/// Cyclic Jacobi eigensolver for tiny `m x m` (`m <= 16`) symmetric tridiagonal matrices.
fn jacobi_tridiag_eig(alpha: &[f64], beta: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let m = alpha.len();
    let (mut a, mut v) = (vec![0.0; m * m], vec![0.0; m * m]);
    for i in 0..m {
        a[i * m + i] = alpha[i]; v[i * m + i] = 1.0;
        if i + 1 < m && i < beta.len() { a[i * m + i + 1] = beta[i]; a[(i + 1) * m + i] = beta[i]; }
    }
    for _ in 0..40 {
        let mut max_off = 0.0f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() < 1e-14 { continue; }
                let tau = (a[q * m + q] - a[p * m + p]) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
                let (c, s) = (1.0 / (1.0 + t * t).sqrt(), t / (1.0 + t * t).sqrt());
                a[p * m + p] -= t * apq; a[q * m + q] += t * apq; a[p * m + q] = 0.0; a[q * m + p] = 0.0;
                for r in 0..m {
                    if r != p && r != q {
                        let (arp, arq) = (a[r * m + p], a[r * m + q]);
                        a[r * m + p] = c * arp - s * arq; a[p * m + r] = a[r * m + p];
                        a[r * m + q] = s * arp + c * arq; a[q * m + r] = a[r * m + q];
                    }
                    let (vrp, vrq) = (v[r * m + p], v[r * m + q]);
                    v[r * m + p] = c * vrp - s * vrq; v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-13 { break; }
    }
    ((0..m).map(|i| a[i * m + i]).collect(), v)
}
