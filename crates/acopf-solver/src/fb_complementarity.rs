#[derive(Debug, Clone, Copy)]
pub struct FbBoxEval {
    pub value: f64,
    pub d_dq: f64,
    pub d_dw: f64,
}

/// Cancellation-free `1 - a / sqrt(a^2 + b^2 + e2)` avoiding catastrophic loss when `a > 0`.
#[inline]
fn one_minus_a_over_r(a: f64, b: f64, e2: f64, r: f64) -> f64 {
    if a >= 0.0 {
        (b * b + e2) / (r * (r + a))
    } else {
        1.0 - a / r
    }
}

/// P3 Unsplit Smooth Fischer-Burmeister PV/PQ box complementarity:
/// `Psi_box^eps(q, w) = -phi_eps(q - qmin, -phi_eps(qmax - q, -w))`.
/// Strictly negative partial derivatives everywhere (`d_dq < 0`, `d_dw < 0` for `eps > 0`).
pub fn fischer_burmeister_box(q: f64, qmin: f64, qmax: f64, w: f64, eps: f64) -> FbBoxEval {
    let e2 = eps * eps;
    let (a1, b1) = (qmax - q, -w);
    let r1 = (a1 * a1 + b1 * b1 + e2).sqrt();
    let phi1 = a1 + b1 - r1;
    let dphi1_dq = -one_minus_a_over_r(a1, b1, e2, r1);
    let dphi1_dw = -one_minus_a_over_r(b1, a1, e2, r1);

    let (a2, b2) = (q - qmin, -phi1);
    let r2 = (a2 * a2 + b2 * b2 + e2).sqrt();
    let val = a2 + b2 - r2;
    let da2 = one_minus_a_over_r(a2, b2, e2, r2);
    let db2 = one_minus_a_over_r(b2, a2, e2, r2);

    FbBoxEval {
        value: -val,
        d_dq: -(da2 - db2 * dphi1_dq),
        d_dw: -(-db2 * dphi1_dw),
    }
}
