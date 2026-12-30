//! Pure-Rust Hermitian Householder tridiagonalization + implicit Wilkinson QR eigensolver (`M4`/`WP-C`, `0 unsafe`).
//! Zero-allocation `HermitianEigScratch` + closed-form `1x1`/`2x2` analytic fast paths.

#[derive(Default)]
pub struct HermitianEigScratch {
    ar: Vec<f64>, ai: Vec<f64>, qr: Vec<f64>, qi: Vec<f64>,
    d: Vec<f64>, e: Vec<f64>, vr: Vec<f64>, vi: Vec<f64>, pr: Vec<f64>, pi: Vec<f64>,
}

impl HermitianEigScratch {
    pub fn ensure(&mut self, n: usize) {
        let nn = n * n;
        if self.ar.len() < nn { self.ar.resize(nn, 0.0); self.ai.resize(nn, 0.0); self.qr.resize(nn, 0.0); self.qi.resize(nn, 0.0); }
        if self.d.len() < n { self.d.resize(n, 0.0); self.e.resize(n, 0.0); self.vr.resize(n, 0.0); self.vi.resize(n, 0.0); self.pr.resize(n, 0.0); self.pi.resize(n, 0.0); }
    }
}

/// Zero-alloc `[M]_-` projection of an `n x n` Hermitian matrix. Returns `(0.5 * ||[M]_-||_F^2, lam_min)`.
pub fn hermitian_neg_part_sq_in_place(
    n: usize, m_re: &[f64], m_im: &[f64], gr: &mut [f64], gi: &mut [f64], ws: &mut HermitianEigScratch,
) -> (f64, f64) {
    let nn = n * n;
    gr[..nn].fill(0.0); gi[..nn].fill(0.0);
    if n == 0 { return (0.0, 0.0); }
    if n == 1 { let a = m_re[0]; return if a < 0.0 && a.is_finite() { gr[0] = a; (0.5 * a * a, a) } else { (0.0, a) }; }
    if n == 2 {
        let (a, d, br, bi) = (m_re[0], m_re[3], m_re[1], m_im[1]);
        let (tr, disc) = (a + d, ((a - d) * (a - d) + 4.0 * (br * br + bi * bi)).sqrt());
        let (l1, l2) = (0.5 * (tr - disc), 0.5 * (tr + disc));
        if l1 >= 0.0 || !l1.is_finite() { return (0.0, l1); }
        if l2 < 0.0 { gr[..4].copy_from_slice(&m_re[..4]); gi[..4].copy_from_slice(&m_im[..4]); return (0.5 * (l1 * l1 + l2 * l2), l1); }
        if disc > 1e-30 { let s = l1 / disc; gr[0] = s * (l2 - a); gr[3] = s * (l2 - d); gr[1] = -s * br; gr[2] = -s * br; gi[1] = -s * bi; gi[2] = s * bi; }
        return (0.5 * l1 * l1, l1);
    }
    ws.ensure(n);
    ws.ar[..nn].copy_from_slice(&m_re[..nn]); ws.ai[..nn].copy_from_slice(&m_im[..nn]);
    ws.qr[..nn].fill(0.0); ws.qi[..nn].fill(0.0);
    for i in 0..n { ws.qr[i * n + i] = 1.0; }
    let (ar, ai, qr, qi) = (&mut ws.ar[..nn], &mut ws.ai[..nn], &mut ws.qr[..nn], &mut ws.qi[..nn]);
    let (d, e, vr, vi, pr, pi) = (&mut ws.d[..n], &mut ws.e[..n], &mut ws.vr[..n], &mut ws.vi[..n], &mut ws.pr[..n], &mut ws.pi[..n]);
    e.fill(0.0);

    for k in 0..n - 1 {
        let (mut norm2, mut phase_r, mut phase_i) = (0.0f64, 1.0f64, 0.0f64);
        for i in k + 1..n { let (xr, xi) = (ar[i * n + k], ai[i * n + k]); norm2 += xr * xr + xi * xi; }
        let alpha = norm2.sqrt();
        if alpha <= 1e-30 { e[k] = 0.0; continue; }
        let (x0r, x0i) = (ar[(k + 1) * n + k], ai[(k + 1) * n + k]);
        let r0 = x0r.hypot(x0i);
        if r0 > 1e-30 { phase_r = x0r / r0; phase_i = x0i / r0; }
        e[k] = -alpha;
        vr[k + 1] = x0r + alpha * phase_r; vi[k + 1] = x0i + alpha * phase_i;
        for i in k + 2..n { vr[i] = ar[i * n + k]; vi[i] = ai[i * n + k]; }
        let v_n2: f64 = (k + 1..n).map(|i| vr[i] * vr[i] + vi[i] * vi[i]).sum();
        if v_n2 <= 1e-30 { continue; }
        let beta = 2.0 / v_n2;
        for i in k + 1..n {
            let (mut sr, mut si) = (0.0, 0.0);
            for j in k + 1..n { let (ajr, aji) = (ar[i * n + j], ai[i * n + j]); sr += ajr * vr[j] - aji * vi[j]; si += ajr * vi[j] + aji * vr[j]; }
            pr[i] = beta * sr; pi[i] = beta * si;
        }
        let c = 0.5 * beta * (k + 1..n).map(|i| vr[i] * pr[i] + vi[i] * pi[i]).sum::<f64>();
        for i in k + 1..n { pr[i] -= c * vr[i]; pi[i] -= c * vi[i]; }
        for i in k + 1..n {
            for j in k + 1..n {
                ar[i * n + j] -= vr[i] * pr[j] + vi[i] * pi[j] + pr[i] * vr[j] + pi[i] * vi[j];
                ai[i * n + j] -= vi[i] * pr[j] - vr[i] * pi[j] + pi[i] * vr[j] - pr[i] * vi[j];
            }
        }
        for i in 0..n {
            let (mut sr, mut si) = (0.0, 0.0);
            for j in k + 1..n { sr += qr[i * n + j] * vr[j] - qi[i * n + j] * vi[j]; si += qr[i * n + j] * vi[j] + qi[i * n + j] * vr[j]; }
            let (br, bi) = (beta * sr, beta * si);
            for j in k + 1..n { qr[i * n + j] -= br * vr[j] + bi * vi[j]; qi[i * n + j] -= bi * vr[j] - br * vi[j]; }
        }
        if r0 > 1e-30 {
            let (pr_c, pi_c) = (phase_r, -phase_i);
            for j in k + 1..n { let (tr, ti) = (ar[(k + 1) * n + j], ai[(k + 1) * n + j]); ar[(k + 1) * n + j] = tr * pr_c - ti * pi_c; ai[(k + 1) * n + j] = tr * pi_c + ti * pr_c; }
            for i in k + 1..n { let (tr, ti) = (ar[i * n + k + 1], ai[i * n + k + 1]); ar[i * n + k + 1] = tr * phase_r - ti * phase_i; ai[i * n + k + 1] = tr * phase_i + ti * phase_r; }
            for i in 0..n { let (tr, ti) = (qr[i * n + k + 1], qi[i * n + k + 1]); qr[i * n + k + 1] = tr * phase_r - ti * phase_i; qi[i * n + k + 1] = tr * phase_i + ti * phase_r; }
        }
    }
    for i in 0..n { d[i] = ar[i * n + i]; }
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n && e[m].abs() > 1e-15 * (d[m].abs() + d[m + 1].abs()).max(1e-30) { m += 1; }
            if m == l || iter >= 40 { break; }
            iter += 1;
            let g0 = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut g = d[m] - d[l] + e[l] / (g0 + g0.hypot(1.0).copysign(g0));
            let (mut s, mut c, mut p) = (1.0f64, 1.0f64, 0.0f64);
            for i in (l..m).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let r = f.hypot(g); e[i + 1] = r;
                if r <= 1e-30 { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                let t = (d[i] - g) * s + 2.0 * c * b;
                p = s * t; d[i + 1] = g + p; g = c * t - b;
                for row in 0..n {
                    let (a, br) = (qr[row * n + i], qr[row * n + i + 1]); qr[row * n + i] = c * a - s * br; qr[row * n + i + 1] = s * a + c * br;
                    let (ai0, bi0) = (qi[row * n + i], qi[row * n + i + 1]); qi[row * n + i] = c * ai0 - s * bi0; qi[row * n + i + 1] = s * ai0 + c * bi0;
                }
            }
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    let (mut sq, mut lmin) = (0.0f64, f64::INFINITY);
    for k in 0..n {
        let lam = d[k]; if lam < lmin { lmin = lam; }
        if lam >= 0.0 || !lam.is_finite() { continue; }
        sq += 0.5 * lam * lam;
        for i in 0..n {
            let (uir, uii) = (qr[i * n + k] * lam, qi[i * n + k] * lam);
            for j in 0..n { let (vjr, vji) = (qr[j * n + k], qi[j * n + k]); gr[i * n + j] += uir * vjr + uii * vji; gi[i * n + j] += uii * vjr - uir * vji; }
        }
    }
    (sq, lmin)
}

pub fn hermitian_neg_part_sq(n: usize, m_re: &[f64], m_im: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let (mut gr, mut gi, mut ws) = (vec![0.0; n * n], vec![0.0; n * n], HermitianEigScratch::default());
    let (sq, _) = hermitian_neg_part_sq_in_place(n, m_re, m_im, &mut gr, &mut gi, &mut ws);
    (sq, gr, gi)
}
