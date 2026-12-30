//! Deterministic bottom-up Schur-complement separator initializer for Chordal Shor ALM (`WP-3` / `G1`, `0 unsafe`).
use crate::h1_neg_lmp::DualMoat;
use crate::p1_chordal::ChordalTree;
use crate::p1_shor_alm_eval::{assemble_clique_matrices, AlmLayout, CliqueWs};
use acopf_core::GridNetwork;

/// Initializes separator consensus multipliers `y[sep_off[c]..]` via exact bottom-up Schur elimination
/// (`1x1` fast path for `|I|==1`, regularized Hermitian Cholesky for `|I|>1`).
/// Preserves `sum_c E_c^T M_c = M_global` identically while making PD-interior child cliques PSD at `outer=0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn init_chordal_separators(net: &GridNetwork, tree: &ChordalTree, lay: &AlmLayout, moat: &DualMoat, y: &mut [f64], ws: &mut CliqueWs) {
    if tree.cliques.len() <= 1 { return; }
    let _ = assemble_clique_matrices(net, tree, lay, moat, y, ws);
    let mut is_sep = Vec::new();
    let (mut interior, mut l_re, mut l_im, mut z_re, mut z_im) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for &c in tree.order.iter().rev() {
        let Some(p) = tree.parent[c] else { continue; };
        let (sep, kc, kp) = (&tree.seps[c], tree.cliques[c].len(), tree.cliques[p].len());
        let ns = sep.len();
        if ns == 0 || ns >= kc { continue; }
        is_sep.clear(); is_sep.resize(kc, false);
        for &(ca, _) in sep { is_sep[ca] = true; }
        interior.clear();
        for i in 0..kc { if !is_sep[i] { interior.push(i); } }
        let ni = interior.len();
        if ni == 0 { continue; }

        let mut scale = 1e-6f64;
        for &ii in &interior { scale = scale.max(ws.m_re[c][ii * kc + ii].abs()); }
        let (mut d_re, mut d_im) = (vec![0.0f64; ns * ns], vec![0.0f64; ns * ns]);
        let mut ok = true;

        if ni == 1 {
            let (i0, d) = (interior[0], ws.m_re[c][interior[0] * kc + interior[0]]);
            if !d.is_finite() || d <= 1e-2 * scale { continue; }
            let inv_d = 1.0 / d;
            for a in 0..ns {
                let ca = sep[a].0;
                let (ar, ai) = (ws.m_re[c][ca * kc + i0], ws.m_im[c][ca * kc + i0]);
                for b in a..ns {
                    let cb = sep[b].0;
                    let (br, bi) = (ws.m_re[c][cb * kc + i0], ws.m_im[c][cb * kc + i0]);
                    d_re[a * ns + b] = inv_d * (ar * br + ai * bi);
                    d_im[a * ns + b] = inv_d * (ai * br - ar * bi);
                }
            }
        } else {
            l_re.clear(); l_re.resize(ni * ni, 0.0); l_im.clear(); l_im.resize(ni * ni, 0.0);
            let piv_min = (1e-2 * scale).max(1e-6);
            for j in 0..ni {
                let ij = interior[j];
                let mut diag = ws.m_re[c][ij * kc + ij];
                for t in 0..j { let (lr, li) = (l_re[j * ni + t], l_im[j * ni + t]); diag -= lr * lr + li * li; }
                if !diag.is_finite() || diag < -1e-2 * scale { ok = false; break; }
                let ljj = diag.max(piv_min).sqrt();
                let inv_ljj = 1.0 / ljj;
                l_re[j * ni + j] = ljj;
                for i in j + 1..ni {
                    let ii = interior[i];
                    let (mut sr, mut si) = (ws.m_re[c][ii * kc + ij], ws.m_im[c][ii * kc + ij]);
                    for t in 0..j {
                        let (ar, ai, br, bi) = (l_re[i * ni + t], l_im[i * ni + t], l_re[j * ni + t], l_im[j * ni + t]);
                        sr -= ar * br + ai * bi; si -= ai * br - ar * bi;
                    }
                    l_re[i * ni + j] = sr * inv_ljj; l_im[i * ni + j] = si * inv_ljj;
                }
            }
            if !ok { continue; }
            z_re.clear(); z_re.resize(ni * ns, 0.0); z_im.clear(); z_im.resize(ni * ns, 0.0);
            for a in 0..ns {
                let ca = sep[a].0;
                for i in 0..ni {
                    let ii = interior[i];
                    let (mut sr, mut si) = (ws.m_re[c][ii * kc + ca], ws.m_im[c][ii * kc + ca]);
                    for t in 0..i {
                        let (lr, li, zr, zi) = (l_re[i * ni + t], l_im[i * ni + t], z_re[t * ns + a], z_im[t * ns + a]);
                        sr -= lr * zr - li * zi; si -= lr * zi + li * zr;
                    }
                    let inv_l = 1.0 / l_re[i * ni + i];
                    z_re[i * ns + a] = sr * inv_l; z_im[i * ns + a] = si * inv_l;
                }
            }
            for a in 0..ns {
                for b in a..ns {
                    let (mut sr, mut si) = (0.0, 0.0);
                    for t in 0..ni {
                        let (ar, ai, br, bi) = (z_re[t * ns + a], z_im[t * ns + a], z_re[t * ns + b], z_im[t * ns + b]);
                        sr += ar * br + ai * bi; si += ar * bi - ai * br;
                    }
                    d_re[a * ns + b] = sr; d_im[a * ns + b] = si;
                }
            }
        }
        let max_s = d_re.iter().chain(&d_im).fold(0.0f64, |m, &v| if v.is_finite() { m.max(v.abs()) } else { f64::INFINITY });
        if !max_s.is_finite() || max_s > 20.0 * scale { continue; }
        let mut off = lay.sep_off[c];
        for a in 0..ns {
            let (ca, pa) = sep[a];
            let sh_d = d_re[a * ns + a] - ws.m_re[c][ca * kc + ca];
            y[off] = sh_d; off += 1;
            ws.m_re[c][ca * kc + ca] += sh_d; ws.m_re[p][pa * kp + pa] -= sh_d;
            for b in a + 1..ns {
                let (cb, pb) = sep[b];
                let (vr, vi) = (d_re[a * ns + b] - ws.m_re[c][ca * kc + cb], d_im[a * ns + b] - ws.m_im[c][ca * kc + cb]);
                y[off] = vr; y[off + 1] = vi; off += 2;
                ws.m_re[c][ca * kc + cb] += vr; ws.m_re[c][cb * kc + ca] += vr; ws.m_im[c][ca * kc + cb] += vi; ws.m_im[c][cb * kc + ca] -= vi;
                ws.m_re[p][pa * kp + pb] -= vr; ws.m_re[p][pb * kp + pa] -= vr; ws.m_im[p][pa * kp + pb] -= vi; ws.m_im[p][pb * kp + pa] += vi;
            }
        }
    }
}

#[inline]
pub(crate) fn proj_ball(sp: f64, sq: f64, gp: f64, gq: f64, eps: f64, r: f64) -> (f64, f64) {
    let (vp, vq) = (sp - gp / eps, sq - gq / eps); let n = vp.hypot(vq); let sc = if n > r { r / n } else { 1.0 }; (vp * sc, vq * sc)
}
pub(crate) fn init_alm_s_bar_and_th(net: &GridNetwork, sol: &acopf_core::AcOpfSolution, lay: &AlmLayout, th_dual0: &[(f64, f64, f64, f64)], inv_s: f64, y: &mut [f64]) -> Vec<[f64; 4]> {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    let kkt_ref = sol.kkt.as_ref().filter(|k| k.lambda_th_f.len() == ne && k.lambda_th_t.len() == ne && sol.vm.len() == nb);
    let mut s_bar = Vec::with_capacity(lay.act_th.len());
    for (k, &e) in lay.act_th.iter().enumerate() {
        let br = &net.branches[e];
        let (vu, vv, tu, tv) = if sol.vm.len() == nb && sol.va.len() == nb { (sol.vm[br.from_idx], sol.vm[br.to_idx], sol.va[br.from_idx], sol.va[br.to_idx]) } else { (1.0, 1.0, 0.0, 0.0) };
        let fl = acopf_core::branch_flows(br, vu, vv, tu, tv);
        let (sf, st) = ({ let n = fl.p_f.hypot(fl.q_f); if n > br.rate_a { br.rate_a / n } else { 1.0 } }, { let n = fl.p_t.hypot(fl.q_t); if n > br.rate_a { br.rate_a / n } else { 1.0 } });
        s_bar.push([fl.p_f * sf, fl.q_f * sf, fl.p_t * st, fl.q_t * st]);
        let (mut a, mut b, mut c, mut d) = th_dual0.get(e).copied().unwrap_or((0.0, 0.0, 0.0, 0.0));
        if let (Some(kc), Some(kr)) = (lay.cur_pos[e], kkt_ref) { let (lf, lt) = (kr.lambda_th_f[e].max(0.0), kr.lambda_th_t[e].max(0.0)); if lf > 1e-12 || lt > 1e-12 { y[lay.o_c + 2 * kc] = 0.5 * lf * vu * vu * inv_s; y[lay.o_c + 2 * kc + 1] = 0.5 * lt * vv * vv * inv_s; a *= 0.5; b *= 0.5; c *= 0.5; d *= 0.5; } }
        y[lay.o_th + 4 * k] = a * inv_s; y[lay.o_th + 4 * k + 1] = b * inv_s; y[lay.o_th + 4 * k + 2] = c * inv_s; y[lay.o_th + 4 * k + 3] = d * inv_s;
    }
    s_bar
}
