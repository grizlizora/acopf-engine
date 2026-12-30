//! Chordal Clique-Tree Dual ALM Objective & Exact Gradient Evaluator (`WP-C`/`WP-3`, `0 unsafe`).
use crate::h1_neg_lmp::DualMoat;
use crate::p1_chordal::ChordalTree;
use crate::p1_edge_cone::edge_lagrangian_coeffs;
use crate::p1_shor_cuts::apply_angle_cut;
use crate::p1_shor_eig::{hermitian_neg_part_sq_in_place, HermitianEigScratch};
use acopf_core::GridNetwork;
use rayon::prelude::*;

pub(crate) struct AlmLayout {
    pub o_lq: usize, pub o_gl: usize, pub o_gh: usize,
    pub o_th: usize, pub o_a: usize, pub o_c: usize, pub o_l: usize, pub o_s: usize, pub dim: usize,
    pub act_th: Vec<usize>, pub act_ang: Vec<usize>, pub act_cur: Vec<usize>, pub act_lnc: Vec<usize>,
    pub lnc_cached: Vec<(f64, f64, f64, f64, f64, f64, f64, f64)>,
    pub th_pos: Vec<Option<usize>>, pub ang_pos: Vec<Option<usize>>, pub cur_pos: Vec<Option<usize>>, pub lnc_pos: Vec<Option<usize>>,
    pub sep_off: Vec<usize>,
}
impl AlmLayout { #[inline] pub fn is_nonneg(&self, j: usize) -> bool { (j >= self.o_gl && j < self.o_th) || (j >= self.o_a && j < self.o_s) } }

pub(crate) struct CliqueWs { pub m_re: Vec<Vec<f64>>, pub m_im: Vec<Vec<f64>>, pub g_re: Vec<Vec<f64>>, pub g_im: Vec<Vec<f64>>, pub eig: HermitianEigScratch, pub eigs: Vec<HermitianEigScratch>, pub sq_buf: Vec<f64> }
impl CliqueWs { pub fn new(tree: &ChordalTree) -> Self { let nc = tree.cliques.len(); let mk = |t: &ChordalTree| t.cliques.iter().map(|c| vec![0.0; c.len() * c.len()]).collect(); Self { m_re: mk(tree), m_im: mk(tree), g_re: mk(tree), g_im: mk(tree), eig: HermitianEigScratch::default(), eigs: (0..nc).map(|_| HermitianEigScratch::default()).collect(), sq_buf: vec![0.0; nc] } } }

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_clique_matrices(net: &GridNetwork, tree: &ChordalTree, lay: &AlmLayout, moat: &DualMoat, yv: &[f64], ws: &mut CliqueWs) -> f64 {
    let mut d_lin = 0.0f64;
    for c in 0..tree.cliques.len() { ws.m_re[c].fill(0.0); ws.m_im[c].fill(0.0); }
    for (i, b) in net.buses.iter().enumerate() {
        let ((c, loc), k) = (tree.bus_owner[i], tree.cliques[tree.bus_owner[i].0].len());
        ws.m_re[c][loc * k + loc] += yv[i] * b.gs - yv[lay.o_lq + i] * b.bs - (yv[lay.o_gl + i] - yv[lay.o_gh + i]);
    }
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let (gpf, gqf, gpt, gqt) = lay.th_pos[e].map_or((0.0, 0.0, 0.0, 0.0), |k| (yv[lay.o_th + 4 * k], yv[lay.o_th + 4 * k + 1], yv[lay.o_th + 4 * k + 2], yv[lay.o_th + 4 * k + 3]));
        let ec = edge_lagrangian_coeffs(br, yv[u] - gpf, yv[lay.o_lq + u] - gqf, yv[v] - gpt, yv[lay.o_lq + v] - gqt);
        let (sp, cp) = br.shift_rad.sin_cos();
        let (mut ac_p, mut as_p) = (ec.a_c * cp - ec.a_s * sp, ec.a_c * sp + ec.a_s * cp);
        if u == v { let (c, loc) = tree.bus_owner[u]; let k = tree.cliques[c].len(); ws.m_re[c][loc * k + loc] += ec.a_i + ec.a_j + ac_p; continue; }
        let Some((c, lu, lv)) = tree.edge_owner[e] else { continue; };
        let (k, mut du, mut dv) = (tree.cliques[c].len(), ec.a_i, ec.a_j);
        if let Some(ka) = lay.ang_pos[e] { apply_angle_cut(e, br, yv[lay.o_a + 2 * ka], yv[lay.o_a + 2 * ka + 1], moat, &mut ac_p, &mut as_p); }
        if let Some(kc) = lay.cur_pos[e] {
            let (mf, mt, g, b, b_sh, inv_t, r2) = (yv[lay.o_c + 2 * kc], yv[lay.o_c + 2 * kc + 1], br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b, 1.0 / br.tap.abs().max(1e-12), br.rate_a * br.rate_a);
            if mf > 0.0 {
                let ((wl, wh), (gf, bf, gft, bft)) = ((moat.v_lo[u].powi(2), moat.v_hi[u].powi(2)), (g * inv_t * inv_t, b_sh * inv_t * inv_t, -inv_t * (g * cp - b * sp), -inv_t * (g * sp + b * cp)));
                du += mf * (gf * gf + bf * bf + r2 / (wl * wh)); dv += mf * (gft * gft + bft * bft); ac_p += 2.0 * mf * (gf * gft + bf * bft); as_p += 2.0 * mf * (gf * bft - bf * gft); d_lin -= mf * r2 * (wl + wh) / (wl * wh);
            }
            if mt > 0.0 {
                let ((wl, wh), (gt, bt, gtf, btf)) = ((moat.v_lo[v].powi(2), moat.v_hi[v].powi(2)), (g, b_sh, -inv_t * (g * cp + b * sp), -inv_t * (-g * sp + b * cp)));
                du += mt * (gtf * gtf + btf * btf); dv += mt * (gt * gt + bt * bt + r2 / (wl * wh)); ac_p += 2.0 * mt * (gtf * gt + btf * bt); as_p += 2.0 * mt * (gtf * bt - btf * gt); d_lin -= mt * r2 * (wl + wh) / (wl * wh);
            }
        }
        if let Some(kl) = lay.lnc_pos[e] { let (m1, m2) = (yv[lay.o_l + 2 * kl], yv[lay.o_l + 2 * kl + 1]); if m1 > 0.0 || m2 > 0.0 { let (cb, sb, k1u, k1v, c1p, k2u, k2v, c2p) = lay.lnc_cached[kl]; du += m1 * k1u + m2 * k2u; dv += m1 * k1v + m2 * k2v; ac_p -= (m1 + m2) * cb; as_p -= (m1 + m2) * sb; d_lin -= m1 * c1p + m2 * c2p; } }
        ws.m_re[c][lu * k + lu] += du; ws.m_re[c][lv * k + lv] += dv; ws.m_re[c][lu * k + lv] += 0.5 * ac_p; ws.m_re[c][lv * k + lu] += 0.5 * ac_p; ws.m_im[c][lu * k + lv] += 0.5 * as_p; ws.m_im[c][lv * k + lu] -= 0.5 * as_p;
    }
    for c in 1..tree.cliques.len() {
        let Some(p) = tree.parent[c] else { continue; };
        let (sep, kc, kp, mut off) = (&tree.seps[c], tree.cliques[c].len(), tree.cliques[p].len(), lay.sep_off[c]);
        for a in 0..sep.len() {
            let (ca, pa, d) = (sep[a].0, sep[a].1, yv[off]); off += 1;
            ws.m_re[c][ca * kc + ca] += d; ws.m_re[p][pa * kp + pa] -= d;
            for b in a + 1..sep.len() {
                let (cb, pb, vr, vi) = (sep[b].0, sep[b].1, yv[off], yv[off + 1]); off += 2;
                ws.m_re[c][ca * kc + cb] += vr; ws.m_re[c][cb * kc + ca] += vr; ws.m_im[c][ca * kc + cb] += vi; ws.m_im[c][cb * kc + ca] -= vi;
                ws.m_re[p][pa * kp + pb] -= vr; ws.m_re[p][pb * kp + pa] -= vr; ws.m_im[p][pa * kp + pb] -= vi; ws.m_im[p][pb * kp + pa] += vi;
            }
        }
    }
    d_lin
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_chordal_alm(net: &GridNetwork, tree: &ChordalTree, lay: &AlmLayout, moat: &DualMoat, yv: &[f64], x_re: &[Vec<f64>], x_im: &[Vec<f64>], p_bar: &[f64], q_bar: &[f64], s_bar: &[[f64; 4]], rho: f64, s_c: f64, eps_g: f64, ws: &mut CliqueWs, grad: &mut [f64]) -> f64 {
    let (inv_s, inv_r) = (1.0 / s_c, 1.0 / rho);
    let mut d_lin = assemble_clique_matrices(net, tree, lay, moat, yv, ws);
    let mut pen_sq = 0.0f64;
    if tree.cliques.len() >= 16 && tree.sum_k3 >= 5_000 && rayon::current_num_threads() > 1 {
        ws.m_re.par_iter_mut().zip(ws.m_im.par_iter_mut()).zip(ws.g_re.par_iter_mut()).zip(ws.g_im.par_iter_mut()).zip(ws.eigs.par_iter_mut()).zip(ws.sq_buf.par_iter_mut()).zip(x_re.par_iter()).zip(x_im.par_iter()).zip(tree.cliques.par_iter())
            .for_each(|((((((((mr, mi), gr), gi), eig), sq), xr), xi), clq)| { for idx in 0..mr.len() { mr[idx] -= inv_r * xr[idx]; mi[idx] -= inv_r * xi[idx]; } *sq = hermitian_neg_part_sq_in_place(clq.len(), mr, mi, gr, gi, eig).0; });
        for &s in &ws.sq_buf { pen_sq += s; }
    } else { for c in 0..tree.cliques.len() { let k = tree.cliques[c].len(); for idx in 0..k * k { ws.m_re[c][idx] -= inv_r * x_re[c][idx]; ws.m_im[c][idx] -= inv_r * x_im[c][idx]; } pen_sq += hermitian_neg_part_sq_in_place(k, &ws.m_re[c], &ws.m_im[c], &mut ws.g_re[c], &mut ws.g_im[c], &mut ws.eig).0; } }
    grad.fill(0.0);
    for (gi, g) in net.generators.iter().enumerate() {
        if !g.status { continue; }
        let (lp, lq, c2, c1, c0, pr, qr) = (yv[g.bus_idx], yv[lay.o_lq + g.bus_idx], g.c2_pu * inv_s, g.c1_pu * inv_s, g.c0 * inv_s, p_bar[gi], q_bar[gi]);
        let (p_opt, q_opt) = (((lp - c1 + eps_g * pr) / (2.0 * c2 + eps_g)).clamp(g.pmin, g.pmax), (qr + lq / eps_g).clamp(g.qmin, g.qmax));
        d_lin += c2 * p_opt * p_opt + (c1 - lp) * p_opt + c0 + 0.5 * eps_g * (p_opt - pr).powi(2) - lq * q_opt + 0.5 * eps_g * (q_opt - qr).powi(2);
        grad[g.bus_idx] += p_opt; grad[lay.o_lq + g.bus_idx] += q_opt;
    }
    for (i, b) in net.buses.iter().enumerate() {
        let ((c, loc), w_lo, w_hi) = (tree.bus_owner[i], moat.v_lo[i].powi(2), moat.v_hi[i].powi(2));
        let xi_ii = -rho * ws.g_re[c][loc * tree.cliques[c].len() + loc];
        d_lin += yv[i] * b.pd + yv[lay.o_lq + i] * b.qd + yv[lay.o_gl + i] * w_lo - yv[lay.o_gh + i] * w_hi;
        grad[i] += -b.pd - b.gs * xi_ii; grad[lay.o_lq + i] += -b.qd + b.bs * xi_ii; grad[lay.o_gl + i] = -w_lo + xi_ii; grad[lay.o_gh + i] = w_hi - xi_ii;
    }
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx == br.to_idx { continue; }
        let Some((c, lu, lv)) = tree.edge_owner[e] else { continue; };
        let (u, v, k) = (br.from_idx, br.to_idx, tree.cliques[c].len());
        let (w_uu, w_vv, w_r, w_i) = (-rho * ws.g_re[c][lu * k + lu], -rho * ws.g_re[c][lv * k + lv], -rho * ws.g_re[c][lu * k + lv], -rho * ws.g_im[c][lu * k + lv]);
        let (g, b, b_sh, inv_t, (sp, cp)) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b, 1.0 / br.tap.abs().max(1e-12), br.shift_rad.sin_cos());
        let (c_r, c_i) = (w_r * cp + w_i * sp, w_i * cp - w_r * sp);
        let (pf, qf, pt, qt) = (g * inv_t * inv_t * w_uu - inv_t * (g * c_r + b * c_i), -b_sh * inv_t * inv_t * w_uu - inv_t * (g * c_i - b * c_r), g * w_vv - inv_t * (g * c_r - b * c_i), -b_sh * w_vv + inv_t * (g * c_i + b * c_r));
        grad[u] -= pf; grad[lay.o_lq + u] -= qf; grad[v] -= pt; grad[lay.o_lq + v] -= qt;
        if let Some(kt) = lay.th_pos[e] {
            let (gpf, gqf, gpt, gqt) = (yv[lay.o_th + 4 * kt], yv[lay.o_th + 4 * kt + 1], yv[lay.o_th + 4 * kt + 2], yv[lay.o_th + 4 * kt + 3]);
            let proj = |sp: f64, sq: f64, gp: f64, gq: f64| -> (f64, f64) {
                let (vp, vq) = (sp - gp / eps_g, sq - gq / eps_g);
                let n = vp.hypot(vq); let sc = if n > br.rate_a { br.rate_a / n } else { 1.0 }; (vp * sc, vq * sc)
            };
            let ((zpf, zqf), (zpt, zqt)) = (proj(s_bar[kt][0], s_bar[kt][1], gpf, gqf), proj(s_bar[kt][2], s_bar[kt][3], gpt, gqt));
            d_lin += gpf * zpf + gqf * zqf + gpt * zpt + gqt * zqt + 0.5 * eps_g * ((zpf - s_bar[kt][0]).powi(2) + (zqf - s_bar[kt][1]).powi(2) + (zpt - s_bar[kt][2]).powi(2) + (zqt - s_bar[kt][3]).powi(2));
            grad[lay.o_th + 4 * kt] = pf - zpf; grad[lay.o_th + 4 * kt + 1] = qf - zqf; grad[lay.o_th + 4 * kt + 2] = pt - zpt; grad[lay.o_th + 4 * kt + 3] = qt - zqt;
        }
        if let Some(ka) = lay.ang_pos[e] { let ((sh, ch), (sl, cl)) = (moat.d_max[e].sin_cos(), moat.d_min[e].sin_cos()); grad[lay.o_a + 2 * ka] = w_r * sh - w_i * ch; grad[lay.o_a + 2 * ka + 1] = -w_r * sl + w_i * cl; }
        if let Some(kc) = lay.cur_pos[e] {
            let (r2, wlu, whu, wlv, whv) = (br.rate_a * br.rate_a, moat.v_lo[u].powi(2), moat.v_hi[u].powi(2), moat.v_lo[v].powi(2), moat.v_hi[v].powi(2));
            let (gf, bf, gft, bft) = (g * inv_t * inv_t, b_sh * inv_t * inv_t, -inv_t * (g * cp - b * sp), -inv_t * (g * sp + b * cp));
            let i2f = (gf * gf + bf * bf) * w_uu + (gft * gft + bft * bft) * w_vv + 2.0 * ((gf * gft + bf * bft) * w_r + (gf * bft - bf * gft) * w_i);
            let (gt, bt, gtf, btf) = (g, b_sh, -inv_t * (g * cp + b * sp), -inv_t * (-g * sp + b * cp));
            let i2t = (gtf * gtf + btf * btf) * w_uu + (gt * gt + bt * bt) * w_vv + 2.0 * ((gtf * gt + btf * bt) * w_r + (gtf * bt - btf * gt) * w_i);
            grad[lay.o_c + 2 * kc] = r2 * (wlu + whu) / (wlu * whu) - (i2f + r2 * w_uu / (wlu * whu)); grad[lay.o_c + 2 * kc + 1] = r2 * (wlv + whv) / (wlv * whv) - (i2t + r2 * w_vv / (wlv * whv));
        }
        if let Some(kl) = lay.lnc_pos[e] { let (cb, sb, k1u, k1v, c1p, k2u, k2v, c2p) = lay.lnc_cached[kl]; let z = cb * w_r + sb * w_i; grad[lay.o_l + 2 * kl] = c1p - (k1u * w_uu + k1v * w_vv - z); grad[lay.o_l + 2 * kl + 1] = c2p - (k2u * w_uu + k2v * w_vv - z); }
    }
    for c in 1..tree.cliques.len() {
        let Some(p) = tree.parent[c] else { continue; };
        let (sep, kc, kp, mut off) = (&tree.seps[c], tree.cliques[c].len(), tree.cliques[p].len(), lay.sep_off[c]);
        for a in 0..sep.len() {
            let (ca, pa) = sep[a]; grad[off] = rho * (ws.g_re[c][ca * kc + ca] - ws.g_re[p][pa * kp + pa]); off += 1;
            for b in a + 1..sep.len() { let (cb, pb) = sep[b]; grad[off] = 2.0 * rho * (ws.g_re[c][ca * kc + cb] - ws.g_re[p][pa * kp + pb]); grad[off + 1] = 2.0 * rho * (ws.g_im[c][ca * kc + cb] - ws.g_im[p][pa * kp + pb]); off += 2; }
        }
    }
    -d_lin + rho * pen_sq
}
