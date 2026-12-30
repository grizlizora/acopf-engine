//! Exact Frobenius column equilibration `d_scale[j] = max(||A*_j||_F, 1.0)` for Chordal Shor ALM (`WP-2` / `H2`, `0 unsafe`).
use crate::h1_neg_lmp::DualMoat;
use crate::p1_chordal::ChordalTree;
use crate::p1_shor_alm_eval::AlmLayout;
use acopf_core::GridNetwork;

pub(crate) fn compute_shor_col_scales(net: &GridNetwork, tree: &ChordalTree, lay: &AlmLayout, moat: &DualMoat) -> Vec<f64> {
    let (nb, nc) = (net.buses.len(), tree.cliques.len());
    let mut d = vec![1.0f64; lay.dim];
    let mut c_off = Vec::with_capacity(nc + 1);
    let mut tot = 0usize;
    for clq in &tree.cliques { c_off.push(tot); tot += clq.len(); }
    c_off.push(tot);
    let (mut dp_d, mut dq_d) = (vec![0.0f64; tot], vec![0.0f64; tot]);
    let (mut lp_sq, mut lq_sq) = (vec![0.0f64; nb], vec![0.0f64; nb]);
    for (i, b) in net.buses.iter().enumerate() {
        let (c, loc) = tree.bus_owner[i];
        dp_d[c_off[c] + loc] += b.gs;
        dq_d[c_off[c] + loc] -= b.bs;
    }
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        let (g, b, b_sh) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b);
        let inv_t = 1.0 / br.tap.abs().max(1e-12);
        let inv_t2 = inv_t * inv_t;
        if u == v {
            let (c, loc) = tree.bus_owner[u];
            let cp = br.shift_rad.cos();
            dp_d[c_off[c] + loc] += g * inv_t2 + g - 2.0 * g * inv_t * cp;
            dq_d[c_off[c] + loc] += -b_sh * inv_t2 - b_sh + 2.0 * b * inv_t * cp;
            continue;
        }
        let Some((c, lu, lv)) = tree.edge_owner[e] else { continue; };
        dp_d[c_off[c] + lu] += g * inv_t2;
        dq_d[c_off[c] + lu] -= b_sh * inv_t2;
        dp_d[c_off[c] + lv] += g;
        dq_d[c_off[c] + lv] -= b_sh;
        let off_sq = 0.5 * (g * g + b * b) * inv_t2;
        lp_sq[u] += off_sq; lq_sq[u] += off_sq;
        lp_sq[v] += off_sq; lq_sq[v] += off_sq;
    }
    for (c, clq) in tree.cliques.iter().enumerate() {
        let base = c_off[c];
        for (loc, &bus) in clq.iter().enumerate() {
            lp_sq[bus] += dp_d[base + loc] * dp_d[base + loc];
            lq_sq[bus] += dq_d[base + loc] * dq_d[base + loc];
        }
    }
    for i in 0..nb {
        d[i] = lp_sq[i].sqrt().max(1.0);
        d[lay.o_lq + i] = lq_sq[i].sqrt().max(1.0);
    }
    for (k, &e) in lay.act_th.iter().enumerate() {
        let br = &net.branches[e];
        let (g, b, b_sh) = (br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b);
        let inv_t = 1.0 / br.tap.abs().max(1e-12);
        let inv_t2 = inv_t * inv_t;
        let off_sq = 0.5 * (g * g + b * b) * inv_t2;
        d[lay.o_th + 4 * k] = ((g * inv_t2).powi(2) + off_sq).sqrt().max(1.0);
        d[lay.o_th + 4 * k + 1] = ((b_sh * inv_t2).powi(2) + off_sq).sqrt().max(1.0);
        d[lay.o_th + 4 * k + 2] = (g * g + off_sq).sqrt().max(1.0);
        d[lay.o_th + 4 * k + 3] = (b_sh * b_sh + off_sq).sqrt().max(1.0);
    }
    for (k, &e) in lay.act_cur.iter().enumerate() {
        let br = &net.branches[e];
        let (u, v, g, b, b_sh) = (br.from_idx, br.to_idx, br.g_ser, br.b_ser, br.b_ser + 0.5 * br.b);
        let (inv_t, (sp, cp), r2) = (1.0 / br.tap.abs().max(1e-12), br.shift_rad.sin_cos(), br.rate_a * br.rate_a);
        let (wlu, whu) = (moat.v_lo[u].powi(2).max(1e-12), moat.v_hi[u].powi(2).max(1e-12));
        let (gf, bf, gft, bft) = (g * inv_t * inv_t, b_sh * inv_t * inv_t, -inv_t * (g * cp - b * sp), -inv_t * (g * sp + b * cp));
        let (duf, dvf, acf, asf) = (gf * gf + bf * bf + r2 / (wlu * whu), gft * gft + bft * bft, 2.0 * (gf * gft + bf * bft), 2.0 * (gf * bft - bf * gft));
        d[lay.o_c + 2 * k] = (duf * duf + dvf * dvf + 0.5 * (acf * acf + asf * asf)).sqrt().max(1.0);
        let (wlv, whv) = (moat.v_lo[v].powi(2).max(1e-12), moat.v_hi[v].powi(2).max(1e-12));
        let (gt, bt, gtf, btf) = (g, b_sh, -inv_t * (g * cp + b * sp), -inv_t * (-g * sp + b * cp));
        let (dut, dvt, act, ast) = (gtf * gtf + btf * btf, gt * gt + bt * bt + r2 / (wlv * whv), 2.0 * (gtf * gt + btf * bt), 2.0 * (gtf * bt - btf * gt));
        d[lay.o_c + 2 * k + 1] = (dut * dut + dvt * dvt + 0.5 * (act * act + ast * ast)).sqrt().max(1.0);
    }
    let sqrt2 = std::f64::consts::SQRT_2;
    for c in 1..nc {
        if tree.parent[c].is_none() { continue; }
        let (ns, mut off) = (tree.seps[c].len(), lay.sep_off[c]);
        for a in 0..ns {
            d[off] = sqrt2; off += 1;
            for _ in a + 1..ns { d[off] = 2.0; d[off + 1] = 2.0; off += 2; }
        }
    }
    d
}

/// Reusable symbolic factorization for Rump Shor PSD verification (`GA4`: 1 symbolic analysis per network).
pub struct CachedShorSymbolic {
    pub nb: usize,
    pub csc: acopf_linalg::SymCscMatrix,
    pub diag_slots: Vec<usize>,
    pub sym: acopf_linalg::SqdSymbolic,
    pub ws: acopf_linalg::SqdWorkspace,
}

impl CachedShorSymbolic {
    pub fn build(net: &GridNetwork) -> Option<Self> {
        let nb = net.buses.len();
        if nb == 0 || nb > 6000 { return None; }
        let mut tb = acopf_linalg::TripletBuilder::new(2 * nb);
        for i in 0..nb { tb.add_structural(i, i, 0.0); tb.add_structural(nb + i, nb + i, 0.0); }
        for br in &net.branches {
            if !br.status || br.from_idx == br.to_idx { continue; }
            let (u, v) = (br.from_idx, br.to_idx);
            tb.add_structural(u, v, 0.0); tb.add_structural(nb + u, nb + v, 0.0);
            tb.add_structural(nb + u, v, 0.0); tb.add_structural(u, nb + v, 0.0);
        }
        let csc = tb.build_structural();
        let (diag_slots, sym) = (csc.diag_slots(), acopf_linalg::SqdSymbolic::analyze(&csc));
        let ws = acopf_linalg::SqdWorkspace::new(&sym);
        Some(Self { nb, csc, diag_slots, sym, ws })
    }

    #[inline]
    pub fn add_sym(&mut self, a: usize, b: usize, v: f64) {
        let (r, c) = if a <= b { (a, b) } else { (b, a) };
        let (lo, hi) = (self.csc.col_ptr[c], self.csc.col_ptr[c + 1]);
        if let Ok(off) = self.csc.row_idx[lo..hi].binary_search(&r) { self.csc.values[lo + off] += v; }
    }
}
