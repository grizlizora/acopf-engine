use crate::td_arena::RadialFeederArena;
use crate::td_envelope::EnvelopeScratch;
use acopf_core::GridNetwork;
use rayon::prelude::*;

/// Slim L1-resident flat SoA physics arrays (`WP-F`/`WP-4`/`WP-3`: interleaved `lim = [rate_a, angmin, angmax]`).
pub struct RadialSoaPhysics {
    pub pd: Vec<f64>, pub qd: Vec<f64>, pub r: Vec<f64>, pub x: Vec<f64>,
    pub gs: Vec<f64>, pub bs: Vec<f64>, pub b_ch: Vec<f64>,
    pub vmin: Vec<f64>, pub vmax: Vec<f64>, pub lim: Vec<[f64; 3]>,
    pub parent_local: Vec<u32>, pub from_is_parent: Vec<u8>,
    pub has_shunts: bool,
}

fn split_by_ranges<'a, T>(mut buf: &'a mut [T], offsets: &[usize], ranges: &[(usize, usize)]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(lo, hi) in ranges { let (hd, tl) = buf.split_at_mut(offsets[hi] - offsets[lo]); out.push(hd); buf = tl; }
    out
}

/// Single fused pass reading each `Bus`/`Branch` ONCE to pack slim SoA physics AND compute feeder envelopes (`WP-3`).
pub fn pack_and_envelope_soa(net: &GridNetwork, arena: &mut RadialFeederArena) -> RadialSoaPhysics {
    let (n, n_f, has_shunts) = (arena.nodes.len(), arena.n_feeders(), arena.has_shunts);
    let (mut pd, mut qd, mut r, mut x) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut vmin, mut vmax, mut lim) = (vec![0.0; n], vec![0.0; n], vec![[0.0; 3]; n]);
    let (mut parent_local, mut from_is_parent) = (vec![0u32; n], vec![0u8; n]);
    let (mut gs, mut bs, mut b_ch) = if has_shunts { (vec![0.0; n], vec![0.0; n], vec![0.0; n]) } else { (Vec::new(), Vec::new(), Vec::new()) };

    let ch_sz = n_f.div_ceil((rayon::current_num_threads() * 4).clamp(1, n_f.max(1)));
    let ranges: Vec<(usize, usize)> = (0..n_f).step_by(ch_sz).map(|lo| (lo, (lo + ch_sz).min(n_f))).collect();
    let (mut pd_c, mut qd_c, mut r_c, mut x_c) = (split_by_ranges(&mut pd, &arena.offsets, &ranges), split_by_ranges(&mut qd, &arena.offsets, &ranges), split_by_ranges(&mut r, &arena.offsets, &ranges), split_by_ranges(&mut x, &arena.offsets, &ranges));
    let (mut vn_c, mut vx_c, mut lm_c) = (split_by_ranges(&mut vmin, &arena.offsets, &ranges), split_by_ranges(&mut vmax, &arena.offsets, &ranges), split_by_ranges(&mut lim, &arena.offsets, &ranges));
    let (mut pl_c, mut fp_c) = (split_by_ranges(&mut parent_local, &arena.offsets, &ranges), split_by_ranges(&mut from_is_parent, &arena.offsets, &ranges));
    let empty_f64 = || -> Vec<&mut [f64]> { (0..ranges.len()).map(|_| &mut [][..]).collect() };
    let (mut gs_c, mut bs_c, mut bc_c) = if has_shunts {
        (split_by_ranges(&mut gs, &arena.offsets, &ranges), split_by_ranges(&mut bs, &arena.offsets, &ranges), split_by_ranges(&mut b_ch, &arena.offsets, &ranges))
    } else { (empty_f64(), empty_f64(), empty_f64()) };

    let env_chunks: Vec<Vec<(f64, f64, f64, f64, f64, f64)>> = ranges.par_iter().enumerate()
        .zip(pd_c.par_iter_mut()).zip(qd_c.par_iter_mut()).zip(r_c.par_iter_mut()).zip(x_c.par_iter_mut())
        .zip(vn_c.par_iter_mut()).zip(vx_c.par_iter_mut()).zip(lm_c.par_iter_mut())
        .zip(pl_c.par_iter_mut()).zip(fp_c.par_iter_mut()).zip(gs_c.par_iter_mut()).zip(bs_c.par_iter_mut()).zip(bc_c.par_iter_mut())
        .map_init(EnvelopeScratch::default, |sc, (((((((((((((_, &(lo, hi)), pd_b), qd_b), r_b), x_b), vn_b), vx_b), lm_b), pl_b), fp_b), gs_b), bs_b), bc_b)| {
            let (base0, mut out) = (arena.offsets[lo], Vec::with_capacity(hi - lo));
            for fi in lo..hi {
                let (a0, a1) = (arena.offsets[fi], arena.offsets[fi + 1]);
                let (m, off) = (a1 - a0, a0 - base0);
                let nds = &arena.nodes[a0..a1];
                sc.reset(m);
                for k in 0..m {
                    let nd = nds[k];
                    let (b, br) = (&net.buses[nd.bus_idx as usize], &net.branches[nd.branch_idx as usize]);
                    let o = off + k;
                    pd_b[o] = b.pd; qd_b[o] = b.qd; r_b[o] = br.r; x_b[o] = br.x; vn_b[o] = b.vmin; vx_b[o] = b.vmax;
                    lm_b[o] = [br.rate_a, br.angmin_rad, br.angmax_rad];
                    pl_b[o] = nd.parent_local; fp_b[o] = u8::from(br.from_idx == nd.parent_bus as usize);
                    if has_shunts { gs_b[o] = b.gs; bs_b[o] = b.bs; bc_b[o] = br.b; }
                }
                for k in (0..m).rev() {
                    let o = off + k;
                    sc.p_sub[k] += pd_b[o] + if has_shunts { gs_b[o] } else { 0.0 };
                    sc.q_sub[k] += qd_b[o] - if has_shunts { bs_b[o] } else { 0.0 };
                    let pk = pl_b[o] as usize;
                    if pk < m { sc.p_sub[pk] += sc.p_sub[k]; sc.q_sub[pk] += sc.q_sub[k]; }
                }
                let (mut p_eq, mut q_eq) = (0.0, 0.0);
                for k in 0..m {
                    let (o, pk) = (off + k, pl_b[off + k] as usize);
                    sc.dv_lin[k] = (if pk < m { sc.dv_lin[pk] } else { 0.0 }) + 2.0 * (r_b[o] * sc.p_sub[k] + x_b[o] * sc.q_sub[k]);
                    let vmin_k = vn_b[o].max(0.5);
                    sc.ell[k] = (sc.p_sub[k] * sc.p_sub[k] + sc.q_sub[k] * sc.q_sub[k]) / (vmin_k * vmin_k);
                    if pk >= m { p_eq += sc.p_sub[k]; q_eq += sc.q_sub[k]; }
                }
                for k in (0..m).rev() {
                    let o = off + k;
                    let (sr, sx) = (sc.sub_r[k] + r_b[o].abs() * sc.ell[k], sc.sub_x[k] + x_b[o].abs() * sc.ell[k]);
                    let pk = pl_b[o] as usize;
                    if pk < m { sc.sub_r[pk] += sr; sc.sub_x[pk] += sx; }
                }
                let rb = &net.buses[arena.root_bus[fi]];
                let (mut vo_lo, mut vo_hi, mut vi_lo, mut vi_hi) = (rb.vmin, rb.vmax, rb.vmin, rb.vmax);
                for k in 0..m {
                    let (o, pk) = (off + k, pl_b[off + k] as usize);
                    let (ra, xa) = (r_b[o].abs(), x_b[o].abs());
                    sc.y[k] = (if pk < m { sc.y[pk] } else { 0.0 }) + (ra * ra + xa * xa) * sc.ell[k] + 2.0 * (ra * sc.sub_r[k] + xa * sc.sub_x[k]);
                    let (v2n, v2x) = (vn_b[o] * vn_b[o], vx_b[o] * vx_b[o]);
                    vo_lo = vo_lo.max((v2n + sc.dv_lin[k]).max(0.25).sqrt()); vo_hi = vo_hi.min((v2x + sc.dv_lin[k] + sc.y[k]).max(0.25).sqrt());
                    vi_lo = vi_lo.max((v2n + sc.dv_lin[k] + sc.y[k]).max(0.25).sqrt()); vi_hi = vi_hi.min((v2x + sc.dv_lin[k]).max(0.25).sqrt());
                }
                out.push((p_eq, q_eq, vi_lo, vi_hi, vo_lo, vo_hi));
            }
            out
        }).collect();

    let mut fi = 0usize;
    for chunk in env_chunks {
        for (pe, qe, il, ih, ol, oh) in chunk {
            arena.p_eq_lin[fi] = pe; arena.q_eq_lin[fi] = qe;
            arena.v_in_min[fi] = il; arena.v_in_max[fi] = ih; arena.v_out_min[fi] = ol; arena.v_out_max[fi] = oh;
            fi += 1;
        }
    }
    RadialSoaPhysics { pd, qd, r, x, gs, bs, b_ch, vmin, vmax, lim, parent_local, from_is_parent, has_shunts }
}
