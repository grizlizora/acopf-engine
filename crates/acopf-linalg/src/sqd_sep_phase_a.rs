use crate::sqd_etree_tasks::{SepChunkBuf, SqdSepScratch};
use crate::sqd_microkernel::rank4_scatter_into_y_offset;
use crate::sqd_symbolic::SqdSymbolic;
use rayon::prelude::*;
use std::sync::Mutex;

type SepThreadBuf = (Vec<f64>, Vec<usize>, Vec<usize>, usize);
struct PoolGuard<'a> { pool: &'a Mutex<&'a mut Vec<SepThreadBuf>>, item: Option<SepThreadBuf> }
impl Drop for PoolGuard<'_> { fn drop(&mut self) { if let Some(it) = self.item.take() { self.pool.lock().unwrap().push(it); } } }

/// Shared Phase A (`L_sub z_k = A[sub, k]`) using flat `SepChunkBuf` + zero-alloc RAII `sc.t_bufs` pool (`WP-4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_sep_phase_a(
    sym: &SqdSymbolic, base: usize, sep_start: usize, sep_end: usize,
    ap_vals: &[f64], l_sub_ro: &[f64], d_sub_ro: &[f64], l_cur_sub_ro: &[usize], sc: &mut SqdSepScratch,
) -> usize {
    let (m_sub, m_sep, l_off) = (sep_start - base, sep_end - sep_start, sym.l_p[base]);
    let (ap_p, ap_i, parent, l_p, l_i, snode_of) = (&sym.pattern.ap_col_ptr, &sym.pattern.ap_row_idx, &sym.parent, &sym.l_p, &sym.l_i_u32, &sym.snodes.snode_of);
    let threads = rayon::current_num_threads().max(1);
    let chunk_sz = (m_sep + (threads * 8).min(m_sep).max(1) - 1) / (threads * 8).min(m_sep).max(1);
    let actual_chunks = (m_sep + chunk_sz - 1) / chunk_sz;
    if sc.chunks.len() != actual_chunks { sc.chunks.resize_with(actual_chunks, SepChunkBuf::default); }
    let pool = Mutex::new(&mut sc.t_bufs);
    sc.chunks.par_iter_mut().with_max_len(1).enumerate().for_each_init(
        || {
            let mut it = pool.lock().unwrap().pop().unwrap_or_default();
            if it.0.len() < m_sub { it.0.resize(m_sub, 0.0); it.1.resize(m_sub, 0); it.2.resize(m_sub, 0); it.2.fill(0); it.3 = 0; }
            PoolGuard { pool: &pool, item: Some(it) }
        },
        |guard, (ci, cbuf)| {
            let ws_t = guard.item.as_mut().unwrap();
            let (y, pat, flag, epoch) = (&mut ws_t.0, &mut ws_t.1, &mut ws_t.2, &mut ws_t.3);
        let (c0, c1) = (ci * chunk_sz, (ci * chunk_sz + chunk_sz).min(m_sep));
        cbuf.out_i.clear(); cbuf.out_z.clear(); cbuf.out_l.clear(); cbuf.out_p.clear(); cbuf.out_p.push(0);
        for c in c0..c1 {
            let k = sep_start + c;
            *epoch = epoch.wrapping_add(1); if *epoch == 0 { flag.fill(0); *epoch = 1; }
            let (mark, mut top) = (*epoch, m_sub);
            for p in ap_p[k]..ap_p[k + 1] {
                let mut i = ap_i[p];
                if i >= base && i < sep_start {
                    y[i - base] += ap_vals[p]; let mut len = 0usize;
                    while flag[i - base] != mark { pat[len] = i; len += 1; flag[i - base] = mark; i = parent[i]; if i == usize::MAX || i >= sep_start || i < base { break; } }
                    while len > 0 { len -= 1; top -= 1; pat[top] = pat[len]; }
                }
            }
            let mut idx = top;
            while idx < m_sub {
                let i = pat[idx];
                if idx + 3 < m_sub && pat[idx + 1] == i + 1 && pat[idx + 2] == i + 2 && pat[idx + 3] == i + 3 && i + 3 < sep_start && snode_of[i] == snode_of[i + 3] {
                    let (p0, p1, p2, p3) = (l_p[i], l_p[i + 1], l_p[i + 2], l_p[i + 3]);
                    let (g0, g1, g2, g3) = (l_cur_sub_ro[i - base], l_cur_sub_ro[i + 1 - base], l_cur_sub_ro[i + 2 - base], l_cur_sub_ro[i + 3 - base]);
                    let t = g3.saturating_sub(p3);
                    if g0 >= p0 + 3 && g0 - p0 == t + 3 && g1 - p1 == t + 2 && g2 - p2 == t + 1 {
                        let y0 = y[i - base]; y[i - base] = 0.0; let s0 = p0 - l_off;
                        y[i + 1 - base] -= l_sub_ro[s0] * y0; y[i + 2 - base] -= l_sub_ro[s0 + 1] * y0; y[i + 3 - base] -= l_sub_ro[s0 + 2] * y0;
                        let y1 = y[i + 1 - base]; y[i + 1 - base] = 0.0; let s1 = p1 - l_off;
                        y[i + 2 - base] -= l_sub_ro[s1] * y1; y[i + 3 - base] -= l_sub_ro[s1 + 1] * y1;
                        let y2 = y[i + 2 - base]; y[i + 2 - base] = 0.0; let s2 = p2 - l_off;
                        y[i + 3 - base] -= l_sub_ro[s2] * y2;
                        let y3 = y[i + 3 - base]; y[i + 3 - base] = 0.0; let s3 = p3 - l_off;
                        if t > 0 { rank4_scatter_into_y_offset(&l_i[p3..g3], &l_sub_ro[s0 + 3..g0 - l_off], &l_sub_ro[s1 + 2..g1 - l_off], &l_sub_ro[s2 + 1..g2 - l_off], &l_sub_ro[s3..g3 - l_off], [y0, y1, y2, y3], base, y); }
                        for (q, yq) in [y0, y1, y2, y3].into_iter().enumerate() { cbuf.out_i.push((i + q) as u32); cbuf.out_z.push(yq); cbuf.out_l.push(yq / d_sub_ro[i + q - base]); }
                        idx += 4; continue;
                    }
                }
                let yi = y[i - base]; y[i - base] = 0.0;
                let (sg, cg) = (l_p[i], l_cur_sub_ro[i - base]);
                for (&row, &lv) in l_i[sg..cg].iter().zip(&l_sub_ro[sg - l_off..cg - l_off]) { y[row as usize - base] -= lv * yi; }
                cbuf.out_i.push(i as u32); cbuf.out_z.push(yi); cbuf.out_l.push(yi / d_sub_ro[i - base]);
                idx += 1;
            }
            cbuf.out_p.push(cbuf.out_i.len());
        }
        },
    );
    chunk_sz
}

/// Parallel recursive zero-fill + `l_cur` advance for `[lo, hi)` in `sub` (`0 unsafe`, `#03`).
pub(crate) fn prep_sub_range_par(
    base: usize, lo: usize, hi: usize, target: u32,
    l_p: &[usize], l_i: &[u32], l_x: &mut [f64], l_cur: &mut [usize], mut sub_ss: Option<&mut [usize]>,
) {
    let len = hi - lo;
    if len <= 1024 {
        let l_off = l_p[base + lo];
        for j in 0..len {
            let (mut cg, end_j) = (l_cur[j], l_p[base + lo + j + 1]);
            while cg < end_j && l_i[cg] < target { l_x[cg - l_off] = 0.0; cg += 1; }
            l_cur[j] = cg; if let Some(ref mut ss) = sub_ss { ss[j] = cg; }
        }
        return;
    }
    let mid = lo + len / 2;
    let (lx_l, lx_r) = l_x.split_at_mut(l_p[base + mid] - l_p[base + lo]);
    let (lc_l, lc_r) = l_cur.split_at_mut(mid - lo);
    if let Some(ss) = sub_ss {
        let (ss_l, ss_r) = ss.split_at_mut(mid - lo);
        rayon::join(|| prep_sub_range_par(base, lo, mid, target, l_p, l_i, lx_l, lc_l, Some(ss_l)), || prep_sub_range_par(base, mid, hi, target, l_p, l_i, lx_r, lc_r, Some(ss_r)));
    } else {
        rayon::join(|| prep_sub_range_par(base, lo, mid, target, l_p, l_i, lx_l, lc_l, None), || prep_sub_range_par(base, mid, hi, target, l_p, l_i, lx_r, lc_r, None));
    }
}
