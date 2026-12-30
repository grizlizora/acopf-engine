use crate::amd_arena::{ensure_arena, AmdBuckets};

/// Zero-alloc Quotient-Graph AMD (`amd_2`, Amestoy-Davis-Duff) with flat arena `iw: Vec<u32>`,
/// intrusive O(1) degree buckets, exact `wflg` epoch, element absorption & dynamic supervariable merging (`#11`).
pub fn amd_qgraph_order(ptr: &[usize], nbrs: &[usize], nv_in: &[usize]) -> Vec<usize> {
    let n = nv_in.len();
    if n <= 2 { return (0..n).collect(); }
    let total_w: usize = nv_in.iter().sum();
    let mut nv: Vec<i32> = nv_in.iter().map(|&v| v.max(1) as i32).collect();
    let (mut pe, mut len, mut elen) = (vec![0i32; n], vec![0usize; n], vec![0i32; n]);
    let (mut sv_next, mut sv_tail) = (vec![usize::MAX; n], (0..n).collect::<Vec<usize>>());
    let mut iw: Vec<u32> = Vec::with_capacity((nbrs.len() * 2 + n * 4).max(64));
    for i in 0..n {
        pe[i] = iw.len() as i32;
        for &u in &nbrs[ptr[i]..ptr[i + 1]] { if u != i { iw.push(u as u32); } }
        len[i] = iw.len() - pe[i] as usize;
    }
    let mut pfree = iw.len();
    iw.resize((pfree * 2 + n * 2).max(pfree + 64), 0);

    let mut buckets = AmdBuckets::new(n, total_w.max(n));
    for i in 0..n {
        let s = pe[i] as usize;
        buckets.insert(i, iw[s..s + len[i]].iter().map(|&u| nv[u as usize] as usize).sum());
    }

    let (mut w, mut e_wt, mut wflg) = (vec![0i64; n], vec![0i64; n], 1i64);
    let (mut in_lp, mut epoch) = (vec![0u32; n], 1u32);
    let (mut lp_vars, mut lp_elems, mut order) = (Vec::with_capacity(64), Vec::with_capacity(32), Vec::with_capacity(n));
    let (mut h_head, mut h_next, mut h_used) = (vec![usize::MAX; n], vec![usize::MAX; n], Vec::with_capacity(64));
    let mut w_rem = total_w as i64;

    while order.len() < n {
        let Some(p) = buckets.pop_min() else { break; };
        let mut cur_sv = p;
        while cur_sv != usize::MAX { order.push(cur_sv); cur_sv = sv_next[cur_sv]; }
        w_rem -= i64::from(nv[p]);
        epoch += 1; in_lp[p] = epoch; lp_vars.clear();

        let (ps, plen, pelen) = (pe[p] as usize, len[p], elen[p] as usize);
        for k in 0..pelen {
            let e = iw[ps + k] as usize;
            if pe[e] >= 0 {
                let (es, el) = (pe[e] as usize, len[e]);
                for m in 0..el {
                    let v = iw[es + m] as usize;
                    if nv[v] > 0 && in_lp[v] != epoch { in_lp[v] = epoch; lp_vars.push(v); }
                }
                pe[e] = -1;
            }
        }
        for k in pelen..plen {
            let v = iw[ps + k] as usize;
            if nv[v] > 0 && in_lp[v] != epoch { in_lp[v] = epoch; lp_vars.push(v); }
        }
        nv[p] = 0; elen[p] = -1;
        let lp_w: i64 = lp_vars.iter().map(|&v| i64::from(nv[v])).sum();
        e_wt[p] = lp_w;
        ensure_arena(&mut iw, &mut pfree, &mut pe, &len, lp_vars.len() + 1);
        pe[p] = pfree as i32; len[p] = lp_vars.len();
        for &v in &lp_vars { iw[pfree] = v as u32; pfree += 1; }

        if wflg > i64::MAX / 2 { w.fill(0); wflg = 1; }
        let mark = wflg; wflg += (total_w as i64) + 2; lp_elems.clear();
        for &v in &lp_vars {
            let (vs, vel) = (pe[v] as usize, elen[v] as usize);
            for k in 0..vel {
                let e = iw[vs + k] as usize;
                if pe[e] >= 0 { if w[e] < mark { w[e] = mark + e_wt[e]; lp_elems.push(e); } w[e] -= i64::from(nv[v]); }
            }
        }
        for &e in &lp_elems { if w[e] <= mark { pe[e] = -1; } }
        h_used.clear();
        for &v in &lp_vars {
            let old_d = buckets.deg[v] as i64; buckets.remove(v);
            let (vs, vlen, vel) = (pe[v] as usize, len[v], elen[v] as usize);
            let (mut new_el, mut ext_e_w, mut ext_v_w, mut wr, mut hv) = (0usize, 0i64, 0i64, vs, p);
            for k in 0..vel {
                let e = iw[vs + k] as usize;
                if pe[e] >= 0 { iw[wr] = e as u32; wr += 1; new_el += 1; hv = hv.wrapping_add(e); ext_e_w += if w[e] >= mark { (w[e] - mark).max(0) } else { e_wt[e] }; }
            }
            let mut new_vl = 0usize;
            for k in vel..vlen {
                let u = iw[vs + k] as usize;
                if nv[u] > 0 && in_lp[u] != epoch { iw[wr] = u as u32; wr += 1; new_vl += 1; ext_v_w += i64::from(nv[u]); hv = hv.wrapping_add(u); }
            }
            let need = new_el + new_vl + 1;
            if need <= vlen {
                for m in (0..new_vl).rev() { iw[vs + new_el + 1 + m] = iw[vs + new_el + m]; }
                iw[vs + new_el] = p as u32; elen[v] = (new_el + 1) as i32; len[v] = need;
            } else {
                ensure_arena(&mut iw, &mut pfree, &mut pe, &len, need);
                let (ns, vs2) = (pfree, pe[v] as usize);
                for m in 0..new_el { iw[ns + m] = iw[vs2 + m]; }
                iw[ns + new_el] = p as u32;
                for m in 0..new_vl { iw[ns + new_el + 1 + m] = iw[vs2 + new_el + m]; }
                pe[v] = ns as i32; elen[v] = (new_el + 1) as i32; len[v] = need; pfree += need;
            }
            let nvv = i64::from(nv[v]);
            let d_new = (ext_v_w + lp_w - nvv + ext_e_w).min(old_d + lp_w - nvv).min(w_rem - nvv).max(0) as usize;
            buckets.insert(v, d_new);
            let h = hv % n;
            if h_head[h] == usize::MAX { h_used.push(h); }
            h_next[v] = h_head[h]; h_head[h] = v;
        }
        // `amd_2` dynamic supervariable absorption for variables sharing identical `(elen, len, adj)` (`#11`).
        for &h in &h_used {
            let mut u = h_head[h];
            while u != usize::MAX {
                let (mut prev_w, mut wv) = (u, h_next[u]);
                let (us, ulen, uel) = (pe[u] as usize, len[u], elen[u]);
                while wv != usize::MAX {
                    let wn = h_next[wv];
                    if elen[wv] == uel && len[wv] == ulen && iw[pe[wv] as usize..pe[wv] as usize + ulen] == iw[us..us + ulen] {
                        buckets.remove(wv);
                        let (du, nvw) = (buckets.deg[u], nv[wv]);
                        buckets.remove(u);
                        nv[u] += nvw; nv[wv] = 0; pe[wv] = -1;
                        sv_next[sv_tail[u]] = wv; sv_tail[u] = sv_tail[wv];
                        buckets.insert(u, du.saturating_sub(nvw as usize));
                        h_next[prev_w] = wn;
                    } else { prev_w = wv; }
                    wv = wn;
                }
                u = h_next[u];
            }
            h_head[h] = usize::MAX;
        }
    }
    order
}
