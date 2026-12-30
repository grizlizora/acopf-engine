/// 3-Way Vertex-Separator FM refinement (`#10`): moves separator nodes `label[u] == 2` into side `0` or `1`
/// (pulling opposite-side neighbors into the separator) whenever it strictly reduces separator weight
/// while maintaining side balance. Preserves exact vertex-separator invariant (no edge between `0` and `1`).
pub fn refine_vertex_separator_3way(ptr: &[usize], nbrs: &[usize], nv: &[usize], label: &mut [u8]) {
    let n = nv.len();
    if n < 8 { return; }
    let total: usize = nv.iter().sum();
    let max_nv = nv.iter().copied().max().unwrap_or(1);
    let delta = (0.12 + 1.5 * (max_nv as f64) / (total.max(1) as f64)).clamp(0.12, 0.30);
    let (mut w0, mut w1, mut ws) = (0usize, 0usize, 0usize);
    for (u, &l) in label.iter().enumerate() {
        match l { 0 => w0 += nv[u], 1 => w1 += nv[u], _ => ws += nv[u] }
    }
    if ws == 0 || w0 == 0 || w1 == 0 { return; }
    let max_side = ((0.5 + delta) * (total as f64)) as usize;
    let mut locked = vec![false; n];
    let mut sep_nodes = Vec::with_capacity(ws.min(n));

    for _pass in 0..3 {
        locked.fill(false);
        sep_nodes.clear();
        for (u, &l) in label.iter().enumerate() { if l == 2 { sep_nodes.push(u); } }
        let mut improved = false;
        for &u in &sep_nodes {
            if label[u] != 2 || locked[u] { continue; }
            // Evaluate moving `u` to side `target in {0, 1}`: opposite-side neighbors enter separator.
            let mut best_move: Option<(isize, u8, usize, usize)> = None;
            for target in 0u8..=1u8 {
                let opp = 1 - target;
                let mut pull_w = 0usize;
                for &v in &nbrs[ptr[u]..ptr[u + 1]] { if label[v] == opp { pull_w += nv[v]; } }
                let gain = nv[u] as isize - pull_w as isize;
                if gain <= 0 { continue; }
                let (nw0, nw1) = if target == 0 { (w0 + nv[u], w1.saturating_sub(pull_w)) } else { (w0.saturating_sub(pull_w), w1 + nv[u]) };
                if nw0 == 0 || nw1 == 0 || nw0 > max_side || nw1 > max_side { continue; }
                let imb = nw0.abs_diff(nw1);
                if best_move.is_none_or(|(bg, _, bi, _)| gain > bg || (gain == bg && imb < bi)) {
                    best_move = Some((gain, target, imb, pull_w));
                }
            }
            if let Some((_, target, _, pull_w)) = best_move {
                let opp = 1 - target;
                label[u] = target; locked[u] = true;
                if target == 0 { w0 += nv[u]; w1 -= pull_w; } else { w1 += nv[u]; w0 -= pull_w; }
                for &v in &nbrs[ptr[u]..ptr[u + 1]] {
                    if label[v] == opp { label[v] = 2; locked[v] = true; }
                }
                improved = true;
            }
        }
        // Clean any redundant separator nodes that only touch one side after pulls.
        for u in 0..n {
            if label[u] != 2 { continue; }
            let (mut h0, mut h1) = (false, false);
            for &v in &nbrs[ptr[u]..ptr[u + 1]] {
                if label[v] == 0 { h0 = true; } else if label[v] == 1 { h1 = true; }
            }
            if !h1 && w0 + nv[u] <= max_side { label[u] = 0; w0 += nv[u]; improved = true; }
            else if !h0 && w1 + nv[u] <= max_side { label[u] = 1; w1 += nv[u]; improved = true; }
        }
        if !improved { break; }
    }
}
