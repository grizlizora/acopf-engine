use crate::amd_qgraph::amd_qgraph_order;
use crate::nd_bisect::{bisect_with_fm_separator, induce_subgraph};

/// Nested Dissection ordering hierarchy, reused by Plugin P6 for zero-cost domain partitioning.
#[derive(Debug, Clone)]
pub struct NdHierarchy {
    pub perm: Vec<usize>,
    pub etree_levels: Vec<usize>,
    pub separators: Vec<Vec<usize>>,
}

/// Deterministic parallel Recursive Nested Dissection down to leaves `<= leaf_limit`,
/// ordering both leaves AND separators via QAMD (`#09` / `#10` / `#12`).
pub fn nested_dissection_order(
    ptr: &[usize], nbrs: &[usize], nv: &[usize], leaf_limit: usize,
) -> NdHierarchy {
    let n = nv.len();
    let nodes: Vec<usize> = (0..n).collect();
    let mut map = vec![usize::MAX; n];
    let (perm, lv_pairs, separators) = nd_recurse(&nodes, ptr, nbrs, nv, leaf_limit, 0, &mut map);
    let mut etree_levels = vec![0usize; n];
    for (g, d) in lv_pairs { etree_levels[g] = d; }
    NdHierarchy { perm, etree_levels, separators }
}

fn nd_recurse(
    nodes: &[usize], g_ptr: &[usize], g_nbrs: &[usize], g_nv: &[usize],
    leaf_limit: usize, depth: usize, map: &mut [usize],
) -> (Vec<usize>, Vec<(usize, usize)>, Vec<Vec<usize>>) {
    let k = nodes.len();
    if k == 0 { return (Vec::new(), Vec::new(), Vec::new()); }
    let (sub_ptr, sub_nbrs, sub_nv) = induce_subgraph(nodes, g_ptr, g_nbrs, g_nv, map);
    if k <= leaf_limit || depth >= 14 {
        let ord = amd_qgraph_order(&sub_ptr, &sub_nbrs, &sub_nv);
        let perm: Vec<usize> = ord.into_iter().map(|loc| nodes[loc]).collect();
        let lvs = perm.iter().map(|&g| (g, depth)).collect();
        return (perm, lvs, Vec::new());
    }

    let (side_a, side_b, sep) = bisect_with_fm_separator(&sub_ptr, &sub_nbrs, &sub_nv);
    if side_a.is_empty() || side_b.is_empty() {
        let ord = amd_qgraph_order(&sub_ptr, &sub_nbrs, &sub_nv);
        let perm: Vec<usize> = ord.into_iter().map(|loc| nodes[loc]).collect();
        let lvs = perm.iter().map(|&g| (g, depth)).collect();
        return (perm, lvs, Vec::new());
    }
    let ga: Vec<usize> = side_a.iter().map(|&i| nodes[i]).collect();
    let gb: Vec<usize> = side_b.iter().map(|&i| nodes[i]).collect();
    // Order separator via QAMD on its induced subgraph instead of raw index order (`#09` / `#10`).
    let mut gs: Vec<usize> = sep.iter().map(|&i| nodes[i]).collect();
    if gs.len() > 2 {
        let (sp, sn, snv) = induce_subgraph(&gs, g_ptr, g_nbrs, g_nv, map);
        let s_ord = amd_qgraph_order(&sp, &sn, &snv);
        gs = s_ord.into_iter().map(|loc| gs[loc]).collect();
    } else {
        gs.sort_unstable();
    }

    let ((mut pa, mut la, mut sa), (pb, lb, sb)) = if k > leaf_limit * 2 && depth < 5 && rayon::current_num_threads() > 1 {
        let n_tot = g_nv.len();
        rayon::join(
            || nd_recurse(&ga, g_ptr, g_nbrs, g_nv, leaf_limit, depth + 1, map),
            || {
                let mut map_r = vec![usize::MAX; n_tot];
                nd_recurse(&gb, g_ptr, g_nbrs, g_nv, leaf_limit, depth + 1, &mut map_r)
            },
        )
    } else {
        let a_res = nd_recurse(&ga, g_ptr, g_nbrs, g_nv, leaf_limit, depth + 1, map);
        let b_res = nd_recurse(&gb, g_ptr, g_nbrs, g_nv, leaf_limit, depth + 1, map);
        (a_res, b_res)
    };

    pa.reserve(pb.len() + gs.len());
    pa.extend(pb);
    la.extend(lb);
    sa.extend(sb);
    if !gs.is_empty() {
        sa.push(gs.clone());
        for g in gs { la.push((g, depth)); pa.push(g); }
    }
    (pa, la, sa)
}
