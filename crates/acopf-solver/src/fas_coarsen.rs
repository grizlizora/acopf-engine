use acopf_core::{Branch, GridNetwork};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct InternalEdge {
    pub u: usize, pub v: usize, pub branch_idx: usize, pub tap: f64, pub shift_rad: f64,
}

#[derive(Debug, Clone)]
pub struct CoarsenLevel {
    pub net: GridNetwork, pub bus_map: Vec<usize>, pub gen_map: Vec<usize>, pub internal_edges: Vec<InternalEdge>,
}

/// Multilevel heavy-edge hierarchy (up to L_max = 4 levels down to N_L <= max(80, N_0 / 8)).
#[derive(Debug, Clone)]
pub struct CoarseHierarchy { pub levels: Vec<CoarsenLevel> }

impl CoarseHierarchy {
    pub fn build(net: &GridNetwork, max_levels: usize) -> Self {
        let nb = net.buses.len().max(1);
        let target = (nb / 8).clamp(80, 12_000);
        let cap = if nb >= 15_000 { 4 } else { 8 };
        let auto_max = ((nb as f64 / target.max(1) as f64).log2().ceil().max(1.0) as usize).clamp(1, cap);
        let (mut levels, mut cur) = (Vec::new(), net);
        for _ in 0..max_levels.max(auto_max).min(cap) {
            let lvl = coarsen_one_level(cur);
            if lvl.net.buses.len() >= (cur.buses.len() * 88) / 100 { break; }
            let done = lvl.net.buses.len() <= target;
            levels.push(lvl);
            if done { break; }
            cur = &levels.last().unwrap().net;
        }
        Self { levels }
    }
}

pub fn coarsen_heavy_edge(net: &GridNetwork) -> (GridNetwork, Vec<usize>, Vec<usize>) {
    let lvl = coarsen_one_level(net);
    (lvl.net, lvl.bus_map, lvl.gen_map)
}

/// Heavy-edge admittance matching with exact transformer frame referral (`0.85 <= tap <= 1.15`)
/// composed onto all external branches incident to contracted node `v`, plus parallel branch merging.
pub fn coarsen_one_level(net: &GridNetwork) -> CoarsenLevel {
    let nb = net.buses.len();
    let mut edges: Vec<(usize, f64)> = net.branches.iter().enumerate()
        .filter(|(_, b)| b.status && (0.85..=1.15).contains(&b.tap) && b.shift_rad.abs() < 0.25
            && (net.buses[b.from_idx].base_kv - net.buses[b.to_idx].base_kv).abs() <= 1e-3)
        .map(|(i, b)| (i, 1.0 / b.impedance_norm().max(1e-6)))
        .collect();
    edges.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    let (mut matched, mut map) = (vec![false; nb], vec![usize::MAX; nb]);
    let (mut node_tap, mut node_shift) = (vec![1.0f64; nb], vec![0.0f64; nb]);
    let (mut c_buses, mut internal_edges) = (Vec::new(), Vec::new());
    let mut bus_id_to_idx = HashMap::new();

    for (e, _) in edges {
        let br = &net.branches[e];
        let (u, v) = (br.from_idx, br.to_idx);
        if u == v || matched[u] || matched[v] || u == net.ref_bus_idx || v == net.ref_bus_idx { continue; }
        matched[u] = true; matched[v] = true;
        let ci = c_buses.len();
        map[u] = ci; map[v] = ci;
        // Contract v into u's voltage frame: V_v ~ (V_u / br.tap) * exp(-j * br.shift_rad)
        node_tap[v] = br.tap;
        node_shift[v] = br.shift_rad;
        internal_edges.push(InternalEdge { u, v, branch_idx: e, tap: br.tap, shift_rad: br.shift_rad });
        let mut b = net.buses[u].clone();
        let bv = &net.buses[v];
        let t2 = br.tap * br.tap;
        b.pd += bv.pd; b.qd += bv.qd;
        b.gs += bv.gs / t2; b.bs += bv.bs / t2 + 0.5 * br.b * (1.0 + 1.0 / t2);
        b.vmin = b.vmin.max(bv.vmin * br.tap);
        b.vmax = b.vmax.min(bv.vmax * br.tap).max(b.vmin + 1e-3);
        bus_id_to_idx.insert(b.id, ci);
        c_buses.push(b);
    }
    for i in 0..nb {
        if !matched[i] { let ci = c_buses.len(); map[i] = ci; bus_id_to_idx.insert(net.buses[i].id, ci); c_buses.push(net.buses[i].clone()); }
    }
    let (mut c_gens, mut gen_map) = (Vec::with_capacity(net.generators.len()), Vec::with_capacity(net.generators.len()));
    for g in &net.generators {
        let mut ng = g.clone(); ng.bus_idx = map[g.bus_idx]; gen_map.push(c_gens.len()); c_gens.push(ng);
    }

    // Compose (node_tap, node_shift) frame referral onto every external branch + merge parallel lines
    let mut c_branches: Vec<Branch> = Vec::new();
    let mut par_map: HashMap<(usize, usize), usize> = HashMap::new();
    for br in &net.branches {
        if !br.status { continue; }
        let (a, b) = (br.from_idx, br.to_idx);
        let (fu, tv) = (map[a], map[b]);
        if fu == tv { continue; }
        let (ta, sa, tb, sb) = (node_tap[a], node_shift[a], node_tap[b], node_shift[b]);
        let mut nb_br = br.clone();
        nb_br.from_idx = fu; nb_br.to_idx = tv;
        if (ta - 1.0).abs() > 1e-9 || (tb - 1.0).abs() > 1e-9 || sa.abs() > 1e-9 || sb.abs() > 1e-9 {
            let tb2 = tb * tb;
            nb_br.tap = (br.tap * ta) / tb;
            nb_br.shift_rad = br.shift_rad + sa - sb;
            nb_br.r = br.r * tb2; nb_br.x = br.x * tb2; nb_br.b = br.b / tb2;
            let (g_s, b_s) = Branch::series_admittance(nb_br.r, nb_br.x);
            nb_br.g_ser = g_s; nb_br.b_ser = b_s;
        }
        let simple = (nb_br.tap - 1.0).abs() < 1e-6 && nb_br.shift_rad.abs() < 1e-6;
        let key = if fu < tv { (fu, tv) } else { (tv, fu) };
        if simple {
            if let Some(&idx) = par_map.get(&key) {
                let dst = &mut c_branches[idx];
                let (g_tot, b_tot) = (dst.g_ser + nb_br.g_ser, dst.b_ser + nb_br.b_ser);
                let y2 = (g_tot * g_tot + b_tot * b_tot).max(1e-18);
                dst.g_ser = g_tot; dst.b_ser = b_tot; dst.r = g_tot / y2; dst.x = -b_tot / y2;
                dst.b += nb_br.b;
                dst.rate_a = if dst.rate_a > 0.0 && nb_br.rate_a > 0.0 { dst.rate_a + nb_br.rate_a } else { 0.0 };
                continue;
            }
            par_map.insert(key, c_branches.len());
        }
        c_branches.push(nb_br);
    }
    let ref_bus_idx = map[net.ref_bus_idx];
    CoarsenLevel {
        net: GridNetwork {
            name: format!("{}_c", net.name), base_mva: net.base_mva,
            ref_bus_idx, buses: c_buses, generators: c_gens, branches: c_branches, bus_id_to_idx,
        },
        bus_map: map, gen_map, internal_edges,
    }
}
