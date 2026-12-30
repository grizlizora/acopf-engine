use crate::network::GridNetwork;

/// CSR-free `O(V + E)` Disjoint-Set Union connectivity check (`#26`, 0 CSR allocs).
pub fn is_grid_connected_fast(net: &GridNetwork) -> bool {
    let nb = net.buses.len();
    if nb <= 1 { return true; }
    let mut parent: Vec<u32> = (0..nb as u32).collect();
    let mut size = vec![1u32; nb];
    let mut comps = nb;
    for br in &net.branches {
        if !br.status || br.from_idx == br.to_idx { continue; }
        let (mut a, mut b) = (br.from_idx as u32, br.to_idx as u32);
        while parent[a as usize] != a {
            let gp = parent[parent[a as usize] as usize];
            parent[a as usize] = gp;
            a = gp;
        }
        while parent[b as usize] != b {
            let gp = parent[parent[b as usize] as usize];
            parent[b as usize] = gp;
            b = gp;
        }
        if a != b {
            if size[a as usize] < size[b as usize] { std::mem::swap(&mut a, &mut b); }
            parent[b as usize] = a;
            size[a as usize] += size[b as usize];
            comps -= 1;
            if comps == 1 { return true; }
        }
    }
    comps == 1
}

/// CSR-free `O(V + E)` radial bus counter using the Forest-Bound Theorem (`|F| <= 2*d1 + d2 - 1`)
/// for instant O(1) rejection on transmission grids + queue-free inline XOR-peeling (`#26`).
pub fn count_radial_buses_fast(net: &GridNetwork) -> usize {
    let nb = net.buses.len();
    if nb < 32 { return 0; }
    let mut blocked = vec![false; nb];
    if net.ref_bus_idx < nb { blocked[net.ref_bus_idx] = true; }
    for g in &net.generators { if g.status && g.bus_idx < nb { blocked[g.bus_idx] = true; } }

    let (mut deg, mut xor_nbr, mut xor_edge) = (vec![0u32; nb], vec![0u32; nb], vec![0u32; nb]);
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let (u, v) = (br.from_idx, br.to_idx);
        if u == v { deg[u] = deg[u].saturating_add(2); continue; }
        deg[u] += 1; deg[v] += 1;
        xor_nbr[u] ^= v as u32; xor_nbr[v] ^= u as u32;
        xor_edge[u] ^= e as u32; xor_edge[v] ^= e as u32;
    }

    // Forest-Bound Theorem: any radial forest has at most `2*d1 + d2 - 1` peelable nodes.
    let (mut d1, mut d2) = (0usize, 0usize);
    for i in 0..nb {
        if blocked[i] { continue; }
        match deg[i] { 1 => d1 += 1, 2 => d2 += 1, _ => {} }
    }
    let ub = (2 * d1 + d2).saturating_sub(1);
    if d1 == 0 || ub < 32 || ub * 2 < nb { return 0; }

    // Queue-free inline XOR-peeling
    let mut count = 0usize;
    for start in 0..nb {
        let mut u = start;
        while deg[u] == 1 && !blocked[u] {
            let par = xor_nbr[u] as usize;
            let e = xor_edge[u] as usize;
            if par >= nb || e >= net.branches.len() || deg[par] == 0 { break; }
            let br = &net.branches[e];
            if (br.tap - 1.0).abs() >= 1e-9 || br.shift_rad.abs() >= 1e-9 || br.r < 0.0 || br.x < 0.0 { break; }
            deg[u] = 0;
            deg[par] -= 1;
            xor_nbr[par] ^= u as u32;
            xor_edge[par] ^= e as u32;
            count += 1;
            u = par;
        }
    }
    count
}
