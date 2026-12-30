use acopf_core::GridNetwork;
use acopf_linalg::{compute_nd_hierarchy_with_thresh, NdHierarchy, TripletBuilder};

/// Seam branch cut at midpoint `m_e` between two P6 sheaf subdomains.
#[derive(Debug, Clone, Copy)]
pub struct SeamEdge {
    pub branch_idx: usize,
    pub u: usize,
    pub v: usize,
    pub dom_u: usize,
    pub dom_v: usize,
    /// Deterministic Disordered Replicator Damping `gamma_e in [0.15, 0.55]`.
    pub gamma_e: f64,
}

/// P6 ND-derived sheaf domain partition with dyadic multirate LTS levels `l(Omega) in [0, 4]`.
#[derive(Debug, Clone)]
pub struct SheafPartition {
    pub n_domains: usize,
    pub bus_domain: Vec<usize>,
    pub domain_buses: Vec<Vec<usize>>,
    pub seams: Vec<SeamEdge>,
    pub lts_levels: Vec<u8>,
    pub perimeter_ratio: f64,
    pub activated: bool,
}

/// Builds a P6 Sheaf Partition using `ordering::compute_nd_hierarchy_with_thresh` (no duplicate ND).
/// Auto-activates ONLY when `N > 3000` and perimeter ratio `|dOmega|/|E| <= 0.25` (0 FLOPs otherwise).
pub fn build_sheaf_partition(net: &GridNetwork, seed: u64, force_activate: bool) -> SheafPartition {
    let nb = net.buses.len();
    if nb <= 3000 && !force_activate {
        return SheafPartition {
            n_domains: 1, bus_domain: vec![0; nb], domain_buses: vec![(0..nb).collect()],
            seams: Vec::new(), lts_levels: vec![0], perimeter_ratio: 0.0, activated: false,
        };
    }
    let mut tb = TripletBuilder::new(nb);
    for i in 0..nb { tb.add_structural(i, i, 1.0); }
    for br in &net.branches {
        if br.status && br.from_idx != br.to_idx { tb.add_structural(br.from_idx, br.to_idx, 1.0); }
    }
    let nd = compute_nd_hierarchy_with_thresh(&tb.build_structural(), true);
    build_sheaf_partition_from_nd(net, &nd, seed, force_activate)
}

/// Builds a `SheafPartition` directly from an already-computed `NdHierarchy` at 0 extra ND cost.
pub fn build_sheaf_partition_from_nd(
    net: &GridNetwork, nd: &NdHierarchy, seed: u64, force_activate: bool,
) -> SheafPartition {
    let nb = net.buses.len();
    let csr = net.build_csr();
    let target_doms = (nb / 256).clamp(2, 512);
    let m = target_doms.min((nb / 2).max(2));
    let mut bus_domain = vec![0usize; nb];
    let mut domain_buses = vec![Vec::new(); m];
    for (pos, &bus) in nd.perm.iter().enumerate() {
        let d = (pos * m) / nb.max(1);
        bus_domain[bus] = d;
        domain_buses[d].push(bus);
    }

    // Reassign ND separator buses to the incident subdomain minimizing cut size
    for sep in &nd.separators {
        for &u in sep {
            let mut best_d = bus_domain[u];
            let mut best_cnt = 0usize;
            for &v in &csr.col_idx[csr.row_ptr[u]..csr.row_ptr[u + 1]] {
                let dv = bus_domain[v];
                let cnt = csr.col_idx[csr.row_ptr[u]..csr.row_ptr[u + 1]]
                    .iter().filter(|&&w| bus_domain[w] == dv).count();
                if cnt > best_cnt || (cnt == best_cnt && dv < best_d) { best_cnt = cnt; best_d = dv; }
            }
            if best_d != bus_domain[u] { bus_domain[u] = best_d; }
        }
    }
    for db in &mut domain_buses { db.clear(); }
    for (u, &d) in bus_domain.iter().enumerate() { domain_buses[d].push(u); }

    let (mut seams, mut active_edges) = (Vec::new(), 0usize);
    let (mut dom_max_b, mut all_b) = (vec![0.0f64; m], Vec::with_capacity(net.branches.len()));
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        active_edges += 1;
        let b_mag = br.b_ser.abs();
        all_b.push(b_mag);
        let (du, dv) = (bus_domain[br.from_idx], bus_domain[br.to_idx]);
        dom_max_b[du] = dom_max_b[du].max(b_mag);
        dom_max_b[dv] = dom_max_b[dv].max(b_mag);
        if du != dv {
            let gamma_e = disordered_replicator_gamma(seed, e as u64);
            seams.push(SeamEdge { branch_idx: e, u: br.from_idx, v: br.to_idx, dom_u: du, dom_v: dv, gamma_e });
        }
    }

    let perimeter_ratio = (seams.len() as f64) / (active_edges.max(1) as f64);
    let activated = force_activate || (nb > 3000 && perimeter_ratio <= 0.25);

    all_b.sort_unstable_by(f64::total_cmp);
    let med_b = all_b.get(all_b.len() / 2).copied().unwrap_or(1.0).max(1e-6);
    let lts_levels: Vec<u8> = dom_max_b.iter().map(|&bm| {
        ((bm / med_b).max(1.0).log2().floor().clamp(0.0, 4.0)) as u8
    }).collect();

    SheafPartition {
        n_domains: m, bus_domain, domain_buses, seams, lts_levels, perimeter_ratio, activated,
    }
}

/// Deterministic Disordered Replicator Damping `gamma_e in [0.15, 0.55]` keyed by `seed ^ edge_id`.
#[inline]
pub fn disordered_replicator_gamma(seed: u64, edge_id: u64) -> f64 {
    let mut z = (seed ^ edge_id).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let h = z ^ (z >> 31);
    let u01 = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    0.15 + 0.40 * u01
}
