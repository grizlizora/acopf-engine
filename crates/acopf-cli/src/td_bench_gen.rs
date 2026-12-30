use acopf_core::{Branch, Bus, BusType, GridNetwork};

/// Generates a deterministic 1,000,000-bus T&D benchmark grid from a transmission backbone
/// (e.g. `case2000_goc`) by attaching radial distribution feeders with `R/X in [0.8, 2.5]`
/// and 1% reverse-flow rooftop PV buses.
pub fn build_td_million_grid(backbone: &GridNetwork, target_buses: usize, seed: u64) -> GridNetwork {
    let mut net = backbone.clone();
    let base_nb = backbone.buses.len();
    if target_buses <= base_nb { return net; }
    let need = target_buses - base_nb;
    let depth = 10usize;
    let n_feeders = (need + depth - 1) / depth;
    let attach: Vec<usize> = (0..base_nb).filter(|&i| i != backbone.ref_bus_idx).collect();

    net.buses.reserve(need);
    net.branches.reserve(need);
    net.bus_id_to_idx.reserve(need);
    let mut next_id = net.buses.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u01 = || -> f64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut added = 0usize;
    for f in 0..n_feeders {
        let mut parent = attach[f % attach.len()];
        let rx_ratio = 0.8 + 1.7 * next_u01(); // R/X in [0.8, 2.5]
        let x_base = 0.002 + 0.003 * next_u01();
        let r_base = x_base * rx_ratio;
        let (g_ser, b_ser) = Branch::series_admittance(r_base, x_base);
        for d in 0..depth {
            if added >= need { break; }
            let (idx, id) = (net.buses.len(), next_id);
            next_id += 1;
            net.bus_id_to_idx.insert(id, idx);
            let is_pv_rev = (added % 100) == 0; // 1% reverse-flow PV buses
            let pd_mag = 1.5e-6 / ((d + 1) as f64);
            let pd = if is_pv_rev { -0.6 * pd_mag } else { pd_mag };
            let qd = 0.25 * pd_mag;
            net.buses.push(Bus {
                id, bus_type: BusType::Pq, pd, qd, gs: 0.0, bs: 0.0,
                vm_init: 1.0, va_init: 0.0, vmin: 0.90, vmax: 1.10, base_kv: 12.66,
            });
            net.branches.push(Branch {
                from_idx: parent, to_idx: idx, from_id: net.buses[parent].id, to_id: id,
                r: r_base, x: x_base, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0,
                rate_a: 0.5, angmin_rad: -0.52, angmax_rad: 0.52, status: true,
            });
            parent = idx;
            added += 1;
        }
    }
    net
}

/// Queries peak process RSS (`VmHWM`, page-size-independent KiB) safely (`0 unsafe`).
#[cfg(target_os = "linux")]
pub fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
        .map_or(0.0, |kib| kib / 1024.0)
}

#[cfg(not(target_os = "linux"))]
pub fn peak_rss_mb() -> f64 { 0.0 }
