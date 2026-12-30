use crate::td_arena::{ArenaNode, RadialFeederArena};
use acopf_core::{GpuMode, GridNetwork};

/// Checks if a feeder slice is a shunt-free linear chain of length `<= 16` eligible for `WGSL_TD_FBS_BATCH`.
pub fn is_gpu_chain_slice(net: &GridNetwork, nodes: &[ArenaNode]) -> bool {
    let m = nodes.len();
    if m == 0 || m > 16 { return false; }
    nodes.iter().enumerate().all(|(k, nd)| {
        let (br, b) = (&net.branches[nd.branch_idx as usize], &net.buses[nd.bus_idx as usize]);
        let want = if k == 0 { u32::MAX } else { (k - 1) as u32 };
        nd.parent_local == want && br.b == 0.0 && b.gs == 0.0 && b.bs == 0.0
    })
}

/// Optional GPU batched FBS tau evaluation on `RadialFeederArena` (`#28`, `13.3` early gate).
#[cfg(feature = "wgpu-gpu")]
pub fn try_gpu_td_taus_arena(
    net: &GridNetwork, arena: &RadialFeederArena, active_idx: &[usize],
    orig_to_core: &[u32], core_vm: &[f64], core_va: &[f64], mode: GpuMode,
) -> Option<(Vec<(f64, f64)>, Vec<bool>)> {
    if mode == GpuMode::Cpu || !acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::TdFbs, active_idx.len().saturating_mul(192), mode) { return None; }
    let gpu_elig: Vec<usize> = active_idx.iter().copied().filter(|&fi| is_gpu_chain_slice(net, arena.feeder_nodes(fi))).collect();
    let total_node_iters: usize = gpu_elig.iter().map(|&fi| arena.feeder_len(fi) * 12).sum();
    if gpu_elig.is_empty() || !acopf_gpu::calibrate_compute_gate(acopf_gpu::GpuOp::TdFbs, total_node_iters, mode) { return None; }
    let (mut metas, mut nodes, mut roots) = (Vec::with_capacity(gpu_elig.len()), Vec::new(), Vec::with_capacity(gpu_elig.len()));
    for &fi in &gpu_elig {
        let nds = arena.feeder_nodes(fi);
        let start = nodes.len() as u32;
        for nd in nds {
            let (br, b) = (&net.branches[nd.branch_idx as usize], &net.buses[nd.bus_idx as usize]);
            nodes.push((br.r, br.x, b.pd, b.qd));
        }
        metas.push(acopf_gpu::TdFeederMeta { node_start: start, node_len: nds.len() as u32, max_iters: 12, pad: 0 });
        let rc = (orig_to_core[arena.root_bus[fi]] - 1) as usize;
        let (s, c) = core_va[rc].sin_cos();
        roots.push((core_vm[rc] * c, core_vm[rc] * s));
    }
    let pq = acopf_gpu::gpu_batch_td_fbs(&metas, &nodes, &roots, mode);
    let (mut taus, mut done) = (vec![(0.0, 0.0); arena.n_feeders()], vec![false; arena.n_feeders()]);
    for (&fi, &(pr, qr)) in gpu_elig.iter().zip(&pq) {
        taus[fi] = (pr - arena.p_eq_lin[fi], qr - arena.q_eq_lin[fi]);
        done[fi] = true;
    }
    Some((taus, done))
}

#[cfg(not(feature = "wgpu-gpu"))]
pub fn try_gpu_td_taus_arena(
    _: &GridNetwork, _: &RadialFeederArena, _: &[usize], _: &[u32], _: &[f64], _: &[f64], _: GpuMode,
) -> Option<(Vec<(f64, f64)>, Vec<bool>)> { None }
