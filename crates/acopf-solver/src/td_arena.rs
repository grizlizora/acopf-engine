use acopf_core::GridNetwork;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering::Relaxed};

/// Compact 16-byte radial feeder node (`WP-F` / `F7`).
#[derive(Debug, Clone, Copy)]
pub struct ArenaNode { pub bus_idx: u32, pub parent_bus: u32, pub parent_local: u32, pub branch_idx: u32 }

/// Flat contiguous SoA arena of all radial feeders (`WP-3`: atomic zero-page `0u32` sentinels, `0 unsafe`, deterministic).
pub struct RadialFeederArena {
    pub nodes: Vec<ArenaNode>, pub offsets: Vec<usize>, pub root_bus: Vec<usize>,
    pub core_buses: Vec<usize>, pub bus_to_flat: Vec<AtomicU32>, pub bus_to_fid: Vec<AtomicU32>,
    pub is_rad_br: Vec<AtomicU8>, pub n_root_children: Vec<u32>, pub has_shunts: bool,
    pub p_eq_lin: Vec<f64>, pub q_eq_lin: Vec<f64>,
    pub v_in_min: Vec<f64>, pub v_in_max: Vec<f64>, pub v_out_min: Vec<f64>, pub v_out_max: Vec<f64>,
}
impl RadialFeederArena {
    #[inline] pub fn n_feeders(&self) -> usize { self.root_bus.len() }
    #[inline] pub fn feeder_nodes(&self, fi: usize) -> &[ArenaNode] { &self.nodes[self.offsets[fi]..self.offsets[fi + 1]] }
    #[inline] pub fn feeder_len(&self, fi: usize) -> usize { self.offsets[fi + 1] - self.offsets[fi] }
}

/// Wave-parallel CSR-free XOR-peeling + parallel atomic `B`-bucket wave packing (`WP-3`, `0 unsafe`, 100% deterministic).
pub fn detect_radial_arena_fast(net: &GridNetwork) -> Option<RadialFeederArena> {
    let (nb, ne) = (net.buses.len(), net.branches.len());
    if nb < 32 { return None; }
    let mut blocked = vec![false; nb];
    if net.ref_bus_idx < nb { blocked[net.ref_bus_idx] = true; }
    for g in &net.generators { blocked[g.bus_idx] = true; }
    let par = nb >= 32_768 && rayon::current_num_threads() > 1;
    let mk_a32 = |n: usize| if par { (0..n).into_par_iter().map(|_| AtomicU32::new(0)).collect::<Vec<_>>() } else { (0..n).map(|_| AtomicU32::new(0)).collect() };
    let mk_a8 = |n: usize| if par { (0..n).into_par_iter().map(|_| AtomicU8::new(0)).collect::<Vec<_>>() } else { (0..n).map(|_| AtomicU8::new(0)).collect() };
    let ((da, na, ea), (mut br_elig, mut br_shunt)) = ((mk_a32(nb), mk_a32(nb), mk_a32(nb)), (vec![0u64; ne.div_ceil(64)], vec![0u64; ne.div_ceil(64)]));
    let reg_branch = |base: usize, ch: &[acopf_core::Branch], bits: &mut [u64], sh_bits: &mut [u64]| {
        for (k, br) in ch.iter().enumerate() {
            if !br.status { continue; }
            let (u, v, e) = (br.from_idx, br.to_idx, (base + k) as u32);
            if u == v { da[u].fetch_add(2, Relaxed); continue; }
            da[u].fetch_add(1, Relaxed); da[v].fetch_add(1, Relaxed); na[u].fetch_xor(v as u32, Relaxed); na[v].fetch_xor(u as u32, Relaxed); ea[u].fetch_xor(e, Relaxed); ea[v].fetch_xor(e, Relaxed);
            if (br.tap - 1.0).abs() < 1e-9 && br.shift_rad.abs() < 1e-9 && br.r >= 0.0 && br.x >= 0.0 { bits[k >> 6] |= 1u64 << (k & 63); }
            if br.b != 0.0 { sh_bits[k >> 6] |= 1u64 << (k & 63); }
        }
    };
    if par { net.branches.par_chunks(16_384).zip(br_elig.par_chunks_mut(256)).zip(br_shunt.par_chunks_mut(256)).enumerate().for_each(|(blk, ((ch, bits), sh))| reg_branch(blk * 16_384, ch, bits, sh)); }
    else { reg_branch(0, &net.branches, &mut br_elig, &mut br_shunt); }
    let is_elig = |e: usize| e < ne && ((br_elig[e >> 6] >> (e & 63)) & 1) != 0;
    let mut cur_wave: Vec<u32> = if par { (0..nb).into_par_iter().filter(|&i| !blocked[i] && da[i].load(Relaxed) == 1 && is_elig(ea[i].load(Relaxed) as usize)).map(|i| i as u32).collect() }
        else { (0..nb).filter(|&i| !blocked[i] && da[i].load(Relaxed) == 1 && is_elig(ea[i].load(Relaxed) as usize)).map(|i| i as u32).collect() };
    if cur_wave.is_empty() { return None; }
    let ((is_rad, p_bus, p_br, is_rad_br), (mut waves, mut total_peeled, mut rad_sh_br)) = ((mk_a8(nb), mk_a32(nb), mk_a32(nb), mk_a8(ne)), (Vec::<Vec<u32>>::with_capacity(16), 0usize, false));
    let check_u = |&u32_id: &u32| -> Option<(u32, u32, u32)> {
        let u = u32_id as usize; if da[u].load(Relaxed) != 1 || blocked[u] { return None; }
        let (p, e) = (na[u].load(Relaxed) as usize, ea[u].load(Relaxed) as usize);
        if p >= nb || !is_elig(e) { return None; }
        let dp = da[p].load(Relaxed); (dp > 1 || (dp == 1 && blocked[p])).then_some((u32_id, p as u32, e as u32))
    };
    let scatter_u = |&(u, p, e): &(u32, u32, u32)| -> bool {
        let (ui, ei) = (u as usize, e as usize);
        is_rad[ui].store(1, Relaxed); p_bus[ui].store(p + 1, Relaxed); p_br[ui].store(e + 1, Relaxed); is_rad_br[ei].store(1, Relaxed); da[ui].store(0, Relaxed);
        ((br_shunt[ei >> 6] >> (ei & 63)) & 1) != 0
    };
    let update_p = |&(u, p, e): &(u32, u32, u32)| -> Option<u32> {
        let pi = p as usize; na[pi].fetch_xor(u, Relaxed); ea[pi].fetch_xor(e, Relaxed);
        (da[pi].fetch_sub(1, Relaxed) == 2 && !blocked[pi]).then_some(p)
    };
    let (mut accepted, mut next_wave): (Vec<(u32, u32, u32)>, Vec<u32>) = (Vec::with_capacity(cur_wave.len()), Vec::with_capacity(cur_wave.len()));
    while !cur_wave.is_empty() {
        accepted.clear();
        if par && cur_wave.len() >= 16_384 { accepted.par_extend(cur_wave.par_iter().filter_map(check_u)); } else { accepted.extend(cur_wave.iter().filter_map(check_u)); }
        if accepted.is_empty() { break; }
        if par && accepted.len() >= 16_384 { rad_sh_br |= accepted.par_iter().map(scatter_u).reduce(|| false, |a, b| a | b); } else { for x in &accepted { rad_sh_br |= scatter_u(x); } }
        next_wave.clear();
        if par && accepted.len() >= 16_384 { next_wave.par_extend(accepted.par_iter().filter_map(update_p)); } else { next_wave.extend(accepted.iter().filter_map(update_p)); }
        if par && next_wave.len() >= 16_384 { next_wave.par_sort_unstable(); next_wave = next_wave.par_iter().copied().filter(|&p| da[p as usize].load(Relaxed) == 1 && is_elig(ea[p as usize].load(Relaxed) as usize)).collect(); }
        else { next_wave.sort_unstable(); next_wave.retain(|&p| da[p as usize].load(Relaxed) == 1 && is_elig(ea[p as usize].load(Relaxed) as usize)); }
        total_peeled += accepted.len();
        waves.push(if par && accepted.len() >= 16_384 { accepted.par_iter().map(|&(u, _, _)| u).collect() } else { accepted.iter().map(|&(u, _, _)| u).collect() });
        std::mem::swap(&mut cur_wave, &mut next_wave);
    }
    if total_peeled < 32 || total_peeled * 2 < nb { return None; }
    let core_buses: Vec<usize> = if par { (0..nb).into_par_iter().filter(|&i| is_rad[i].load(Relaxed) == 0).collect() } else { (0..nb).filter(|&i| is_rad[i].load(Relaxed) == 0).collect() };
    let has_shunts = rad_sh_br || if par { net.buses.par_iter().zip(&is_rad).any(|(b, r)| r.load(Relaxed) != 0 && (b.gs != 0.0 || b.bs != 0.0)) } else { net.buses.iter().zip(&is_rad).any(|(b, r)| r.load(Relaxed) != 0 && (b.gs != 0.0 || b.bs != 0.0)) };
    let is_root = mk_a8(nb);
    for wave in &waves {
        let mark_r = |&u: &u32| { let p = (p_bus[u as usize].load(Relaxed) - 1) as usize; if is_rad[p].load(Relaxed) == 0 { is_root[p].store(1, Relaxed); } };
        if par && wave.len() >= 16_384 { wave.par_iter().for_each(mark_r); } else { wave.iter().for_each(mark_r); }
    }
    let (mut root_bus, mut root_to_fid) = (Vec::new(), vec![0u32; nb]);
    for &r in &core_buses { if is_root[r].load(Relaxed) != 0 { let id = root_bus.len(); root_to_fid[r] = (id + 1) as u32; root_bus.push(r); } }
    let (n_f, bus_to_fid, bus_to_flat) = (root_bus.len(), mk_a32(nb), mk_a32(nb));
    let (lens_a, nrc_a) = (mk_a32(n_f), mk_a32(n_f));
    for wave in waves.iter().rev() {
        let pass1 = |&u32_id: &u32| {
            let (u, p) = (u32_id as usize, (p_bus[u32_id as usize].load(Relaxed) - 1) as usize);
            let is_direct = is_rad[p].load(Relaxed) == 0;
            let fid1 = if is_direct { root_to_fid[p] } else { bus_to_fid[p].load(Relaxed) };
            bus_to_fid[u].store(fid1, Relaxed); let fid = (fid1 - 1) as usize;
            lens_a[fid].fetch_add(1, Relaxed); if is_direct { nrc_a[fid].fetch_add(1, Relaxed); }
        };
        if par && wave.len() >= 16_384 { wave.par_iter().for_each(pass1); } else { wave.iter().for_each(pass1); }
    }
    let mut offsets = Vec::with_capacity(n_f + 1); offsets.push(0);
    for a in &lens_a { offsets.push(offsets.last().unwrap() + a.load(Relaxed) as usize); }
    let n_root_children: Vec<u32> = nrc_a.into_iter().map(AtomicU32::into_inner).collect();
    let mut nodes = vec![ArenaNode { bus_idx: 0, parent_bus: 0, parent_local: 0, branch_idx: 0 }; total_peeled];
    let (mut cur_root, mut cur_deep): (Vec<usize>, Vec<usize>) = (offsets[..n_f].to_vec(), (0..n_f).map(|fi| offsets[fi] + n_root_children[fi] as usize).collect());
    let ch_sz = n_f.div_ceil((rayon::current_num_threads() * 4).clamp(1, n_f.max(1)));
    let ranges: Vec<(usize, usize)> = (0..n_f).step_by(ch_sz).map(|lo| (lo, (lo + ch_sz).min(n_f))).collect();
    let (mut node_buckets, mut rest) = (Vec::with_capacity(ranges.len()), nodes.as_mut_slice());
    for &(lo, hi) in &ranges { let (hd, tl) = rest.split_at_mut(offsets[hi] - offsets[lo]); node_buckets.push(hd); rest = tl; }
    for wave in waves.iter().rev() {
        if par && wave.len() >= 16_384 && ranges.len() > 1 {
            let chunk_buckets: Vec<Vec<Vec<u32>>> = wave.par_chunks(16_384).map(|ch| { let mut local = vec![Vec::new(); ranges.len()]; for &u in ch { local[((bus_to_fid[u as usize].load(Relaxed) - 1) as usize) / ch_sz].push(u); } local }).collect();
            node_buckets.par_iter_mut().zip(cur_root.par_chunks_mut(ch_sz)).zip(cur_deep.par_chunks_mut(ch_sz)).enumerate().for_each(|(bi, ((nb_s, cr_b), cd_b))| {
                let (f_lo, base_off) = (ranges[bi].0, offsets[ranges[bi].0]);
                for cb in &chunk_buckets { for &u32_id in &cb[bi] {
                    let (u, p, fid) = (u32_id as usize, (p_bus[u32_id as usize].load(Relaxed) - 1) as usize, (bus_to_fid[u32_id as usize].load(Relaxed) - 1) as usize);
                    let (pos, pl) = if is_rad[p].load(Relaxed) == 0 { let pos = cr_b[fid - f_lo]; cr_b[fid - f_lo] += 1; (pos, u32::MAX) } else { let pos = cd_b[fid - f_lo]; cd_b[fid - f_lo] += 1; (pos, ((bus_to_flat[p].load(Relaxed) - 1) as usize - offsets[fid]) as u32) };
                    bus_to_flat[u].store((pos + 1) as u32, Relaxed); nb_s[pos - base_off] = ArenaNode { bus_idx: u32_id, parent_bus: p as u32, parent_local: pl, branch_idx: p_br[u].load(Relaxed) - 1 };
                } }
            });
        } else {
            for &u32_id in wave {
                let (u, p, fid) = (u32_id as usize, (p_bus[u32_id as usize].load(Relaxed) - 1) as usize, (bus_to_fid[u32_id as usize].load(Relaxed) - 1) as usize);
                let (bi, (pos, pl)) = (fid / ch_sz, if is_rad[p].load(Relaxed) == 0 { let pos = cur_root[fid]; cur_root[fid] += 1; (pos, u32::MAX) } else { let pos = cur_deep[fid]; cur_deep[fid] += 1; (pos, ((bus_to_flat[p].load(Relaxed) - 1) as usize - offsets[fid]) as u32) });
                bus_to_flat[u].store((pos + 1) as u32, Relaxed); node_buckets[bi][pos - offsets[ranges[bi].0]] = ArenaNode { bus_idx: u32_id, parent_bus: p as u32, parent_local: pl, branch_idx: p_br[u].load(Relaxed) - 1 };
            }
        }
    }
    Some(RadialFeederArena { nodes, offsets, root_bus, core_buses, bus_to_flat, bus_to_fid, is_rad_br, n_root_children, has_shunts, p_eq_lin: vec![0.0; n_f], q_eq_lin: vec![0.0; n_f], v_in_min: vec![0.0; n_f], v_in_max: vec![0.0; n_f], v_out_min: vec![0.0; n_f], v_out_max: vec![0.0; n_f] })
}
