//! `N1PhiPool` & `B2-Split` 2-pass GPU `n1_lodf_phi` dispatch ().
#[cfg(feature = "wgpu-gpu")]
use crate::{gpu_kernels_f64::N1OutF64, gpu_n1_phi_kernel::{N1BranchF32, N1BranchF64, N1CandF32, N1CandF64, N1OutF32, N1PhiParams}, gpu_pool::{GpuBatchEncoder, GrowBuf}, gpu_stage::map_write_direct, gpu_wgpu_exec::WgpuRuntime};
#[cfg(feature = "wgpu-gpu")] use rayon::prelude::*;
#[cfg(feature = "wgpu-gpu")] use wgpu::{BindGroup, BufferUsages, Device};

#[cfg(feature = "wgpu-gpu")]
pub(crate) struct N1PhiPool {
    pub br: GrowBuf, pub br64: GrowBuf, pub phi_hi: GrowBuf, pub phi_lo: GrowBuf,
    pub cand: GrowBuf, pub params: GrowBuf, pub part: GrowBuf, pub out: GrowBuf, pub rd: GrowBuf,
    pub bg: Option<(bool, BindGroup)>, pub red_bg: Option<BindGroup>,
    pub key: u64, pub hi_scratch: Vec<f32>, pub lo_scratch: Vec<f32>, pub cand_scratch: Vec<u64>,
}

#[cfg(feature = "wgpu-gpu")]
impl N1PhiPool {
    pub fn new(dev: &Device, st_in: BufferUsages, st_out: BufferUsages, rd: BufferUsages, uni: BufferUsages, a: &mut usize) -> Self {
        Self {
            br: GrowBuf::new(dev, 4096, st_in, a), br64: GrowBuf::new(dev, 64, st_in, a),
            phi_hi: GrowBuf::new(dev, 4096, st_in, a), phi_lo: GrowBuf::new(dev, 64, st_in, a),
            cand: GrowBuf::new(dev, 4096, st_in, a), params: GrowBuf::new(dev, 64, uni, a),
            part: GrowBuf::new(dev, 4096, BufferUsages::STORAGE, a), out: GrowBuf::new(dev, 4096, st_out, a),
            rd: GrowBuf::new(dev, 64, rd, a), bg: None, red_bg: None, key: 0,
            hi_scratch: Vec::new(), lo_scratch: Vec::new(), cand_scratch: Vec::new(),
        }
    }
}

#[cfg(feature = "wgpu-gpu")]
fn hash_n1p_inputs(base_pf: &[f64], w_f: &[f64], inv_rate: &[f64], from_idx: &[usize], to_idx: &[usize], nb: usize, kc: usize, phi_flat: &[f64], hf64: bool) -> u64 {
    const P: u64 = 0x0100_0000_01b3;
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (base_pf.len() as u64) ^ ((nb as u64) << 20) ^ ((kc as u64) << 40) ^ u64::from(hf64);
    let mix = |h: &mut u64, v: u64| { *h = (*h ^ v).wrapping_mul(P); };
    let sample_f64 = |h: &mut u64, sl: &[f64]| {
        mix(h, sl.len() as u64); mix(h, sl.as_ptr() as usize as u64);
        if sl.len() <= 4096 { for &v in sl { mix(h, v.to_bits()); } }
        else { let step = (sl.len() / 64).max(1); for i in (0..sl.len()).step_by(step) { mix(h, sl[i].to_bits()); } mix(h, sl[sl.len() - 1].to_bits()); }
    };
    sample_f64(&mut h, base_pf); sample_f64(&mut h, w_f); sample_f64(&mut h, inv_rate); sample_f64(&mut h, phi_flat);
    if !from_idx.is_empty() { mix(&mut h, from_idx[0] as u64); mix(&mut h, from_idx[from_idx.len() - 1] as u64); }
    if !to_idx.is_empty() { mix(&mut h, to_idx[0] as u64); mix(&mut h, to_idx[to_idx.len() - 1] as u64); }
    h
}

#[cfg(feature = "wgpu-gpu")]
impl WgpuRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn n1_lodf_phi_batch_df64(&self, base_pf: &[f64], w_f: &[f64], inv_rate: &[f64], from_idx: &[usize], to_idx: &[usize], nb: usize, phi_flat: &[f64], scales: &[f64], out_edges: &[usize]) -> Option<Vec<(f64, usize)>> {
        let (ne, kc, hf64, mp) = (base_pf.len(), scales.len(), self.has_f64, self.mappable_primary); if ne == 0 || kc == 0 { return Some(Vec::new()); }
        let (kc_pad, n_tiles) = (kc.next_multiple_of(4), (ne as u32).div_ceil(256).clamp(1, 64));
        let (kc4, tile_e, direct) = (kc_pad / 4, (ne as u32).div_ceil(n_tiles), n_tiles == 1);
        let (wg_x, out_stride) = ((kc4 as u32).div_ceil(32), if hf64 { 16usize } else { 8usize });
        let (br_b, phi_b, c_b) = ((ne * 16) as u64, (nb * kc_pad * 4) as u64, (kc_pad * out_stride) as u64);
        let (part_b, o_b) = (((n_tiles as usize) * kc * out_stride) as u64, (kc * out_stride) as u64);
        if !self.can_fit_limits(br_b.max(phi_b).max(c_b).max(part_b), wg_x.max(n_tiles).max((kc as u32).div_ceil(64)), 64) { return None; }
        let key = hash_n1p_inputs(base_pf, w_f, inv_rate, from_idx, to_idx, nb, kc, phi_flat, hf64);
        let mut guard = self.pool.lock().ok()?; let p = &mut *guard;
        let (st_in, st_out, rd) = (p.in_usage(), p.out_usage(), BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let n1p = &mut p.n1p;
        let mut g = n1p.br.ensure(&self.device, br_b, st_in, &mut p.alloc_count) | n1p.phi_hi.ensure(&self.device, phi_b, st_in, &mut p.alloc_count) | n1p.cand.ensure(&self.device, c_b, st_in, &mut p.alloc_count) | n1p.part.ensure(&self.device, part_b, BufferUsages::STORAGE, &mut p.alloc_count) | n1p.out.ensure(&self.device, o_b, st_out, &mut p.alloc_count);
        if hf64 { g |= n1p.br64.ensure(&self.device, br_b, st_in, &mut p.alloc_count) | n1p.phi_lo.ensure(&self.device, phi_b, st_in, &mut p.alloc_count); }
        if !mp { n1p.rd.ensure(&self.device, o_b, rd, &mut p.alloc_count); }
        if g || n1p.key != key {
            let par = nb * kc_pad >= 16_384 && rayon::current_num_threads() > 1;
            let fill_br32 = |dst: &mut [N1BranchF32]| { for l in 0..ne { let act = inv_rate[l] > 0.0 && w_f[l] > 0.0; dst[l] = if act { N1BranchF32 { bp_ir: (base_pf[l] * inv_rate[l]) as f32, wf_ir: (w_f[l] * inv_rate[l]) as f32, u: from_idx[l] as u32, v: to_idx[l] as u32 } } else { N1BranchF32 { bp_ir: 0.0, wf_ir: 0.0, u: 0, v: 0 } }; } };
            if !(mp && br_b >= 65_536 && map_write_direct(&self.device, &n1p.br.buf, 0, br_b, |raw| fill_br32(bytemuck::cast_slice_mut(raw)))) {
                let mut v = vec![N1BranchF32 { bp_ir: 0.0, wf_ir: 0.0, u: 0, v: 0 }; ne]; fill_br32(&mut v); self.queue.write_buffer(&n1p.br.buf, 0, bytemuck::cast_slice(&v));
            }
            let tr_hi = |dst: &mut [f32]| {
                let row_fn = |(b, row): (usize, &mut [f32])| { for k in 0..kc { row[k] = phi_flat[k * nb + b] as f32; } for k in kc..kc_pad { row[k] = 0.0; } };
                if par { dst.par_chunks_mut(kc_pad).enumerate().for_each(row_fn); } else { dst.chunks_mut(kc_pad).enumerate().for_each(row_fn); }
            };
            if !(mp && phi_b >= 65_536 && map_write_direct(&self.device, &n1p.phi_hi.buf, 0, phi_b, |raw| tr_hi(bytemuck::cast_slice_mut(raw)))) {
                n1p.hi_scratch.resize(nb * kc_pad, 0.0); tr_hi(&mut n1p.hi_scratch); self.queue.write_buffer(&n1p.phi_hi.buf, 0, bytemuck::cast_slice(&n1p.hi_scratch));
            }
            if hf64 {
                let br64: Vec<N1BranchF64> = (0..ne).map(|l| if inv_rate[l] > 0.0 && w_f[l] > 0.0 { N1BranchF64 { bp_ir: base_pf[l] * inv_rate[l], wf_ir: w_f[l] * inv_rate[l] } } else { N1BranchF64 { bp_ir: 0.0, wf_ir: 0.0 } }).collect();
                self.queue.write_buffer(&n1p.br64.buf, 0, bytemuck::cast_slice(&br64));
                let tr_lo = |dst: &mut [f32]| {
                    let row_fn = |(b, row): (usize, &mut [f32])| { for k in 0..kc { let v = phi_flat[k * nb + b]; row[k] = (v - f64::from(v as f32)) as f32; } for k in kc..kc_pad { row[k] = 0.0; } };
                    if par { dst.par_chunks_mut(kc_pad).enumerate().for_each(row_fn); } else { dst.chunks_mut(kc_pad).enumerate().for_each(row_fn); }
                };
                n1p.lo_scratch.resize(nb * kc_pad, 0.0); tr_lo(&mut n1p.lo_scratch); self.queue.write_buffer(&n1p.phi_lo.buf, 0, bytemuck::cast_slice(&n1p.lo_scratch));
            }
            n1p.key = key;
        }
        n1p.cand_scratch.resize(if hf64 { kc_pad * 2 } else { kc_pad }, 0);
        if hf64 {
            let cs = bytemuck::cast_slice_mut::<u64, N1CandF64>(&mut n1p.cand_scratch);
            for k in 0..kc { cs[k] = N1CandF64 { scale: scales[k], out_edge: out_edges[k] as u32, pad: 0 }; }
            for k in kc..kc_pad { cs[k] = N1CandF64 { scale: 0.0, out_edge: u32::MAX, pad: 0 }; }
        } else {
            let cs = bytemuck::cast_slice_mut::<u64, N1CandF32>(&mut n1p.cand_scratch);
            for k in 0..kc { cs[k] = N1CandF32 { scale: scales[k] as f32, out_edge: out_edges[k] as u32 }; }
            for k in kc..kc_pad { cs[k] = N1CandF32 { scale: 0.0, out_edge: u32::MAX }; }
        }
        self.queue.write_buffer(&n1p.cand.buf, 0, bytemuck::cast_slice(&n1p.cand_scratch));
        self.queue.write_buffer(&n1p.params.buf, 0, bytemuck::bytes_of(&N1PhiParams { n_mon: ne as u32, n_bus: nb as u32, n_cand: kc as u32, tile_e, kc4: kc4 as u32, n_tiles, pad0: 0, pad1: 0 }));
        if g || n1p.bg.as_ref().map_or(true, |(d, _)| *d != direct) {
            let dst = if direct { n1p.out.buf.as_entire_binding() } else { n1p.part.buf.as_entire_binding() };
            let bg = if hf64 {
                let e = [wgpu::BindGroupEntry { binding: 0, resource: n1p.br.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: n1p.br64.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: n1p.phi_hi.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: n1p.phi_lo.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 4, resource: n1p.cand.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 5, resource: n1p.params.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 6, resource: dst }];
                self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.n1_phi_pipe.get_bind_group_layout(0), entries: &e })
            } else {
                let e = [wgpu::BindGroupEntry { binding: 0, resource: n1p.br.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: n1p.phi_hi.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: n1p.cand.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: n1p.params.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 4, resource: dst }];
                self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.n1_phi_pipe.get_bind_group_layout(0), entries: &e })
            };
            n1p.bg = Some((direct, bg));
        }
        if !direct && (g || n1p.red_bg.is_none()) {
            let e = [wgpu::BindGroupEntry { binding: 0, resource: n1p.part.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: n1p.params.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: n1p.out.buf.as_entire_binding() }];
            n1p.red_bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.n1_phi_red_pipe.get_bind_group_layout(0), entries: &e }));
        }
        let mut enc = GpuBatchEncoder::new(&self.device, &self.queue);
        enc.dispatch(&self.n1_phi_pipe, &n1p.bg.as_ref().unwrap().1, wg_x, n_tiles);
        if !direct { enc.dispatch(&self.n1_phi_red_pipe, n1p.red_bg.as_ref().unwrap(), (kc as u32).div_ceil(64), 1); }
        enc.submit_and_read_out(&n1p.out.buf, &n1p.rd.buf, o_b, mp, |raw| if hf64 { bytemuck::cast_slice::<u8, N1OutF64>(raw).iter().map(|o| (o.max_ratio, o.worst_line as usize)).collect() } else { bytemuck::cast_slice::<u8, N1OutF32>(raw).iter().map(|o| (o.max_ratio as f64, o.worst_line as usize)).collect() })
    }
}
