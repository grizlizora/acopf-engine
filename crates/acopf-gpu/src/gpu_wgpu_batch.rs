#[cfg(feature = "wgpu-gpu")]
use crate::{gpu_kernels::{df64_to_f64, pack_f64_to_df64_into, pack_f64_to_df64_slice}, gpu_kernels_f64::N1OutF64, gpu_n1_kernel::{N1Out, N1Params}, gpu_pool::GpuBatchEncoder, gpu_stage::map_write_direct, gpu_wgpu_exec::WgpuRuntime};
#[cfg(feature = "wgpu-gpu")] const RD_MAP: wgpu::BufferUsages = wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST);

#[cfg(feature = "wgpu-gpu")]
impl WgpuRuntime {
    pub(crate) fn n1_lodf_batch_df64(&self, base_pf: &[f64], lodf: &[f64], inv_rate: &[f64], out_pf: &[f64]) -> Option<Vec<(f64, usize)>> {
        let (ne, kc) = (base_pf.len(), out_pf.len()); if ne == 0 || kc == 0 { return Some(Vec::new()); }
        let (b_b, l_b, f_b, o_b) = ((ne * 8) as u64, (kc * ne * 8) as u64, (kc * 8) as u64, (kc * 16) as u64);
        if !self.can_fit_limits(b_b.max(l_b).max(f_b).max(o_b), kc as u32, 128) { return None; }
        let mut guard = self.pool.lock().ok()?; let p = &mut *guard; let (st_in, st_out) = (p.in_usage(), p.out_usage());
        let g = p.n1_base.ensure(&self.device, b_b, st_in, &mut p.alloc_count) | p.n1_lodf.ensure(&self.device, l_b, st_in, &mut p.alloc_count) | p.n1_rate.ensure(&self.device, b_b, st_in, &mut p.alloc_count) | p.n1_fout.ensure(&self.device, f_b, st_in, &mut p.alloc_count) | p.n1_out.ensure(&self.device, o_b, st_out, &mut p.alloc_count);
        if !self.mappable_primary { p.n1_rd.ensure(&self.device, o_b, RD_MAP, &mut p.alloc_count); }
        if self.has_f64 {
            self.queue.write_buffer(&p.n1_base.buf, 0, bytemuck::cast_slice(base_pf)); self.queue.write_buffer(&p.n1_lodf.buf, 0, bytemuck::cast_slice(lodf));
            self.queue.write_buffer(&p.n1_rate.buf, 0, bytemuck::cast_slice(inv_rate)); self.queue.write_buffer(&p.n1_fout.buf, 0, bytemuck::cast_slice(out_pf));
        } else {
            pack_f64_to_df64_into(base_pf, &mut p.df64_scratch); self.queue.write_buffer(&p.n1_base.buf, 0, bytemuck::cast_slice(&p.df64_scratch));
            pack_f64_to_df64_into(lodf, &mut p.df64_scratch); self.queue.write_buffer(&p.n1_lodf.buf, 0, bytemuck::cast_slice(&p.df64_scratch));
            pack_f64_to_df64_into(inv_rate, &mut p.df64_scratch); self.queue.write_buffer(&p.n1_rate.buf, 0, bytemuck::cast_slice(&p.df64_scratch));
            pack_f64_to_df64_into(out_pf, &mut p.df64_scratch); self.queue.write_buffer(&p.n1_fout.buf, 0, bytemuck::cast_slice(&p.df64_scratch));
        }
        self.queue.write_buffer(&p.n1_params.buf, 0, bytemuck::bytes_of(&N1Params { n_mon: ne as u32, n_cand: kc as u32, pad0: 0, pad1: 0 }));
        if g || p.n1_bg.is_none() {
            let e = [wgpu::BindGroupEntry { binding: 0, resource: p.n1_base.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: p.n1_lodf.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: p.n1_rate.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: p.n1_fout.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 4, resource: p.n1_params.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 5, resource: p.n1_out.buf.as_entire_binding() }];
            p.n1_bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.n1_pipe.get_bind_group_layout(0), entries: &e }));
        }
        let (mut enc, hf64) = (GpuBatchEncoder::new(&self.device, &self.queue), self.has_f64);
        enc.dispatch(&self.n1_pipe, p.n1_bg.as_ref().unwrap(), kc as u32, 1);
        enc.submit_and_read_out(&p.n1_out.buf, &p.n1_rd.buf, o_b, self.mappable_primary, |raw| if hf64 { bytemuck::cast_slice::<u8, N1OutF64>(raw).iter().map(|o| (o.max_ratio, o.worst_line as usize)).collect() } else { bytemuck::cast_slice::<u8, N1Out>(raw).iter().map(|o| (df64_to_f64(o.max_ratio), o.worst_line as usize)).collect() })
    }

    pub(crate) fn batch_dots_df64(&self, pairs: &[(&[f64], &[f64])]) -> Option<Vec<f64>> {
        if pairs.is_empty() { return Some(Vec::new()); }
        let align = self.device.limits().min_storage_buffer_offset_alignment as u64;
        let (mut in_off, mut out_off, mut jobs, mut key) = (0u64, 0u64, Vec::with_capacity(pairs.len()), Vec::with_capacity(pairs.len()));
        for &(a, b) in pairs {
            let n = a.len().min(b.len()); let (in_b, n_wg) = ((n.max(1) * 8) as u64, (n.max(1) as u32).div_ceil(256).min(512)); let out_b = (n_wg as usize * 8) as u64;
            if !self.can_fit_limits(in_b.max(out_b), n_wg, 256) { return None; }
            jobs.push((n, in_off, in_b, out_off, out_b, n_wg)); key.push((in_off, in_b, out_off, out_b));
            in_off = (in_off + in_b).next_multiple_of(align); out_off = (out_off + out_b).next_multiple_of(align);
        }
        if !self.can_fit_limits(in_off.max(out_off), 1, 256) { return None; }
        let mut guard = self.pool.lock().ok()?; let p = &mut *guard; let (st_in, st_out, mp, hf64) = (p.in_usage(), p.out_usage(), self.mappable_primary, self.has_f64);
        let g = p.dot_a.ensure(&self.device, in_off, st_in, &mut p.alloc_count) | p.dot_b.ensure(&self.device, in_off, st_in, &mut p.alloc_count) | p.dot_out.ensure(&self.device, out_off, st_out, &mut p.alloc_count);
        if g { p.dot_bg = None; }
        if !mp { p.dot_rd.ensure(&self.device, out_off, RD_MAP, &mut p.alloc_count); }
        if g || p.dot_bgs_key != key {
            let layout = self.dot_pipe.get_bind_group_layout(0);
            let mk = |i, buf, off, sz| wgpu::BindGroupEntry { binding: i, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: buf, offset: off, size: std::num::NonZeroU64::new(sz) }) };
            p.dot_bgs = key.iter().map(|&(io, ib, oo, ob)| self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &[mk(0, &p.dot_a.buf, io, ib), mk(1, &p.dot_b.buf, io, ib), mk(2, &p.dot_out.buf, oo, ob)] })).collect();
            p.dot_bgs_key = key;
        }
        let mut enc = GpuBatchEncoder::new(&self.device, &self.queue);
        for (idx, (&(a, b), &(n, io, ib, _, _, n_wg))) in pairs.iter().zip(&jobs).enumerate() {
            if n == 0 { continue; }
            if !(mp && ib >= 65_536 && map_write_direct(&self.device, &p.dot_a.buf, io, ib, |raw| if hf64 { raw.copy_from_slice(bytemuck::cast_slice(&a[..n])); } else { pack_f64_to_df64_slice(&a[..n], bytemuck::cast_slice_mut(raw)); })
                 && map_write_direct(&self.device, &p.dot_b.buf, io, ib, |raw| if hf64 { raw.copy_from_slice(bytemuck::cast_slice(&b[..n])); } else { pack_f64_to_df64_slice(&b[..n], bytemuck::cast_slice_mut(raw)); })) {
                if hf64 { self.queue.write_buffer(&p.dot_a.buf, io, bytemuck::cast_slice(&a[..n])); self.queue.write_buffer(&p.dot_b.buf, io, bytemuck::cast_slice(&b[..n])); }
                else { pack_f64_to_df64_into(&a[..n], &mut p.df64_scratch); self.queue.write_buffer(&p.dot_a.buf, io, bytemuck::cast_slice(&p.df64_scratch)); pack_f64_to_df64_into(&b[..n], &mut p.df64_scratch); self.queue.write_buffer(&p.dot_b.buf, io, bytemuck::cast_slice(&p.df64_scratch)); }
            }
            enc.dispatch(&self.dot_pipe, &p.dot_bgs[idx], n_wg, 1);
        }
        enc.submit_and_read_out(&p.dot_out.buf, &p.dot_rd.buf, out_off, mp, |raw| jobs.iter().map(|&(n, _, _, oo, ob, _)| if n == 0 { 0.0 } else if hf64 { bytemuck::cast_slice::<u8, f64>(&raw[oo as usize..(oo + ob) as usize]).iter().sum() } else { bytemuck::cast_slice::<u8, [f32; 2]>(&raw[oo as usize..(oo + ob) as usize]).iter().map(|&v| df64_to_f64(v)).sum() }).collect())
    }
}
