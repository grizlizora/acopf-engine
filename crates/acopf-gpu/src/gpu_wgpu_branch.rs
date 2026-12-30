use acopf_core::{branch_flows, BranchFlow, GridNetwork};
use rayon::prelude::*;
#[cfg(feature = "wgpu-gpu")]
use crate::{gpu_branch_kernel::{BrParams, BrStatic, GpuBranchOut}, gpu_kernels::{df64_to_f64, f64_to_df64}, gpu_kernels_f64_ac::{BrStaticF64, GpuBranchOutF64}, gpu_pool::GpuBatchEncoder, gpu_stage::upload_buf, gpu_wgpu_exec::WgpuRuntime};

/// Zero-allocation multi-core CPU reference into caller's pre-faulted `out` slice ().
pub(crate) fn cpu_batch_branch_flows_series_into(net: &GridNetwork, vms: &[&[f64]], vas: &[&[f64]], out: &mut [BranchFlow]) {
    let (ne, nt) = (net.branches.len(), vms.len().min(vas.len()));
    if ne == 0 || nt == 0 || out.len() < nt * ne { return; }
    let eval_t = |(t, slice): (usize, &mut [BranchFlow])| {
        let (vm, va) = (vms[t], vas[t]);
        for (dst, br) in slice.iter_mut().zip(&net.branches) {
            *dst = if !br.status { BranchFlow { p_f: 0.0, q_f: 0.0, p_t: 0.0, q_t: 0.0 } }
            else { branch_flows(br, vm[br.from_idx], vm[br.to_idx], va[br.from_idx], va[br.to_idx]) };
        }
    };
    if nt * ne >= 4_096 && rayon::current_num_threads() > 1 {
        out[..nt * ne].par_chunks_mut(ne).enumerate().for_each(eval_t);
    } else {
        out[..nt * ne].chunks_mut(ne).enumerate().for_each(eval_t);
    }
}

#[cfg(feature = "wgpu-gpu")]
impl WgpuRuntime {
    pub(crate) fn branch_flows_series_df64_into(&self, net: &GridNetwork, vms: &[&[f64]], vas: &[&[f64]], out: &mut [BranchFlow]) -> bool {
        let (ne, nb, nt) = (net.branches.len(), net.buses.len(), vms.len().min(vas.len()));
        if ne == 0 || nt == 0 { return true; }
        let tot = nt * ne;
        if out.len() < tot { return false; }
        let (s_bytes, b_bytes, o_bytes, wg_x, wg_y) = ((ne * 64) as u64, (nt * nb * 16) as u64, (tot * 32) as u64, (ne as u32).div_ceil(128), nt as u32);
        if !self.can_fit_limits(s_bytes.max(b_bytes).max(o_bytes), wg_x.max(wg_y), 128) { return false; }
        let (bh, rd, hf64, mp) = (net.physics_hash(), wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, self.has_f64, self.mappable_primary);
        let Ok(mut guard) = self.pool.lock() else { return false; }; let p = &mut *guard;
        let (st_in, st_out) = (p.in_usage(), p.out_usage());
        let g = p.br_static.ensure(&self.device, s_bytes, st_in, &mut p.alloc_count) | p.br_bus.ensure(&self.device, b_bytes, st_in, &mut p.alloc_count) | p.br_out.ensure(&self.device, o_bytes, st_out, &mut p.alloc_count);
        if !mp { p.br_rd.ensure(&self.device, o_bytes, rd, &mut p.alloc_count); }
        if g || p.br_static_hash != bh || p.br_static_len != ne {
            if hf64 {
                let st: Vec<BrStaticF64> = net.branches.iter().map(|br| { let it = 1.0 / br.tap; BrStaticF64 { d: [br.g_ser, br.b_ser, 0.5 * br.b, it, it * it, br.shift_rad], meta: [br.from_idx as u32, br.to_idx as u32, u32::from(br.status), 0] } }).collect();
                self.queue.write_buffer(&p.br_static.buf, 0, bytemuck::cast_slice(&st));
            } else {
                let st: Vec<BrStatic> = net.branches.iter().map(|br| { let it = 1.0 / br.tap; BrStatic { d: [f64_to_df64(br.g_ser), f64_to_df64(br.b_ser), f64_to_df64(0.5 * br.b), f64_to_df64(it), f64_to_df64(it * it), f64_to_df64(br.shift_rad)], meta: [br.from_idx as u32, br.to_idx as u32, u32::from(br.status), 0] } }).collect();
                self.queue.write_buffer(&p.br_static.buf, 0, bytemuck::cast_slice(&st));
            }
            p.br_static_hash = bh; p.br_static_len = ne;
        }
        let pkey = (ne as u32, nb as u32, nt as u32);
        if p.br_params_key != pkey {
            self.queue.write_buffer(&p.br_params.buf, 0, bytemuck::bytes_of(&BrParams { n_br: pkey.0, n_bus: pkey.1, n_periods: pkey.2, pad: 0 }));
            p.br_params_key = pkey;
        }
        let mut enc = GpuBatchEncoder::new(&self.device, &self.queue);
        let par_bus = nt * nb >= 8_192 && rayon::current_num_threads() > 1;
        upload_buf(&self.device, &self.queue, enc.enc_mut(), &mut p.up_stage, &mut p.alloc_count, mp, &p.br_bus.buf, b_bytes, |raw| {
            if hf64 {
                let dst = bytemuck::cast_slice_mut::<u8, f64>(raw);
                let fill_t = |(t, c): (usize, &mut [f64])| { let (vm, va) = (vms[t], vas[t]); for i in 0..nb { c[2 * i] = vm[i]; c[2 * i + 1] = va[i]; } };
                if par_bus { dst.par_chunks_mut(2 * nb).enumerate().for_each(fill_t); } else { dst.chunks_mut(2 * nb).enumerate().for_each(fill_t); }
            } else {
                let dst = bytemuck::cast_slice_mut::<u8, [f32; 2]>(raw);
                let fill_t = |(t, c): (usize, &mut [[f32; 2]])| { let (vm, va) = (vms[t], vas[t]); for i in 0..nb { c[2 * i] = f64_to_df64(vm[i]); c[2 * i + 1] = f64_to_df64(va[i]); } };
                if par_bus { dst.par_chunks_mut(2 * nb).enumerate().for_each(fill_t); } else { dst.chunks_mut(2 * nb).enumerate().for_each(fill_t); }
            }
        });
        if g || p.br_bg.is_none() {
            let entries = [wgpu::BindGroupEntry { binding: 0, resource: p.br_static.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: p.br_bus.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: p.br_params.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: p.br_out.buf.as_entire_binding() }];
            p.br_bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.branch_pipe.get_bind_group_layout(0), entries: &entries }));
        }
        enc.dispatch(&self.branch_pipe, p.br_bg.as_ref().unwrap(), wg_x, wg_y);
        let par_out = tot >= 16_384 && rayon::current_num_threads() > 1;
        enc.submit_and_read_out(&p.br_out.buf, &p.br_rd.buf, o_bytes, mp, |raw| if hf64 {
            let sl = bytemuck::cast_slice::<u8, GpuBranchOutF64>(raw);
            let f = |(dc, sc): (&mut [BranchFlow], &[GpuBranchOutF64])| { for (d, o) in dc.iter_mut().zip(sc) { *d = BranchFlow { p_f: o.data[0], q_f: o.data[1], p_t: o.data[2], q_t: o.data[3] }; } };
            if par_out { out[..tot].par_chunks_mut(4096).zip(sl.par_chunks(4096)).for_each(f); } else { f((&mut out[..tot], sl)); }
        } else {
            let sl = bytemuck::cast_slice::<u8, GpuBranchOut>(raw);
            let f = |(dc, sc): (&mut [BranchFlow], &[GpuBranchOut])| { for (d, o) in dc.iter_mut().zip(sc) { *d = BranchFlow { p_f: df64_to_f64(o.data[0]), q_f: df64_to_f64(o.data[1]), p_t: df64_to_f64(o.data[2]), q_t: df64_to_f64(o.data[3]) }; } };
            if par_out { out[..tot].par_chunks_mut(4096).zip(sl.par_chunks(4096)).for_each(f); } else { f((&mut out[..tot], sl)); }
        }).is_some()
    }
}
