#[cfg(feature = "wgpu-gpu")]
use crate::{gpu_calibrate::median3_ns, gpu_kernels::{df64_to_f64, f64_to_df64}, gpu_kernels_f64_ac::TdPairF64, gpu_pool::GpuBatchEncoder, gpu_stage::{map_write_direct, upload_buf}, gpu_td_kernel::{TdFeederMeta, TdOutDf64}, gpu_wgpu_exec::WgpuRuntime};
#[cfg(feature = "wgpu-gpu")] use rayon::prelude::*;
#[cfg(feature = "wgpu-gpu")] use std::time::Instant;
#[cfg(feature = "wgpu-gpu")] const RD_MAP: wgpu::BufferUsages = wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST);

#[cfg(feature = "wgpu-gpu")]
pub(crate) fn fast_td_fingerprint(metas: &[TdFeederMeta], nodes: &[(f64, f64, f64, f64)]) -> u64 {
    const P: u64 = 0x0100_0000_01b3;
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (metas.len() as u64) ^ ((nodes.len() as u64) << 32);
    let mix = |h: &mut u64, v: u64| { *h = (*h ^ v).wrapping_mul(P); };
    mix(&mut h, metas.as_ptr() as usize as u64); mix(&mut h, nodes.as_ptr() as usize as u64);
    let m_step = if metas.len() <= 256 { 1 } else { (metas.len() / 64).max(1) };
    for i in (0..metas.len()).step_by(m_step) { let m = metas[i]; mix(&mut h, u64::from(m.node_start) ^ (u64::from(m.node_len) << 32) ^ (u64::from(m.max_iters) << 48)); }
    if let Some(&m) = metas.last() { mix(&mut h, u64::from(m.node_start) ^ (u64::from(m.node_len) << 32) ^ (u64::from(m.max_iters) << 48)); }
    let n_step = if nodes.len() <= 1024 { 1 } else { (nodes.len() / 64).max(1) };
    for i in (0..nodes.len()).step_by(n_step) { let (r, x, pd, qd) = nodes[i]; mix(&mut h, r.to_bits() ^ x.to_bits().rotate_left(13) ^ pd.to_bits().rotate_left(29) ^ qd.to_bits().rotate_left(47)); }
    if let Some(&(r, x, pd, qd)) = nodes.last() { mix(&mut h, r.to_bits() ^ x.to_bits().rotate_left(13) ^ pd.to_bits().rotate_left(29) ^ qd.to_bits().rotate_left(47)); }
    h
}

#[cfg(feature = "wgpu-gpu")]
impl WgpuRuntime {
    /// Self-calibrating `f64` vs `df64` auto-dispatcher with mandatory `< 1e-11` parity gate ().
    pub(crate) fn resolve_td_use_f64(&self) -> bool {
        if !self.has_f64 || self.td_pipe_f64.is_none() || self.precision_mode == "df64" { return false; }
        if self.precision_mode == "f64" { return true; }
        *self.td_use_f64.get_or_init(|| {
            let nf = 4_096usize;
            let metas: Vec<TdFeederMeta> = (0..nf).map(|f| TdFeederMeta { node_start: (f * 4) as u32, node_len: 4, max_iters: 8, pad: 0 }).collect();
            let (nodes, roots) = (vec![(0.004, 0.006, 0.005, 0.002); nf * 4], vec![(1.0, 0.0); nf]);
            let (mut out_f64, mut out_df64) = (None, None);
            let t_f64 = median3_ns(|| { let t = Instant::now(); out_f64 = self.td_fbs_exec(&metas, &nodes, &roots, Some(0xF64_A070), true); t.elapsed().as_nanos() });
            let t_df64 = median3_ns(|| { let t = Instant::now(); out_df64 = self.td_fbs_exec(&metas, &nodes, &roots, Some(0xDF64_A070), false); t.elapsed().as_nanos() });
            let df_ok = match (&out_f64, &out_df64) {
                (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(&(p0, q0), &(p1, q1))| (p0 - p1).abs().max((q0 - q1).abs()) < 1e-11),
                _ => false,
            };
            !df_ok || t_f64 <= t_df64
        })
    }

    pub(crate) fn td_fbs_batch_df64(&self, metas: &[TdFeederMeta], nodes: &[(f64, f64, f64, f64)], roots: &[(f64, f64)], static_hash: Option<u64>) -> Option<Vec<(f64, f64)>> {
        self.td_fbs_exec(metas, nodes, roots, static_hash, self.resolve_td_use_f64())
    }

    pub(crate) fn td_fbs_exec(&self, metas: &[TdFeederMeta], nodes: &[(f64, f64, f64, f64)], roots: &[(f64, f64)], static_hash: Option<u64>, use_f64: bool) -> Option<Vec<(f64, f64)>> {
        let nf = metas.len().min(roots.len()); if nf == 0 { return Some(Vec::new()); }
        let (metas, roots) = (&metas[..nf], &roots[..nf]);
        let th = static_hash.unwrap_or_else(|| fast_td_fingerprint(metas, nodes)) ^ if use_f64 { 0xA5A5_5A5A_F640_0001 } else { 0x5A5A_A5A5_DF64_0000 };
        let (mp, mut guard) = (self.mappable_primary, self.pool.lock().ok()?); let p = &mut *guard;
        let need_static = p.td_static_hash != th || p.td_static_len != nodes.len();
        let max_len = if need_static { metas.iter().map(|m| m.node_len).max().unwrap_or(0) } else { p.td_max_node_len };
        if max_len > 16 { return None; }
        let use_soa = max_len > 0 && nf.saturating_mul(max_len as usize) <= nodes.len().saturating_mul(2);
        let packed_n = if use_soa { nf * (max_len as usize) } else { nodes.len() };
        let (fast4, m_b, n_b, r_b) = (max_len <= 4, (nf * 16) as u64, (packed_n.max(1) * 32) as u64, (nf * 16) as u64);
        let (wg_sz, wg_x) = if fast4 { (128u32, (nf as u32).div_ceil(128)) } else { (64u32, (nf as u32).div_ceil(64)) };
        if !self.can_fit_limits(m_b.max(n_b).max(r_b), wg_x, wg_sz) { return None; }
        let pipe = match (use_f64, fast4) {
            (true, true) => self.td_pipe_f64_fast4.as_ref()?,
            (true, false) => self.td_pipe_f64.as_ref()?,
            (false, true) => &self.td_pipe_df64_fast4,
            (false, false) => &self.td_pipe_df64,
        };
        let (st_in, st_out) = (p.in_usage(), p.out_usage());
        let g = p.td_meta.ensure(&self.device, m_b, st_in, &mut p.alloc_count) | p.td_nodes.ensure(&self.device, n_b, st_in, &mut p.alloc_count) | p.td_roots.ensure(&self.device, r_b, st_in, &mut p.alloc_count) | p.td_out.ensure(&self.device, r_b, st_out, &mut p.alloc_count);
        if !mp { p.td_rd.ensure(&self.device, r_b, RD_MAP, &mut p.alloc_count); }
        if g || need_static {
            p.td_max_node_len = max_len;
            let pad_val = if use_soa { nf as u32 } else { 0u32 };
            let fill_meta = |dst: &mut [TdFeederMeta]| { for (d, &m) in dst.iter_mut().zip(metas) { *d = TdFeederMeta { pad: pad_val, ..m }; } };
            if !(mp && m_b >= 65_536 && map_write_direct(&self.device, &p.td_meta.buf, 0, m_b, |raw| fill_meta(bytemuck::cast_slice_mut(raw)))) {
                let mut mv = vec![TdFeederMeta { node_start: 0, node_len: 0, max_iters: 0, pad: 0 }; nf]; fill_meta(&mut mv); self.queue.write_buffer(&p.td_meta.buf, 0, bytemuck::cast_slice(&mv));
            }
            let par_n = packed_n >= 8_192 && rayon::current_num_threads() > 1;
            let pack_f64 = |dst: &mut [f64]| {
                if use_soa {
                    let ml = max_len as usize;
                    for k in 0..ml {
                        let base = k * nf * 4;
                        let fill_c = |(f, c): (usize, &mut [f64])| { let m = metas[f]; if k < m.node_len as usize { let (r, x, pd, qd) = nodes[m.node_start as usize + k]; c[0] = r; c[1] = x; c[2] = pd; c[3] = qd; } else { c.fill(0.0); } };
                        if par_n { dst[base..base + nf * 4].par_chunks_mut(4).enumerate().for_each(fill_c); } else { dst[base..base + nf * 4].chunks_mut(4).enumerate().for_each(fill_c); }
                    }
                } else {
                    let f = |(c, &(r, x, pd, qd)): (&mut [f64], &(f64, f64, f64, f64))| { c[0] = r; c[1] = x; c[2] = pd; c[3] = qd; };
                    if par_n { dst.par_chunks_mut(4).zip(nodes.par_iter()).for_each(f); } else { dst.chunks_mut(4).zip(nodes).for_each(f); }
                }
            };
            let pack_df = |dst: &mut [[f32; 2]]| {
                if use_soa {
                    let ml = max_len as usize;
                    for k in 0..ml {
                        let base = k * nf * 4;
                        let fill_c = |(f, c): (usize, &mut [[f32; 2]])| { let m = metas[f]; if k < m.node_len as usize { let (r, x, pd, qd) = nodes[m.node_start as usize + k]; c[0] = f64_to_df64(r); c[1] = f64_to_df64(x); c[2] = f64_to_df64(pd); c[3] = f64_to_df64(qd); } else { c.fill([0.0, 0.0]); } };
                        if par_n { dst[base..base + nf * 4].par_chunks_mut(4).enumerate().for_each(fill_c); } else { dst[base..base + nf * 4].chunks_mut(4).enumerate().for_each(fill_c); }
                    }
                } else {
                    let f = |(c, &(r, x, pd, qd)): (&mut [[f32; 2]], &(f64, f64, f64, f64))| { c[0] = f64_to_df64(r); c[1] = f64_to_df64(x); c[2] = f64_to_df64(pd); c[3] = f64_to_df64(qd); };
                    if par_n { dst.par_chunks_mut(4).zip(nodes.par_iter()).for_each(f); } else { dst.chunks_mut(4).zip(nodes).for_each(f); }
                }
            };
            if !(mp && n_b >= 65_536 && map_write_direct(&self.device, &p.td_nodes.buf, 0, n_b, |raw| if use_f64 { pack_f64(bytemuck::cast_slice_mut(raw)); } else { pack_df(bytemuck::cast_slice_mut(raw)); })) {
                if use_f64 { p.f64_scratch.resize(packed_n * 4, 0.0); pack_f64(&mut p.f64_scratch); self.queue.write_buffer(&p.td_nodes.buf, 0, bytemuck::cast_slice(&p.f64_scratch)); }
                else { p.df64_scratch.resize(packed_n * 4, [0.0, 0.0]); pack_df(&mut p.df64_scratch); self.queue.write_buffer(&p.td_nodes.buf, 0, bytemuck::cast_slice(&p.df64_scratch)); }
            }
            p.td_static_hash = th; p.td_static_len = nodes.len();
        }
        let mut enc = GpuBatchEncoder::new(&self.device, &self.queue);
        let par_r = nf >= 16_384 && rayon::current_num_threads() > 1;
        upload_buf(&self.device, &self.queue, enc.enc_mut(), &mut p.up_stage, &mut p.alloc_count, mp, &p.td_roots.buf, r_b, |raw| {
            if use_f64 {
                let dst = bytemuck::cast_slice_mut::<u8, f64>(raw);
                if par_r { dst.par_chunks_mut(4096).zip(roots.par_chunks(2048)).for_each(|(dc, sc)| { for (i, &(vr0, vi0)) in sc.iter().enumerate() { dc[2 * i] = vr0; dc[2 * i + 1] = vi0; } }); }
                else { for (i, &(vr0, vi0)) in roots.iter().enumerate() { dst[2 * i] = vr0; dst[2 * i + 1] = vi0; } }
            } else {
                let dst = bytemuck::cast_slice_mut::<u8, [f32; 2]>(raw);
                if par_r { dst.par_chunks_mut(4096).zip(roots.par_chunks(2048)).for_each(|(dc, sc)| { for (i, &(vr0, vi0)) in sc.iter().enumerate() { dc[2 * i] = f64_to_df64(vr0); dc[2 * i + 1] = f64_to_df64(vi0); } }); }
                else { for (i, &(vr0, vi0)) in roots.iter().enumerate() { dst[2 * i] = f64_to_df64(vr0); dst[2 * i + 1] = f64_to_df64(vi0); } }
            }
        });
        if g || p.td_bg.as_ref().map_or(true, |(f64m, f4m, sz, _)| *f64m != use_f64 || *f4m != fast4 || *sz != m_b) {
            let e = [wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &p.td_meta.buf, offset: 0, size: std::num::NonZeroU64::new(m_b) }) }, wgpu::BindGroupEntry { binding: 1, resource: p.td_nodes.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: p.td_roots.buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: p.td_out.buf.as_entire_binding() }];
            p.td_bg = Some((use_f64, fast4, m_b, self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &e })));
        }
        enc.dispatch(pipe, &p.td_bg.as_ref().unwrap().3, wg_x, 1);
        enc.submit_and_read_out(&p.td_out.buf, &p.td_rd.buf, r_b, mp, |raw| if use_f64 {
            let sl = bytemuck::cast_slice::<u8, TdPairF64>(raw);
            if par_r { sl.par_iter().with_min_len(8192).map(|o| (o.a, o.b)).collect() } else { sl.iter().map(|o| (o.a, o.b)).collect() }
        } else {
            let sl = bytemuck::cast_slice::<u8, TdOutDf64>(raw);
            if par_r { sl.par_iter().with_min_len(8192).map(|o| (df64_to_f64(o.p_root), df64_to_f64(o.q_root))).collect() } else { sl.iter().map(|o| (df64_to_f64(o.p_root), df64_to_f64(o.q_root))).collect() }
        })
    }
}
