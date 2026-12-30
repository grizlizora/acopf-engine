#[cfg(feature = "wgpu-gpu")]
use crate::{gpu_kernels::{f64_to_df64, pack_f64_to_df64_slice, unpack_df64_to_f64_slice}, gpu_pool::{GpuBatchEncoder, GrowBuf}, gpu_spmv_sell::build_sell32, gpu_stage::{upload_buf, upload_pair}};
#[cfg(feature = "wgpu-gpu")] use rayon::prelude::*;

/// 4-way ILP deterministic FNV-1a 64-bit hash of `&[f64]` using exact prime `0x0100_0000_01b3` (`#31`).
pub fn fast_hash_f64_slice(values: &[f64]) -> u64 {
    const P: u64 = 0x0100_0000_01b3;
    let (mut h0, mut h1, mut h2, mut h3) = (0xcbf2_9ce4_8422_2325u64 ^ (values.len() as u64), 0x9e37_79b9_7f4a_7c15u64, 0x517c_c1b7_2722_0a95u64, 0x94d0_49bb_1331_11ebu64);
    let mut i = 0usize;
    while i + 4 <= values.len() {
        h0 = (h0 ^ values[i].to_bits()).wrapping_mul(P); h1 = (h1 ^ values[i + 1].to_bits()).wrapping_mul(P);
        h2 = (h2 ^ values[i + 2].to_bits()).wrapping_mul(P); h3 = (h3 ^ values[i + 3].to_bits()).wrapping_mul(P);
        i += 4;
    }
    while i < values.len() { h0 = (h0 ^ values[i].to_bits()).wrapping_mul(P); i += 1; }
    ((h0 ^ h1.rotate_left(17)).wrapping_mul(P) ^ h2.rotate_left(31)).wrapping_mul(P) ^ h3.rotate_left(47)
}

#[cfg(feature = "wgpu-gpu")]
struct CachedSymPattern {
    key: (usize, usize, u64), last_vals_hash: Option<u64>, last_used: u64,
    sell_gm: Vec<u32>, sell_vals_buf: wgpu::Buffer, x_buf: wgpu::Buffer,
    y_buf: wgpu::Buffer, y_rd: wgpu::Buffer, bg: wgpu::BindGroup,
}

#[cfg(feature = "wgpu-gpu")]
pub(crate) struct GpuSymCscCache {
    entries: Vec<CachedSymPattern>, tick: u64, up_stage: Option<GrowBuf>, stage_allocs: usize,
    pub cache_hits: usize, pub index_uploads: usize, pub vals_skips: usize,
}

#[cfg(feature = "wgpu-gpu")]
impl GpuSymCscCache {
    pub fn new() -> Self { Self { entries: Vec::new(), tick: 0, up_stage: None, stage_allocs: 0, cache_hits: 0, index_uploads: 0, vals_skips: 0 } }
    fn hash_pat(col_ptr: &[usize], row_idx: &[usize]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &v in col_ptr.iter().chain(row_idx) { h ^= v as u64; h = h.wrapping_mul(0x0100_0000_01b3); }
        h
    }
    #[allow(clippy::too_many_arguments)]
    pub fn spmv_cached_into(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, pipe: &wgpu::ComputePipeline, has_f64: bool, mappable: bool, n: usize, col_ptr: &[usize], row_idx: &[usize], values: &[f64], x: &[f64], pat_hash: Option<u64>, vals_hash: Option<u64>, out: &mut [f64]) -> bool {
        use wgpu::util::DeviceExt;
        if n == 0 || values.is_empty() { out[..n].fill(0.0); return true; }
        let ph = pat_hash.filter(|&h| h != 0).unwrap_or_else(|| Self::hash_pat(col_ptr, row_idx));
        let vhash = vals_hash.unwrap_or_else(|| fast_hash_f64_slice(values));
        let key = (n, values.len(), ph);
        self.tick += 1;
        let idx = if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.cache_hits += 1; self.entries[pos].last_used = self.tick; pos
        } else {
            let max_b = u64::from(dev.limits().max_storage_buffer_binding_size).min(dev.limits().max_buffer_size);
            let Some((sp, sc, sgm, perm)) = build_sell32(n, col_ptr, row_idx, max_b) else { return false; };
            self.index_uploads += 1;
            let init = |s: &[u32]| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(s), usage: wgpu::BufferUsages::STORAGE });
            let (b_sp, b_ci, b_pm) = (init(&sp), init(&sc), init(&perm));
            let mk = |sz: u64, u| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: sz.max(16), usage: u, mapped_at_creation: false });
            let (vb, xb) = ((sgm.len() * 8) as u64, (n * 8) as u64);
            let in_u = if mappable { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_DST } else { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST };
            let y_u = if mappable { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ } else { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC };
            let (sell_vals_buf, x_buf, y_buf, y_rd) = (mk(vb, in_u), mk(xb, in_u), mk(xb, y_u), mk(if mappable { 16 } else { xb }, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST));
            let y_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &y_buf, offset: 0, size: std::num::NonZeroU64::new(xb) });
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: b_sp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_ci.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sell_vals_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_pm.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: y_res },
            ];
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            if self.entries.len() >= 8 { let ev = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used).map(|(i, _)| i).unwrap_or(0); self.entries.swap_remove(ev); }
            self.entries.push(CachedSymPattern { key, last_vals_hash: None, last_used: self.tick, sell_gm: sgm, sell_vals_buf, x_buf, y_buf, y_rd, bg });
            self.entries.len() - 1
        };
        let entry = &mut self.entries[idx];
        let mut batch = GpuBatchEncoder::new(dev, queue);
        let xb = (n * 8) as u64;
        let fill_x = |raw: &mut [u8]| {
            if has_f64 { raw.copy_from_slice(bytemuck::cast_slice(&x[..n])); }
            else { pack_f64_to_df64_slice(&x[..n], bytemuck::cast_slice_mut(raw)); }
        };
        if entry.last_vals_hash != Some(vhash) {
            let (gm, vb, par) = (&entry.sell_gm, (entry.sell_gm.len() * 8) as u64, entry.sell_gm.len() >= 16_384 && rayon::current_num_threads() > 1);
            let fill_v = |raw: &mut [u8]| {
                if has_f64 {
                    let dst = bytemuck::cast_slice_mut::<u8, f64>(raw);
                    let f = |(d, &g): (&mut f64, &u32)| *d = if g == u32::MAX { 0.0 } else { values[g as usize] };
                    if par { dst.par_iter_mut().zip(gm.par_iter()).for_each(f); } else { dst.iter_mut().zip(gm).for_each(f); }
                } else {
                    let dst = bytemuck::cast_slice_mut::<u8, [f32; 2]>(raw);
                    let f = |(d, &g): (&mut [f32; 2], &u32)| *d = if g == u32::MAX { [0.0, 0.0] } else { f64_to_df64(values[g as usize]) };
                    if par { dst.par_iter_mut().zip(gm.par_iter()).for_each(f); } else { dst.iter_mut().zip(gm).for_each(f); }
                }
            };
            upload_pair(dev, queue, batch.enc_mut(), &mut self.up_stage, &mut self.stage_allocs, mappable, &entry.sell_vals_buf, vb, fill_v, &entry.x_buf, xb, fill_x);
            entry.last_vals_hash = Some(vhash);
        } else {
            self.vals_skips += 1;
            upload_buf(dev, queue, batch.enc_mut(), &mut self.up_stage, &mut self.stage_allocs, mappable, &entry.x_buf, xb, fill_x);
        }
        batch.dispatch(pipe, &entry.bg, (n as u32).div_ceil(128), 1);
        batch.submit_and_read_out(&entry.y_buf, &entry.y_rd, xb, mappable, |raw| {
            if has_f64 { out[..n].copy_from_slice(bytemuck::cast_slice::<u8, f64>(raw)); }
            else { unpack_df64_to_f64_slice(bytemuck::cast_slice::<u8, [f32; 2]>(raw), &mut out[..n]); }
        }).is_some()
    }
}
