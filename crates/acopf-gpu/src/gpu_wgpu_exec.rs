#[cfg(feature = "wgpu-gpu")]
use crate::{gpu_branch_kernel::WGSL_BRANCH_FLOWS, gpu_kernels::{df64_to_f64, pack_f64_to_df64_slice, WGSL_DOT_DF64}, gpu_kernels_f64::{WGSL_DOT_F64, WGSL_N1_LODF_F64, WGSL_SPMV_SELL_F64}, gpu_kernels_f64_ac::WGSL_BRANCH_FLOWS_F64, gpu_n1_kernel::WGSL_N1_LODF_BATCH, gpu_n1_phi_f64_kernel::{WGSL_N1_LODF_PHI_F64, WGSL_N1_PHI_REDUCE_F64}, gpu_n1_phi_kernel::{WGSL_N1_LODF_PHI_F32, WGSL_N1_PHI_REDUCE_F32}, gpu_pool::{GpuBatchEncoder, GpuBufferPool}, gpu_spmv_cache::GpuSymCscCache, gpu_spmv_sell::WGSL_SPMV_SELL_DF64, gpu_stage::upload_pair, gpu_td_f64_kernel::WGSL_TD_FBS_F64, gpu_td_kernel::WGSL_TD_FBS_BATCH};
#[cfg(feature = "wgpu-gpu")]
use std::sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex, OnceLock};

#[cfg(feature = "wgpu-gpu")]
pub(crate) struct WgpuRuntime {
    pub(crate) device: wgpu::Device, pub(crate) queue: wgpu::Queue, pub(crate) limits: wgpu::Limits,
    pub(crate) has_f64: bool, pub(crate) mappable_primary: bool, pub(crate) precision_mode: &'static str,
    pub(crate) healthy: Arc<AtomicBool>,
    pub(crate) spmv_pipe: wgpu::ComputePipeline, pub(crate) dot_pipe: wgpu::ComputePipeline,
    pub(crate) branch_pipe: wgpu::ComputePipeline, pub(crate) n1_pipe: wgpu::ComputePipeline,
    pub(crate) n1_phi_pipe: wgpu::ComputePipeline, pub(crate) n1_phi_red_pipe: wgpu::ComputePipeline,
    pub(crate) td_pipe_df64: wgpu::ComputePipeline, pub(crate) td_pipe_df64_fast4: wgpu::ComputePipeline,
    pub(crate) td_pipe_f64: Option<wgpu::ComputePipeline>, pub(crate) td_pipe_f64_fast4: Option<wgpu::ComputePipeline>,
    pub(crate) td_use_f64: OnceLock<bool>,
    pub(crate) pool: Mutex<GpuBufferPool>, pub(crate) spmv_cache: Mutex<GpuSymCscCache>,
}

#[cfg(feature = "wgpu-gpu")]
impl WgpuRuntime {
    #[inline] pub(crate) fn is_healthy(&self) -> bool { self.healthy.load(Ordering::Acquire) }
    pub(crate) fn from_adapter(adapter: wgpu::Adapter, is_unified_mem: bool) -> Option<Self> {
        let precision_mode = crate::gpu_probe::gpu_precision_env();
        let want_f64 = precision_mode != "df64" && adapter.features().contains(wgpu::Features::SHADER_F64);
        if want_f64 { Self::try_init(&adapter, is_unified_mem, precision_mode, true).or_else(|| Self::try_init(&adapter, is_unified_mem, precision_mode, false)) }
        else { Self::try_init(&adapter, is_unified_mem, precision_mode, false) }
    }
    fn try_init(adapter: &wgpu::Adapter, is_unified_mem: bool, precision_mode: &'static str, try_f64: bool) -> Option<Self> {
        let alim = adapter.limits();
        if alim.max_compute_workgroup_storage_size < 16_384 { return None; }
        let mappable_primary = is_unified_mem && adapter.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let base_feat = if mappable_primary { wgpu::Features::MAPPABLE_PRIMARY_BUFFERS } else { wgpu::Features::empty() };
        let req = |f: wgpu::Features| pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("acopf-gpu"), required_features: f, required_limits: alim.clone(), memory_hints: Default::default() }, None)).ok();
        let (has_f64, (device, queue)) = if try_f64 { (true, req(base_feat | wgpu::Features::SHADER_F64)?) } else { (false, req(base_feat)?) };
        let (limits, healthy) = (device.limits(), Arc::new(AtomicBool::new(true)));
        let (h1, h2) = (Arc::clone(&healthy), Arc::clone(&healthy));
        device.on_uncaptured_error(Box::new(move |_| { h1.store(false, Ordering::Release); }));
        device.set_device_lost_callback(move |_, _| { h2.store(false, Ordering::Release); });
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mk_mod = |lbl: &str, src: &str| device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(lbl), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let mk_p = |lbl: &str, m: &wgpu::ShaderModule, entry: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(lbl), layout: None, module: m, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        let mk = |lbl: &str, src: &str, entry: &str| { let m = mk_mod(lbl, src); mk_p(lbl, &m, entry) };
        let (sp, dt, br, n1, n1p, n1r) = if has_f64 {
            (WGSL_SPMV_SELL_F64, WGSL_DOT_F64, WGSL_BRANCH_FLOWS_F64, WGSL_N1_LODF_F64, WGSL_N1_LODF_PHI_F64, WGSL_N1_PHI_REDUCE_F64)
        } else {
            (WGSL_SPMV_SELL_DF64, WGSL_DOT_DF64, WGSL_BRANCH_FLOWS, WGSL_N1_LODF_BATCH, WGSL_N1_LODF_PHI_F32, WGSL_N1_PHI_REDUCE_F32)
        };
        let (spmv_pipe, dot_pipe, branch_pipe, n1_pipe, n1_phi_pipe, n1_phi_red_pipe) = (mk("spmv", sp, "spmv_sell_main"), mk("dot", dt, "dot_main"), mk("br", br, "branch_flows_main"), mk("n1", n1, "n1_lodf_main"), mk("n1p", n1p, "n1_phi_main"), mk("n1r", n1r, "n1_phi_red_main"));
        let td_df_mod = mk_mod("td_df64", WGSL_TD_FBS_BATCH);
        let (td_pipe_df64, td_pipe_df64_fast4) = (mk_p("td_df64_g16", &td_df_mod, "td_fbs_gen16"), mk_p("td_df64_f4", &td_df_mod, "td_fbs_fast4"));
        let (td_pipe_f64, td_pipe_f64_fast4) = if has_f64 {
            let tm = mk_mod("td_f64", WGSL_TD_FBS_F64);
            (Some(mk_p("td_f64_g16", &tm, "td_fbs_gen16")), Some(mk_p("td_f64_f4", &tm, "td_fbs_fast4")))
        } else { (None, None) };
        if let Some(err) = pollster::block_on(device.pop_error_scope()) { eprintln!("[acopf-gpu] wgpu shader/pipeline error (f64={has_f64}): {err}"); return None; }
        if !healthy.load(Ordering::Acquire) { return None; }
        Some(Self { spmv_pipe, dot_pipe, branch_pipe, n1_pipe, n1_phi_pipe, n1_phi_red_pipe, td_pipe_df64, td_pipe_df64_fast4, td_pipe_f64, td_pipe_f64_fast4, td_use_f64: OnceLock::new(), pool: Mutex::new(GpuBufferPool::new(&device, mappable_primary)), spmv_cache: Mutex::new(GpuSymCscCache::new()), device, queue, limits, has_f64, mappable_primary, precision_mode, healthy })
    }
    #[inline]
    pub(crate) fn can_fit_limits(&self, max_buf_bytes: u64, wg_x: u32, req_wg_size: u32) -> bool {
        self.is_healthy() && max_buf_bytes <= u64::from(self.limits.max_storage_buffer_binding_size) && max_buf_bytes <= self.limits.max_buffer_size && wg_x <= self.limits.max_compute_workgroups_per_dimension && req_wg_size <= self.limits.max_compute_invocations_per_workgroup
    }
    pub(crate) fn stats(&self) -> (usize, usize, usize, usize) {
        let Ok(p) = self.pool.lock() else { return (0, 0, 0, 0); };
        let Ok(c) = self.spmv_cache.lock() else { return (p.alloc_count, 0, 0, 0); };
        (p.alloc_count, c.cache_hits, c.index_uploads, c.vals_skips)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spmv_sym_csc_cached_into(&self, n: usize, col_ptr: &[usize], row_idx: &[usize], vals: &[f64], x: &[f64], pat_hash: Option<u64>, vals_hash: Option<u64>, out: &mut [f64]) -> bool {
        if !self.can_fit_limits(((vals.len() * 16).max(n * 8)) as u64, (n as u32).div_ceil(128), 128) { return false; }
        let Ok(mut c) = self.spmv_cache.lock() else { return false; };
        c.spmv_cached_into(&self.device, &self.queue, &self.spmv_pipe, self.has_f64, self.mappable_primary, n, col_ptr, row_idx, vals, x, pat_hash, vals_hash, out)
    }
    pub(crate) fn dot_df64(&self, a: &[f64], b: &[f64]) -> Option<f64> {
        let n = a.len().min(b.len()); if n == 0 { return Some(0.0); }
        let (in_b, n_wg) = ((n * 8) as u64, (n as u32).div_ceil(256).min(512));
        let out_b = (n_wg as usize * 8) as u64;
        if !self.can_fit_limits(in_b.max(out_b), n_wg, 256) { return None; }
        let rd = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let mut guard = self.pool.lock().ok()?; let p = &mut *guard;
        let (st_in, st_out, hf64, mp) = (p.in_usage(), p.out_usage(), self.has_f64, self.mappable_primary);
        let g = p.dot_a.ensure(&self.device, in_b, st_in, &mut p.alloc_count) | p.dot_b.ensure(&self.device, in_b, st_in, &mut p.alloc_count) | p.dot_out.ensure(&self.device, out_b, st_out, &mut p.alloc_count);
        if g { p.dot_bgs.clear(); p.dot_bgs_key.clear(); }
        if !mp { p.dot_rd.ensure(&self.device, out_b, rd, &mut p.alloc_count); }
        let mut enc = GpuBatchEncoder::new(&self.device, &self.queue);
        let fill_v = |src: &[f64], raw: &mut [u8]| if hf64 { raw.copy_from_slice(bytemuck::cast_slice(src)); } else { pack_f64_to_df64_slice(src, bytemuck::cast_slice_mut(raw)); };
        upload_pair(&self.device, &self.queue, enc.enc_mut(), &mut p.up_stage, &mut p.alloc_count, mp, &p.dot_a.buf, in_b, |raw| fill_v(&a[..n], raw), &p.dot_b.buf, in_b, |raw| fill_v(&b[..n], raw));
        if g || p.dot_bg.as_ref().map_or(true, |(ib, ob, _)| *ib != in_b || *ob != out_b) {
            let be = |binding, buffer, sz| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: std::num::NonZeroU64::new(sz) }) };
            p.dot_bg = Some((in_b, out_b, self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.dot_pipe.get_bind_group_layout(0), entries: &[be(0, &p.dot_a.buf, in_b), be(1, &p.dot_b.buf, in_b), be(2, &p.dot_out.buf, out_b)] })));
        }
        enc.dispatch(&self.dot_pipe, &p.dot_bg.as_ref().unwrap().2, n_wg, 1);
        enc.submit_and_read_out(&p.dot_out.buf, &p.dot_rd.buf, out_b, mp, |raw| if hf64 { bytemuck::cast_slice::<u8, f64>(raw).iter().sum() } else { bytemuck::cast_slice::<u8, [f32; 2]>(raw).iter().map(|&v| df64_to_f64(v)).sum() })
    }
}
