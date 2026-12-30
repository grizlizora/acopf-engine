#[cfg(feature = "wgpu-gpu")]
use crate::gpu_wgpu_n1_phi::N1PhiPool;
#[cfg(feature = "wgpu-gpu")]
use wgpu::{BindGroup, Buffer, BufferDescriptor, BufferUsages, ComputePipeline, Device, Queue};

/// Grow-only persistent GPU buffer (`0` reallocations on steady-state dispatches, `#12`, `#30`).
#[cfg(feature = "wgpu-gpu")]
pub(crate) struct GrowBuf { pub buf: Buffer, pub cap_bytes: u64 }

#[cfg(feature = "wgpu-gpu")]
impl GrowBuf {
    pub fn new(dev: &Device, bytes: u64, usage: BufferUsages, allocs: &mut usize) -> Self {
        let cap = bytes.max(64).next_multiple_of(4096);
        *allocs += 1;
        let buf = dev.create_buffer(&BufferDescriptor { label: None, size: cap, usage, mapped_at_creation: false });
        Self { buf, cap_bytes: cap }
    }
    pub fn ensure(&mut self, dev: &Device, need: u64, usage: BufferUsages, allocs: &mut usize) -> bool {
        if need <= self.cap_bytes { return false; }
        let lim = dev.limits();
        let max_lim = if usage.contains(BufferUsages::STORAGE) { u64::from(lim.max_storage_buffer_binding_size).min(lim.max_buffer_size) } else { lim.max_buffer_size };
        let cap = need.next_power_of_two().max(4096).min(max_lim.max(4096));
        *allocs += 1; self.cap_bytes = cap;
        self.buf = dev.create_buffer(&BufferDescriptor { label: None, size: cap, usage, mapped_at_creation: false });
        true
    }
}

/// Persistent grow-only `GpuBufferPool` with cached `BindGroup`s, zero-copy `MAP_WRITE`/`MAP_READ`
/// on unified memory, pooled discrete PCIe staging (`up_stage`), and static-input fingerprints.
#[cfg(feature = "wgpu-gpu")]
pub(crate) struct GpuBufferPool {
    pub mappable_primary: bool,
    pub up_stage: Option<GrowBuf>,
    pub dot_a: GrowBuf, pub dot_b: GrowBuf, pub dot_out: GrowBuf, pub dot_rd: GrowBuf,
    pub dot_bg: Option<(u64, u64, BindGroup)>,
    pub dot_bgs: Vec<BindGroup>, pub dot_bgs_key: Vec<(u64, u64, u64, u64)>,
    pub br_static: GrowBuf, pub br_bus: GrowBuf, pub br_params: GrowBuf, pub br_out: GrowBuf, pub br_rd: GrowBuf,
    pub br_bg: Option<BindGroup>, pub br_static_hash: u64, pub br_static_len: usize, pub br_params_key: (u32, u32, u32),
    pub n1_base: GrowBuf, pub n1_lodf: GrowBuf, pub n1_rate: GrowBuf, pub n1_fout: GrowBuf,
    pub n1_params: GrowBuf, pub n1_out: GrowBuf, pub n1_rd: GrowBuf, pub n1_bg: Option<BindGroup>,
    pub n1p: N1PhiPool,
    pub td_meta: GrowBuf, pub td_nodes: GrowBuf, pub td_roots: GrowBuf, pub td_out: GrowBuf, pub td_rd: GrowBuf,
    pub td_bg: Option<(bool, bool, u64, BindGroup)>, pub td_static_hash: u64, pub td_static_len: usize, pub td_max_node_len: u32,
    pub f64_scratch: Vec<f64>, pub df64_scratch: Vec<[f32; 2]>,
    pub alloc_count: usize,
}

#[cfg(feature = "wgpu-gpu")]
impl GpuBufferPool {
    #[inline] pub fn in_usage(&self) -> BufferUsages { if self.mappable_primary { BufferUsages::STORAGE | BufferUsages::MAP_WRITE | BufferUsages::COPY_DST } else { BufferUsages::STORAGE | BufferUsages::COPY_DST } }
    #[inline] pub fn out_usage(&self) -> BufferUsages { if self.mappable_primary { BufferUsages::STORAGE | BufferUsages::MAP_READ } else { BufferUsages::STORAGE | BufferUsages::COPY_SRC } }
    pub fn new(dev: &Device, mappable_primary: bool) -> Self {
        let mut a = 0usize;
        let st_in = if mappable_primary { BufferUsages::STORAGE | BufferUsages::MAP_WRITE | BufferUsages::COPY_DST } else { BufferUsages::STORAGE | BufferUsages::COPY_DST };
        let st_out = if mappable_primary { BufferUsages::STORAGE | BufferUsages::MAP_READ } else { BufferUsages::STORAGE | BufferUsages::COPY_SRC };
        let (rd, uni) = (BufferUsages::MAP_READ | BufferUsages::COPY_DST, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let n1p = N1PhiPool::new(dev, st_in, st_out, rd, uni, &mut a);
        Self {
            mappable_primary, up_stage: None,
            dot_a: GrowBuf::new(dev, 4096, st_in, &mut a), dot_b: GrowBuf::new(dev, 4096, st_in, &mut a),
            dot_out: GrowBuf::new(dev, 4096, st_out, &mut a), dot_rd: GrowBuf::new(dev, 64, rd, &mut a), dot_bg: None,
            dot_bgs: Vec::new(), dot_bgs_key: Vec::new(),
            br_static: GrowBuf::new(dev, 4096, st_in, &mut a), br_bus: GrowBuf::new(dev, 4096, st_in, &mut a),
            br_params: GrowBuf::new(dev, 64, uni, &mut a), br_out: GrowBuf::new(dev, 4096, st_out, &mut a),
            br_rd: GrowBuf::new(dev, 64, rd, &mut a), br_bg: None, br_static_hash: 0, br_static_len: 0, br_params_key: (0, 0, 0),
            n1_base: GrowBuf::new(dev, 4096, st_in, &mut a), n1_lodf: GrowBuf::new(dev, 4096, st_in, &mut a),
            n1_rate: GrowBuf::new(dev, 4096, st_in, &mut a), n1_fout: GrowBuf::new(dev, 4096, st_in, &mut a),
            n1_params: GrowBuf::new(dev, 64, uni, &mut a), n1_out: GrowBuf::new(dev, 4096, st_out, &mut a),
            n1_rd: GrowBuf::new(dev, 64, rd, &mut a), n1_bg: None,
            n1p,
            td_meta: GrowBuf::new(dev, 4096, st_in, &mut a), td_nodes: GrowBuf::new(dev, 4096, st_in, &mut a),
            td_roots: GrowBuf::new(dev, 4096, st_in, &mut a), td_out: GrowBuf::new(dev, 4096, st_out, &mut a),
            td_rd: GrowBuf::new(dev, 64, rd, &mut a), td_bg: None, td_static_hash: 0, td_static_len: 0, td_max_node_len: 0,
            f64_scratch: Vec::new(), df64_scratch: Vec::new(), alloc_count: a,
        }
    }
}

/// Multi-dispatch encoder grouping `K` compute passes into `1 CommandEncoder -> 1 submit -> 1 poll` (`#30`).
#[cfg(feature = "wgpu-gpu")]
pub(crate) struct GpuBatchEncoder<'a> { dev: &'a Device, queue: &'a Queue, enc: wgpu::CommandEncoder }

#[cfg(feature = "wgpu-gpu")]
impl<'a> GpuBatchEncoder<'a> {
    pub fn new(dev: &'a Device, queue: &'a Queue) -> Self { Self { dev, queue, enc: dev.create_command_encoder(&Default::default()) } }
    #[inline] pub fn enc_mut(&mut self) -> &mut wgpu::CommandEncoder { &mut self.enc }
    pub fn dispatch(&mut self, pipe: &ComputePipeline, bg: &BindGroup, wg_x: u32, wg_y: u32) {
        let mut pass = self.enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe); pass.set_bind_group(0, bg, &[]); pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    pub fn copy_to_readback(&mut self, src: &Buffer, dst: &Buffer, bytes: u64) { self.enc.copy_buffer_to_buffer(src, 0, dst, 0, bytes); }
    /// Zero-copy readback: skips staging copy when `mappable_primary == true` (`M5`).
    pub fn submit_and_read_out<R>(mut self, out_buf: &Buffer, rd_buf: &Buffer, bytes: u64, mappable: bool, decode: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let target = if mappable { out_buf } else { self.copy_to_readback(out_buf, rd_buf, bytes); rd_buf };
        self.submit_and_read_with(target, bytes, decode)
    }
    pub fn submit_and_read_with<R>(self, rd: &Buffer, bytes: u64, decode: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.queue.submit(Some(self.enc.finish()));
        let slice = rd.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.dev.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;
        let res = { let view = slice.get_mapped_range(); decode(&view) };
        rd.unmap();
        Some(res)
    }
}
