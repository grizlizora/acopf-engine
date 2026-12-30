//! Zero-copy unified-memory (`MAP_WRITE`) and pooled discrete-PCIe staging (`MAP_WRITE | COPY_SRC`) uploads ().
#[cfg(feature = "wgpu-gpu")]
use crate::gpu_pool::GrowBuf;
#[cfg(feature = "wgpu-gpu")]
use wgpu::{Buffer, BufferUsages, CommandEncoder, Device, Queue};

/// Zero-copy `MAP_WRITE` fill directly into a mappable GPU buffer.
#[cfg(feature = "wgpu-gpu")]
pub(crate) fn map_write_direct(dev: &Device, buf: &Buffer, offset: u64, bytes: u64, fill: impl FnOnce(&mut [u8])) -> bool {
    if bytes == 0 { return true; }
    let slice = buf.slice(offset..offset + bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Write, move |r| { let _ = tx.send(r); });
    dev.poll(wgpu::Maintain::Wait);
    if rx.recv().ok().and_then(Result::ok).is_none() { return false; }
    { let mut view = slice.get_mapped_range_mut(); fill(&mut view); }
    buf.unmap();
    true
}

/// Batched zero-copy `MAP_WRITE` into two primary buffers with 1 `dev.poll(Wait)`.
#[cfg(feature = "wgpu-gpu")]
pub(crate) fn map_write_pair(
    dev: &Device, ba: &Buffer, bytes_a: u64, fa: impl FnOnce(&mut [u8]),
    bb: &Buffer, bytes_b: u64, fb: impl FnOnce(&mut [u8]),
) -> bool {
    if bytes_a == 0 || bytes_b == 0 { return true; }
    let ((sa, sb), ((txa, rxa), (txb, rxb))) = (
        (ba.slice(0..bytes_a), bb.slice(0..bytes_b)),
        (std::sync::mpsc::channel(), std::sync::mpsc::channel()),
    );
    sa.map_async(wgpu::MapMode::Write, move |r| { let _ = txa.send(r); });
    sb.map_async(wgpu::MapMode::Write, move |r| { let _ = txb.send(r); });
    dev.poll(wgpu::Maintain::Wait);
    let (oa, ob) = (rxa.recv().ok().and_then(Result::ok).is_some(), rxb.recv().ok().and_then(Result::ok).is_some());
    if oa && ob {
        { let (mut va, mut vb) = (sa.get_mapped_range_mut(), sb.get_mapped_range_mut()); fa(&mut va); fb(&mut vb); }
        ba.unmap(); bb.unmap(); return true;
    }
    if oa { ba.unmap(); }
    if ob { bb.unmap(); }
    false
}

#[cfg(feature = "wgpu-gpu")]
fn ensure_stage<'a>(dev: &Device, slot: &'a mut Option<GrowBuf>, bytes: u64, allocs: &mut usize) -> &'a GrowBuf {
    let usage = BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC;
    match slot {
        Some(b) => { b.ensure(dev, bytes, usage, allocs); b }
        None => slot.insert(GrowBuf::new(dev, bytes, usage, allocs)),
    }
}

/// Universal upload helper:
/// - Unified (`mappable`): direct `MAP_WRITE` for `>= 64 KB`, `queue.write_buffer` for tiny buffers (0 poll stall).
/// - Discrete (`!mappable`): pooled `up_stage` + `enc.copy_buffer_to_buffer` for `>= 4 KB` (0 double-copy, 1 submit).
#[cfg(feature = "wgpu-gpu")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_buf(
    dev: &Device, queue: &Queue, enc: &mut CommandEncoder, up_stage: &mut Option<GrowBuf>,
    allocs: &mut usize, mappable: bool, dst: &Buffer, bytes: u64, mut fill: impl FnMut(&mut [u8]),
) {
    if bytes == 0 { return; }
    if mappable {
        if bytes >= 65_536 && map_write_direct(dev, dst, 0, bytes, &mut fill) { return; }
    } else if bytes >= 4_096 {
        let stg = ensure_stage(dev, up_stage, bytes, allocs);
        if stg.cap_bytes >= bytes && map_write_direct(dev, &stg.buf, 0, bytes, &mut fill) {
            enc.copy_buffer_to_buffer(&stg.buf, 0, dst, 0, bytes);
            return;
        }
    }
    let mut tmp = vec![0u64; (bytes as usize).div_ceil(8)];
    let raw = &mut bytemuck::cast_slice_mut::<u64, u8>(&mut tmp)[..bytes as usize];
    fill(raw);
    queue.write_buffer(dst, 0, raw);
}

/// Batched 2-buffer upload helper:
/// - Unified (`mappable`): single-poll `map_write_pair` for `>= 64 KB` pairs.
/// - Discrete (`!mappable`): single `map_write_direct` into non-overlapping 16B-aligned slices of `up_stage`
///   followed by two `enc.copy_buffer_to_buffer` commands in the caller's `CommandEncoder`.
#[cfg(feature = "wgpu-gpu")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_pair(
    dev: &Device, queue: &Queue, enc: &mut CommandEncoder, up_stage: &mut Option<GrowBuf>,
    allocs: &mut usize, mappable: bool,
    dst_a: &Buffer, bytes_a: u64, mut fa: impl FnMut(&mut [u8]),
    dst_b: &Buffer, bytes_b: u64, mut fb: impl FnMut(&mut [u8]),
) {
    if bytes_a == 0 { upload_buf(dev, queue, enc, up_stage, allocs, mappable, dst_b, bytes_b, fb); return; }
    if bytes_b == 0 { upload_buf(dev, queue, enc, up_stage, allocs, mappable, dst_a, bytes_a, fa); return; }
    if mappable {
        if bytes_a >= 65_536 && bytes_b >= 65_536 && map_write_pair(dev, dst_a, bytes_a, &mut fa, dst_b, bytes_b, &mut fb) { return; }
        let mut ta = vec![0u64; (bytes_a as usize).div_ceil(8)];
        let mut tb = vec![0u64; (bytes_b as usize).div_ceil(8)];
        let ra = &mut bytemuck::cast_slice_mut::<u64, u8>(&mut ta)[..bytes_a as usize];
        let rb = &mut bytemuck::cast_slice_mut::<u64, u8>(&mut tb)[..bytes_b as usize];
        fa(ra); fb(rb);
        queue.write_buffer(dst_a, 0, ra); queue.write_buffer(dst_b, 0, rb);
        return;
    }
    let off_b = bytes_a.next_multiple_of(16);
    let tot = off_b + bytes_b;
    if tot >= 4_096 && tot <= dev.limits().max_buffer_size {
        let stg = ensure_stage(dev, up_stage, tot, allocs);
        let (ba, bb, ob) = (bytes_a as usize, bytes_b as usize, off_b as usize);
        if stg.cap_bytes >= tot && map_write_direct(dev, &stg.buf, 0, tot, |raw| { fa(&mut raw[..ba]); fb(&mut raw[ob..ob + bb]); }) {
            enc.copy_buffer_to_buffer(&stg.buf, 0, dst_a, 0, bytes_a);
            enc.copy_buffer_to_buffer(&stg.buf, off_b, dst_b, 0, bytes_b);
            return;
        }
    }
    let mut ta = vec![0u64; (bytes_a as usize).div_ceil(8)];
    let mut tb = vec![0u64; (bytes_b as usize).div_ceil(8)];
    let ra = &mut bytemuck::cast_slice_mut::<u64, u8>(&mut ta)[..bytes_a as usize];
    let rb = &mut bytemuck::cast_slice_mut::<u64, u8>(&mut tb)[..bytes_b as usize];
    fa(ra); fb(rb);
    queue.write_buffer(dst_a, 0, ra); queue.write_buffer(dst_b, 0, rb);
}
