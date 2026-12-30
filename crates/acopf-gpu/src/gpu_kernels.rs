use rayon::prelude::*;

/// Splits IEEE-754 `f64` into an exact compensated double-float `(hi, lo)` pair (`hi + lo = x`, ~48-bit mantissa).
#[inline]
pub fn f64_to_df64(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = (x - f64::from(hi)) as f32;
    [hi, lo]
}

/// Reconstructs `f64` from a compensated double-float `(hi, lo)` pair.
#[inline]
pub fn df64_to_f64(v: [f32; 2]) -> f64 {
    f64::from(v[0]) + f64::from(v[1])
}

/// Packs `&[f64]` directly into `&mut [[f32; 2]]`, parallelizing via `rayon` above `16_384` elements.
pub fn pack_f64_to_df64_slice(src: &[f64], dst: &mut [[f32; 2]]) {
    let n = src.len().min(dst.len());
    if n >= 16_384 && rayon::current_num_threads() > 1 {
        dst[..n].par_chunks_mut(4096).zip(src[..n].par_chunks(4096))
            .for_each(|(dc, sc)| { for (d, &s) in dc.iter_mut().zip(sc) { *d = f64_to_df64(s); } });
    } else {
        for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) { *d = f64_to_df64(s); }
    }
}

/// Packs `&[f64]` into reusable `Vec<[f32; 2]>`, parallelizing via `rayon` above `16_384` elements (`#30`).
pub fn pack_f64_to_df64_into(src: &[f64], dst: &mut Vec<[f32; 2]>) {
    dst.resize(src.len(), [0.0, 0.0]);
    pack_f64_to_df64_slice(src, dst);
}

/// Unpacks `&[[f32; 2]]` into `&mut [f64]`, parallelizing via `rayon` above `16_384` elements ().
pub fn unpack_df64_to_f64_slice(src: &[[f32; 2]], dst: &mut [f64]) {
    let n = src.len().min(dst.len());
    if n >= 16_384 && rayon::current_num_threads() > 1 {
        dst[..n].par_chunks_mut(4096).zip(src[..n].par_chunks(4096))
            .for_each(|(dc, sc)| { for (d, &s) in dc.iter_mut().zip(sc) { *d = df64_to_f64(s); } });
    } else {
        for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) { *d = df64_to_f64(s); }
    }
}

pub fn pack_f64_to_df64(src: &[f64]) -> Vec<[f32; 2]> {
    let mut out = Vec::new();
    pack_f64_to_df64_into(src, &mut out);
    out
}

/// WGSL contraction-proof grid-stride compensated `df64` dot product (`<= 512` partials).
pub const WGSL_DOT_DF64: &str = r#"
@group(0) @binding(0) var<storage, read> a_df: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> b_df: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> partial_df: array<vec2<f32>>;

var<workgroup> smem_hi: array<f32, 256>;
var<workgroup> smem_lo: array<f32, 256>;
var<private> _z: u32;

fn hide(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ _z); }
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = hide(fma(1.0, a, b)); let bb = hide(fma(-1.0, a, s)); let aa = hide(fma(-1.0, bb, s));
    return vec2<f32>(s, hide(fma(-1.0, aa, a)) + hide(fma(-1.0, bb, b)));
}
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x); return two_sum(s.x, fma(1.0, s.y, a.y + b.y));
}
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = hide(a.x * b.x); let err = hide(fma(a.x, b.x, -p));
    return two_sum(p, fma(a.x, b.y, fma(a.y, b.x, err)));
}

@compute @workgroup_size(256)
fn dot_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n = arrayLength(&a_df);
    _z = select(0u, 1u, n == 0x0FFFFFEFu);
    let tid = lid.x;
    let gstride = nwg.x * 256u;
    var acc = vec2<f32>(0.0, 0.0);
    var idx = gid.x;
    loop {
        if (idx >= n) { break; }
        acc = df_add(acc, df_mul(a_df[idx], b_df[idx]));
        idx = idx + gstride;
    }
    smem_hi[tid] = acc.x; smem_lo[tid] = acc.y;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            let s = df_add(vec2<f32>(smem_hi[tid], smem_lo[tid]), vec2<f32>(smem_hi[tid + stride], smem_lo[tid + stride]));
            smem_hi[tid] = s.x; smem_lo[tid] = s.y;
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { partial_df[wid.x] = vec2<f32>(smem_hi[0u], smem_lo[0u]); }
}
"#;
