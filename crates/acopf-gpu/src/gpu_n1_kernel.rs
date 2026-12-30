/// Uniform parameters for `WGSL_N1_LODF_BATCH`.
#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct N1Params { pub n_mon: u32, pub n_cand: u32, pub pad0: u32, pub pad1: u32 }

/// Output scalar per outage candidate: `(max_loading_df64, worst_line_idx, pad)` (16 bytes).
#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct N1Out { pub max_ratio: [f32; 2], pub worst_line: u32, pub pad: u32 }

/// WGSL contraction-proof `df64` batched N-1 LODF kernel ().
#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_N1_LODF_BATCH: &str = r#"
struct N1Params { n_mon: u32, n_cand: u32, pad0: u32, pad1: u32 };
struct N1Out { max_ratio: vec2<f32>, worst_line: u32, pad: u32 };

@group(0) @binding(0) var<storage, read> base_pf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> lodf_mat: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> inv_rate: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> out_pf: array<vec2<f32>>;
@group(0) @binding(4) var<uniform> params: N1Params;
@group(0) @binding(5) var<storage, read_write> results: array<N1Out>;

var<workgroup> smem_hi: array<f32, 128>;
var<workgroup> smem_lo: array<f32, 128>;
var<workgroup> smem_idx: array<u32, 128>;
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
fn df_abs(a: vec2<f32>) -> vec2<f32> {
    if (a.x < 0.0 || (a.x == 0.0 && a.y < 0.0)) { return vec2<f32>(-a.x, -a.y); }
    return a;
}
fn df_gt(a: vec2<f32>, b: vec2<f32>) -> bool { return (a.x > b.x) || (a.x == b.x && a.y > b.y); }

@compute @workgroup_size(128)
fn n1_lodf_main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    _z = params.pad0;
    let k = wid.x;
    if (k >= params.n_cand) { return; }
    let tid = lid.x; let ne = params.n_mon; let f_out = out_pf[k];
    var best = vec2<f32>(0.0, 0.0); var best_l = 0u;
    var l = tid;
    loop {
        if (l >= ne) { break; }
        let ir = inv_rate[l];
        if (ir.x > 0.0) {
            let bp = base_pf[l]; let lm = lodf_mat[k * ne + l];
            let abs_err = (abs(lm.x * f_out.x) + abs(bp.x)) * ir.x * 2e-6 + 1e-6;
            let est = abs(fma(lm.x, f_out.x, bp.x)) * ir.x + abs_err;
            if (est >= best.x) {
                let ratio = df_mul(df_abs(df_add(bp, df_mul(lm, f_out))), ir);
                if (df_gt(ratio, best)) { best = ratio; best_l = l; }
            }
        }
        l = l + 128u;
    }
    smem_hi[tid] = best.x; smem_lo[tid] = best.y; smem_idx[tid] = best_l;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            let a = vec2<f32>(smem_hi[tid], smem_lo[tid]);
            let b = vec2<f32>(smem_hi[tid + stride], smem_lo[tid + stride]);
            if (df_gt(b, a) || (a.x == b.x && a.y == b.y && smem_idx[tid + stride] < smem_idx[tid])) {
                smem_hi[tid] = b.x; smem_lo[tid] = b.y; smem_idx[tid] = smem_idx[tid + stride];
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { results[k] = N1Out(vec2<f32>(smem_hi[0u], smem_lo[0u]), smem_idx[0u], 0u); }
}
"#;

/// Reference CPU FP64 N-1 LODF batch evaluator matching `WGSL_N1_LODF_BATCH`.
pub fn cpu_batch_n1_lodf(base_pf: &[f64], lodf_rows: &[f64], inv_rate: &[f64], out_pf: &[f64]) -> Vec<(f64, usize)> {
    let ne = base_pf.len();
    out_pf.iter().enumerate().map(|(k, &fo)| {
        let row = &lodf_rows[k * ne..(k + 1) * ne];
        let (mut best, mut best_l) = (0.0f64, 0usize);
        for l in 0..ne {
            if inv_rate[l] > 0.0 {
                let ratio = (base_pf[l] + row[l] * fo).abs() * inv_rate[l];
                if ratio > best { best = ratio; best_l = l; }
            }
        }
        (best, best_l)
    }).collect()
}
