/// Native IEEE-754 `f64` WGSL compute shaders for Vulkan/DX12/CUDA GPUs with `Features::SHADER_F64` (`#29`/).
/// Intentionally omits `enable f64;` (unsupported in Naga 24.0; `Features::SHADER_F64` unlocks `f64` directly).
#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_DOT_F64: &str = r#"
@group(0) @binding(0) var<storage, read> a_v: array<f64>;
@group(0) @binding(1) var<storage, read> b_v: array<f64>;
@group(0) @binding(2) var<storage, read_write> partial: array<f64>;

var<workgroup> smem: array<f64, 256>;

@compute @workgroup_size(256)
fn dot_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n = arrayLength(&a_v);
    let tid = lid.x;
    let gstride = nwg.x * 256u;
    var acc: f64 = 0.0lf;
    var idx = gid.x;
    loop {
        if (idx >= n) { break; }
        acc = fma(a_v[idx], b_v[idx], acc);
        idx = idx + gstride;
    }
    smem[tid] = acc;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { smem[tid] = smem[tid] + smem[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { partial[wid.x] = smem[0u]; }
}
"#;

/// Coalesced SELL-32-sigma SpMV in native `f64` (`@workgroup_size(128)`, 100% coalesced stride-1 warp loads).
#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_SPMV_SELL_F64: &str = r#"
@group(0) @binding(0) var<storage, read> slice_ptr: array<u32>;
@group(0) @binding(1) var<storage, read> col_idx: array<u32>;
@group(0) @binding(2) var<storage, read> sell_vals: array<f64>;
@group(0) @binding(3) var<storage, read> perm: array<u32>;
@group(0) @binding(4) var<storage, read> x_v: array<f64>;
@group(0) @binding(5) var<storage, read_write> y_v: array<f64>;

@compute @workgroup_size(128)
fn spmv_sell_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&y_v);
    let row = gid.x;
    if (row >= n) { return; }
    let s = row >> 5u;
    let lane = row & 31u;
    let end = slice_ptr[s + 1u];
    var acc: f64 = 0.0lf;
    for (var p = slice_ptr[s] + lane; p < end; p = p + 32u) {
        acc = fma(sell_vals[p], x_v[col_idx[p]], acc);
    }
    if (arrayLength(&perm) == n) { y_v[perm[row]] = acc; } else { y_v[row] = acc; }
}
"#;

#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct N1OutF64 {
    pub max_ratio: f64,
    pub worst_line: u32,
    pub pad: u32,
}

#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_N1_LODF_F64: &str = r#"
struct N1Params { n_mon: u32, n_cand: u32, pad0: u32, pad1: u32 };
struct N1Out { max_ratio: f64, worst_line: u32, pad: u32 };

@group(0) @binding(0) var<storage, read> base_pf: array<f64>;
@group(0) @binding(1) var<storage, read> lodf_mat: array<f64>;
@group(0) @binding(2) var<storage, read> inv_rate: array<f64>;
@group(0) @binding(3) var<storage, read> out_pf: array<f64>;
@group(0) @binding(4) var<uniform> params: N1Params;
@group(0) @binding(5) var<storage, read_write> results: array<N1Out>;

var<workgroup> smem_val: array<f64, 128>;
var<workgroup> smem_idx: array<u32, 128>;

@compute @workgroup_size(128)
fn n1_lodf_main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let k = wid.x;
    if (k >= params.n_cand) { return; }
    let tid = lid.x; let ne = params.n_mon; let f_out = out_pf[k];
    var best: f64 = 0.0lf; var best_l = 0u; var l = tid;
    loop {
        if (l >= ne) { break; }
        let ir = inv_rate[l];
        if (ir > 0.0lf) {
            let ratio = abs(fma(lodf_mat[k * ne + l], f_out, base_pf[l])) * ir;
            if (ratio > best) { best = ratio; best_l = l; }
        }
        l = l + 128u;
    }
    smem_val[tid] = best; smem_idx[tid] = best_l;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            let a = smem_val[tid]; let b = smem_val[tid + stride];
            if (b > a || (a == b && smem_idx[tid + stride] < smem_idx[tid])) {
                smem_val[tid] = b; smem_idx[tid] = smem_idx[tid + stride];
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { results[k] = N1Out(smem_val[0u], smem_idx[0u], 0u); }
}
"#;
