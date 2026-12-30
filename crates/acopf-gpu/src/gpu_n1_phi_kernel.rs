//! `B2-Split` `vec4<f32>` register-blocked `phi_T` + uniform `prev_u/prev_v` cache + 2-pass GPU reduce ().
//! Native `f32` conservative upper bound (`0` false negatives); see `gpu_n1_phi_f64_kernel.rs` for `f64` polish.
use rayon::prelude::*;

#[repr(C)] #[derive(Clone, Copy, Debug)] #[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct N1PhiParams { pub n_mon: u32, pub n_bus: u32, pub n_cand: u32, pub tile_e: u32, pub kc4: u32, pub n_tiles: u32, pub pad0: u32, pub pad1: u32 }
#[repr(C)] #[derive(Clone, Copy, Debug)] #[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct N1BranchF32 { pub bp_ir: f32, pub wf_ir: f32, pub u: u32, pub v: u32 }
#[repr(C)] #[derive(Clone, Copy, Debug)] #[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct N1BranchF64 { pub bp_ir: f64, pub wf_ir: f64 }
#[repr(C)] #[derive(Clone, Copy, Debug)] #[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct N1CandF32 { pub scale: f32, pub out_edge: u32 }
#[repr(C)] #[derive(Clone, Copy, Debug)] #[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct N1OutF32 { pub max_ratio: f32, pub worst_line: u32 }
#[repr(C)] #[derive(Clone, Copy, Debug)] #[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct N1CandF64 { pub scale: f64, pub out_edge: u32, pub pad: u32 }

#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_N1_LODF_PHI_F32: &str = r#"
struct Params { n_mon: u32, n_bus: u32, n_cand: u32, tile_e: u32, kc4: u32, n_tiles: u32, pad0: u32, pad1: u32 };
struct Br { bp_ir: f32, wf_ir: f32, u: u32, v: u32 };
struct Cand { scale: f32, out_edge: u32 };
struct Out { max_ratio: f32, worst_line: u32 };
@group(0) @binding(0) var<storage, read> branches: array<Br>;
@group(0) @binding(1) var<storage, read> phi_hi: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cands: array<Cand>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read_write> results: array<Out>;

@compute @workgroup_size(32)
fn n1_phi_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let k4 = gid.x; let kc4 = params.kc4;
    if (k4 >= kc4) { return; }
    let k0 = k4 * 4u; let kc = params.n_cand;
    let c0 = cands[k0]; let c1 = cands[k0 + 1u]; let c2 = cands[k0 + 2u]; let c3 = cands[k0 + 3u];
    let sc = vec4<f32>(c0.scale, c1.scale, c2.scale, c3.scale);
    let out_e = vec4<u32>(c0.out_edge, c1.out_edge, c2.out_edge, c3.out_edge);
    let l0 = wid.y * params.tile_e; let l1 = min(l0 + params.tile_e, params.n_mon);
    var best = vec4<f32>(0.0f); var best_l = vec4<u32>(0u);
    var prev_u = 0xFFFFFFFFu; var prev_v = 0xFFFFFFFFu;
    var phi_u = vec4<f32>(0.0f); var phi_v = vec4<f32>(0.0f);
    for (var l = l0; l < l1; l = l + 1u) {
        let br = branches[l];
        if (br.wf_ir <= 0.0f) { continue; }
        let bu = br.u; let bv = br.v; let old_u = phi_u; let old_pu = prev_u;
        if (bu != prev_u) {
            if (bu == prev_v) { phi_u = phi_v; } else { phi_u = phi_hi[bu * kc4 + k4]; }
            prev_u = bu;
        }
        if (bv != prev_v) {
            if (bv == old_pu) { phi_v = old_u; } else if (bv == prev_u) { phi_v = phi_u; } else { phi_v = phi_hi[bv * kc4 + k4]; }
            prev_v = bv;
        }
        let raw = fma(abs(fma(br.wf_ir * (phi_u - phi_v), sc, vec4<f32>(br.bp_ir))), vec4<f32>(1.00001f), vec4<f32>(1e-5f));
        let ratio = select(raw, vec4<f32>(0.0f), vec4<u32>(l) == out_e);
        let gt = ratio > best;
        best = select(best, ratio, gt); best_l = select(best_l, vec4<u32>(l), gt);
    }
    let off = wid.y * kc + k0;
    if (k0 < kc) { results[off] = Out(best.x, best_l.x); }
    if (k0 + 1u < kc) { results[off + 1u] = Out(best.y, best_l.y); }
    if (k0 + 2u < kc) { results[off + 2u] = Out(best.z, best_l.z); }
    if (k0 + 3u < kc) { results[off + 3u] = Out(best.w, best_l.w); }
}
"#;

#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_N1_PHI_REDUCE_F32: &str = r#"
struct Params { n_mon: u32, n_bus: u32, n_cand: u32, tile_e: u32, kc4: u32, n_tiles: u32, pad0: u32, pad1: u32 };
struct Out { max_ratio: f32, worst_line: u32 };
@group(0) @binding(0) var<storage, read> part: array<Out>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> results: array<Out>;

@compute @workgroup_size(64)
fn n1_phi_red_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x; let kc = params.n_cand;
    if (k >= kc) { return; }
    var best = 0.0f; var best_l = 0u;
    for (var t = 0u; t < params.n_tiles; t = t + 1u) {
        let o = part[t * kc + k];
        if (o.max_ratio > best) { best = o.max_ratio; best_l = o.worst_line; }
    }
    results[k] = Out(best, best_l);
}
"#;

/// Honest multi-core CPU reference for GPU-side N-1 LODF from `phi` (`par_iter` when `n_cand >= 8`, `M5`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_batch_n1_lodf_phi(base_pf: &[f64], w_f: &[f64], inv_rate: &[f64], from_idx: &[usize], to_idx: &[usize], nb: usize, phi_flat: &[f64], scales: &[f64], out_edges: &[usize]) -> Vec<(f64, usize)> {
    let ne = base_pf.len();
    let eval_one = |k: usize| -> (f64, usize) {
        let (phi, sc, oe) = (&phi_flat[k * nb..(k + 1) * nb], scales[k], out_edges[k]);
        let (mut best, mut best_l) = (0.0f64, 0usize);
        for l in 0..ne {
            if l == oe || inv_rate[l] <= 0.0 || w_f[l] <= 0.0 { continue; }
            let ratio = (base_pf[l] + w_f[l] * (phi[from_idx[l]] - phi[to_idx[l]]) * sc).abs() * inv_rate[l];
            if ratio > best { best = ratio; best_l = l; }
        }
        (best, best_l)
    };
    if scales.len() >= 8 && rayon::current_num_threads() > 1 { (0..scales.len()).into_par_iter().map(eval_one).collect() } else { (0..scales.len()).map(eval_one).collect() }
}
