//! `B2-Split` `vec4<f32>` hot filter + inline cold `f64` polish & 2-pass `f64` GPU reduce ().
//! Zero `-Xlf` literals and zero `enable f64;` (100% Naga 24.0 safe).

#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_N1_LODF_PHI_F64: &str = r#"
struct Params { n_mon: u32, n_bus: u32, n_cand: u32, tile_e: u32, kc4: u32, n_tiles: u32, pad0: u32, pad1: u32 };
struct Br { bp_ir: f32, wf_ir: f32, u: u32, v: u32 };
struct Br64 { bp_ir: f64, wf_ir: f64 };
struct Cand { scale: f64, out_edge: u32, pad: u32 };
struct Out { max_ratio: f64, worst_line: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> branches: array<Br>;
@group(0) @binding(1) var<storage, read> br64: array<Br64>;
@group(0) @binding(2) var<storage, read> phi_hi: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> phi_lo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> cands: array<Cand>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read_write> results: array<Out>;

@compute @workgroup_size(32)
fn n1_phi_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let k4 = gid.x; let kc4 = params.kc4;
    if (k4 >= kc4) { return; }
    let k0 = k4 * 4u; let kc = params.n_cand;
    let c0 = cands[k0]; let c1 = cands[k0 + 1u]; let c2 = cands[k0 + 2u]; let c3 = cands[k0 + 3u];
    let sc = vec4<f32>(f32(c0.scale), f32(c1.scale), f32(c2.scale), f32(c3.scale));
    let abs_sc = abs(sc);
    let out_e = vec4<u32>(c0.out_edge, c1.out_edge, c2.out_edge, c3.out_edge);
    let l0 = wid.y * params.tile_e; let l1 = min(l0 + params.tile_e, params.n_mon);
    var b0: f64 = 0.0lf; var b1: f64 = 0.0lf; var b2: f64 = 0.0lf; var b3: f64 = 0.0lf;
    var bl0 = 0u; var bl1 = 0u; var bl2 = 0u; var bl3 = 0u;
    var best_lo = vec4<f32>(0.0f);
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
        let df = br.wf_ir * (phi_u - phi_v);
        let raw = abs(fma(df, sc, vec4<f32>(br.bp_ir)));
        let mag = br.wf_ir * (abs(phi_u) + abs(phi_v)) * abs_sc + abs(br.bp_ir);
        let est = select(fma(mag, vec4<f32>(2e-6f), raw) + vec4<f32>(1e-6f), vec4<f32>(-1.0f), vec4<u32>(l) == out_e);
        if (any(est >= best_lo)) {
            let b64 = br64[l];
            let lo_u = phi_lo[bu * kc4 + k4]; let lo_v = phi_lo[bv * kc4 + k4];
            if (est.x >= best_lo.x) {
                let r = abs(fma(b64.wf_ir * ((f64(phi_u.x) + f64(lo_u.x)) - (f64(phi_v.x) + f64(lo_v.x))), c0.scale, b64.bp_ir));
                if (r > b0) { b0 = r; bl0 = l; best_lo.x = f32(r) * 0.999999f - 1e-7f; }
            }
            if (est.y >= best_lo.y) {
                let r = abs(fma(b64.wf_ir * ((f64(phi_u.y) + f64(lo_u.y)) - (f64(phi_v.y) + f64(lo_v.y))), c1.scale, b64.bp_ir));
                if (r > b1) { b1 = r; bl1 = l; best_lo.y = f32(r) * 0.999999f - 1e-7f; }
            }
            if (est.z >= best_lo.z) {
                let r = abs(fma(b64.wf_ir * ((f64(phi_u.z) + f64(lo_u.z)) - (f64(phi_v.z) + f64(lo_v.z))), c2.scale, b64.bp_ir));
                if (r > b2) { b2 = r; bl2 = l; best_lo.z = f32(r) * 0.999999f - 1e-7f; }
            }
            if (est.w >= best_lo.w) {
                let r = abs(fma(b64.wf_ir * ((f64(phi_u.w) + f64(lo_u.w)) - (f64(phi_v.w) + f64(lo_v.w))), c3.scale, b64.bp_ir));
                if (r > b3) { b3 = r; bl3 = l; best_lo.w = f32(r) * 0.999999f - 1e-7f; }
            }
        }
    }
    let off = wid.y * kc + k0;
    if (k0 < kc) { results[off] = Out(b0, bl0, 0u); }
    if (k0 + 1u < kc) { results[off + 1u] = Out(b1, bl1, 0u); }
    if (k0 + 2u < kc) { results[off + 2u] = Out(b2, bl2, 0u); }
    if (k0 + 3u < kc) { results[off + 3u] = Out(b3, bl3, 0u); }
}
"#;

#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_N1_PHI_REDUCE_F64: &str = r#"
struct Params { n_mon: u32, n_bus: u32, n_cand: u32, tile_e: u32, kc4: u32, n_tiles: u32, pad0: u32, pad1: u32 };
struct Out { max_ratio: f64, worst_line: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> part: array<Out>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> results: array<Out>;

@compute @workgroup_size(64)
fn n1_phi_red_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x; let kc = params.n_cand;
    if (k >= kc) { return; }
    var best: f64 = 0.0lf; var best_l = 0u;
    for (var t = 0u; t < params.n_tiles; t = t + 1u) {
        let o = part[t * kc + k];
        if (o.max_ratio > best) { best = o.max_ratio; best_l = o.worst_line; }
    }
    results[k] = Out(best, best_l, 0u);
}
"#;

#[cfg(all(test, feature = "wgpu-gpu"))]
mod tests {
    #[test]
    fn wgsl_n1_phi_f64_omits_invalid_enable_f64() {
        assert!(!super::WGSL_N1_LODF_PHI_F64.contains("enable f64"));
        assert!(!super::WGSL_N1_PHI_REDUCE_F64.contains("enable f64"));
    }
}
