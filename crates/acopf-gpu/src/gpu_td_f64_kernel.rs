use crate::gpu_td_kernel::TdFeederMeta;
use rayon::prelude::*;

/// 2-entry-point native `f64` T&D FBS WGSL (): `fast4` (`@wg(128)`, 0 B smem) + `gen16` (`@wg(64)`).
#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_TD_FBS_F64: &str = r#"
struct Meta { start: u32, len: u32, max_it: u32, pad: u32 };
struct Node { r: f64, x: f64, pd: f64, qd: f64 };
struct Pair { a: f64, b: f64 };
@group(0) @binding(0) var<storage, read> metas: array<Meta>;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> roots: array<Pair>;
@group(0) @binding(3) var<storage, read_write> outs: array<Pair>;
var<workgroup> smem_vr: array<f64, 1024>;
var<workgroup> smem_vi: array<f64, 1024>;
fn f64_inv(v2: f64) -> f64 { let y0 = f64(1.0 / f32(v2)); let y1 = fma(y0, fma(-v2, y0, 1.0lf), y0); return fma(y1, fma(-v2, y1, 1.0lf), y1); }
@compute @workgroup_size(128)
fn td_fbs_fast4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x; if (f >= arrayLength(&metas)) { return; }
    let m = metas[f]; let len = min(m.len, 4u); if (len == 0u) { outs[f] = Pair(0.0lf, 0.0lf); return; }
    let rt = roots[f]; let step = select(1u, m.pad, m.pad != 0u); let base = select(m.start, f, m.pad != 0u);
    let zn = Node(0.0lf, 0.0lf, 0.0lf, 0.0lf); let n0 = nodes[base];
    var n1 = zn; if (len > 1u) { n1 = nodes[base + step]; }
    var n2 = zn; if (len > 2u) { n2 = nodes[base + 2u * step]; }
    var n3 = zn; if (len > 3u) { n3 = nodes[base + 3u * step]; }
    let want_hi = select(3u, 4u, m.max_it > 10u);
    let f32_it = select(0u, m.max_it - want_hi, m.max_it > want_hi); let hi_it = m.max_it - f32_it;
    var r0 = f32(rt.a); var i0 = f32(rt.b); var r1 = r0; var i1 = i0; var r2 = r0; var i2 = i0; var r3 = r0; var i3 = i0;
    for (var it = 0u; it < f32_it; it = it + 1u) {
        let v3 = 1.0 / (r3 * r3 + i3 * i3); let b3r = (f32(n3.pd) * r3 + f32(n3.qd) * i3) * v3; let b3i = (f32(n3.pd) * i3 - f32(n3.qd) * r3) * v3;
        let v2 = 1.0 / (r2 * r2 + i2 * i2); let b2r = b3r + (f32(n2.pd) * r2 + f32(n2.qd) * i2) * v2; let b2i = b3i + (f32(n2.pd) * i2 - f32(n2.qd) * r2) * v2;
        let v1 = 1.0 / (r1 * r1 + i1 * i1); let b1r = b2r + (f32(n1.pd) * r1 + f32(n1.qd) * i1) * v1; let b1i = b2i + (f32(n1.pd) * i1 - f32(n1.qd) * r1) * v1;
        let v0 = 1.0 / (r0 * r0 + i0 * i0); let b0r = b1r + (f32(n0.pd) * r0 + f32(n0.qd) * i0) * v0; let b0i = b1i + (f32(n0.pd) * i0 - f32(n0.qd) * r0) * v0;
        r0 = f32(rt.a) - (f32(n0.r) * b0r - f32(n0.x) * b0i); i0 = f32(rt.b) - (f32(n0.r) * b0i + f32(n0.x) * b0r);
        r1 = r0 - (f32(n1.r) * b1r - f32(n1.x) * b1i); i1 = i0 - (f32(n1.r) * b1i + f32(n1.x) * b1r);
        r2 = r1 - (f32(n2.r) * b2r - f32(n2.x) * b2i); i2 = i1 - (f32(n2.r) * b2i + f32(n2.x) * b2r);
        r3 = r2 - (f32(n3.r) * b3r - f32(n3.x) * b3i); i3 = i2 - (f32(n3.r) * b3i + f32(n3.x) * b3r);
    }
    var vr0 = select(rt.a, f64(r0), f32_it > 0u); var vi0 = select(rt.b, f64(i0), f32_it > 0u);
    var vr1 = select(rt.a, f64(r1), f32_it > 0u); var vi1 = select(rt.b, f64(i1), f32_it > 0u);
    var vr2 = select(rt.a, f64(r2), f32_it > 0u); var vi2 = select(rt.b, f64(i2), f32_it > 0u);
    var vr3 = select(rt.a, f64(r3), f32_it > 0u); var vi3 = select(rt.b, f64(i3), f32_it > 0u);
    var ir_root: f64 = 0.0lf; var ii_root: f64 = 0.0lf;
    for (var it = 0u; it < hi_it; it = it + 1u) {
        let iv3 = f64_inv(vr3 * vr3 + vi3 * vi3); let b3r = (n3.pd * vr3 + n3.qd * vi3) * iv3; let b3i = (n3.pd * vi3 - n3.qd * vr3) * iv3;
        let iv2 = f64_inv(vr2 * vr2 + vi2 * vi2); let b2r = b3r + (n2.pd * vr2 + n2.qd * vi2) * iv2; let b2i = b3i + (n2.pd * vi2 - n2.qd * vr2) * iv2;
        let iv1 = f64_inv(vr1 * vr1 + vi1 * vi1); let b1r = b2r + (n1.pd * vr1 + n1.qd * vi1) * iv1; let b1i = b2i + (n1.pd * vi1 - n1.qd * vr1) * iv1;
        let iv0 = f64_inv(vr0 * vr0 + vi0 * vi0); let b0r = b1r + (n0.pd * vr0 + n0.qd * vi0) * iv0; let b0i = b1i + (n0.pd * vi0 - n0.qd * vr0) * iv0;
        ir_root = b0r; ii_root = b0i;
        if (it + 1u < hi_it) {
            vr0 = rt.a - (n0.r * b0r - n0.x * b0i); vi0 = rt.b - (n0.r * b0i + n0.x * b0r);
            vr1 = vr0 - (n1.r * b1r - n1.x * b1i); vi1 = vi0 - (n1.r * b1i + n1.x * b1r);
            vr2 = vr1 - (n2.r * b2r - n2.x * b2i); vi2 = vi1 - (n2.r * b2i + n2.x * b2r);
            vr3 = vr2 - (n3.r * b3r - n3.x * b3i); vi3 = vi2 - (n3.r * b3i + n3.x * b3r);
        }
    }
    outs[f] = Pair(rt.a * ir_root + rt.b * ii_root, rt.b * ir_root - rt.a * ii_root);
}

@compute @workgroup_size(64)
fn td_fbs_gen16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let f = gid.x; if (f >= arrayLength(&metas)) { return; }
    let m = metas[f]; let len = min(m.len, 16u); if (len == 0u) { outs[f] = Pair(0.0lf, 0.0lf); return; }
    let rt = roots[f]; let tid = lid.x; let step = select(1u, m.pad, m.pad != 0u); let base = select(m.start, f, m.pad != 0u);
    let want_hi = select(3u, 4u, m.max_it > 10u);
    let f32_it = select(0u, m.max_it - want_hi, m.max_it > want_hi); let hi_it = m.max_it - f32_it;
    for (var k = 0u; k < len; k = k + 1u) { smem_vr[k * 64u + tid] = rt.a; smem_vi[k * 64u + tid] = rt.b; }
    for (var it = 0u; it < f32_it; it = it + 1u) {
        var air = 0.0; var aii = 0.0;
        for (var rev = 0u; rev < len; rev = rev + 1u) {
            let k = len - 1u - rev; let nd = nodes[base + k * step]; let idx = k * 64u + tid;
            let vrk = f32(smem_vr[idx]); let vik = f32(smem_vi[idx]); let iv2 = 1.0 / (vrk * vrk + vik * vik);
            air = air + (f32(nd.pd) * vrk + f32(nd.qd) * vik) * iv2; aii = aii + (f32(nd.pd) * vik - f32(nd.qd) * vrk) * iv2;
            smem_vr[idx] = f64(air); smem_vi[idx] = f64(aii);
        }
        var pvr = f32(rt.a); var pvi = f32(rt.b);
        for (var k = 0u; k < len; k = k + 1u) {
            let nd = nodes[base + k * step]; let idx = k * 64u + tid;
            let br = f32(smem_vr[idx]); let bi = f32(smem_vi[idx]);
            pvr = pvr - (f32(nd.r) * br - f32(nd.x) * bi); pvi = pvi - (f32(nd.r) * bi + f32(nd.x) * br);
            smem_vr[idx] = f64(pvr); smem_vi[idx] = f64(pvi);
        }
    }
    var ir_root: f64 = 0.0lf; var ii_root: f64 = 0.0lf;
    for (var it = 0u; it < hi_it; it = it + 1u) {
        var air: f64 = 0.0lf; var aii: f64 = 0.0lf;
        for (var rev = 0u; rev < len; rev = rev + 1u) {
            let k = len - 1u - rev; let nd = nodes[base + k * step]; let idx = k * 64u + tid;
            let vrk = smem_vr[idx]; let vik = smem_vi[idx]; let iv2 = f64_inv(vrk * vrk + vik * vik);
            air = air + (nd.pd * vrk + nd.qd * vik) * iv2; aii = aii + (nd.pd * vik - nd.qd * vrk) * iv2;
            smem_vr[idx] = air; smem_vi[idx] = aii;
        }
        ir_root = air; ii_root = aii;
        if (it + 1u < hi_it) {
            var pvr = rt.a; var pvi = rt.b;
            for (var k = 0u; k < len; k = k + 1u) {
                let nd = nodes[base + k * step]; let idx = k * 64u + tid;
                let br = smem_vr[idx]; let bi = smem_vi[idx];
                pvr = pvr - (nd.r * br - nd.x * bi); pvi = pvi - (nd.r * bi + nd.x * br);
                smem_vr[idx] = pvr; smem_vi[idx] = pvi;
            }
        }
    }
    outs[f] = Pair(rt.a * ir_root + rt.b * ii_root, rt.b * ir_root - rt.a * ii_root);
}
"#;

/// Reference multi-core CPU FP64 batched radial feeder FBS (`M5`, arbitrary `node_len`, no 16-node truncation).
pub fn cpu_batch_td_fbs(metas: &[TdFeederMeta], nodes: &[(f64, f64, f64, f64)], roots: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let run_one = |(m, &(vr0, vi0)): (&TdFeederMeta, &(f64, f64))| -> (f64, f64) {
        let (len, s) = (m.node_len as usize, m.node_start as usize);
        let (mut vr, mut vi, mut bir, mut bii) = (vec![vr0; len], vec![vi0; len], vec![0.0; len], vec![0.0; len]);
        let (mut ir_root, mut ii_root) = (0.0, 0.0);
        for _ in 0..m.max_iters {
            let (mut air, mut aii) = (0.0, 0.0);
            for k in (0..len).rev() {
                let (_, _, pd, qd) = nodes[s + k]; let v2 = vr[k] * vr[k] + vi[k] * vi[k];
                air += (pd * vr[k] + qd * vi[k]) / v2; aii += (pd * vi[k] - qd * vr[k]) / v2;
                bir[k] = air; bii[k] = aii;
            }
            ir_root = air; ii_root = aii;
            let (mut pvr, mut pvi) = (vr0, vi0);
            for k in 0..len {
                let (r, x, _, _) = nodes[s + k];
                vr[k] = pvr - (r * bir[k] - x * bii[k]); vi[k] = pvi - (r * bii[k] + x * bir[k]);
                pvr = vr[k]; pvi = vi[k];
            }
        }
        (vr0 * ir_root + vi0 * ii_root, vi0 * ir_root - vr0 * ii_root)
    };
    if metas.len() >= 256 && rayon::current_num_threads() > 1 { metas.par_iter().zip(roots.par_iter()).map(run_one).collect() }
    else { metas.iter().zip(roots).map(run_one).collect() }
}
