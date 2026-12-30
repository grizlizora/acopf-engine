#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TdFeederMeta { pub node_start: u32, pub node_len: u32, pub max_iters: u32, pub pad: u32 }

#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "wgpu-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TdOutDf64 { pub p_root: [f32; 2], pub q_root: [f32; 2] }

/// Contraction-proof 2-entry-point `df64` T&D FBS WGSL ():
/// `td_fbs_fast4` (`@wg(128)`, 0 B smem) + `td_fbs_gen16` (`@wg(64)`, 16 KB transposed smem),
/// SoA coalesced `base + k * step`, hybrid `f32`-warmup/`df64`-polish, skip dead final forward sweep.
#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_TD_FBS_BATCH: &str = r#"
struct Meta { start: u32, len: u32, max_it: u32, pad: u32 };
struct Node { r: vec2<f32>, x: vec2<f32>, pd: vec2<f32>, qd: vec2<f32> };
struct Root { vr0: vec2<f32>, vi0: vec2<f32> };
struct Out  { p_root: vec2<f32>, q_root: vec2<f32> };
@group(0) @binding(0) var<storage, read> metas: array<Meta>;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> roots: array<Root>;
@group(0) @binding(3) var<storage, read_write> outs: array<Out>;
var<workgroup> smem_vr: array<vec2<f32>, 1024>;
var<workgroup> smem_vi: array<vec2<f32>, 1024>;
var<private> _z: u32;

fn hide(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ _z); }
fn two_sum(a: f32, b: f32) -> vec2<f32> { let s = hide(fma(1.0, a, b)); let bb = hide(fma(-1.0, a, s)); let aa = hide(fma(-1.0, bb, s)); return vec2<f32>(s, hide(fma(-1.0, aa, a)) + hide(fma(-1.0, bb, b))); }
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { let s = two_sum(a.x, b.x); return two_sum(s.x, fma(1.0, s.y, a.y + b.y)); }
fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return df_add(a, vec2<f32>(-b.x, -b.y)); }
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { let p = hide(a.x * b.x); let err = hide(fma(a.x, b.x, -p)); return two_sum(p, fma(a.x, b.y, fma(a.y, b.x, err))); }
fn df_inv(b: vec2<f32>) -> vec2<f32> { let q = vec2<f32>(hide(1.0 / b.x), 0.0); return df_mul(q, df_sub(vec2<f32>(2.0, 0.0), df_mul(b, q))); }

@compute @workgroup_size(128)
fn td_fbs_fast4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nf = arrayLength(&metas); _z = select(0u, 1u, nf == 0x0FFFFFEFu);
    let f = gid.x; if (f >= nf) { return; }
    let m = metas[f]; let len = min(m.len, 4u); if (len == 0u) { outs[f] = Out(vec2<f32>(0.0), vec2<f32>(0.0)); return; }
    let rt = roots[f]; let step = select(1u, m.pad, m.pad != 0u); let base = select(m.start, f, m.pad != 0u);
    let z = vec2<f32>(0.0, 0.0); let zn = Node(z, z, z, z);
    let n0 = nodes[base];
    var n1 = zn; if (len > 1u) { n1 = nodes[base + step]; }
    var n2 = zn; if (len > 2u) { n2 = nodes[base + 2u * step]; }
    var n3 = zn; if (len > 3u) { n3 = nodes[base + 3u * step]; }
    let want_hi = select(3u, 4u, m.max_it > 10u);
    let f32_it = select(0u, m.max_it - want_hi, m.max_it > want_hi);
    let hi_it = m.max_it - f32_it;
    var r0 = rt.vr0.x; var i0 = rt.vi0.x; var r1 = r0; var i1 = i0; var r2 = r0; var i2 = i0; var r3 = r0; var i3 = i0;
    for (var it = 0u; it < f32_it; it = it + 1u) {
        let v3 = 1.0 / (r3 * r3 + i3 * i3); let b3r = (n3.pd.x * r3 + n3.qd.x * i3) * v3; let b3i = (n3.pd.x * i3 - n3.qd.x * r3) * v3;
        let v2 = 1.0 / (r2 * r2 + i2 * i2); let b2r = b3r + (n2.pd.x * r2 + n2.qd.x * i2) * v2; let b2i = b3i + (n2.pd.x * i2 - n2.qd.x * r2) * v2;
        let v1 = 1.0 / (r1 * r1 + i1 * i1); let b1r = b2r + (n1.pd.x * r1 + n1.qd.x * i1) * v1; let b1i = b2i + (n1.pd.x * i1 - n1.qd.x * r1) * v1;
        let v0 = 1.0 / (r0 * r0 + i0 * i0); let b0r = b1r + (n0.pd.x * r0 + n0.qd.x * i0) * v0; let b0i = b1i + (n0.pd.x * i0 - n0.qd.x * r0) * v0;
        r0 = rt.vr0.x - (n0.r.x * b0r - n0.x.x * b0i); i0 = rt.vi0.x - (n0.r.x * b0i + n0.x.x * b0r);
        r1 = r0 - (n1.r.x * b1r - n1.x.x * b1i); i1 = i0 - (n1.r.x * b1i + n1.x.x * b1r);
        r2 = r1 - (n2.r.x * b2r - n2.x.x * b2i); i2 = i1 - (n2.r.x * b2i + n2.x.x * b2r);
        r3 = r2 - (n3.r.x * b3r - n3.x.x * b3i); i3 = i2 - (n3.r.x * b3i + n3.x.x * b3r);
    }
    var vr0 = select(rt.vr0, vec2<f32>(r0, 0.0), f32_it > 0u); var vi0 = select(rt.vi0, vec2<f32>(i0, 0.0), f32_it > 0u);
    var vr1 = select(rt.vr0, vec2<f32>(r1, 0.0), f32_it > 0u); var vi1 = select(rt.vi0, vec2<f32>(i1, 0.0), f32_it > 0u);
    var vr2 = select(rt.vr0, vec2<f32>(r2, 0.0), f32_it > 0u); var vi2 = select(rt.vi0, vec2<f32>(i2, 0.0), f32_it > 0u);
    var vr3 = select(rt.vr0, vec2<f32>(r3, 0.0), f32_it > 0u); var vi3 = select(rt.vi0, vec2<f32>(i3, 0.0), f32_it > 0u);
    var ir_root = z; var ii_root = z;
    for (var it = 0u; it < hi_it; it = it + 1u) {
        let iv3 = df_inv(df_add(df_mul(vr3, vr3), df_mul(vi3, vi3)));
        let b3r = df_mul(df_add(df_mul(n3.pd, vr3), df_mul(n3.qd, vi3)), iv3); let b3i = df_mul(df_sub(df_mul(n3.pd, vi3), df_mul(n3.qd, vr3)), iv3);
        let iv2 = df_inv(df_add(df_mul(vr2, vr2), df_mul(vi2, vi2)));
        let b2r = df_add(b3r, df_mul(df_add(df_mul(n2.pd, vr2), df_mul(n2.qd, vi2)), iv2)); let b2i = df_add(b3i, df_mul(df_sub(df_mul(n2.pd, vi2), df_mul(n2.qd, vr2)), iv2));
        let iv1 = df_inv(df_add(df_mul(vr1, vr1), df_mul(vi1, vi1)));
        let b1r = df_add(b2r, df_mul(df_add(df_mul(n1.pd, vr1), df_mul(n1.qd, vi1)), iv1)); let b1i = df_add(b2i, df_mul(df_sub(df_mul(n1.pd, vi1), df_mul(n1.qd, vr1)), iv1));
        let iv0 = df_inv(df_add(df_mul(vr0, vr0), df_mul(vi0, vi0)));
        let b0r = df_add(b1r, df_mul(df_add(df_mul(n0.pd, vr0), df_mul(n0.qd, vi0)), iv0)); let b0i = df_add(b1i, df_mul(df_sub(df_mul(n0.pd, vi0), df_mul(n0.qd, vr0)), iv0));
        ir_root = b0r; ii_root = b0i;
        if (it + 1u < hi_it) {
            vr0 = df_sub(rt.vr0, df_sub(df_mul(n0.r, b0r), df_mul(n0.x, b0i))); vi0 = df_sub(rt.vi0, df_add(df_mul(n0.r, b0i), df_mul(n0.x, b0r)));
            vr1 = df_sub(vr0, df_sub(df_mul(n1.r, b1r), df_mul(n1.x, b1i))); vi1 = df_sub(vi0, df_add(df_mul(n1.r, b1i), df_mul(n1.x, b1r)));
            vr2 = df_sub(vr1, df_sub(df_mul(n2.r, b2r), df_mul(n2.x, b2i))); vi2 = df_sub(vi1, df_add(df_mul(n2.r, b2i), df_mul(n2.x, b2r)));
            vr3 = df_sub(vr2, df_sub(df_mul(n3.r, b3r), df_mul(n3.x, b3i))); vi3 = df_sub(vi2, df_add(df_mul(n3.r, b3i), df_mul(n3.x, b3r)));
        }
    }
    outs[f] = Out(df_add(df_mul(rt.vr0, ir_root), df_mul(rt.vi0, ii_root)), df_sub(df_mul(rt.vi0, ir_root), df_mul(rt.vr0, ii_root)));
}

@compute @workgroup_size(64)
fn td_fbs_gen16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let nf = arrayLength(&metas); _z = select(0u, 1u, nf == 0x0FFFFFEFu);
    let f = gid.x; if (f >= nf) { return; }
    let m = metas[f]; let len = min(m.len, 16u); if (len == 0u) { outs[f] = Out(vec2<f32>(0.0), vec2<f32>(0.0)); return; }
    let rt = roots[f]; let tid = lid.x; let step = select(1u, m.pad, m.pad != 0u); let base = select(m.start, f, m.pad != 0u);
    let want_hi = select(3u, 4u, m.max_it > 10u);
    let f32_it = select(0u, m.max_it - want_hi, m.max_it > want_hi); let hi_it = m.max_it - f32_it;
    for (var k = 0u; k < len; k = k + 1u) { smem_vr[k * 64u + tid] = rt.vr0; smem_vi[k * 64u + tid] = rt.vi0; }
    for (var it = 0u; it < f32_it; it = it + 1u) {
        var air = 0.0; var aii = 0.0;
        for (var rev = 0u; rev < len; rev = rev + 1u) {
            let k = len - 1u - rev; let nd = nodes[base + k * step]; let idx = k * 64u + tid;
            let vrk = smem_vr[idx].x; let vik = smem_vi[idx].x; let iv2 = 1.0 / (vrk * vrk + vik * vik);
            air = air + (nd.pd.x * vrk + nd.qd.x * vik) * iv2; aii = aii + (nd.pd.x * vik - nd.qd.x * vrk) * iv2;
            smem_vr[idx] = vec2<f32>(air, 0.0); smem_vi[idx] = vec2<f32>(aii, 0.0);
        }
        var pvr = rt.vr0.x; var pvi = rt.vi0.x;
        for (var k = 0u; k < len; k = k + 1u) {
            let nd = nodes[base + k * step]; let idx = k * 64u + tid;
            let br = smem_vr[idx].x; let bi = smem_vi[idx].x;
            pvr = pvr - (nd.r.x * br - nd.x.x * bi); pvi = pvi - (nd.r.x * bi + nd.x.x * br);
            smem_vr[idx] = vec2<f32>(pvr, 0.0); smem_vi[idx] = vec2<f32>(pvi, 0.0);
        }
    }
    var ir_root = vec2<f32>(0.0, 0.0); var ii_root = vec2<f32>(0.0, 0.0);
    for (var it = 0u; it < hi_it; it = it + 1u) {
        var air = vec2<f32>(0.0, 0.0); var aii = vec2<f32>(0.0, 0.0);
        for (var rev = 0u; rev < len; rev = rev + 1u) {
            let k = len - 1u - rev; let nd = nodes[base + k * step]; let idx = k * 64u + tid;
            let vrk = smem_vr[idx]; let vik = smem_vi[idx];
            let iv2 = df_inv(df_add(df_mul(vrk, vrk), df_mul(vik, vik)));
            air = df_add(air, df_mul(df_add(df_mul(nd.pd, vrk), df_mul(nd.qd, vik)), iv2));
            aii = df_add(aii, df_mul(df_sub(df_mul(nd.pd, vik), df_mul(nd.qd, vrk)), iv2));
            smem_vr[idx] = air; smem_vi[idx] = aii;
        }
        ir_root = air; ii_root = aii;
        if (it + 1u < hi_it) {
            var pvr = rt.vr0; var pvi = rt.vi0;
            for (var k = 0u; k < len; k = k + 1u) {
                let nd = nodes[base + k * step]; let idx = k * 64u + tid;
                let br = smem_vr[idx]; let bi = smem_vi[idx];
                pvr = df_sub(pvr, df_sub(df_mul(nd.r, br), df_mul(nd.x, bi)));
                pvi = df_sub(pvi, df_add(df_mul(nd.r, bi), df_mul(nd.x, br)));
                smem_vr[idx] = pvr; smem_vi[idx] = pvi;
            }
        }
    }
    outs[f] = Out(df_add(df_mul(rt.vr0, ir_root), df_mul(rt.vi0, ii_root)), df_sub(df_mul(rt.vi0, ir_root), df_mul(rt.vr0, ii_root)));
}
"#;
