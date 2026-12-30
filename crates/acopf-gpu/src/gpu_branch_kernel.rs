/// Static per-branch parameters uploaded ONCE per grid (`#12`, `#14`): 6 `df64` + 4 `u32` = 64 bytes.
#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BrStatic { pub d: [[f32; 2]; 6], pub meta: [u32; 4] }

/// Uniform dispatch parameters `[n_br, n_bus, n_periods, 0]`.
#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BrParams { pub n_br: u32, pub n_bus: u32, pub n_periods: u32, pub pad: u32 }

/// Packed per-branch `df64` output `(p_f, q_f, p_t, q_t)` (32 bytes).
#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuBranchOut { pub data: [[f32; 2]; 4] }

/// Batched `T`-period exact AC pi-model branch-flow `df64` shader:
/// Contraction-proof `hide` XOR barrier + 2D dispatch `(ne.div_ceil(128), nt, 1)` + branchless `df_sincos` ().
#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_BRANCH_FLOWS: &str = r#"
struct BrStatic { d: array<vec2<f32>, 6>, idx: vec4<u32> };
struct BusState { vm: vec2<f32>, va: vec2<f32> };
struct BrParams { n_br: u32, n_bus: u32, n_periods: u32, pad: u32 };
struct BrOut { d: array<vec2<f32>, 4> };

@group(0) @binding(0) var<storage, read> branches: array<BrStatic>;
@group(0) @binding(1) var<storage, read> buses: array<BusState>;
@group(0) @binding(2) var<uniform> params: BrParams;
@group(0) @binding(3) var<storage, read_write> flows: array<BrOut>;

var<private> _z: u32;
fn hide(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ _z); }
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = hide(fma(1.0, a, b)); let bb = hide(fma(-1.0, a, s)); let aa = hide(fma(-1.0, bb, s));
    return vec2<f32>(s, hide(fma(-1.0, aa, a)) + hide(fma(-1.0, bb, b)));
}
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x); return two_sum(s.x, fma(1.0, s.y, a.y + b.y));
}
fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return df_add(a, vec2<f32>(-b.x, -b.y)); }
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = hide(a.x * b.x); let err = hide(fma(a.x, b.x, -p));
    return two_sum(p, fma(a.x, b.y, fma(a.y, b.x, err)));
}
fn df_from(x: f32) -> vec2<f32> { return vec2<f32>(x, 0.0); }

fn df_sincos(delta: vec2<f32>) -> vec4<f32> {
    let k = round(delta.x * 0.6366197723675814);
    let pi2 = vec2<f32>(1.5707963705062866, -4.3711390001862428e-8);
    let r = df_sub(delta, df_mul(df_from(k), pi2));
    let r2 = df_mul(r, r);
    let x2 = r2.x;
    let stail = fma(x2, fma(x2, fma(x2, 1.6059044e-10, -2.5052108e-8), 2.7557319e-6), -1.984127e-4);
    let s1 = df_add(vec2<f32>(8.333334e-3, -4.346172e-10), df_mul(r2, df_from(stail)));
    let s2 = df_add(vec2<f32>(-0.16666667, 4.9670537e-9), df_mul(r2, s1));
    let sr = df_mul(r, df_add(df_from(1.0), df_mul(r2, s2)));
    let ctail = fma(x2, fma(x2, fma(x2, 2.0876757e-9, -2.7557319e-7), 2.4801587e-5), -1.3888889e-3);
    let c1 = df_add(vec2<f32>(4.1666668e-2, -1.2417634e-9), df_mul(r2, df_from(ctail)));
    let c2 = df_add(df_from(-0.5), df_mul(r2, c1));
    let cr = df_add(df_from(1.0), df_mul(r2, c2));
    let q = i32(k) & 3;
    let odd = (q & 1) != 0; let neg = (q & 2) != 0;
    let s0 = select(sr, cr, odd); let c0 = select(cr, -sr, odd);
    let sd = select(s0, -s0, neg); let cd = select(c0, -c0, neg);
    return vec4<f32>(sd.x, sd.y, cd.x, cd.y);
}

@compute @workgroup_size(128)
fn branch_flows_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    _z = params.pad;
    let e = gid.x; let t = gid.y;
    if (e >= params.n_br || t >= params.n_periods) { return; }
    let idx = t * params.n_br + e;
    let br = branches[e];
    if (br.idx.z == 0u) {
        let z = vec2<f32>(0.0, 0.0);
        flows[idx].d = array<vec2<f32>, 4>(z, z, z, z);
        return;
    }
    let boff = t * params.n_bus;
    let bi = buses[boff + br.idx.x]; let bj = buses[boff + br.idx.y];
    let g = br.d[0]; let bs = br.d[1]; let hb = br.d[2];
    let inv_t = br.d[3]; let inv_t2 = br.d[4]; let sh = br.d[5];
    let delta = df_sub(df_sub(bi.va, bj.va), sh);
    let sc = df_sincos(delta);
    let sd = vec2<f32>(sc.x, sc.y); let cd = vec2<f32>(sc.z, sc.w);
    let vi2_t2 = df_mul(df_mul(bi.vm, bi.vm), inv_t2);
    let vj2 = df_mul(bj.vm, bj.vm);
    let vivj_t = df_mul(df_mul(bi.vm, bj.vm), inv_t);
    let g_cd = df_mul(g, cd); let b_sd = df_mul(bs, sd);
    let g_sd = df_mul(g, sd); let b_cd = df_mul(bs, cd);
    let bsh = df_add(bs, hb); let neg_bsh = vec2<f32>(-bsh.x, -bsh.y);
    flows[idx].d[0] = df_sub(df_mul(g, vi2_t2), df_mul(vivj_t, df_add(g_cd, b_sd)));
    flows[idx].d[1] = df_sub(df_mul(neg_bsh, vi2_t2), df_mul(vivj_t, df_sub(g_sd, b_cd)));
    flows[idx].d[2] = df_sub(df_mul(g, vj2), df_mul(vivj_t, df_sub(g_cd, b_sd)));
    flows[idx].d[3] = df_add(df_mul(neg_bsh, vj2), df_mul(vivj_t, df_add(g_sd, b_cd)));
}
"#;
