/// Native IEEE-754 `f64` AC branch-flow (2D dispatch + branchless Horner `f64_sincos`).
#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BrStaticF64 {
    pub d: [f64; 6],
    pub meta: [u32; 4],
}

#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuBranchOutF64 {
    pub data: [f64; 4],
}

#[cfg(feature = "wgpu-gpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct TdPairF64 {
    pub a: f64,
    pub b: f64,
}

#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_BRANCH_FLOWS_F64: &str = r#"
struct BrStatic { d: array<f64, 6>, idx: vec4<u32> };
struct BusState { vm: f64, va: f64 };
struct BrParams { n_br: u32, n_bus: u32, n_periods: u32, pad: u32 };
struct BrOut { d: array<f64, 4> };

@group(0) @binding(0) var<storage, read> branches: array<BrStatic>;
@group(0) @binding(1) var<storage, read> buses: array<BusState>;
@group(0) @binding(2) var<uniform> params: BrParams;
@group(0) @binding(3) var<storage, read_write> flows: array<BrOut>;

fn f64_sincos(delta: f64) -> vec2<f64> {
    let k = round(delta * 0.63661977236758134308lf);
    let r = fma(-k, 1.57079632679489661923lf, delta);
    let r2 = r * r;
    let s = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, 1.6059043836821615e-10lf, f64(-2.5052108385441719e-8)), 2.7557319223985891e-6lf), f64(-1.9841269841269841e-4)), 8.3333333333333333e-3lf), f64(-0.16666666666666666667)), 1.0lf);
    let c = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, 2.0876756987868099e-9lf, f64(-2.7557319223985891e-7)), 2.4801587301587302e-5lf), f64(-1.3888888888888889e-3)), 4.1666666666666667e-2lf), f64(-0.5)), 1.0lf);
    let q = i32(k) & 3;
    let odd = (q & 1) != 0;
    let neg = (q & 2) != 0;
    let s0 = select(s, c, odd);
    let c0 = select(c, -s, odd);
    return vec2<f64>(select(s0, -s0, neg), select(c0, -c0, neg));
}

@compute @workgroup_size(128)
fn branch_flows_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    let t = gid.y;
    if (e >= params.n_br || t >= params.n_periods) { return; }
    let idx = t * params.n_br + e;
    let br = branches[e];
    if (br.idx.z == 0u) { flows[idx].d = array<f64, 4>(0.0lf, 0.0lf, 0.0lf, 0.0lf); return; }
    let boff = t * params.n_bus;
    let bi = buses[boff + br.idx.x]; let bj = buses[boff + br.idx.y];
    let g = br.d[0]; let bs = br.d[1]; let hb = br.d[2]; let inv_t = br.d[3]; let inv_t2 = br.d[4]; let sh = br.d[5];
    let sc = f64_sincos((bi.va - bj.va) - sh);
    let sd = sc.x; let cd = sc.y;
    let vi2_t2 = bi.vm * bi.vm * inv_t2; let vj2 = bj.vm * bj.vm; let vivj_t = bi.vm * bj.vm * inv_t;
    let g_cd = g * cd; let b_sd = bs * sd; let g_sd = g * sd; let b_cd = bs * cd; let nbsh = -(bs + hb);
    flows[idx].d[0] = g * vi2_t2 - vivj_t * (g_cd + b_sd);
    flows[idx].d[1] = nbsh * vi2_t2 - vivj_t * (g_sd - b_cd);
    flows[idx].d[2] = g * vj2 - vivj_t * (g_cd - b_sd);
    flows[idx].d[3] = nbsh * vj2 + vivj_t * (g_sd + b_cd);
}
"#;

#[cfg(all(test, feature = "wgpu-gpu"))]
mod tests {
    #[test]
    fn wgsl_all_f64_and_df64_shaders_pass_naga24_validation() {
        let f64_mods = [
            ("br_f64", super::WGSL_BRANCH_FLOWS_F64),
            ("dot_f64", crate::gpu_kernels_f64::WGSL_DOT_F64),
            ("spmv_sell_f64", crate::gpu_kernels_f64::WGSL_SPMV_SELL_F64),
            ("n1_f64", crate::gpu_kernels_f64::WGSL_N1_LODF_F64),
            ("n1p_f64", crate::gpu_n1_phi_f64_kernel::WGSL_N1_LODF_PHI_F64),
            ("n1p_red_f64", crate::gpu_n1_phi_f64_kernel::WGSL_N1_PHI_REDUCE_F64),
            ("td_f64", crate::gpu_td_f64_kernel::WGSL_TD_FBS_F64),
        ];
        let df64_mods = [
            ("br_df64", crate::gpu_branch_kernel::WGSL_BRANCH_FLOWS),
            ("dot_df64", crate::gpu_kernels::WGSL_DOT_DF64),
            ("spmv_sell_df64", crate::gpu_spmv_sell::WGSL_SPMV_SELL_DF64),
            ("n1_df64", crate::gpu_n1_kernel::WGSL_N1_LODF_BATCH),
            ("n1p_f32", crate::gpu_n1_phi_kernel::WGSL_N1_LODF_PHI_F32),
            ("n1p_red_f32", crate::gpu_n1_phi_kernel::WGSL_N1_PHI_REDUCE_F32),
            ("td_df64", crate::gpu_td_kernel::WGSL_TD_FBS_BATCH),
        ];
        for (lbl, src) in f64_mods {
            assert!(!src.contains("enable f64"), "{lbl} must omit enable f64");
            for tok in src.split(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | ';')) {
                assert!(!(tok.starts_with('-') && tok.ends_with("lf")), "Naga 24.0 rejects '{tok}' in {lbl}");
            }
            assert!(!src.contains("0.0lf -"), "Naga 24.0 rejects '0.0lf -' in {lbl}");
        }
        if let Some(adapter) = crate::gpu_probe::request_best_adapter() {
            let f = if adapter.features().contains(wgpu::Features::SHADER_F64) { wgpu::Features::SHADER_F64 } else { wgpu::Features::empty() };
            if let Ok((dev, _)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: None, required_features: f, required_limits: adapter.limits(), memory_hints: Default::default() }, None)) {
                for (lbl, wgsl) in f64_mods.into_iter().chain(df64_mods) {
                    dev.push_error_scope(wgpu::ErrorFilter::Validation);
                    let _ = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(lbl), source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
                    if let Some(err) = pollster::block_on(dev.pop_error_scope()) {
                        let msg = err.to_string();
                        assert!(!msg.contains("parsing error") && !msg.contains("Cannot apply"), "Naga 24.0 parse failure in {lbl}: {msg}");
                        if !lbl.ends_with("f64") { panic!("Validation error in df64/f32 shader {lbl}: {msg}"); }
                    }
                }
            }
        }
    }
}
