//! SELL-32-sigma coalesced symmetric-CSC SpMV builder & contraction-proof `df64` WGSL shader ().

/// WGSL contraction-proof `df64` SELL-32-sigma SpMV (`@workgroup_size(128)`, stride-1 warp coalescing).
#[cfg(feature = "wgpu-gpu")]
pub(crate) const WGSL_SPMV_SELL_DF64: &str = r#"
@group(0) @binding(0) var<storage, read> slice_ptr: array<u32>;
@group(0) @binding(1) var<storage, read> col_idx: array<u32>;
@group(0) @binding(2) var<storage, read> sell_vals_df: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> perm: array<u32>;
@group(0) @binding(4) var<storage, read> x_df: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> y_df: array<vec2<f32>>;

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

@compute @workgroup_size(128)
fn spmv_sell_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&y_df);
    _z = select(0u, 1u, n == 0x0FFFFFEFu);
    let row = gid.x;
    if (row >= n) { return; }
    let s = row >> 5u;
    let lane = row & 31u;
    let end = slice_ptr[s + 1u];
    var acc = vec2<f32>(0.0, 0.0);
    for (var p = slice_ptr[s] + lane; p < end; p = p + 32u) {
        acc = df_add(acc, df_mul(sell_vals_df[p], x_df[col_idx[p]]));
    }
    if (arrayLength(&perm) == n) { y_df[perm[row]] = acc; } else { y_df[row] = acc; }
}
"#;

/// Builds Sliced ELLPACK (`C = 32`) from symmetric lower/upper CSC `(col_ptr, row_idx)`.
/// Uses natural order when padding `<= 1.25x`, else `O(n + max_deg)` counting sort by row degree.
/// Returns `None` if `sell_nnz > 2 * csr_nnz.max(4096)` or exceeds `max_buf_bytes` (triggers clean CPU fallback).
#[cfg(feature = "wgpu-gpu")]
#[allow(clippy::type_complexity)]
pub(crate) fn build_sell32(
    n: usize, col_ptr: &[usize], row_idx: &[usize], max_buf_bytes: u64,
) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> {
    let mut deg = vec![0u32; n];
    for j in 0..n {
        for p in col_ptr[j]..col_ptr[j + 1] {
            let r = row_idx[p];
            deg[r] += 1;
            if r != j { deg[j] += 1; }
        }
    }
    let mut rp = vec![0u32; n + 1];
    let mut max_deg = 0u32;
    for i in 0..n { rp[i + 1] = rp[i] + deg[i]; max_deg = max_deg.max(deg[i]); }
    let csr_nnz = rp[n] as usize;
    let (mut ci, mut gm, mut cur) = (vec![0u32; csr_nnz], vec![0u32; csr_nnz], rp[..n].to_vec());
    for j in 0..n {
        for p in col_ptr[j]..col_ptr[j + 1] {
            let r = row_idx[p];
            let q1 = cur[r] as usize; ci[q1] = j as u32; gm[q1] = p as u32; cur[r] += 1;
            if r != j { let q2 = cur[j] as usize; ci[q2] = r as u32; gm[q2] = p as u32; cur[j] += 1; }
        }
    }

    let n_slices = n.div_ceil(32);
    let mut nat_sell_nnz = 0usize;
    for s in 0..n_slices {
        let (r0, r1) = (s * 32, ((s + 1) * 32).min(n));
        let w = deg[r0..r1].iter().copied().max().unwrap_or(0) as usize;
        nat_sell_nnz += 32 * w;
    }

    let (order, perm): (Vec<u32>, Vec<u32>) = if nat_sell_nnz * 4 <= csr_nnz * 5 {
        ((0..n as u32).collect(), vec![0u32])
    } else {
        let md = max_deg as usize;
        let mut cnt = vec![0usize; md + 1];
        for &d in &deg { cnt[md - (d as usize)] += 1; }
        let mut off = vec![0usize; md + 1];
        for b in 0..md { off[b + 1] = off[b] + cnt[b]; }
        let mut ord = vec![0u32; n];
        for (r, &d) in deg.iter().enumerate() {
            let b = md - (d as usize);
            ord[off[b]] = r as u32;
            off[b] += 1;
        }
        let p = ord.clone();
        (ord, p)
    };

    let mut slice_ptr = Vec::with_capacity(n_slices + 1);
    slice_ptr.push(0u32);
    let mut sell_nnz = 0usize;
    for s in 0..n_slices {
        let (r0, r1) = (s * 32, ((s + 1) * 32).min(n));
        let w = order[r0..r1].iter().map(|&orig| deg[orig as usize]).max().unwrap_or(0) as usize;
        sell_nnz = sell_nnz.checked_add(32 * w)?;
        slice_ptr.push(u32::try_from(sell_nnz).ok()?);
    }
    if sell_nnz > 2 * csr_nnz.max(4096) || (sell_nnz as u64).saturating_mul(8) > max_buf_bytes {
        return None;
    }

    let (mut sell_col, mut sell_gm) = (vec![0u32; sell_nnz], vec![u32::MAX; sell_nnz]);
    for s in 0..n_slices {
        let (base, next) = (slice_ptr[s] as usize, slice_ptr[s + 1] as usize);
        let w = (next - base) / 32;
        for lane in 0..32 {
            let r_new = s * 32 + lane;
            if r_new < n {
                let r_orig = order[r_new] as usize;
                let (p0, p1) = (rp[r_orig] as usize, rp[r_orig + 1] as usize);
                let len = p1 - p0;
                let last_col = if len > 0 { ci[p1 - 1] } else { 0u32 };
                for k in 0..w {
                    let dst = base + k * 32 + lane;
                    if k < len { sell_col[dst] = ci[p0 + k]; sell_gm[dst] = gm[p0 + k]; }
                    else { sell_col[dst] = last_col; sell_gm[dst] = u32::MAX; }
                }
            }
        }
    }
    Some((slice_ptr, sell_col, sell_gm, perm))
}
