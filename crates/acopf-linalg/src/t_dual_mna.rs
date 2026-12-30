use crate::equilibration::{ruiz_equilibrate_pow2, scale_sym_csc_pow2, scale_vec_pow2};
use crate::gmres_ir::{solve_gmres_ir, GmresConfig};
use crate::sparse::TripletBuilder;
use crate::sqd_factor::{factorize_numeric_sqd, factorize_numeric_sqd_guided, SqdFactor};
use crate::sqd_symbolic::{SqdSymbolic, SqdWorkspace};
use acopf_core::GridNetwork;

#[derive(Debug, Clone)]
pub struct TDualReport {
    pub stiff_branch_indices: Vec<usize>,
    pub tau_adapt: f64,
    pub voltages: Vec<f64>,
    pub stiff_currents: Vec<f64>,
    pub rel_residual: f64,
    pub naive_inf_norm: f64,
    pub mna_scaled_inf_norm: f64,
}

/// Automatically flags stiff low-impedance branches (`|z_ij| < tau_adapt`) for T-dual MNA switch.
pub fn detect_stiff_branches(net: &GridNetwork, rel_factor: f64) -> (Vec<usize>, f64) {
    let mut z_norms: Vec<f64> = net
        .branches.iter()
        .filter(|b| b.status)
        .map(|b| b.impedance_norm())
        .filter(|&z| z > 0.0 && z.is_finite())
        .collect();
    if z_norms.is_empty() {
        return (Vec::new(), 0.0);
    }
    z_norms.sort_unstable_by(f64::total_cmp);
    let median = z_norms[z_norms.len() / 2];
    let tau = median * rel_factor.max(1e-12);
    let stiff: Vec<usize> = net
        .branches.iter().enumerate()
        .filter(|(_, b)| b.status && b.impedance_norm() < tau)
        .map(|(idx, _)| idx)
        .collect();
    (stiff, tau)
}

/// Solves a susceptance nodal network with stiff jumper lines (`|z_ij| ~ 1e-7`) using exact
/// T-dual MNA (`V_i - V_j - z_ij I_ij = 0`) + exact reference bus pinning (`V_ref = 0`)
/// + Power-of-2 Ruiz + SQD + GMRES-IR.
pub fn solve_t_dual_linear_mna(
    net: &GridNetwork,
    injections: &[f64],
    rel_factor: f64,
) -> Result<TDualReport, String> {
    let nb = net.buses.len();
    let ref_idx = net.ref_bus_idx;
    if nb == 0 || ref_idx >= nb || injections.len() != nb {
        return Err("invalid bus count, ref_bus_idx, or injections length mismatch".into());
    }
    let (stiff, tau_adapt) = detect_stiff_branches(net, rel_factor);
    let mut is_stiff = vec![false; net.branches.len()];
    for &idx in &stiff { is_stiff[idx] = true; }

    let mut naive_tb = TripletBuilder::new(nb);
    for br in &net.branches {
        if !br.status { continue; }
        let y = 1.0 / br.impedance_norm().max(1e-15);
        if br.from_idx != ref_idx { naive_tb.add(br.from_idx, br.from_idx, y); }
        if br.to_idx != ref_idx { naive_tb.add(br.to_idx, br.to_idx, y); }
        if br.from_idx != ref_idx && br.to_idx != ref_idx { naive_tb.add(br.from_idx, br.to_idx, -y); }
    }
    naive_tb.add(ref_idx, ref_idx, 1.0);
    let naive_inf_norm = naive_tb.build().inf_norm();

    // Build symmetric SQD T-dual MNA with row/col `ref_idx` zeroed and diagonal 1.0 -> V_ref = 0 exact.
    let ns = stiff.len();
    let n_tot = nb + ns;
    let mut tb = TripletBuilder::new(n_tot);
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || is_stiff[e] { continue; }
        let y = 1.0 / br.impedance_norm().max(1e-15);
        if br.from_idx != ref_idx { tb.add(br.from_idx, br.from_idx, y); }
        if br.to_idx != ref_idx { tb.add(br.to_idx, br.to_idx, y); }
        if br.from_idx != ref_idx && br.to_idx != ref_idx {
            tb.add(br.from_idx, br.to_idx, -y);
        }
    }
    tb.add(ref_idx, ref_idx, 1.0);
    for (k, &e) in stiff.iter().enumerate() {
        let br = &net.branches[e];
        let row = nb + k;
        if br.from_idx != ref_idx { tb.add(br.from_idx, row, 1.0); }
        if br.to_idx != ref_idx { tb.add(br.to_idx, row, -1.0); }
        tb.add(row, row, -br.impedance_norm());
    }

    let mat = tb.build();
    let mut rhs = vec![0.0; n_tot];
    rhs[..nb].copy_from_slice(injections);
    rhs[ref_idx] = 0.0;

    let scaling = ruiz_equilibrate_pow2(&mat, 10);
    let scaled_mat = scale_sym_csc_pow2(&mat, &scaling);
    let scaled_rhs = scale_vec_pow2(&rhs, &scaling);
    let sym = SqdSymbolic::analyze(&scaled_mat);
    let mut ws = SqdWorkspace::new(&sym);
    sym.pattern.scatter_unscaled_into(&scaled_mat.values, &mut ws.ap_vals);
    let mut inh = factorize_numeric_sqd(&sym, &mut ws, nb, 1e-14)?;
    if inh.zero > 0 { inh = factorize_numeric_sqd_guided(&sym, &mut ws, nb, 1e-14, 1e-10)?.0; }
    let fac = SqdFactor::from_symbolic_ws(&sym, &ws, inh);
    let gmres = solve_gmres_ir(&scaled_mat, &fac, &scaled_rhs, GmresConfig {
        tol: 1e-13, max_iters: 16, restart: 8,
    });
    let sol = scale_vec_pow2(&gmres.x, &scaling);
    let ax = mat.matvec(&sol);
    let err = ax.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0, crate::sparse::nan_max);
    let rhs_inf = rhs.iter().map(|v| v.abs()).fold(1e-30, crate::sparse::nan_max);
    let rel_residual = err / rhs_inf;
    if !rel_residual.is_finite() { return Err("non-finite residual in T-dual MNA solve".into()); }

    Ok(TDualReport {
        stiff_branch_indices: stiff,
        tau_adapt,
        voltages: sol[..nb].to_vec(),
        stiff_currents: sol[nb..].to_vec(),
        rel_residual,
        naive_inf_norm,
        mna_scaled_inf_norm: scaled_mat.inf_norm(),
    })
}
