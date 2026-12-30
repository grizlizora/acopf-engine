use acopf_core::parse_matpower_file;
use acopf_linalg::{
    compute_nd_hierarchy, factorize_numeric_in_place, norm_inf, ruiz_equilibrate_pow2,
    scale_sym_csc_pow2, scale_vec_pow2, solve_gmres_ir, solve_t_dual_linear_mna,
    split_outliers_tau_sep, BunchKaufman, GmresConfig, Inertia, SqdFactor, SqdFactorF32,
    SqdSymbolic, SqdWorkspace, TripletBuilder, WoodburySolver,
};
use std::path::PathBuf;

fn pglib_path(name: &str) -> PathBuf {
    acopf_core::pglib_case_path(name)
}

#[test]
fn sqd_factor_and_gmres_ir_f32_precond_converge_to_1e_12() {
    let mut tb = TripletBuilder::new(6);
    for i in 0..4 { tb.add(i, i, 4.0 + i as f64); }
    tb.add(0, 1, 0.5); tb.add(1, 2, -0.3); tb.add(2, 3, 0.4);
    tb.add(0, 4, 1.0); tb.add(1, 4, -1.0);
    tb.add(2, 5, 1.0); tb.add(3, 5, -1.0);
    tb.add(4, 4, -1e-4); tb.add(5, 5, -1e-4);
    let a = tb.build();
    let x_true = vec![1.2, -0.7, 0.4, 2.1, -0.5, 0.9];
    let b = a.matvec(&x_true);

    let sym = SqdSymbolic::analyze(&a);
    let mut ws = SqdWorkspace::new(&sym);
    sym.pattern.scatter_unscaled_into(&a.values, &mut ws.ap_vals);
    let inh = factorize_numeric_in_place(&sym, &mut ws, 1e-14).unwrap();
    assert_eq!(inh, Inertia { pos: 4, neg: 2, zero: 0 });
    let fac32 = SqdFactorF32::factorize_from_symbolic(&sym, &ws.ap_vals, 1e-12).unwrap();
    assert_eq!(fac32.inertia, Inertia { pos: 4, neg: 2, zero: 0 });
    let rep = solve_gmres_ir(&a, &fac32, &b, GmresConfig { tol: 1e-12, max_iters: 15, restart: 6 });
    assert!(rep.rel_residual < 1e-12, "res={}", rep.rel_residual);
    let err: Vec<f64> = rep.x.iter().zip(&x_true).map(|(x, xt)| x - xt).collect();
    assert!(norm_inf(&err) < 1e-11);
    let nd = compute_nd_hierarchy(&a);
    assert_eq!(nd.perm.len(), 6);
}

#[test]
fn woodbury_sylvester_inertia_flip_and_2x2_bunch_kaufman_indefinite() {
    // 1. Exact inertia-flipping case: K0 = [1], u = [1], c = [-2] => K = [-1] (pos=0, neg=1)
    let mut tb1 = TripletBuilder::new(1);
    tb1.add(0, 0, 1.0);
    let fac1 = SqdFactor::factorize(&tb1.build(), 1e-14).unwrap();
    let wb_flip = WoodburySolver::build(&fac1, vec![vec![1.0]], &[-2.0]).unwrap();
    assert_eq!(wb_flip.inertia, Inertia { pos: 0, neg: 1, zero: 0 });
    assert!((wb_flip.solve(&[3.0])[0] - (-3.0)).abs() < 1e-13);

    // 2. Zero-diagonal 2x2 [[0,1],[1,0]] and full BK partial-pivot 3x3 [[1,2,0],[2,4,1],[0,1,0]]
    let bk = BunchKaufman::factorize(&[0.0, 1.0, 1.0, 0.0], 2, 1e-13).unwrap();
    assert_eq!(bk.inertia, Inertia { pos: 1, neg: 1, zero: 0 });
    let sol = bk.solve(&[5.0, -2.0]);
    assert!((sol[0] - (-2.0)).abs() < 1e-13 && (sol[1] - 5.0).abs() < 1e-13);
    let a3 = [1.0, 2.0, 0.0, 2.0, 4.0, 1.0, 0.0, 1.0, 0.0];
    let bk3 = BunchKaufman::factorize(&a3, 3, 1e-13).expect("BK full partial pivoting");
    assert_eq!(bk3.inertia, Inertia { pos: 2, neg: 1, zero: 0 });
    let x3 = bk3.solve(&[5.0, 11.0, 2.0]); // x = [1, 2, 1]
    assert!((x3[0] - 1.0).abs() < 1e-12 && (x3[1] - 2.0).abs() < 1e-12 && (x3[2] - 1.0).abs() < 1e-12);

    // 3. Rank-2 update matching direct refactorization + inertia
    let mut tb = TripletBuilder::new(5);
    for i in 0..3 { tb.add(i, i, 5.0 + i as f64); }
    tb.add(0, 1, 1.0); tb.add(1, 2, 0.5);
    tb.add(0, 3, 1.0); tb.add(1, 3, -1.0);
    tb.add(1, 4, 1.0); tb.add(2, 4, -1.0);
    tb.add(3, 3, -0.1); tb.add(4, 4, -0.1);
    let k0 = tb.build();
    let fac0 = SqdFactor::factorize(&k0, 1e-14).unwrap();
    let (mut u0, mut u1) = (vec![0.0; 5], vec![0.0; 5]);
    u0[0] = 1.0; u1[3] = 1.0;
    let wb = WoodburySolver::build(&fac0, vec![u0, u1], &[10.0, -5.0]).unwrap();

    let mut tb2 = TripletBuilder::new(5);
    for j in 0..5 {
        for p in k0.col_ptr[j]..k0.col_ptr[j + 1] { tb2.add(k0.row_idx[p], j, k0.values[p]); }
    }
    tb2.add(0, 0, 10.0); tb2.add(3, 3, -5.0);
    let fac_dir = SqdFactor::factorize(&tb2.build(), 1e-14).unwrap();
    let b = vec![1.0, -2.0, 3.0, 0.5, -1.5];
    let diff: Vec<f64> = wb.solve(&b).iter().zip(fac_dir.solve(&b)).map(|(a, b)| a - b).collect();
    assert!(norm_inf(&diff) < 1e-12);
    assert_eq!(wb.inertia, fac_dir.inertia);
}

#[test]
fn t_dual_mna_pins_vref_to_zero_and_satisfies_independent_kcl() {
    let mut net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    net.branches[6].r = 0.0;
    net.branches[6].x = 1e-7;
    let (g, b) = acopf_core::Branch::series_admittance(0.0, 1e-7);
    net.branches[6].g_ser = g;
    net.branches[6].b_ser = b;

    let mut inj: Vec<f64> = net.buses.iter().map(|bus| -bus.pd).collect();
    inj[net.ref_bus_idx] = net.buses.iter().map(|bus| bus.pd).sum();
    let rep = solve_t_dual_linear_mna(&net, &inj, 1e-3).unwrap();
    assert!(rep.stiff_branch_indices.contains(&6));
    assert!(rep.naive_inf_norm > 1e7 && rep.mna_scaled_inf_norm < 100.0);
    assert!(rep.rel_residual < 1e-12);
    // Exact reference bus pinning V_ref = 0
    assert!(rep.voltages[net.ref_bus_idx].abs() < 1e-12, "V_ref={}", rep.voltages[net.ref_bus_idx]);

    // Independent KCL verification on every non-reference bus
    let mut kcl = vec![0.0; net.buses.len()];
    let mut stiff_pos = vec![None; net.branches.len()];
    for (k, &e) in rep.stiff_branch_indices.iter().enumerate() { stiff_pos[e] = Some(k); }
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status { continue; }
        let flow = match stiff_pos[e] {
            Some(k) => rep.stiff_currents[k],
            None => (rep.voltages[br.from_idx] - rep.voltages[br.to_idx]) / br.impedance_norm(),
        };
        kcl[br.from_idx] += flow;
        kcl[br.to_idx] -= flow;
    }
    for i in 0..net.buses.len() {
        if i == net.ref_bus_idx { continue; }
        assert!((kcl[i] - inj[i]).abs() < 1e-10, "bus {i} KCL err={}", (kcl[i] - inj[i]).abs());
    }
    let mut bad_ref = net.clone();
    bad_ref.ref_bus_idx = bad_ref.buses.len();
    assert!(solve_t_dual_linear_mna(&bad_ref, &inj, 1e-3).is_err());
}

#[test]
fn pow2_ruiz_zero_mantissa_loss_and_tau_sep_outlier_split() {
    let mut tb = TripletBuilder::new(4);
    tb.add(0, 0, 1e6); tb.add(1, 1, 1.0); tb.add(2, 2, 1.0); tb.add(3, 3, 1e-6);
    tb.add(0, 1, 1e5); tb.add(1, 2, 0.5); tb.add(2, 3, 1e-3);
    let a = tb.build();
    let scaling = ruiz_equilibrate_pow2(&a, 10);
    let sa = scale_sym_csc_pow2(&a, &scaling);
    for &nrm in &sa.row_inf_norms() {
        assert!((0.25..=4.0).contains(&nrm));
    }
    assert_eq!(split_outliers_tau_sep(&a, 100.0).outlier_count, 1);
    assert!(scale_vec_pow2(&[1.0, 2.0, 3.0, 4.0], &scaling).iter().all(|x| x.is_finite()));
}
