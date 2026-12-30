use acopf_linalg::gmres_ws::sync_csr_cache;
use acopf_linalg::{
    classify_sqd_pivot, factorize_dispatch, factorize_parallel_dispatch, nan_max, norm_inf,
    ruiz_equilibrate_pow2_warm, ruiz_equilibrate_pow2_warm_csr, solve_gmres_ir_ws, GmresConfig,
    GmresWorkspace, Pow2Scaling, PrecondSolve, SqdFactorView, SqdSymbolic, SqdWorkspace,
    SymCscMatrix, TripletBuilder,
};

#[test]
fn m3_counting_sort_triplet_and_nan_propagation() {
    let mut tb = TripletBuilder::new(8);
    let entries = [(5, 2, 1.25), (2, 5, -0.5), (0, 0, 3.0), (7, 3, 2.0), (5, 2, 0.75), (3, 7, -1.5), (1, 4, 0.25), (4, 1, 0.5), (7, 7, 4.0)];
    for &(r, c, v) in &entries { tb.add(r, c, v); }
    let mat = tb.build();
    let mut dense = [[0.0f64; 8]; 8];
    for &(r, c, v) in &entries {
        let (hi, lo) = if r >= c { (r, c) } else { (c, r) };
        dense[hi][lo] += v;
    }
    let x: Vec<f64> = (0..8).map(|i| (i as f64) * 0.37 - 1.1).collect();
    let y_csc = mat.matvec(&x);
    let mut y_ref = vec![0.0; 8];
    for c in 0..8 {
        for r in c..8 {
            let v = dense[r][c];
            if v != 0.0 { y_ref[r] += v * x[c]; if r != c { y_ref[c] += v * x[r]; } }
        }
    }
    for i in 0..8 { assert!((y_csc[i] - y_ref[i]).abs() < 1e-14); }

    assert!(nan_max(1.0, f64::NAN).is_nan() && nan_max(f64::NAN, 1.0).is_nan());
    assert!(norm_inf(&[1.0, f64::NAN, 2.0]).is_nan());
    let mut tb_nan = TripletBuilder::new(2);
    tb_nan.add(0, 0, 2.0); tb_nan.add(1, 1, f64::NAN);
    assert!(tb_nan.build().inf_norm().is_nan());

    let mut tb2 = TripletBuilder::new(4);
    for i in 0..4 { tb2.add(i, i, 3.0); if i + 1 < 4 { tb2.add(i, i + 1, -0.5); } }
    let m2 = tb2.build();
    let sym2 = SqdSymbolic::analyze(&m2);
    let mut ws2 = SqdWorkspace::new(&sym2);
    sym2.pattern.scatter_unscaled_into(&m2.values, &mut ws2.ap_vals);
    let _ = factorize_dispatch(&sym2, &mut ws2, 1e-14, None, None, false).unwrap();
    let mut gws = GmresWorkspace::default();
    let (res, _) = solve_gmres_ir_ws(&m2, &SqdFactorView { sym: &sym2, ws: &ws2 }, &[1.0, f64::NAN, 0.0, 1.0], GmresConfig::default(), &mut gws, false);
    assert!(res.is_nan(), "GMRES-IR must propagate NaN RHS instead of reporting 0 residual");
}

#[test]
fn m3_classify_sqd_pivot_primal_and_dual_guards() {
    let (nx_free, ptol, pfloor) = (10usize, 1e-14, 1e-5);
    let (d0, p0, n0, z0, pert0) = classify_sqd_pivot(0.0, 3, ptol, Some((nx_free, pfloor)), Some(nx_free));
    assert_eq!((d0, p0, n0, z0, pert0), (pfloor, 1, 0, 0, 1));
    let (d1, _, _, _, pert1) = classify_sqd_pivot(-0.5 * pfloor, 3, ptol, Some((nx_free, pfloor)), Some(nx_free));
    assert_eq!((d1, pert1), (pfloor, 1));
    let (d2, _, _, _, pert2) = classify_sqd_pivot(-10.0 * pfloor, 3, ptol, Some((nx_free, pfloor)), Some(nx_free));
    assert_eq!((d2, pert2), (10.0 * pfloor, 1));
    let (dd, _, nd, _, pert_d) = classify_sqd_pivot(0.0, nx_free + 1, ptol, Some((nx_free, pfloor)), Some(nx_free));
    assert_eq!((dd, nd, pert_d), (-1e-10, 1, 0));
}

#[test]
fn m3_ruiz_csr_bit_exact_and_250k_tree_par_solve_parity() {
    let n = 64usize;
    let mut tb = TripletBuilder::new(n);
    for i in 0..n {
        tb.add(i, i, 10.0 + (i as f64) * 3.5);
        if i + 1 < n { tb.add(i, i + 1, -0.7 * ((i % 7) as f64 + 1.0)); }
        if i + 8 < n { tb.add(i, i + 8, 0.15 * ((i % 5) as f64 + 1.0)); }
    }
    let mat = tb.build();
    let mut gws = GmresWorkspace::default();
    sync_csr_cache(&mat, &mut gws.csr_cache);
    let mut sc_ref = Pow2Scaling { exponents: vec![0; n], iterations: 0, max_row_norm_after: 1.0 };
    let mut sc_csr = Pow2Scaling { exponents: vec![0; n], iterations: 0, max_row_norm_after: 1.0 };
    let (mut nr_ref, mut nr_csr) = (vec![0.0; n], vec![0.0; n]);
    ruiz_equilibrate_pow2_warm(&mat, &mut sc_ref, 4, &mut nr_ref);
    ruiz_equilibrate_pow2_warm_csr(&mat, gws.csr_cache.as_ref().map(|(_, v)| v), &mut sc_csr, 4, &mut nr_csr);
    assert_eq!(sc_ref.exponents, sc_csr.exponents);
    for (a, b) in nr_ref.iter().zip(&nr_csr) { assert_eq!(a.to_bits(), b.to_bits()); }

    let (gx, gy) = (68usize, 68usize);
    let (nb, n2) = (gx * gy, 2 * gx * gy);
    let mut tb2 = TripletBuilder::new(n2);
    for y in 0..gy {
        for x in 0..gx {
            let u = y * gx + x;
            let mut deg = 0.0;
            for (dx, dy) in [(1usize, 0usize), (0, 1)] {
                if x + dx < gx && y + dy < gy {
                    let v = (y + dy) * gx + (x + dx);
                    let w = 0.4 + 0.05 * (((u + v) % 7) as f64);
                    tb2.add(u, v, -w); tb2.add(u, nb + v, 0.35 * w); tb2.add(v, nb + u, -0.25 * w);
                    deg += w;
                }
            }
            tb2.add(u, u, 4.0 + 2.0 * deg); tb2.add(u, nb + u, 1.5); tb2.add(nb + u, nb + u, -1e-2);
        }
    }
    let big: SymCscMatrix = tb2.build();
    let sym = SqdSymbolic::analyze(&big);
    assert!(sym.nnz_l() >= 250_000, "expected nnz_l >= 250k, got {}", sym.nnz_l());
    let (mut ws_s, mut ws_p) = (SqdWorkspace::new(&sym), SqdWorkspace::new(&sym));
    sym.pattern.scatter_unscaled_into(&big.values, &mut ws_s.ap_vals);
    sym.pattern.scatter_unscaled_into(&big.values, &mut ws_p.ap_vals);
    let (is, ps) = factorize_dispatch(&sym, &mut ws_s, 1e-14, None, Some(nb), true).unwrap();
    let (ip, pp) = factorize_parallel_dispatch(&sym, &mut ws_p, 1e-14, None, Some(nb)).unwrap();
    assert_eq!((is, ps), (ip, pp));
    let rhs: Vec<f64> = (0..n2).map(|i| ((i * 53 + 11) % 97) as f64 * 0.02 - 1.0).collect();
    let (mut x1, mut x2, mut buf) = (vec![0.0; n2], vec![0.0; n2], vec![0.0; n2]);
    SqdFactorView { sym: &sym, ws: &ws_p }.solve_in_place(&rhs, &mut x1, &mut buf);
    SqdFactorView { sym: &sym, ws: &ws_p }.solve_in_place(&rhs, &mut x2, &mut buf);
    for (a, b) in x1.iter().zip(&x2) { assert_eq!(a.to_bits(), b.to_bits(), "tree-par solve must be bit-deterministic"); }
    let res = norm_inf(&big.matvec(&x1).iter().zip(&rhs).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm_inf(&rhs);
    assert!(res < 1e-11, "250k tree-par solve residual={res:.3e}");
}
