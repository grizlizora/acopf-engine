use acopf_linalg::{
    compute_nd_hierarchy_with_thresh, factorize_numeric_in_place, factorize_parallel_dispatch,
    is_tier0_well_conditioned, is_tier0_well_conditioned_bounds, ruiz_equilibrate_pow2,
    scale_sym_csc_pow2, solve_gmres_ir, BunchKaufman, FactorBounds, GmresConfig, SqdF32Workspace,
    SqdFactorView, SqdSymbolic, SqdWorkspace, TripletBuilder,
};

fn build_2d_grid_laplacian(side: usize) -> acopf_linalg::SymCscMatrix {
    let n = side * side;
    let mut tb = TripletBuilder::new(n);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            tb.add(u, u, 5.0);
            if c + 1 < side { tb.add(u, u + 1, -1.0); }
            if r + 1 < side { tb.add(u, u + side, -1.0); }
        }
    }
    tb.build()
}

#[test]
fn nd_hierarchy_bijection_and_valid_vertex_separator() {
    let grid = build_2d_grid_laplacian(24);
    let h = compute_nd_hierarchy_with_thresh(&grid, true);
    assert_eq!(h.perm.len(), grid.n);
    let mut seen = vec![false; grid.n];
    for &p in &h.perm {
        assert!(p < grid.n && !seen[p], "ND perm must be a bijection");
        seen[p] = true;
    }
    // Verify top-level separator (last in postorder `separators`) disconnects the grid into >= 2 components
    assert!(!h.separators.is_empty(), "forced ND on 24x24 grid must produce separators");
    let top_sep = h.separators.last().unwrap();
    assert!(!top_sep.is_empty() && top_sep.len() < grid.n);
    let mut removed = vec![false; grid.n];
    for &v in top_sep { removed[v] = true; }
    let mut adj = vec![Vec::new(); grid.n];
    for j in 0..grid.n {
        for p in grid.col_ptr[j]..grid.col_ptr[j + 1] {
            let i = grid.row_idx[p];
            if i != j && !removed[i] && !removed[j] { adj[i].push(j); adj[j].push(i); }
        }
    }
    let (mut vis, mut comps) = (vec![false; grid.n], 0usize);
    for start in 0..grid.n {
        if removed[start] || vis[start] { continue; }
        comps += 1;
        let mut q = vec![start]; vis[start] = true;
        while let Some(u) = q.pop() {
            for &w in &adj[u] { if !vis[w] { vis[w] = true; q.push(w); } }
        }
    }
    assert!(comps >= 2, "top ND separator must split graph into >=2 components, got {comps}");
}

#[test]
fn ill_conditioned_kkt_gmres_ir_and_singular_parallel_inertia() {
    let (nx, nc) = (12usize, 8usize);
    let n = nx + nc;
    let mut tb = TripletBuilder::new(n);
    for i in 0..nx { tb.add(i, i, if i < 4 { 1e6 } else { 1e-6 }); }
    for c in 0..nc {
        tb.add(c, nx + c, 1.0);
        tb.add((c + 4) % nx, nx + c, 0.5);
        tb.add(nx + c, nx + c, -1e-9);
    }
    let kkt = tb.build();
    let sc = ruiz_equilibrate_pow2(&kkt, 6);
    let kkt_sc = scale_sym_csc_pow2(&kkt, &sc);
    let sym = SqdSymbolic::analyze(&kkt_sc);
    let mut ws = SqdWorkspace::new(&sym);
    sym.pattern.scatter_unscaled_into(&kkt_sc.values, &mut ws.ap_vals);
    factorize_numeric_in_place(&sym, &mut ws, 1e-13).expect("sqd factor");
    let rhs: Vec<f64> = (0..n).map(|i| ((i + 1) as f64) * 0.1).collect();
    let rep = solve_gmres_ir(&kkt_sc, &SqdFactorView { sym: &sym, ws: &ws }, &rhs, GmresConfig { tol: 1e-10, max_iters: 20, ..GmresConfig::default() });
    assert!(rep.x.iter().all(|v| v.is_finite()) && rep.rel_residual <= 1e-9, "GMRES-IR rel_res={:.3e}", rep.rel_residual);

    // Singular KKT parallel inertia detection
    let mut tbs = TripletBuilder::new(10);
    for i in 0..6 { tbs.add(i, i, 2.0); }
    for c in 0..3 { tbs.add(c, 6 + c, 1.0); }
    tbs.add(9, 9, 0.0);
    let sing = tbs.build();
    let ssym = SqdSymbolic::analyze(&sing);
    let mut sws = SqdWorkspace::new(&ssym);
    ssym.pattern.scatter_unscaled_into(&sing.values, &mut sws.ap_vals);
    let (inh, _) = factorize_parallel_dispatch(&ssym, &mut sws, 1e-12, None, None).expect("parallel singular factor");
    assert!(inh.zero >= 1, "expected zero pivot in singular KKT, got {inh:?}");
}

#[test]
fn sqd_f32_workspace_reuse_after_non_finite_pivot_and_nan_guards() {
    let a = build_2d_grid_laplacian(4);
    let sym = SqdSymbolic::analyze(&a);
    let mut ap_bad = vec![0.0; sym.pattern.ap_row_idx.len()];
    sym.pattern.scatter_unscaled_into(&a.values, &mut ap_bad);
    ap_bad[0] = f64::NAN;
    let mut ws = SqdF32Workspace::default();
    assert!(ws.factorize_in_place(&sym, &ap_bad, None, 1e-12).is_err());
    assert!(ws.dirty, "failed factorize_in_place must leave dirty=true");

    let mut ap_ok = vec![0.0; sym.pattern.ap_row_idx.len()];
    sym.pattern.scatter_unscaled_into(&a.values, &mut ap_ok);
    let inh = ws.factorize_in_place(&sym, &ap_ok, None, 1e-12).expect("workspace reuse after Err");
    assert_eq!(inh.pos, a.n);
    assert!(!ws.dirty);

    let mut b = FactorBounds::default();
    b.observe_d(2.0);
    b.observe_l(f64::NAN);
    assert!(!is_tier0_well_conditioned_bounds(b, 1e-2, false));
    assert!(!is_tier0_well_conditioned(&[1.0, 2.0], &[1.0, f64::NAN], 1e-2, false));

    let bk = BunchKaufman::factorize(&[0.0, 1e160, 1e160, 0.0], 2, 1e-12).expect("scaled 2x2 BK");
    let sol = bk.solve(&[2e160, -3e160]);
    assert!((sol[0] + 3.0).abs() < 1e-12 && (sol[1] - 2.0).abs() < 1e-12, "sol={sol:?}");
}
