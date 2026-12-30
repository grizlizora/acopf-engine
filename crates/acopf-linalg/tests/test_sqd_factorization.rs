use acopf_linalg::{
    compute_fill_reducing_perm, factorize_dispatch, factorize_parallel_dispatch,
    factorize_separator_parallel, norm_inf, PrecondSolve, SqdF32Workspace, SqdFactorF32View,
    SqdFactorView, SqdSymbolic, SqdWorkspace, TripletBuilder,
};

fn build_2d_sqd_grid(nx: usize, ny: usize) -> (acopf_linalg::SymCscMatrix, usize) {
    let nb = nx * ny;
    let n = 2 * nb; // nb primal positive + nb dual negative (SQD saddle-point grid)
    let mut tb = TripletBuilder::new(n);
    for r in 0..ny {
        for c in 0..nx {
            let u = r * nx + c;
            tb.add(u, u, 8.0 + 0.01 * (u as f64));
            tb.add(nb + u, nb + u, -0.5);
            tb.add(u, nb + u, 1.5);
            if c + 1 < nx {
                let v = u + 1;
                tb.add(u, v, -1.2); tb.add(u, nb + v, 0.4); tb.add(v, nb + u, 0.4);
            }
            if r + 1 < ny {
                let v = u + nx;
                tb.add(u, v, -1.1); tb.add(u, nb + v, 0.35); tb.add(v, nb + u, 0.35);
            }
        }
    }
    (tb.build(), nb)
}

#[test]
fn phase9a_supernodal_parallel_exact_guided_zero_alloc_and_f32_ws() {
    // 1. Thin ND permutation is a valid 0..n bijection on n = 2592 (36x36 x 2)
    let (mat, nx_free) = build_2d_sqd_grid(36, 36);
    let n = mat.n;
    let perm = compute_fill_reducing_perm(&mat);
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &p in &perm { assert!(p < n && !seen[p]); seen[p] = true; }

    let sym = SqdSymbolic::analyze_with_perm(&mat, perm);
    assert!(sym.leaf_count >= 2, "expected multi-level etree leaves >= 2, got {}", sym.leaf_count);
    assert!(sym.snodes.n_snodes() < n && sym.snodes.snode_ptr.windows(2).any(|w| w[1] - w[0] >= 4), "must have >=4-col supernodes");
    assert_eq!(sym.l_i_u32.len(), sym.nnz_l());

    // 2. Supernodal 4x4 vs pure scalar LDL^T AND vs explicit parallel_dispatch: identical inertia & < 1e-11 residual
    let mut sym_scalar = sym.clone();
    sym_scalar.snodes.snode_of = (0..n).collect();
    let (mut ws_ser, mut ws_sca, mut ws_par) = (SqdWorkspace::new(&sym), SqdWorkspace::new(&sym_scalar), SqdWorkspace::new(&sym));
    sym.pattern.scatter_unscaled_into(&mat.values, &mut ws_ser.ap_vals);
    sym_scalar.pattern.scatter_unscaled_into(&mat.values, &mut ws_sca.ap_vals);
    sym.pattern.scatter_unscaled_into(&mat.values, &mut ws_par.ap_vals);
    let (inh_ser, _) = factorize_dispatch(&sym, &mut ws_ser, 1e-14, None, Some(nx_free), true).unwrap();
    let (inh_sca, _) = factorize_dispatch(&sym_scalar, &mut ws_sca, 1e-14, None, Some(nx_free), true).unwrap();
    let (inh_par, _) = factorize_parallel_dispatch(&sym, &mut ws_par, 1e-14, None, Some(nx_free)).unwrap();
    assert_eq!(inh_ser, inh_sca); assert_eq!(inh_ser, inh_par);
    assert_eq!((inh_par.pos, inh_par.neg, inh_par.zero), (nx_free, n - nx_free, 0));

    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() + 0.25).collect();
    let (mut x_ser, mut x_sca, mut x_par, mut buf) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    SqdFactorView { sym: &sym, ws: &ws_ser }.solve_in_place(&rhs, &mut x_ser, &mut buf);
    SqdFactorView { sym: &sym_scalar, ws: &ws_sca }.solve_in_place(&rhs, &mut x_sca, &mut buf);
    SqdFactorView { sym: &sym, ws: &ws_par }.solve_in_place(&rhs, &mut x_par, &mut buf);
    let mut ax = vec![0.0; n];
    mat.matvec_into(&x_par, &mut ax);
    let res_par = norm_inf(&rhs.iter().zip(&ax).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm_inf(&rhs);
    assert!(res_par < 1e-11, "parallel SQD residual too large: {res_par:.3e}");
    assert!(norm_inf(&x_ser.iter().zip(&x_sca).map(|(a, b)| a - b).collect::<Vec<_>>()) < 1e-11, "supernodal vs scalar mismatch");
    assert!(norm_inf(&x_ser.iter().zip(&x_par).map(|(a, b)| a - b).collect::<Vec<_>>()) < 1e-11, "serial vs parallel mismatch");

    // 3. Zero workspace reallocations & bit-exact determinism on repeated parallel factorizations
    let (lx_ptr, d_ptr) = (ws_par.l_x.as_ptr(), ws_par.d.as_ptr());
    let d_snap = ws_par.d.clone();
    let (inh_par2, _) = factorize_parallel_dispatch(&sym, &mut ws_par, 1e-14, None, Some(nx_free)).unwrap();
    assert_eq!(inh_par2, inh_par);
    assert_eq!((ws_par.l_x.as_ptr(), ws_par.d.as_ptr()), (lx_ptr, d_ptr));
    assert_eq!(ws_par.d, d_snap);

    // 4. Explicit `factorize_separator_parallel` (dense root separator) parity + 0 scratch reallocs
    let acopf_linalg::EtreeTaskNode::Branch { sep_start, sep_end, .. } = &sym.task_tree else { panic!("expected root Branch"); };
    assert!(*sep_end > *sep_start, "root separator must be non-empty");
    let mut ws_sep = SqdWorkspace::new(&sym);
    sym.pattern.scatter_unscaled_into(&mat.values, &mut ws_sep.ap_vals);
    ws_sep.l_x.copy_from_slice(&ws_ser.l_x); ws_sep.d.copy_from_slice(&ws_ser.d);
    ws_sep.l_cur.copy_from_slice(&sym.l_p[..n]);
    for i in 0..*sep_start { let mut c = sym.l_p[i]; while c < sym.l_p[i + 1] && (sym.l_i_u32[c] as usize) < *sep_start { c += 1; } ws_sep.l_cur[i] = c; }
    let mut sc = acopf_linalg::sqd_etree_tasks::SqdSepScratch::default();
    let (isep1, _, _) = factorize_separator_parallel(&sym, 0, *sep_start, *sep_end, &ws_sep.ap_vals, &mut ws_sep.l_x, &mut ws_sep.d, &mut ws_sep.l_cur, &mut sc, 1e-14, None, Some(nx_free)).unwrap();
    let sm_ptr = sc.s_mat.as_ptr();
    for i in 0..*sep_start { let mut c = sym.l_p[i]; while c < sym.l_p[i + 1] && (sym.l_i_u32[c] as usize) < *sep_start { c += 1; } ws_sep.l_cur[i] = c; }
    let (isep2, _, _) = factorize_separator_parallel(&sym, 0, *sep_start, *sep_end, &ws_sep.ap_vals, &mut ws_sep.l_x, &mut ws_sep.d, &mut ws_sep.l_cur, &mut sc, 1e-14, None, Some(nx_free)).unwrap();
    assert_eq!(isep1, isep2);
    assert_eq!(sc.s_mat.as_ptr(), sm_ptr, "SqdSepScratch must not reallocate on repeat calls");
    let mut x_sep = vec![0.0; n];
    SqdFactorView { sym: &sym, ws: &ws_sep }.solve_in_place(&rhs, &mut x_sep, &mut buf);
    assert!(norm_inf(&x_sep.iter().zip(&x_ser).map(|(a, b)| a - b).collect::<Vec<_>>()) < 1e-11);
    // 4b. Sparse-parallel separator parity against serial LDL^T (zero double-work on sub)
    for i in 0..*sep_start { let mut c = sym.l_p[i]; while c < sym.l_p[i + 1] && (sym.l_i_u32[c] as usize) < *sep_start { c += 1; } ws_sep.l_cur[i] = c; }
    ws_sep.l_cur[*sep_start..*sep_end].copy_from_slice(&sym.l_p[*sep_start..*sep_end]);
    let (isep_sp, _, _) = acopf_linalg::factorize_separator_sparse(&sym, 0, *sep_start, *sep_end, &ws_sep.ap_vals, &mut ws_sep.l_x, &mut ws_sep.d, &mut ws_sep.l_cur, &mut ws_sep.y, &mut ws_sep.pat, &mut ws_sep.flag, &mut ws_sep.flag_epoch, &mut sc, 1e-14, None, Some(nx_free)).unwrap();
    assert_eq!(isep_sp, isep1);
    SqdFactorView { sym: &sym, ws: &ws_sep }.solve_in_place(&rhs, &mut x_sep, &mut buf);
    assert!(norm_inf(&x_sep.iter().zip(&x_ser).map(|(a, b)| a - b).collect::<Vec<_>>()) < 1e-11);

    // 5. Serial vs EXPLICIT parallel_dispatch guided SQD parity (induced negative primal diagonal)
    let mut mat_indef = mat.clone();
    for j in 0..10 { let s = mat_indef.diag_slots()[j]; mat_indef.values[s] = -50.0; }
    sym.pattern.scatter_unscaled_into(&mat_indef.values, &mut ws_ser.ap_vals);
    sym.pattern.scatter_unscaled_into(&mat_indef.values, &mut ws_par.ap_vals);
    let (ig_ser, pg_ser) = factorize_dispatch(&sym, &mut ws_ser, 1e-14, Some((nx_free, 1e-3)), Some(nx_free), true).unwrap();
    let (ig_par, pg_par) = factorize_parallel_dispatch(&sym, &mut ws_par, 1e-14, Some((nx_free, 1e-3)), Some(nx_free)).unwrap();
    assert_eq!((ig_ser, pg_ser), (ig_par, pg_par));
    assert_eq!((ig_par.pos, ig_par.neg, ig_par.zero), (nx_free, n - nx_free, 0));
    assert!(pg_par >= 10);

    // 6. Zero-alloc SqdF32Workspace reuse & accuracy
    sym.pattern.scatter_unscaled_into(&mat.values, &mut ws_par.ap_vals);
    let mut f32_ws = SqdF32Workspace::default();
    let inh32 = f32_ws.factorize_in_place(&sym, &ws_par.ap_vals, Some(nx_free), 1e-6).unwrap();
    assert_eq!(inh32, inh_par);
    let p32 = f32_ws.l_x.as_ptr();
    let _ = f32_ws.factorize_in_place(&sym, &ws_par.ap_vals, Some(nx_free), 1e-6).unwrap();
    assert_eq!(f32_ws.l_x.as_ptr(), p32);
    let mut x32 = vec![0.0; n];
    SqdFactorF32View { sym: &sym, ws: &f32_ws }.solve_in_place(&rhs, &mut x32, &mut buf);
    assert!(norm_inf(&x32.iter().zip(&x_par).map(|(a, b)| a - b).collect::<Vec<_>>()) < 1e-4);
}
