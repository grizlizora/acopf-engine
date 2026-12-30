use acopf_linalg::{
    factorize_dispatch, factorize_parallel_dispatch, norm_inf, EtreeTaskNode, PrecondSolve,
    SepMode, SqdFactorView, SqdSymbolic, SqdWorkspace, TripletBuilder,
};

fn build_large_sqd_grid(gx: usize, gy: usize) -> (acopf_linalg::SymCscMatrix, usize) {
    let nb = gx * gy;
    let nx_free = nb;
    let n = 2 * nb;
    let mut tb = TripletBuilder::new(n);
    for y in 0..gy {
        for x in 0..gx {
            let u = y * gx + x;
            let mut deg = 0.0;
            for (dx, dy) in [(1usize, 0usize), (0, 1)] {
                if x + dx < gx && y + dy < gy {
                    let v = (y + dy) * gx + (x + dx);
                    let w = 0.35 + 0.05 * (((u + v) % 7) as f64);
                    tb.add(u, v, -w);
                    tb.add(u, nb + v, 0.4 * w);
                    tb.add(v, nb + u, -0.3 * w);
                    deg += w;
                }
            }
            // Primal block (with a few negative diagonals to stress guided SQD too)
            tb.add(u, u, 4.0 + 2.0 * deg + 0.01 * ((u % 13) as f64));
            // Primal-dual coupling + dual block
            tb.add(u, nb + u, 1.5 + 0.1 * ((u % 5) as f64));
            tb.add(nb + u, nb + u, -1e-2 - 1e-3 * ((u % 11) as f64));
        }
    }
    (tb.build(), nx_free)
}

fn has_sep_mode(node: &EtreeTaskNode, want: SepMode) -> bool {
    match node {
        EtreeTaskNode::Leaf { .. } => false,
        EtreeTaskNode::Branch { left, right, sep_mode, .. } => {
            *sep_mode == want || has_sep_mode(left, want) || has_sep_mode(right, want)
        }
    }
}

fn max_branch_depth(node: &EtreeTaskNode) -> usize {
    match node {
        EtreeTaskNode::Leaf { .. } => 0,
        EtreeTaskNode::Branch { left, right, .. } => 1 + max_branch_depth(left).max(max_branch_depth(right)),
    }
}

#[test]
fn phase23_parallel_vs_serial_sqd_sparse_sep_and_recursive_fwd_parity() {
    let (mat, nx_free) = build_large_sqd_grid(56, 56);
    let n = mat.n;
    let sym = SqdSymbolic::analyze(&mat);
    assert!(sym.nnz_l() >= 150_000, "need nnz_l >= 150k to trigger tree-par solve, got {}", sym.nnz_l());
    assert!(max_branch_depth(&sym.task_tree) >= 2, "need multi-level branch tree");
    assert!(has_sep_mode(&sym.task_tree, SepMode::SparseParallel), "expected SparseParallel separator mode in task tree");

    let mut ws_ser = SqdWorkspace::new(&sym);
    let mut ws_par = SqdWorkspace::new(&sym);
    sym.pattern.scatter_unscaled_into(&mat.values, &mut ws_ser.ap_vals);
    sym.pattern.scatter_unscaled_into(&mat.values, &mut ws_par.ap_vals);

    let (inh_ser, pert_ser) = factorize_dispatch(&sym, &mut ws_ser, 1e-14, None, Some(nx_free), true).unwrap();
    let (inh_par, pert_par) = factorize_parallel_dispatch(&sym, &mut ws_par, 1e-14, None, Some(nx_free)).unwrap();

    assert_eq!((inh_ser, pert_ser), (inh_par, pert_par), "inertia mismatch ser={inh_ser:?} par={inh_par:?}");
    let d_rel = ws_ser.d.iter().zip(&ws_par.d).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f64, f64::max);
    let lx_rel = ws_ser.l_x.iter().zip(&ws_par.l_x).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f64, f64::max);
    assert!(d_rel < 1e-11, "d rel mismatch: {d_rel:.3e}");
    assert!(lx_rel < 1e-11, "l_x rel mismatch: {lx_rel:.3e}");
    assert!((ws_ser.bounds.d_min - ws_par.bounds.d_min).abs() <= 1e-11 * ws_ser.bounds.d_min.max(1.0));
    assert!((ws_ser.bounds.d_max - ws_par.bounds.d_max).abs() <= 1e-11 * ws_ser.bounds.d_max.max(1.0));
    assert!((ws_ser.bounds.l_max - ws_par.bounds.l_max).abs() <= 1e-11 * ws_ser.bounds.l_max.max(1.0));

    let rhs: Vec<f64> = (0..n).map(|i| ((i * 73 + 19) % 101) as f64 * 0.03 - 1.5).collect();
    let (mut x_par, mut x_ser, mut buf) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    SqdFactorView { sym: &sym, ws: &ws_par }.solve_in_place(&rhs, &mut x_par, &mut buf);
    // Compute exact serial solve via explicit `solve_serial` reference (P^T A P = L D L^T):
    for (new_i, &old_i) in sym.perm.iter().enumerate() { buf[new_i] = rhs[old_i]; }
    for j in 0..n {
        let xj = buf[j];
        for p in sym.l_p[j]..sym.l_p[j + 1] { buf[sym.l_i_u32[p] as usize] -= ws_ser.l_x[p] * xj; }
    }
    for j in 0..n { buf[j] /= ws_ser.d[j]; }
    for j in (0..n).rev() {
        let mut s = buf[j];
        for p in sym.l_p[j]..sym.l_p[j + 1] { s -= ws_ser.l_x[p] * buf[sym.l_i_u32[p] as usize]; }
        buf[j] = s;
    }
    for (new_i, &old_i) in sym.perm.iter().enumerate() { x_ser[old_i] = buf[new_i]; }

    let x_diff = norm_inf(&x_par.iter().zip(&x_ser).map(|(a, b)| a - b).collect::<Vec<_>>());
    let ax_par = mat.matvec(&x_par);
    let res_par = norm_inf(&ax_par.iter().zip(&rhs).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm_inf(&rhs);
    assert!(x_diff < 1e-11, "tree-par solve vs serial solve mismatch: {x_diff:.3e}");
    assert!(res_par < 1e-11, "residual too large: {res_par:.3e}");
}

#[test]
fn phase23_sparse_sep_amalgamated_branched_and_repeated_ws_parity() {
    let (zones, z_sz) = (8usize, 400usize);
    let (nb, nx_free, n) = (zones * z_sz, zones * z_sz, 2 * zones * z_sz);
    let mut tb = TripletBuilder::new(n);
    for z in 0..zones {
        let off = z * z_sz;
        for i in 0..z_sz {
            let u = off + i;
            let mut deg = 0.0;
            for &step in &[1usize, 20usize] {
                if i + step < z_sz && (step != 1 || (i + 1) % 20 != 0) {
                    let v = off + i + step;
                    let w = 0.5 + 0.07 * (((u + v) % 9) as f64);
                    tb.add(u, v, -w); tb.add(u, nb + v, 0.3 * w); tb.add(v, nb + u, -0.25 * w);
                    deg += w;
                }
            }
            if z + 1 < zones && i % 13 == 0 {
                let v = (z + 1) * z_sz + ((i * 7) % z_sz);
                let w = if (z + i) % 2 == 0 { 0.0 } else { 0.4 };
                tb.add_structural(u, v, -w); tb.add_structural(u, nb + v, 0.5 * w); tb.add_structural(v, nb + u, -0.5 * w);
                deg += w;
            }
            tb.add_structural(u, u, 3.0 + 2.0 * deg);
            tb.add_structural(u, nb + u, 1.2 + 0.05 * ((u % 7) as f64));
            tb.add_structural(nb + u, nb + u, 0.0);
        }
    }
    let mat = tb.build_structural();
    let sym = SqdSymbolic::analyze(&mat);
    assert!(has_sep_mode(&sym.task_tree, SepMode::SparseParallel), "expected SparseParallel");
    let (mut ws_ser, mut ws_par) = (SqdWorkspace::new(&sym), SqdWorkspace::new(&sym));
    for round in 0..2 {
        let mut m2 = mat.clone();
        let sc = 1.0 + 0.37 * (round as f64);
        for v in &mut m2.values { *v *= sc; }
        sym.pattern.scatter_unscaled_into(&m2.values, &mut ws_ser.ap_vals);
        sym.pattern.scatter_unscaled_into(&m2.values, &mut ws_par.ap_vals);
        let (is, ps) = factorize_dispatch(&sym, &mut ws_ser, 1e-14, None, Some(nx_free), true).unwrap();
        let (ip, pp) = factorize_parallel_dispatch(&sym, &mut ws_par, 1e-14, None, Some(nx_free)).unwrap();
        assert_eq!((is, ps), (ip, pp), "round {round} inertia mismatch");
        let d_rel = ws_ser.d.iter().zip(&ws_par.d).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f64, f64::max);
        let lx_rel = ws_ser.l_x.iter().zip(&ws_par.l_x).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f64, f64::max);
        assert!(d_rel < 1e-11 && lx_rel < 1e-11, "round {round}: d_rel={d_rel:.3e} lx_rel={lx_rel:.3e}");
        let (igs, pgs) = factorize_dispatch(&sym, &mut ws_ser, 1e-14, Some((nx_free, 1e-3)), Some(nx_free), true).unwrap();
        let (igp, pgp) = factorize_parallel_dispatch(&sym, &mut ws_par, 1e-14, Some((nx_free, 1e-3)), Some(nx_free)).unwrap();
        assert_eq!((igs, pgs), (igp, pgp), "round {round} guided inertia mismatch");
    }
}
