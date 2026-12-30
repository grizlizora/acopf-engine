use acopf_core::parser_matpower_sections::fast_parse_f64;
use acopf_core::{parse_matpower_file, parse_matpower_str};
use acopf_linalg::{ruiz_equilibrate_pow2, scale_sym_csc_pow2_into, SymCsrView, TripletBuilder};
use acopf_solver::ipm_handoff::IpmSession;
use acopf_solver::ipm_utils::{average_mu, fraction_to_boundary, kkt_residuals_into};
use acopf_solver::kkt_assembly::{factorize_sqd_kkt, KktSession};
use acopf_solver::kkt_condense::build_condensed_kkt_triplets_from_map;
use acopf_solver::kkt_scatter::{scatter_condensed_kkt_into, update_condense_map_in_place};
use acopf_solver::mehrotra::compute_mehrotra_step_into;
use acopf_solver::nlp_eval::{evaluate_nlp, evaluate_nlp_into};
use acopf_solver::nlp_model::AcOpfModel;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;

struct CountingAlloc;
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| if c.get() { ALLOC_COUNT.with(|n| n.set(n.get() + 1)); });
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) { System.dealloc(ptr, layout); }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn direct_kkt_scatter_matches_triplet_builder_bit_exact() {
    for name in ["pglib_opf_case118_ieee.m", "pglib_opf_case300_ieee.m"] {
        let net = parse_matpower_file(pglib_path(name)).unwrap();
        let model = AcOpfModel::new(&net);
        let mut st = model.initial_state();
        for (i, v) in st.lam_e.iter_mut().enumerate() { *v = 0.05 * ((i % 7) as f64 - 3.0); }
        for (i, v) in st.lam_i.iter_mut().enumerate() { *v = if i % 5 == 0 { 0.25 } else { 0.0 }; }
        let ev = evaluate_nlp(&model, &st.x);
        let mut sess = KktSession::default();
        let _ = update_condense_map_in_place(&model, &st, &ev, &mut sess.cond_map, &mut sess.ineq_condensed, &mut sess.exp_ineqs);
        let tb0 = build_condensed_kkt_triplets_from_map(&model, &st, &ev, &sess.cond_map, &sess.ineq_condensed, &mut sess.hess_scratch);
        let (mut csc_scat, slots) = tb0.build_structural_with_map();

        // Perturb state with same pattern and compare direct scatter vs fresh TripletBuilder bit-for-bit
        for (i, x) in st.x.iter_mut().enumerate() { if !model.is_fixed[i] { *x += 1e-4 * ((i % 3) as f64 - 1.0); } }
        let ev2 = evaluate_nlp(&model, &st.x);
        let pat2 = update_condense_map_in_place(&model, &st, &ev2, &mut sess.cond_map, &mut sess.ineq_condensed, &mut sess.exp_ineqs);
        assert!(!pat2);
        assert!(scatter_condensed_kkt_into(&model, &st, &ev2, &sess.cond_map, &sess.ineq_condensed, &mut sess.hess_scratch, &mut csc_scat, &slots));
        let tb_ref = build_condensed_kkt_triplets_from_map(&model, &st, &ev2, &sess.cond_map, &sess.ineq_condensed, &mut sess.hess_scratch);
        let (csc_ref, _) = tb_ref.build_structural_with_map();
        assert_eq!(csc_scat.values.len(), csc_ref.values.len());
        for (a, b) in csc_scat.values.iter().zip(&csc_ref.values) {
            assert_eq!(a.to_bits(), b.to_bits(), "{name} scatter != triplet builder: {a} vs {b}");
        }
    }
}

#[test]
fn hot_ipm_iteration_performs_zero_heap_allocations() {
    let net = parse_matpower_file(pglib_path("pglib_opf_case118_ieee.m")).unwrap();
    let model = AcOpfModel::new(&net);
    let mut st = model.initial_state();
    let mut sess = IpmSession::new(&model, 1e-8, 1e-6);
    evaluate_nlp_into(&model, &st.x, &mut sess.ev);
    for k in 0..model.mi { st.s_i[k] = (-sess.ev.c_i[k]).max(0.25); }
    let mu = average_mu(&model, &st).clamp(1e-7, 0.1);
    let (feas, dual, comp) = kkt_residuals_into(&model, &st, &sess.ev, &mut sess.scratch.r_x);
    // Warm-up iteration 0 (builds symbolic, workspaces, slots, scaling)
    let mut fk0 = factorize_sqd_kkt(&model, &st, &sess.ev, mu, feas.max(dual).max(comp), 1.0, 0.0, &mut sess.reg, &mut sess.kkt).unwrap();
    let _ = compute_mehrotra_step_into(&model, &st, &sess.ev, &mut fk0, &mut sess.kkt, &mut sess.scratch, 0.995, 1e-8, 0.0).unwrap();

    // Hot iteration: measure allocations across evaluate_nlp_into + kkt_residuals_into + factorize + mehrotra + ftb
    ALLOC_COUNT.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    evaluate_nlp_into(&model, &st.x, &mut sess.ev);
    let (f1, d1, c1) = kkt_residuals_into(&model, &st, &sess.ev, &mut sess.scratch.r_x);
    let mut fk1 = factorize_sqd_kkt(&model, &st, &sess.ev, mu, f1.max(d1).max(c1), 1.0, 0.0, &mut sess.reg, &mut sess.kkt).unwrap();
    let (use_mcc, _) = compute_mehrotra_step_into(&model, &st, &sess.ev, &mut fk1, &mut sess.kkt, &mut sess.scratch, 0.995, 1e-8, 0.0).unwrap();
    let step = if use_mcc { &sess.scratch.mcc } else { &sess.scratch.cor };
    let _ = fraction_to_boundary(&model, &st, &step.dx, &step.ds_i, &step.dz_l, &step.dz_u, &step.dlam_i, 0.995);
    COUNTING.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.with(|n| n.get());
    assert_eq!(allocs, 0, "Hot IPM iteration allocated {allocs} times (expected 0)");
    assert!(sess.kkt.scatter_hits >= 1);
}

#[test]
fn streaming_matpower_parser_and_parallel_scaling_are_bit_exact() {
    for tok in ["0", "-0.0", "100", "-123.456789", "0.000012345", "1.23456789012345", "1.5e-7", "-3.25E+4", "999999999999999"] {
        let a = fast_parse_f64(tok).unwrap();
        let b: f64 = tok.parse().unwrap();
        assert_eq!(a.to_bits(), b.to_bits(), "fast_parse_f64 mismatch on `{tok}`: {a} vs {b}");
    }
    for name in ["pglib_opf_case14_ieee.m", "pglib_opf_case118_ieee.m"] {
        let path = pglib_path(name);
        let n_file = parse_matpower_file(&path).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        let n_str = parse_matpower_str(&raw).unwrap();
        assert_eq!(n_file.buses.len(), n_str.buses.len());
        assert_eq!(n_file.branches.len(), n_str.branches.len());
        assert_eq!(n_file.generators.len(), n_str.generators.len());
        for (a, b) in n_file.buses.iter().zip(&n_str.buses) {
            assert_eq!((a.pd.to_bits(), a.qd.to_bits(), a.vmin.to_bits()), (b.pd.to_bits(), b.qd.to_bits(), b.vmin.to_bits()));
        }
        for (a, b) in n_file.branches.iter().zip(&n_str.branches) {
            assert_eq!((a.r.to_bits(), a.x.to_bits(), a.tap.to_bits(), a.shift_rad.to_bits()), (b.r.to_bits(), b.x.to_bits(), b.tap.to_bits(), b.shift_rad.to_bits()));
        }
    }
    // Verify parallel scale_sym_csc_pow2_into (>= 262_144 nnz) & SymCsrView bit-exact vs serial
    let n = 4096usize;
    let mut tb = TripletBuilder::new(n);
    for i in 0..n {
        tb.add(i, i, 10.0 + (i % 13) as f64);
        for d in 1..=64 { if i + d < n { tb.add(i, i + d, -0.1 * (d as f64)); } }
    }
    let a = tb.build();
    assert!(a.nnz() >= 262_144);
    let sc = ruiz_equilibrate_pow2(&a, 4);
    let mut dst_par = vec![0.0; a.nnz()];
    scale_sym_csc_pow2_into(&a, &sc, &mut dst_par);
    for j in 0..a.n {
        let ej = sc.exponents[j];
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let ref_v = acopf_linalg::pow2_scale(a.values[p], sc.exponents[a.row_idx[p]] + ej);
            assert_eq!(dst_par[p].to_bits(), ref_v.to_bits());
        }
    }
    let csr = SymCsrView::from_sym_csc(&a);
    let x: Vec<f64> = (0..n).map(|i| ((i % 17) as f64 - 8.0) * 0.125).collect();
    let (mut y_csr, mut y_csc) = (vec![0.0; n], vec![0.0; n]);
    csr.matvec_par_into(&a.values, &x, &mut y_csr);
    a.matvec_into(&x, &mut y_csc);
    for i in 0..n { assert!((y_csr[i] - y_csc[i]).abs() < 1e-12); }
}
