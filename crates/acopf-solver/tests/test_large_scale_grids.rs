use acopf_core::{branch_flows, parse_matpower_file, verify_solution, Branch, Bus, BusType, GridNetwork, SolveStatus, SolverConfig, VerificationConfig};
use acopf_linalg::{compute_nd_hierarchy_with_thresh, SqdFactor, TripletBuilder};
use acopf_solver::lanczos_snb::shift_invert_lanczos_snb_mapped;
use acopf_solver::p6_reflux_i128::{exact_midpoint_voltage, midpoint_branch_split};
use acopf_solver::p6_sheaf_part::{build_sheaf_partition, build_sheaf_partition_from_nd};
use acopf_solver::p6_sheaf_solver::run_p6_sheaf_relaxation;
use acopf_solver::p7_ep3_landau::{landau_cusp_root, Ep3LandauDetector};
use acopf_solver::p7_snb_keller::{citardauq_upper_pv_branch, keller_snb_tunnel_state, solve_min_load_shedding_acopf};
use acopf_solver::solve_acopf;
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

#[test]
fn p6_midpoint_split_exact_physics_and_lts_mismatch_reduction() {
    // C1: Tap + phase-shifter + charging midpoint split matches unsplit branch_flows & losses to < 1e-12
    let (r, x, b) = (0.03, 0.12, 0.06);
    let (g_ser, b_ser) = Branch::series_admittance(r, x);
    let br = Branch { from_idx: 0, to_idx: 1, from_id: 1, to_id: 2, r, x, b, g_ser, b_ser, tap: 1.05, shift_rad: 9.0_f64.to_radians(), rate_a: 5.0, angmin_rad: -0.5, angmax_rad: 0.5, status: true };
    let (vm_u, va_u, vm_v, va_v) = (1.04, 0.12, 0.97, -0.09);
    let orig = branch_flows(&br, vm_u, vm_v, va_u, va_v);
    let (vm_m, va_m) = exact_midpoint_voltage(&br, vm_u, va_u, vm_v, va_v);
    let sp = midpoint_branch_split(&br, vm_u, va_u, vm_m, va_m, vm_v, va_v);
    assert!((sp.p_f_u - orig.p_f).abs() < 1e-12 && (sp.q_f_u - orig.q_f).abs() < 1e-12 && (sp.p_t_v - orig.p_t).abs() < 1e-12 && (sp.q_t_v - orig.q_t).abs() < 1e-12);
    assert!(sp.mism_p.abs() < 1e-12 && sp.mism_q.abs() < 1e-12 && (sp.loss_p - (orig.p_f + orig.p_t)).abs() < 1e-12);
    let i2_loss_q = orig.q_f + orig.q_t + 0.5 * b * ((vm_u / br.tap).powi(2) + vm_v * vm_v);
    assert!((sp.loss_q - i2_loss_q).abs() < 1e-12);

    // C2: Dormant for N <= 3000; active reuses NdHierarchy, strictly reduces seam mismatch, drift == 0
    let c118 = parse_matpower_file(pglib_path("pglib_opf_case118_ieee.m")).unwrap();
    let dormant = build_sheaf_partition(&c118, 42, false);
    assert!(!dormant.activated && dormant.n_domains == 1 && dormant.seams.is_empty());

    let nb = c118.buses.len();
    let mut tb = TripletBuilder::new(nb);
    for i in 0..nb { tb.add_structural(i, i, 1.0); }
    for br in &c118.branches { if br.status { tb.add_structural(br.from_idx, br.to_idx, 1.0); } }
    let nd = compute_nd_hierarchy_with_thresh(&tb.build_structural(), true);
    let part = build_sheaf_partition_from_nd(&c118, &nd, 42, true);
    assert!(part.activated && part.n_domains >= 2 && part.seams.iter().all(|s| (0.15..=0.55).contains(&s.gamma_e)));
    let vm0: Vec<f64> = (0..nb).map(|i| (0.96 + 0.02 * ((i % 5) as f64)).clamp(c118.buses[i].vmin, c118.buses[i].vmax)).collect();
    let va0: Vec<f64> = (0..nb).map(|i| if i == c118.ref_bus_idx { 0.0 } else { 0.12 * ((i as f64) * 0.37).sin() }).collect();
    let (r1, r2) = (run_p6_sheaf_relaxation(&c118, &vm0, &va0, 6, 42, true), run_p6_sheaf_relaxation(&c118, &vm0, &va0, 6, 42, true));
    assert_eq!((r1.reflux_drift_i128, &r1.vm, &r1.va), (0, &r2.vm, &r2.va));
    assert!(r1.initial_seam_mismatch > 1e-4 && r1.max_seam_mismatch < r1.initial_seam_mismatch * 0.25);
}

#[test]
fn p7_ep3_landau_lanczos_citardauq_and_live_snb_escalation() {
    let mut det = Ep3LandauDetector::default();
    for (k, a) in [(1.0, 0.9), (0.1, 0.95), (0.01, 0.99), (1e-3, 1.0)] { assert!(!det.observe(k, a, 0.0).triggered); }
    let sig = det.observe(0.5, 0.01, 10.0);
    assert!(sig.triggered && sig.h_k.abs() >= 1.0);
    let q = landau_cusp_root(1.5);
    assert!((q * q * q - q - (2.0 / (3.0 * 3.0f64.sqrt())) * 1.5).abs() < 1e-12);

    // C3: Exact kkt_to_bus mapping (NOT idx % nb!) recovers true bus 7 even with shifted KKT index
    let (n_kkt, nb) = (45usize, 14usize);
    let mut tb = TripletBuilder::new(n_kkt);
    tb.add(19, 19, 1e-4);
    for i in 0..n_kkt { if i != 19 { tb.add(i, i, 2.0 + (i as f64) * 0.1); } }
    let fac = SqdFactor::factorize(&tb.build(), 1e-14).unwrap();
    let mut map = vec![None; n_kkt];
    map[19] = Some(7); // 19 % 14 == 5 != 7!
    for i in 0..n_kkt { if i != 19 { map[i] = Some(i % nb); } }
    let eig = shift_invert_lanczos_snb_mapped(&fac, nb, Some(&map), 10, 7);
    assert!((eig.lambda_min - 1e-4).abs() < 1e-6 && eig.is_local_snb && eig.n_eff < 2.0);
    let max_bus = eig.bus_energy.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(max_bus, 7, "Lanczos must localize on mapped bus 7, not idx % nb = 5");

    // Cancellation-free Citardauq quartic PV tunneling
    let pv = citardauq_upper_pv_branch(0.8, 0.2, 0.02, 0.10, 1.05);
    assert!(pv.feasible && pv.v_upper > pv.v_lower && pv.v_upper > 0.9);
    let u = pv.v_upper * pv.v_upper;
    let res = u * u + (2.0 * (0.02 * 0.8 + 0.10 * 0.2) - 1.05 * 1.05) * u + (0.02 * 0.02 + 0.10 * 0.10) * (0.8 * 0.8 + 0.2 * 0.2);
    assert!(res.abs() < 1e-13);

    // Live solve_acopf escalation on 4x overloaded case14 (systemic collapse -> InfeasibleStall + honest load shed)
    let mut c14 = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let (mut vm, mut va) = (vec![0.75; c14.buses.len()], vec![0.0; c14.buses.len()]);
    assert!(keller_snb_tunnel_state(&c14, &mut vm, &mut va, &eig, 0.05) >= 1);
    for b in &mut c14.buses { b.pd *= 4.0; b.qd *= 4.0; }
    let live = solve_acopf(&c14, &SolverConfig::default()).unwrap();
    assert_eq!(live.metrics.status, SolveStatus::InfeasibleStall);
    assert!(live.metrics.p7_snb_activations >= 1 && live.metrics.p7_load_shed_fraction > 0.05);
    let shed = solve_min_load_shedding_acopf(&c14, &SolverConfig::default(), 6).unwrap();
    let mut c14_s = c14.clone();
    for b in &mut c14_s.buses { if b.pd > 0.0 { b.pd *= shed.alpha_feasible; } b.qd *= shed.alpha_feasible; }
    assert!(verify_solution(&c14_s, &shed.solution, VerificationConfig::default()).feasible);
}

fn run_tier3_case(name: &str, ref_cost: f64, max_s: f64, require_optimal: bool) {
    let vcfg = VerificationConfig { tol_power: 1e-8, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 };
    let net = parse_matpower_file(pglib_path(name)).unwrap();
    let sol = solve_acopf(&net, &SolverConfig::default()).expect(name);
    let rep = verify_solution(&net, &sol, vcfg);
    let gap_pct = 100.0 * (rep.total_cost - ref_cost).abs() / ref_cost;
    eprintln!("[tier3] {name:28} wall={:.1}ms ipm={} nnz_L={} drift={} pq={:.2e} cost={:.1} gap={:.3}% feas={}",
        sol.metrics.wall_time_ms, sol.metrics.iterations_ipm, sol.metrics.nnz_l, sol.metrics.p6_reflux_drift_i128,
        rep.max_p_mismatch.max(rep.max_q_mismatch), rep.total_cost, gap_pct, rep.feasible);
    assert!(rep.feasible, "{name} GS-1 failed: {:?}", rep.failure_reasons);
    let ok_st = if require_optimal { sol.metrics.status == SolveStatus::Optimal } else { matches!(sol.metrics.status, SolveStatus::Optimal | SolveStatus::MaxIterations) };
    assert!(ok_st && sol.metrics.p7_snb_activations == 0 && sol.metrics.p6_reflux_drift_i128 == 0, "{name} status={:?} p7={} drift={}", sol.metrics.status, sol.metrics.p7_snb_activations, sol.metrics.p6_reflux_drift_i128);
    assert!(gap_pct <= 0.15 && sol.metrics.wall_time_ms <= max_s * 1000.0, "{name} gap={gap_pct:.3}% wall={:.1}ms", sol.metrics.wall_time_ms);
}

#[test] #[ignore = "Tier-3 parallel: case10000_goc"]
fn release_tier3_10k() { run_tier3_case("pglib_opf_case10000_goc.m", 1_354_000.0, 6.0, true); }
#[test] #[ignore = "Tier-3 parallel: case30000_goc"]
fn release_tier3_30k() { run_tier3_case("pglib_opf_case30000_goc.m", 1_142_300.0, 45.0, true); }
#[test] #[ignore = "Tier-3 parallel: 1M T&D"]
fn release_tier3_1m_td() {
    let vcfg = VerificationConfig { tol_power: 1e-8, tol_bounds: 1e-6, tol_thermal: 1e-6, tol_angle: 1e-6 };
    let backbone = parse_matpower_file(pglib_path("pglib_opf_case2000_goc.m")).unwrap();
    let td_1m = make_1m_td(&backbone, 1_000_000, 42);
    let sol_1m = solve_acopf(&td_1m, &SolverConfig::default()).expect("1M T&D solve");
    let rep_1m = verify_solution(&td_1m, &sol_1m, vcfg);
    eprintln!("[td-1m] buses={} comp={} wall={:.1}ms pq={:.2e} feas={}",
        td_1m.buses.len(), sol_1m.metrics.td_compressed_buses, sol_1m.metrics.wall_time_ms,
        rep_1m.max_p_mismatch.max(rep_1m.max_q_mismatch), rep_1m.feasible);
    assert!(rep_1m.feasible && sol_1m.metrics.td_compressed_buses >= 900_000);
    assert_eq!((sol_1m.metrics.status, sol_1m.metrics.p7_snb_activations), (SolveStatus::Optimal, 0));
    assert!(sol_1m.metrics.wall_time_ms <= 2600.0, "1M T&D took {:.1}ms > 2600ms", sol_1m.metrics.wall_time_ms);
}

fn make_1m_td(backbone: &GridNetwork, target: usize, seed: u64) -> GridNetwork {
    let (mut net, need) = (backbone.clone(), target.saturating_sub(backbone.buses.len()));
    let attach: Vec<usize> = (0..backbone.buses.len()).filter(|&i| i != backbone.ref_bus_idx).collect();
    net.buses.reserve(need); net.branches.reserve(need); net.bus_id_to_idx.reserve(need);
    let (mut next_id, mut rng, mut added) = (net.buses.iter().map(|b| b.id).max().unwrap_or(0) + 1, seed.wrapping_add(0x9e37_79b9_7f4a_7c15), 0usize);
    for f in 0..((need + 9) / 10) {
        let mut parent = attach[f % attach.len()];
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u01 = ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let (x, r) = (0.002 + 0.002 * u01, (0.002 + 0.002 * u01) * (0.8 + 1.7 * u01));
        let (g_ser, b_ser) = Branch::series_admittance(r, x);
        for d in 0..10 {
            if added >= need { break; }
            let (idx, id) = (net.buses.len(), next_id); next_id += 1; net.bus_id_to_idx.insert(id, idx);
            let pm = 1.5e-6 / ((d + 1) as f64);
            net.buses.push(Bus { id, bus_type: BusType::Pq, pd: if added % 100 == 0 { -0.6 * pm } else { pm }, qd: 0.25 * pm, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, vmin: 0.90, vmax: 1.10, base_kv: 12.66 });
            net.branches.push(Branch { from_idx: parent, to_idx: idx, from_id: net.buses[parent].id, to_id: id, r, x, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.5, angmin_rad: -0.52, angmax_rad: 0.52, status: true });
            parent = idx; added += 1;
        }
    }
    net
}
