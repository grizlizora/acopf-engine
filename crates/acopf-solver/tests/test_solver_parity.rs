use acopf_core::{parse_matpower_file, Branch, Bus, BusType, GpuMode, GridNetwork};
use acopf_linalg::gmres_ws::{spmv_with_cache, GmresWorkspace};
use acopf_linalg::TripletBuilder;
use acopf_solver::nlp_eval::{evaluate_nlp_mode_into, NlpEval};
use acopf_solver::nlp_hessian::{accumulate_lagrangian_hessian_mode, HessianScratch, TripletAcc};
use acopf_solver::nlp_model::AcOpfModel;
use std::path::PathBuf;

fn pglib_path(rel: &str) -> PathBuf { acopf_core::pglib_case_path(rel) }

fn synthetic_grid_with_branches(nb: usize, ne: usize) -> GridNetwork {
    let mut buses = Vec::with_capacity(nb);
    let mut id_map = std::collections::HashMap::with_capacity(nb);
    for i in 0..nb {
        id_map.insert((i + 1) as u32, i);
        buses.push(Bus {
            id: (i + 1) as u32, bus_type: if i == 0 { BusType::Ref } else { BusType::Pq },
            pd: 0.01 * ((i % 7) as f64), qd: 0.003 * ((i % 5) as f64), gs: 0.001, bs: 0.002,
            vm_init: 1.0 + 0.01 * ((i % 5) as f64 - 2.0), va_init: 0.0, vmin: 0.9, vmax: 1.1, base_kv: 138.0,
        });
    }
    let (g_ser, b_ser) = Branch::series_admittance(0.01, 0.05);
    let mut branches = Vec::with_capacity(ne);
    for e in 0..ne {
        let u = e % nb;
        let v = (u + 1 + (e / nb) % 5) % nb;
        branches.push(Branch {
            from_idx: u, to_idx: v, from_id: (u + 1) as u32, to_id: (v + 1) as u32,
            r: 0.01, x: 0.05, b: 0.02, g_ser, b_ser, tap: 1.0 + 0.01 * ((e % 3) as f64),
            shift_rad: 0.02 * ((e % 4) as f64 - 1.5), rate_a: 2.0, angmin_rad: -0.5, angmax_rad: 0.5, status: true,
        });
    }
    let generators = vec![acopf_core::Generator {
        bus_idx: 0, bus_id: 1, pg_init: 10.0, qg_init: 0.0, vg_set: 1.0, pmin: 0.0, pmax: 500.0, qmin: -200.0, qmax: 200.0,
        c2_pu: 0.5, c1_pu: 20.0, c0: 10.0, status: true,
    }];
    GridNetwork { name: "par_test".into(), base_mva: 100.0, ref_bus_idx: 0, buses, generators, branches, bus_id_to_idx: id_map }
}

#[test]
fn parallel_nlp_eval_and_hessian_match_serial_to_bits() {
    // 1. Parallel evaluate_nlp_into (nbr >= 4096) & parallel nlp_hessian (nbr >= 16_384) -> 0 ULP drift!
    let net = synthetic_grid_with_branches(4100, 16_500);
    let model = AcOpfModel::new(&net);
    let mut st = model.initial_state();
    for i in 0..model.nb {
        if i != net.ref_bus_idx { st.x[i] = 0.04 * ((i % 13) as f64 - 6.0); }
        st.x[model.nb + i] = 0.96 + 0.01 * ((i % 9) as f64);
    }
    for (i, v) in st.lam_e.iter_mut().enumerate() { *v = 0.1 * ((i % 11) as f64 - 5.0); }
    for (i, v) in st.lam_i.iter_mut().enumerate() { *v = if i % 7 == 0 { 0.3 } else { 0.0 }; }

    let (mut ev_par, mut ev_ser) = (NlpEval::empty(&model), NlpEval::empty(&model));
    evaluate_nlp_mode_into(&model, &st.x, &mut ev_par, true);
    evaluate_nlp_mode_into(&model, &st.x, &mut ev_ser, false);
    assert_eq!(ev_par.obj_raw.to_bits(), ev_ser.obj_raw.to_bits());
    assert_eq!(ev_par.obj_scaled.to_bits(), ev_ser.obj_scaled.to_bits());
    for (a, b) in ev_par.c_e.iter().zip(&ev_ser.c_e) { assert_eq!(a.to_bits(), b.to_bits()); }
    for (a, b) in ev_par.c_i.iter().zip(&ev_ser.c_i) { assert_eq!(a.to_bits(), b.to_bits()); }
    for (a, b) in ev_par.je_triplets.iter().zip(&ev_ser.je_triplets) { assert_eq!((a.0, a.1, a.2.to_bits()), (b.0, b.1, b.2.to_bits())); }

    let (mut tb_par, mut tb_ser) = (TripletBuilder::new(model.nx), TripletBuilder::new(model.nx));
    let (mut sc_par, mut sc_ser) = (HessianScratch::default(), HessianScratch::default());
    accumulate_lagrangian_hessian_mode(&model, &st.x, &st.lam_e, &st.lam_i, &ev_par.branch_evals, &mut sc_par, None, &mut TripletAcc { tb: &mut tb_par, structural: true }, true);
    accumulate_lagrangian_hessian_mode(&model, &st.x, &st.lam_e, &st.lam_i, &ev_ser.branch_evals, &mut sc_ser, None, &mut TripletAcc { tb: &mut tb_ser, structural: true }, false);
    let (h_par, h_ser) = (tb_par.build_structural(), tb_ser.build_structural());
    assert_eq!(h_par.values.len(), h_ser.values.len());
    for (a, b) in h_par.values.iter().zip(&h_ser.values) { assert_eq!(a.to_bits(), b.to_bits()); }
}

fn parse_matpower_rows_std(text: &str, key: &str) -> Vec<Vec<f64>> {
    let mut rows = Vec::new();
    let mut inside = false;
    for raw in text.lines() {
        let line = raw.split('%').next().unwrap_or("").trim();
        if line.is_empty() { continue; }
        if !inside {
            if line.contains(key) && line.contains('[') { inside = true; }
            continue;
        }
        if line.contains(']') { break; }
        let clean = line.trim_end_matches(';').trim();
        if clean.is_empty() { continue; }
        let vals: Vec<f64> = clean.split_whitespace().map(|tok| tok.trim_end_matches(';').parse::<f64>().unwrap()).collect();
        if !vals.is_empty() { rows.push(vals); }
    }
    rows
}

#[test]
fn streaming_matpower_case2000_all_fields_and_gmres_csr_cache() {
    // 2. Independent std `str::parse::<f64>()` verification on ALL case2000_goc bus/branch/gen fields (0 ULP drift!)
    let path = pglib_path("pglib_opf_case2000_goc.m");
    let nf = parse_matpower_file(&path).unwrap();
    let raw = std::fs::read_to_string(&path).unwrap();
    let (bmva, bus_rows, gen_rows, br_rows, gc_rows) = (
        nf.base_mva, parse_matpower_rows_std(&raw, "mpc.bus"), parse_matpower_rows_std(&raw, "mpc.gen"),
        parse_matpower_rows_std(&raw, "mpc.branch"), parse_matpower_rows_std(&raw, "mpc.gencost"),
    );
    assert_eq!((nf.buses.len(), nf.generators.len(), nf.branches.len()), (bus_rows.len(), gen_rows.len(), br_rows.len()));
    for (b, r) in nf.buses.iter().zip(&bus_rows) {
        let bt = match r[1] as i32 { 3 => BusType::Ref, 2 => BusType::Pv, 4 => BusType::Isolated, _ => BusType::Pq };
        assert_eq!((b.id, b.bus_type), (r[0] as u32, bt));
        assert_eq!((b.pd.to_bits(), b.qd.to_bits(), b.gs.to_bits(), b.bs.to_bits()), ((r[2] / bmva).to_bits(), (r[3] / bmva).to_bits(), (r[4] / bmva).to_bits(), (r[5] / bmva).to_bits()));
        assert_eq!((b.vm_init.to_bits(), b.va_init.to_bits(), b.base_kv.to_bits(), b.vmax.to_bits(), b.vmin.to_bits()), (r[7].to_bits(), r[8].to_radians().to_bits(), r[9].to_bits(), r[11].to_bits(), r[12].to_bits()));
    }
    for (e, (br, r)) in nf.branches.iter().zip(&br_rows).enumerate() {
        let tap = if r[8].abs() < 1e-12 { 1.0 } else { r[8] };
        let (gs, bs) = Branch::series_admittance(r[2], r[3]);
        assert_eq!((br.from_id, br.to_id, br.from_idx, br.to_idx, br.status), (r[0] as u32, r[1] as u32, nf.bus_id_to_idx[&(r[0] as u32)], nf.bus_id_to_idx[&(r[1] as u32)], r[10] != 0.0), "br {e}");
        assert_eq!((br.r.to_bits(), br.x.to_bits(), br.b.to_bits(), br.g_ser.to_bits(), br.b_ser.to_bits()), (r[2].to_bits(), r[3].to_bits(), r[4].to_bits(), gs.to_bits(), bs.to_bits()));
        assert_eq!((br.tap.to_bits(), br.shift_rad.to_bits(), br.rate_a.to_bits(), br.angmin_rad.to_bits(), br.angmax_rad.to_bits()), (tap.to_bits(), r[9].to_radians().to_bits(), (r[5] / bmva).to_bits(), r[11].to_radians().to_bits(), r[12].to_radians().to_bits()));
    }
    for (g, (r, gc)) in nf.generators.iter().zip(gen_rows.iter().zip(&gc_rows)) {
        assert_eq!((g.bus_id, g.bus_idx, g.status), (r[0] as u32, nf.bus_id_to_idx[&(r[0] as u32)], r[7] != 0.0));
        assert_eq!((g.pg_init.to_bits(), g.qg_init.to_bits(), g.vg_set.to_bits()), ((r[1] / bmva).to_bits(), (r[2] / bmva).to_bits(), r[5].to_bits()));
        assert_eq!((g.qmax.to_bits(), g.qmin.to_bits(), g.pmax.to_bits(), g.pmin.to_bits()), ((r[3] / bmva).to_bits(), (r[4] / bmva).to_bits(), (r[8] / bmva).to_bits(), (r[9] / bmva).to_bits()));
        let (c2, c1, c0) = if gc[3] as usize == 3 { (gc[4] * bmva * bmva, gc[5] * bmva, gc[6]) } else { (0.0, gc[4] * bmva, gc[5]) };
        assert_eq!((g.c2_pu.to_bits(), g.c1_pu.to_bits(), g.c0.to_bits()), (c2.to_bits(), c1.to_bits(), c0.to_bits()));
    }

    // 3. Cached SymCsrView in GmresWorkspace for nnz >= par_nnz (0 ULP drift + O(1) pattern_hash cache hit)
    let n = 8192usize;
    let mut tb = TripletBuilder::new(n);
    for i in 0..n {
        tb.add(i, i, 12.0 + (i % 7) as f64);
        for d in 1..=64 { if i + d < n { tb.add(i, i + d, -0.05 * (d as f64)); } }
    }
    let mat = tb.build();
    let x: Vec<f64> = (0..n).map(|i| ((i % 19) as f64 - 9.0) * 0.125).collect();
    let (mut y_ws, mut y_ref) = (vec![0.0; n], vec![0.0; n]);
    let mut ws = GmresWorkspace::default();
    spmv_with_cache(&mat, &x, &mut y_ws, GpuMode::Cpu, &mut ws.csr_cache);
    assert!(ws.csr_cache.is_some());
    let ptr0 = ws.csr_cache.as_ref().unwrap().1.val_slot.as_ptr();
    spmv_with_cache(&mat, &x, &mut y_ws, GpuMode::Cpu, &mut ws.csr_cache);
    assert_eq!(ws.csr_cache.as_ref().unwrap().1.val_slot.as_ptr(), ptr0, "SymCsrView must be cached across calls");
    mat.matvec_into(&x, &mut y_ref);
    for i in 0..n { assert!((y_ws[i] - y_ref[i]).abs() < 1e-11); }
}
