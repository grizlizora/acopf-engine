use acopf_core::{
    count_radial_buses_fast, parse_matpower_file, parse_psse_raw_file, verify_solution, Branch,
    Bus, BusType, Generator, GpuMode, GridNetwork, SolverConfig, StorageUnit, VerificationConfig,
};
use acopf_solver::{solve_acopf, solve_acopf_series_with_storage};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

fn ext_root() -> PathBuf {
    if let Some(p) = std::env::var_os("PGLIB_DIR").map(PathBuf::from) {
        if let Some(par) = p.parent() { if par.join("PowerModels.jl").is_dir() { return par.to_path_buf(); } }
    }
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
    if data.join("pglib-opf").is_dir() && data.join("PowerModels.jl").is_dir() { return data; }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../дослідження_AC-OPF/код_github")
}

fn resolve_pglib_dir() -> Option<PathBuf> { acopf_core::resolve_pglib_dir() }

fn parse_baseline(path: &Path) -> HashMap<String, f64> {
    let mut map = HashMap::new();
    let Ok(txt) = fs::read_to_string(path) else { return map; };
    for line in txt.lines().map(str::trim).filter(|l| l.starts_with('|')) {
        let cols: Vec<&str> = line.split('|').map(str::trim).filter(|c| !c.is_empty()).collect();
        if cols.len() >= 5 && cols[0].starts_with("pglib_opf_") {
            if let Ok(c) = cols[4].parse::<f64>() { if c.is_finite() { map.insert(cols[0].to_string(), c); } }
        }
    }
    map
}

fn load_pandapower_case33bw(path: &Path) -> Result<GridNetwork, String> {
    let root: serde_json::Value = serde_json::from_str(&fs::read_to_string(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let obj = &root["_object"];
    let sn = obj["sn_mva"].as_f64().unwrap_or(10.0);
    let parse_tbl = |k: &str| -> (HashMap<String, usize>, Vec<Vec<serde_json::Value>>) {
        let tbl: serde_json::Value = serde_json::from_str(obj[k]["_object"].as_str().unwrap_or("{}")).unwrap_or_default();
        let cols: HashMap<String, usize> = tbl["columns"].as_array().into_iter().flatten().enumerate().map(|(i, v)| (v.as_str().unwrap_or("").to_string(), i)).collect();
        let rows: Vec<Vec<serde_json::Value>> = tbl["data"].as_array().into_iter().flatten().map(|r| r.as_array().cloned().unwrap_or_default()).collect();
        (cols, rows)
    };
    let (bc, brows) = parse_tbl("bus");
    let (mut buses, mut map, mut vn_kv) = (Vec::new(), HashMap::new(), 12.66);
    for (i, r) in brows.iter().enumerate() {
        vn_kv = r[bc["vn_kv"]].as_f64().unwrap_or(12.66);
        let vmin = r.get(bc["min_vm_pu"]).and_then(|v| v.as_f64()).unwrap_or(0.90);
        let vmax = r.get(bc["max_vm_pu"]).and_then(|v| v.as_f64()).unwrap_or(1.10);
        buses.push(Bus { id: (i + 1) as u32, bus_type: if i == 0 { BusType::Ref } else { BusType::Pq }, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: 1.0, va_init: 0.0, base_kv: vn_kv, vmax, vmin });
        map.insert((i + 1) as u32, i);
    }
    let (lc, lrows) = parse_tbl("load");
    for r in &lrows {
        if r.get(lc["in_service"]).and_then(|v| v.as_bool()).unwrap_or(true) {
            let b = r[lc["bus"]].as_u64().unwrap_or(0) as usize;
            let sc = r.get(lc["scaling"]).and_then(|v| v.as_f64()).unwrap_or(1.0);
            buses[b].pd += r[lc["p_mw"]].as_f64().unwrap_or(0.0) * sc / sn;
            buses[b].qd += r[lc["q_mvar"]].as_f64().unwrap_or(0.0) * sc / sn;
        }
    }
    let (z_base, (ec, erows), mut branches) = (vn_kv * vn_kv / sn, parse_tbl("line"), Vec::new());
    for r in &erows {
        let in_svc = r.get(ec["in_service"]).and_then(|v| v.as_bool()).unwrap_or(true);
        let (u, v, len) = (r[ec["from_bus"]].as_u64().unwrap_or(0) as usize, r[ec["to_bus"]].as_u64().unwrap_or(0) as usize, r[ec["length_km"]].as_f64().unwrap_or(1.0));
        let (rr, xx) = (r[ec["r_ohm_per_km"]].as_f64().unwrap_or(0.1) * len / z_base, r[ec["x_ohm_per_km"]].as_f64().unwrap_or(0.1) * len / z_base);
        let (g_ser, b_ser) = Branch::series_admittance(rr, xx);
        branches.push(Branch { from_idx: u, to_idx: v, from_id: (u + 1) as u32, to_id: (v + 1) as u32, r: rr, x: xx, b: 0.0, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: 0.0, angmin_rad: -1.0, angmax_rad: 1.0, status: in_svc });
    }
    let gens = vec![Generator { bus_idx: 0, bus_id: 1, pg_init: 0.4, qg_init: 0.2, qmax: 2.0, qmin: -2.0, vg_set: 1.0, status: true, pmax: 2.0, pmin: -0.5, c2_pu: 10.0, c1_pu: 500.0, c0: 0.0 }];
    Ok(GridNetwork { name: "pandapower_case33bw".into(), base_mva: sn, ref_bus_idx: 0, buses, generators: gens, branches, bus_id_to_idx: map })
}

#[test]
fn test_blind_pglib_psse_distribution_and_ercot() {
    let (root, mut cfg, vcfg) = (ext_root(), SolverConfig::default(), VerificationConfig::default());
    cfg.gpu_mode = GpuMode::Cpu;
    if let Some(pglib) = resolve_pglib_dir() {
        let base = parse_baseline(&pglib.join("BASELINE.md"));
        for (cid, rel) in [
            ("pglib_opf_case57_ieee", "pglib_opf_case57_ieee.m"), ("pglib_opf_case57_ieee__api", "api/pglib_opf_case57_ieee__api.m"),
            ("pglib_opf_case57_ieee__sad", "sad/pglib_opf_case57_ieee__sad.m"), ("pglib_opf_case89_pegase", "pglib_opf_case89_pegase.m"),
            ("pglib_opf_case162_ieee_dtc", "pglib_opf_case162_ieee_dtc.m"), ("pglib_opf_case200_activ", "pglib_opf_case200_activ.m"),
            ("pglib_opf_case200_activ__sad", "sad/pglib_opf_case200_activ__sad.m"), ("pglib_opf_case500_goc", "pglib_opf_case500_goc.m"),
        ] {
            let p = pglib.join(rel); if !p.is_file() { continue; }
            let net = parse_matpower_file(&p).expect("parse pglib");
            let sol = solve_acopf(&net, &cfg).expect("solve blind pglib");
            let ver = verify_solution(&net, &sol, vcfg);
            assert!(ver.feasible, "blind {cid} infeasible: {:?}", ver.failure_reasons);
            if let Some(&bref) = base.get(cid) { assert!((100.0 * (ver.total_cost - bref) / bref.abs().max(1e-12)).abs() <= 0.15, "blind {cid}"); }
        }
    }
    for f in ["case3.raw", "case5.raw", "case14.raw", "case24.raw", "case30.raw"] {
        let p = root.join("PowerModels.jl/test/data/pti").join(f); if !p.is_file() { continue; }
        let net = parse_psse_raw_file(&p).expect("parse pti raw");
        assert!(verify_solution(&net, &solve_acopf(&net, &cfg).expect("solve pti raw"), vcfg).feasible, "PTI {f} infeasible");
    }
    let pp = root.join("pandapower/pandapower/networks/power_system_test_case_jsons/case33bw.json");
    if pp.is_file() {
        let net = load_pandapower_case33bw(&pp).expect("parse case33bw");
        assert!(count_radial_buses_fast(&net) >= 30);
        assert!(verify_solution(&net, &solve_acopf(&net, &cfg).expect("solve case33bw"), vcfg).feasible);
    }
    let (ercot, c118) = (root.join("gridfm-datakit/gridfm_datakit/load_profiles/ercot_load_act_hr_2024_total.csv"), resolve_pglib_dir().map(|p| p.join("pglib_opf_case118_ieee.m")));
    if ercot.is_file() && c118.as_ref().is_some_and(|p| p.is_file()) {
        let base_net = parse_matpower_file(c118.unwrap()).expect("parse 118");
        let vals: Vec<f64> = fs::read_to_string(&ercot).unwrap().lines().take(24).filter_map(|l| l.trim().parse::<f64>().ok()).collect();
        let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
        let grids: Vec<GridNetwork> = vals.iter().map(|&w| { let mut g = base_net.clone(); let s = (w / mean).clamp(0.75, 1.15); for b in &mut g.buses { b.pd *= s; b.qd *= s; } g }).collect();
        let st = vec![StorageUnit { bus_idx: 10, p_min: -0.3, p_max: 0.3, e_min: 0.1, e_max: 1.5, e_init: 0.6, eta_charge: 0.92, eta_discharge: 0.92, delta_huber: 1e-3, dt_hours: 1.0 }];
        let traj = solve_acopf_series_with_storage(&grids, &st, &cfg, true).expect("ercot 24h");
        assert_eq!(traj.solutions.len(), 24); assert!(traj.max_soc_violation <= 1e-6);
        for (t, sol) in traj.solutions.iter().enumerate() {
            let mut gt = grids[t].clone(); gt.buses[st[0].bus_idx].pd -= traj.p_dispatch[0][t];
            assert!(verify_solution(&gt, sol, vcfg).feasible, "ERCOT hour {t} infeasible");
        }
    }
}

#[test]
#[ignore = "Release large blind PGLib sweep"]
fn release_phase27_large_blind_pglib() {
    let Some(pglib) = resolve_pglib_dir() else { return; };
    let (base, mut cfg, vcfg) = (parse_baseline(&pglib.join("BASELINE.md")), SolverConfig::default(), VerificationConfig::default());
    cfg.gpu_mode = GpuMode::Cpu;
    let cases = [
        ("pglib_opf_case1888_rte", "pglib_opf_case1888_rte.m"), ("pglib_opf_case2383wp_k", "pglib_opf_case2383wp_k.m"),
        ("pglib_opf_case2869_pegase__api", "api/pglib_opf_case2869_pegase__api.m"), ("pglib_opf_case2869_pegase__sad", "sad/pglib_opf_case2869_pegase__sad.m"),
        ("pglib_opf_case3120sp_k", "pglib_opf_case3120sp_k.m"), ("pglib_opf_case4661_sdet", "pglib_opf_case4661_sdet.m"),
        ("pglib_opf_case6470_rte", "pglib_opf_case6470_rte.m"), ("pglib_opf_case9241_pegase", "pglib_opf_case9241_pegase.m"),
        ("pglib_opf_case13659_pegase", "pglib_opf_case13659_pegase.m"),
    ];
    let (mut pass, mut total, mut failed) = (0usize, 0usize, Vec::<String>::new());
    for (cid, rel) in cases {
        let p = pglib.join(rel); if !p.is_file() { continue; } total += 1;
        let net = parse_matpower_file(&p).expect("parse");
        let sol = solve_acopf(&net, &cfg).expect("solve");
        let ver = verify_solution(&net, &sol, vcfg);
        let gap = base.get(cid).map_or(f64::NAN, |b| 100.0 * (ver.total_cost - b) / b.abs().max(1e-12));
        if ver.feasible && gap.abs() <= 0.25 { pass += 1; } else { failed.push(format!("{cid}(feas={},gap={:+.3}%)", ver.feasible, gap)); }
        println!("[blind-large] {cid}: feas={} status={:?} gap={:+.4}% pq={:.2e} ipm={} wall={:.1}ms", ver.feasible, sol.metrics.status, gap, ver.max_p_mismatch.max(ver.max_q_mismatch), sol.metrics.iterations_ipm, sol.metrics.wall_time_ms);
    }
    println!("[blind-large] {}: {pass}/{total} passed GS-1 + |gap| <= 0.25% | failed={:?}", if failed.is_empty() { "PASS" } else { "FAIL" }, failed);
}
