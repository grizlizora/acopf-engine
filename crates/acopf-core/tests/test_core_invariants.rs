use acopf_core::{
    evaluate_paired_gate, from_json_str, parse_matpower_str, parse_psse_raw_str, StorageUnit,
};

#[test]
fn matpower_comma_rows_and_bad_basemva_and_bad_tap() {
    let ok = r#"
function mpc = case_comma
mpc.baseMVA = 100;
mpc.bus = [1,3,0,0,0,0,1,1,0,138,1,1.1,0.9; 2,1,10,5,0,0,1,1,0,138,1,1.1,0.9];
mpc.gen = [1,10,5,50,-50,1,100,1,100,0];
mpc.branch = [1,2,0.01,0.05,0.02,100,100,100,0,0,1,-60,60];
mpc.gencost = [2,0,0,2,20,0];
"#;
    let net = parse_matpower_str(ok).expect("comma-separated MATPOWER");
    assert_eq!(net.buses.len(), 2);
    assert_eq!(net.branches.len(), 1);

    let bad_base = ok.replace("mpc.baseMVA = 100;", "mpc.baseMVA = oops;");
    assert!(parse_matpower_str(&bad_base).is_err(), "unparseable baseMVA must fail");

    let bad_tap = ok.replace("100,0,0,1", "100,-1.0,0,1");
    assert!(parse_matpower_str(&bad_tap).is_err(), "negative tap must fail");
}

#[test]
fn psse_raw_zip_loads_branch_shunts_windv2_zero_and_tab_end() {
    let raw = "0, 100.0, 33\nCase\nLine3\n\
1,'B1',138.0,3,1,1,1,1.0,0.0,1.1,0.9\n\
2,'B2',138.0,1,1,1,1,1.0,0.0,1.1,0.9\n\
0\t/ end bus\n\
2,'1',1,1,1,10.0,5.0,0.0,0.0,2.0,-1.5\n\
0 / end load\n\
0 / end fixed shunt\n\
1,'1',10.0,0.0,50.0,-50.0,1.0,0,100.0,0.0,1.0,0.0,0.0,1.0,1,100.0,100.0,0.0\n\
0 / end gen\n\
1,2,'1',0.01,0.05,0.02,100.0,100.0,100.0,0.03,0.04,0.05,0.06,1\n\
0 / end branch\n\
1,2,0,'1',1,1,1,0.0,0.0,2,'T1',1\n\
0.01,0.05,100.0\n\
1.05,0.0,0.0,100.0\n\
0.0,0.0\n\
0 / end xfrmr\n";
    let net = parse_psse_raw_str(raw, "psse_t").expect("psse parse");
    assert_eq!(net.buses.len(), 2);
    // Bus 1 has GI=0.03, BI=0.04; Bus 2 has YP/100=0.02 + GJ=0.05 = 0.07, YQ/100=-0.015 + BJ=0.06 = 0.045
    assert!((net.buses[0].gs - 0.03).abs() < 1e-12 && (net.buses[0].bs - 0.04).abs() < 1e-12);
    assert!((net.buses[1].gs - 0.07).abs() < 1e-12 && (net.buses[1].bs - 0.045).abs() < 1e-12);
    assert_eq!(net.branches.len(), 2);
    assert!((net.branches[1].tap - 1.05).abs() < 1e-12, "WINDV2=0 must default to 1.0, got {}", net.branches[1].tap);
}

#[test]
fn powermodels_gfr_gto_storage_validate_and_calibration_nan_gate() {
    let pm = r#"{
        "baseMVA": 100.0, "per_unit": true,
        "bus": {"1": {"bus_i": 1, "bus_type": 3}, "2": {"bus_i": 2, "bus_type": 1}},
        "branch": {"1": {"f_bus": 1, "t_bus": 2, "br_r": 0.01, "br_x": 0.05, "g_fr": 0.02, "g_to": 0.03, "tap": 1.0, "br_status": 1}}
    }"#;
    let net = from_json_str(pm).expect("pm json");
    assert!((net.buses[0].gs - 0.02).abs() < 1e-12 && (net.buses[1].gs - 0.03).abs() < 1e-12);

    let bad_pm = pm.replace("\"tap\": 1.0", "\"tap\": -0.5");
    assert!(from_json_str(&bad_pm).is_err(), "negative PM tap must fail");

    let mut su = StorageUnit {
        bus_idx: 0, p_min: 1.0, p_max: -1.0, e_min: 0.0, e_max: 2.0, e_init: 1.0,
        eta_charge: 0.9, eta_discharge: 0.9, delta_huber: 1e-3, dt_hours: 1.0,
    };
    assert!(su.validate().is_err(), "swapped p_min > p_max must fail validate()");
    assert!(su.invert_huber(0.5).is_finite());
    assert!(su.optimal_dispatch_for_price(f64::NAN, 1.0).is_finite());
    su.p_min = -1.0; su.p_max = 1.0;
    assert!(su.validate().is_ok());

    let (acc, _) = evaluate_paired_gate(&[0.5, 0.4, 0.6, 0.5, 0.5, f64::NAN], 0, 0.01, 0.1, &[]);
    assert!(!acc, "non-finite paired_gains must fail calibration gate");
}
