use acopf_core::{from_json_str, from_json_value, parse_matpower_file, to_json_pretty};
use acopf_server::http_routes::route_solve;
use acopf_server::http_server::serve_http_on_listener;
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn pglib_path(rel: &str) -> PathBuf {
    acopf_core::pglib_case_path(rel)
}

#[test]
fn phase20_from_json_value_and_raw_value_http_parity() {
    let net = parse_matpower_file(pglib_path("pglib_opf_case14_ieee.m")).unwrap();
    let canon_str = to_json_pretty(&net).unwrap();
    let canon_val: Value = serde_json::from_str(&canon_str).unwrap();
    let from_val = from_json_value(&canon_val).unwrap();
    let from_str = from_json_str(&canon_str).unwrap();
    assert_eq!(from_val.buses.len(), from_str.buses.len());
    assert_eq!(from_val.branches.len(), from_str.branches.len());
    assert_eq!(from_val.physics_hash(), from_str.physics_hash());

    // PowerModels JSON parity via `from_json_value` vs `from_json_str`
    let pm_val = json!({
        "name": "pm2", "baseMVA": 100.0, "per_unit": true,
        "bus": {
            "1": {"bus_i": 1, "bus_type": 3, "vm": 1.0, "va": 0.0, "vmin": 0.9, "vmax": 1.1, "base_kv": 138.0},
            "2": {"bus_i": 2, "bus_type": 1, "pd": 0.5, "qd": 0.2, "vm": 1.0, "va": 0.0, "vmin": 0.9, "vmax": 1.1, "base_kv": 138.0}
        },
        "gen": {"1": {"gen_bus": 1, "pg": 0.5, "qg": 0.2, "pmin": 0.0, "pmax": 2.0, "qmin": -1.0, "qmax": 1.0, "vg": 1.0, "gen_status": 1, "model": 2, "cost": [10.0, 20.0, 0.0]}},
        "branch": {"1": {"f_bus": 1, "t_bus": 2, "br_r": 0.01, "br_x": 0.05, "b_fr": 0.0, "b_to": 0.0, "tap": 1.0, "shift": 0.0, "rate_a": 2.0, "angmin": -0.5, "angmax": 0.5, "br_status": 1}}
    });
    let pm_a = from_json_value(&pm_val).unwrap();
    let pm_b = from_json_str(&pm_val.to_string()).unwrap();
    assert_eq!(pm_a.physics_hash(), pm_b.physics_hash());

    // Zero-roundtrip `RawValue` HTTP solve (`network_json` inline) + CSV skip-verify parity
    let req_body = format!("{{\"network_json\":{canon_str}}}");
    let (st, ct, body) = route_solve(&req_body, false, false);
    assert_eq!((st, ct), ("200 OK", "application/json"));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["verification"]["feasible"], true);
    let cost = v["verification"]["total_cost"].as_f64().unwrap();
    assert!((cost - 2178.08).abs() < 2.0, "unexpected cost={cost}");

    let (st_csv, ct_csv, body_csv) = route_solve(&req_body, false, true);
    assert_eq!(st_csv, "200 OK");
    assert!(ct_csv.starts_with("text/csv") && body_csv.contains("section,index,id_a,id_b,v1,v2,v3,v4,v5,v6"));
}

#[tokio::test]
async fn phase20_chunked_sse_stream_sends_started_and_solution() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { let _ = serve_http_on_listener(listener).await; });

    let case14 = pglib_path("pglib_opf_case14_ieee.m");
    let payload = json!({ "path": case14.to_string_lossy() }).to_string();
    let req = format!(
        "POST /v1/stream HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(req.as_bytes()).await.unwrap();
    let mut resp = Vec::new();
    s.read_to_end(&mut resp).await.unwrap();
    let text = String::from_utf8(resp).unwrap();
    assert!(text.contains("Transfer-Encoding: chunked"), "missing chunked header: {text}");
    assert!(text.contains("event: started"), "missing started event: {text}");
    assert!(text.contains("event: solution"), "missing solution event: {text}");
    assert!(text.contains("\"feasible\":true"), "missing feasible solution: {text}");
}
