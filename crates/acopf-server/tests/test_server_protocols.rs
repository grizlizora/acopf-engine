use acopf_server::grpc_bridge::{
    dispatch_grpc_frame, encode_grpc_frame, serve_grpc_on_listener, GrpcMethod,
};
use acopf_server::{compute_ws_accept, handle_http_request, serve_http_on_listener};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn pglib_case14() -> String {
    acopf_core::pglib_case_path("pglib_opf_case14_ieee.m").to_string_lossy().into_owned()
}

#[test]
fn rest_http_and_sse_and_grpc_unit_dispatch() {
    let (status, _, body) = handle_http_request("GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(status, "200 OK");
    assert!(body.contains("acopf-engine"));
    let (gst, _, gb) = handle_http_request("GET /v1/gpu-info HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(gst, "200 OK");
    let gv: serde_json::Value = serde_json::from_str(&gb).unwrap();
    assert!(gv["gpu"]["calibration"]["thresh_n1_lodf"].is_number() && gv["gpu"]["calibration"]["thresh_td_fbs"].is_number());

    let req_body = serde_json::json!({ "path": pglib_case14() }).to_string();
    let sse_raw = format!("POST /v1/stream HTTP/1.1\r\nContent-Length: {}\r\n\r\n{req_body}", req_body.len());
    let (st, ct, b) = handle_http_request(&sse_raw);
    assert_eq!((st, ct), ("200 OK", "text/event-stream"));
    assert!(b.starts_with("event: solution\ndata: "));

    // Phase 7C: Accept: text/csv, /v1/certify, /v1/n1, /v1/series
    let csv_raw = format!("POST /v1/solve HTTP/1.1\r\nAccept: text/csv\r\nContent-Length: {}\r\n\r\n{req_body}", req_body.len());
    let (cst, cct, cb) = handle_http_request(&csv_raw);
    assert_eq!(cst, "200 OK"); assert!(cct.starts_with("text/csv") && cb.contains("bus,0,1,0,"));

    let solve_json: serde_json::Value = serde_json::from_str(b.trim_start_matches("event: solution\ndata: ").trim()).unwrap();
    let cert_body = serde_json::json!({ "path": pglib_case14(), "solution": solve_json["solution"] }).to_string();
    let (st_c, _, b_c) = handle_http_request(&format!("POST /v1/certify HTTP/1.1\r\nContent-Length: {}\r\n\r\n{cert_body}", cert_body.len()));
    assert_eq!(st_c, "200 OK");
    let vc: serde_json::Value = serde_json::from_str(&b_c).unwrap();
    assert_eq!(vc["certificate"]["valid_lower_bound"], true);

    let n1_body = serde_json::json!({ "path": pglib_case14(), "limit": 2 }).to_string();
    let (st_n, _, b_n) = handle_http_request(&format!("POST /v1/n1 HTTP/1.1\r\nContent-Length: {}\r\n\r\n{n1_body}", n1_body.len()));
    assert_eq!(st_n, "200 OK"); assert!(b_n.contains("\"results\""));

    let ser_body = serde_json::json!({ "paths": [pglib_case14(), pglib_case14()] }).to_string();
    let (st_s, _, b_s) = handle_http_request(&format!("POST /v1/series HTTP/1.1\r\nContent-Length: {}\r\n\r\n{ser_body}", ser_body.len()));
    assert_eq!(st_s, "200 OK"); assert!(b_s.contains("\"solutions\""));

    let h_resp = dispatch_grpc_frame(GrpcMethod::Health, &encode_grpc_frame(b"{}")).unwrap();
    let h_json: serde_json::Value = serde_json::from_slice(&h_resp[5..]).unwrap();
    assert_eq!(h_json["data"]["status"], "SERVING");
}

#[tokio::test]
async fn live_loopback_http_over_64kib_and_rfc6455_websocket_and_grpc() {
    // 1. Live HTTP listener with > 80 KiB POST body (proves zero 64 KiB truncation!)
    let http_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = http_l.local_addr().unwrap();
    let http_task = tokio::spawn(async move { let _ = serve_http_on_listener(http_l).await; });

    let matpower_src = std::fs::read_to_string(pglib_case14()).unwrap();
    let padded = format!("{matpower_src}\n% {}", "x".repeat(75_000));
    let big_body = serde_json::json!({ "matpower": padded }).to_string();
    assert!(big_body.len() > 75_000);
    let mut s = TcpStream::connect(http_addr).await.unwrap();
    let req = format!("POST /v1/solve HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{big_body}", big_body.len());
    s.write_all(req.as_bytes()).await.unwrap();
    let mut raw_resp = Vec::new();
    s.read_to_end(&mut raw_resp).await.unwrap();
    let resp_str = String::from_utf8(raw_resp).unwrap();
    assert!(resp_str.starts_with("HTTP/1.1 200 OK"));
    let json_body = resp_str.split("\r\n\r\n").nth(1).unwrap();
    let v: serde_json::Value = serde_json::from_str(json_body).unwrap();
    assert_eq!(v["verification"]["feasible"], true);

    // 2. Live RFC 6455 WebSocket upgrade + masked text frame on /v1/ws
    let mut ws = TcpStream::connect(http_addr).await.unwrap();
    let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
    let upgrade = format!(
        "GET /v1/ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    ws.write_all(upgrade.as_bytes()).await.unwrap();
    let mut hs_buf = [0u8; 256];
    let n = ws.read(&mut hs_buf).await.unwrap();
    let hs = String::from_utf8_lossy(&hs_buf[..n]);
    assert!(hs.starts_with("HTTP/1.1 101") && hs.contains(&compute_ws_accept(ws_key)));

    // Send masked WebSocket Ping (0x89) first and verify Pong (0x8A) reply before Text solve
    let ping_mask = [0x12u8, 0x34, 0x56, 0x78];
    let ping_msg = b"hi";
    let ping_frame = [0x89u8, 0x82, ping_mask[0], ping_mask[1], ping_mask[2], ping_mask[3], ping_msg[0] ^ ping_mask[0], ping_msg[1] ^ ping_mask[1]];
    ws.write_all(&ping_frame).await.unwrap();
    let mut pong_buf = [0u8; 4];
    ws.read_exact(&mut pong_buf).await.unwrap();
    assert_eq!(&pong_buf, &[0x8a, 0x02, b'h', b'i']);

    let ws_payload = serde_json::json!({ "path": pglib_case14() }).to_string();
    let mask = [0x37u8, 0xfa, 0x21, 0x3d];
    let mut cframe = vec![0x81u8];
    if ws_payload.len() < 126 { cframe.push(0x80 | (ws_payload.len() as u8)); }
    else { cframe.push(0x80 | 126); cframe.extend_from_slice(&(ws_payload.len() as u16).to_be_bytes()); }
    cframe.extend_from_slice(&mask);
    for (i, b) in ws_payload.as_bytes().iter().enumerate() { cframe.push(b ^ mask[i & 3]); }
    ws.write_all(&cframe).await.unwrap();
    let mut shdr = [0u8; 2];
    ws.read_exact(&mut shdr).await.unwrap();
    assert_eq!(shdr[0], 0x81);
    let slen = match shdr[1] & 0x7f {
        126 => { let mut e = [0u8; 2]; ws.read_exact(&mut e).await.unwrap(); u16::from_be_bytes(e) as usize }
        n => n as usize,
    };
    let mut sbody = vec![0u8; slen];
    ws.read_exact(&mut sbody).await.unwrap();
    let wv: serde_json::Value = serde_json::from_slice(&sbody).unwrap();
    assert_eq!(wv["verification"]["feasible"], true);
    http_task.abort();

    // 3. Live TCP binary gRPC listener loopback
    let grpc_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let grpc_addr = grpc_l.local_addr().unwrap();
    let grpc_task = tokio::spawn(async move { let _ = serve_grpc_on_listener(grpc_l).await; });
    let mut gs = TcpStream::connect(grpc_addr).await.unwrap();
    let frame = encode_grpc_frame(ws_payload.as_bytes());
    let mut wire = Vec::with_capacity(1 + frame.len());
    wire.push(GrpcMethod::Solve as u8);
    wire.extend_from_slice(&frame);
    gs.write_all(&wire).await.unwrap();
    let mut ghdr = [0u8; 5];
    gs.read_exact(&mut ghdr).await.unwrap();
    let glen = u32::from_be_bytes([ghdr[1], ghdr[2], ghdr[3], ghdr[4]]) as usize;
    let mut gbody = vec![0u8; glen];
    gs.read_exact(&mut gbody).await.unwrap();
    let gv: serde_json::Value = serde_json::from_slice(&gbody).unwrap();
    assert_eq!(gv["ok"], true);
    assert_eq!(gv["data"]["verification"]["feasible"], true);
    grpc_task.abort();
}
