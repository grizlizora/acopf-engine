use acopf_server::http_server::{handle_http_request_with_headers, serve_http_on_listener};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[test]
fn csv_response_emits_acopf_status_and_feasible_headers() {
    let p = acopf_core::pglib_case_path("pglib_opf_case14_ieee.m");
    let body = serde_json::json!({ "path": p.to_string_lossy() }).to_string();
    let req = format!(
        "POST /v1/solve HTTP/1.1\r\nHost: localhost\r\nAccept: text/csv\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let (status, ct, extra, csv) = handle_http_request_with_headers(&req);
    assert_eq!(status, "200 OK");
    assert!(ct.starts_with("text/csv"));
    assert!(extra.contains("X-Acopf-Status: Optimal\r\n"), "missing X-Acopf-Status in {extra:?}");
    assert!(extra.contains("X-Acopf-Feasible: true\r\n"), "missing X-Acopf-Feasible in {extra:?}");
    assert!(csv.starts_with("section,index,id_a"));
}

#[tokio::test]
async fn health_and_404_bypass_solve_semaphore() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv = tokio::spawn(async move { let _ = serve_http_on_listener(listener).await; });

    let mut s1 = TcpStream::connect(addr).await.expect("connect health");
    s1.write_all(b"GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n").await.unwrap();
    let mut buf1 = String::new();
    s1.read_to_string(&mut buf1).await.unwrap();
    assert!(buf1.starts_with("HTTP/1.1 200 OK") && buf1.contains("\"status\":\"ok\""));

    let mut s2 = TcpStream::connect(addr).await.expect("connect 404");
    s2.write_all(b"GET /v1/nonexistent HTTP/1.1\r\nHost: localhost\r\n\r\n").await.unwrap();
    let mut buf2 = String::new();
    s2.read_to_string(&mut buf2).await.unwrap();
    assert!(buf2.starts_with("HTTP/1.1 404 Not Found"));
    srv.abort();
}
