use crate::http_routes::{route_certify, route_n1, route_series, route_solve, route_solve_meta, route_verify};
use crate::ws_codec::{compute_ws_accept, read_ws_frame, write_pair_vectored, write_ws_text_frame};
use serde::Serialize;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;

/// Configurable max HTTP/WS/gRPC body bytes (default `64 MiB`, override `ACOPF_MAX_BODY_BYTES` or `ACOPF_MAX_PAYLOAD_BYTES`).
pub fn max_payload_bytes() -> usize { std::env::var("ACOPF_MAX_BODY_BYTES").or_else(|_| std::env::var("ACOPF_MAX_PAYLOAD_BYTES")).ok().and_then(|s| s.parse().ok()).unwrap_or(64 * 1024 * 1024) }
pub(crate) fn solve_semaphore() -> Arc<Semaphore> { static SEM: OnceLock<Arc<Semaphore>> = OnceLock::new(); SEM.get_or_init(|| Arc::new(Semaphore::new(std::env::var("ACOPF_MAX_CONCURRENT_SOLVES").ok().and_then(|s| s.parse().ok()).unwrap_or(4usize).max(1)))).clone() }

#[derive(Serialize)] struct HealthResp { status: &'static str, engine: &'static str, version: &'static str }
#[derive(Serialize)] struct GpuInfoResp { ok: bool, gpu: acopf_gpu::AcopfGpuInfo }

/// Starts headless async HTTP/1.1 REST + chunked SSE + RFC 6455 WebSocket (`/v1/ws`) server.
pub async fn serve_http(addr: &str) -> Result<(), String> { serve_http_on_listener(TcpListener::bind(addr).await.map_err(|e| format!("bind {addr}: {e}"))?).await }
pub async fn serve_http_on_listener(listener: TcpListener) -> Result<(), String> {
    loop {
        let (stream, _) = listener.accept().await.map_err(|e| format!("accept: {e}"))?;
        tokio::spawn(async move { let _ = handle_connection(stream).await; });
    }
}

async fn write_chunk(stream: &mut TcpStream, data: &[u8]) -> Result<(), String> {
    write_pair_vectored(stream, format!("{:x}\r\n", data.len()).as_bytes(), data).await?;
    stream.write_all(b"\r\n").await.map_err(|e| e.to_string())
}

async fn write_http_resp(stream: &mut TcpStream, status: &str, ct: &str, extra: &str, body: &str) -> Result<(), String> {
    let hdr = format!("HTTP/1.1 {status}\r\nContent-Type: {ct}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    write_pair_vectored(stream, hdr.as_bytes(), body.as_bytes()).await
}

async fn handle_connection(mut stream: TcpStream) -> Result<(), String> {
    let raw = match tokio::time::timeout(Duration::from_secs(30), read_full_http_request(&mut stream)).await {
        Ok(Ok(s)) => s,
        Ok(Err((st, msg))) => { let _ = write_http_resp(&mut stream, st, "application/json", "", &serde_json::json!({ "error": msg }).to_string()).await; return Ok(()); }
        Err(_) => { let _ = write_http_resp(&mut stream, "408 Request Timeout", "application/json", "", "{\"error\":\"read timeout\"}").await; return Ok(()); }
    };
    if raw.is_empty() { return Ok(()); }
    let (header_part, body_raw) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let first = header_part.lines().next().unwrap_or("");
    if first.starts_with("GET /v1/ws ") || first.starts_with("GET /v1/ws?") {
        if let Some(ws_key) = extract_header(header_part, "sec-websocket-key") { return handle_websocket(stream, &ws_key).await; }
    }
    if first.starts_with("POST /v1/stream ") || first.starts_with("POST /v1/stream?") {
        let body = body_raw.trim().to_string();
        stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await.map_err(|e| e.to_string())?;
        write_chunk(&mut stream, b"event: started\ndata: {\"status\":\"solving\"}\n\n").await?;
        let _permit = solve_semaphore().acquire_owned().await.map_err(|e| e.to_string())?;
        let (_, ct, ev_body) = tokio::task::spawn_blocking(move || route_solve(&body, true, false)).await
            .unwrap_or(("500 Internal Server Error", "text/event-stream", "event: error\ndata: {\"error\":\"worker panicked\"}\n\n".into()));
        let sse_body = if ct == "text/event-stream" { ev_body } else { format!("event: error\ndata: {ev_body}\n\n") };
        write_chunk(&mut stream, sse_body.as_bytes()).await?;
        return stream.write_all(b"0\r\n\r\n").await.map_err(|e| e.to_string());
    }
    let mut fp = first.split_whitespace();
    let (m0, p0) = (fp.next().unwrap_or(""), fp.next().unwrap_or("").split('?').next().unwrap_or(""));
    let _permit = if matches!((m0, p0), ("POST", "/v1/solve" | "/v1/verify" | "/v1/certify" | "/v1/n1" | "/v1/series")) { Some(solve_semaphore().acquire_owned().await.map_err(|e| e.to_string())?) } else { None };
    let (status, ct, extra, body) = tokio::task::spawn_blocking(move || handle_http_request_with_headers(&raw)).await.unwrap_or(("500 Internal Server Error", "application/json", String::new(), "{\"error\":\"worker panicked\"}".into()));
    write_http_resp(&mut stream, status, ct, &extra, &body).await
}

/// Incremental `O(N)` HTTP request reader (`#35`, `WP5`: returns exact 413/431/501 status codes).
async fn read_full_http_request(stream: &mut TcpStream) -> Result<String, (&'static str, String)> {
    let (mut buf, mut chunk) = (Vec::with_capacity(4096), [0u8; 8192]);
    let header_end = loop {
        let prev_len = buf.len();
        let n = stream.read(&mut chunk).await.map_err(|e| ("400 Bad Request", e.to_string()))?;
        if n == 0 { return Ok(String::from_utf8_lossy(&buf).into_owned()); }
        buf.extend_from_slice(&chunk[..n]);
        let scan_from = prev_len.saturating_sub(3);
        if let Some(pos) = buf[scan_from..].windows(4).position(|w| w == b"\r\n\r\n") { break scan_from + pos + 4; }
        if buf.len() > 64 * 1024 { return Err(("431 Request Header Fields Too Large", "HTTP header exceeds 64 KiB".into())); }
    };
    let headers = String::from_utf8_lossy(&buf[..header_end]);
    if extract_header(&headers, "transfer-encoding").is_some_and(|te| te.to_ascii_lowercase().contains("chunked")) {
        return Err(("501 Not Implemented", "chunked request bodies are not supported".into()));
    }
    let content_len: usize = match extract_header(&headers, "content-length") { Some(v) => v.trim().parse().map_err(|_| ("400 Bad Request", "invalid Content-Length header".into()))?, None => 0 };
    let max_b = max_payload_bytes();
    if content_len > max_b { return Err(("413 Payload Too Large", format!("HTTP body exceeds {max_b} bytes"))); }
    let target = header_end.checked_add(content_len).ok_or(("400 Bad Request", "HTTP content-length overflow".into()))?;
    let want_extra = target.saturating_sub(buf.len()).min(65_536);
    if buf.capacity().saturating_sub(buf.len()) < want_extra { buf.reserve(want_extra); }
    while buf.len() < target {
        let n = stream.read(&mut chunk).await.map_err(|e| ("400 Bad Request", e.to_string()))?;
        if n == 0 { break; }
        buf.extend_from_slice(&chunk[..n]);
    }
    buf.truncate(buf.len().min(target));
    Ok(String::from_utf8(buf).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

async fn handle_websocket(mut stream: TcpStream, key: &str) -> Result<(), String> {
    let hs = format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n", compute_ws_accept(key));
    stream.write_all(hs.as_bytes()).await.map_err(|e| e.to_string())?;
    while let Some(msg) = read_ws_frame(&mut stream).await? {
        let _permit = solve_semaphore().acquire_owned().await.map_err(|e| e.to_string())?;
        let (_, _, resp) = tokio::task::spawn_blocking(move || route_solve(&msg, false, false)).await
            .unwrap_or(("500 Internal Server Error", "application/json", "{\"error\":\"worker panicked\"}".into()));
        write_ws_text_frame(&mut stream, &resp).await?;
    }
    Ok(())
}

fn extract_header(headers: &str, name_lower: &str) -> Option<String> {
    headers.lines().skip(1).find_map(|line| line.split_once(':').and_then(|(k, v)| k.trim().eq_ignore_ascii_case(name_lower).then(|| v.trim().to_string())))
}

pub fn handle_http_request(raw_http: &str) -> (&'static str, &'static str, String) { let (s, ct, _, b) = handle_http_request_with_headers(raw_http); (s, ct, b) }
pub fn handle_http_request_with_headers(raw_http: &str) -> (&'static str, &'static str, String, String) {
    let (header_part, body_raw) = raw_http.split_once("\r\n\r\n").unwrap_or((raw_http, ""));
    let mut parts = header_part.lines().next().unwrap_or("").split_whitespace();
    let (method, raw_path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let (path, body) = (raw_path.split('?').next().unwrap_or(raw_path), body_raw.trim());
    let accept_csv = extract_header(header_part, "accept").is_some_and(|a| a.to_ascii_lowercase().contains("text/csv"));
    let wrap = |(s, ct, b): (&'static str, &'static str, String)| (s, ct, String::new(), b);
    match (method, path) {
        ("GET", "/v1/health") => ("200 OK", "application/json", String::new(), serde_json::to_string(&HealthResp { status: "ok", engine: "acopf-engine", version: "0.1.0" }).unwrap_or_default()),
        ("GET", "/v1/gpu-info") => ("200 OK", "application/json", String::new(), serde_json::to_string(&GpuInfoResp { ok: true, gpu: acopf_gpu::calibrated_gpu_info() }).unwrap_or_default()),
        ("POST", "/v1/solve") => route_solve_meta(body, false, accept_csv),
        ("POST", "/v1/stream") => wrap(route_solve(body, true, false)),
        ("POST", "/v1/verify") => wrap(route_verify(body)),
        ("POST", "/v1/certify") => wrap(route_certify(body)),
        ("POST", "/v1/n1") => wrap(route_n1(body)),
        ("POST", "/v1/series") => wrap(route_series(body)),
        _ => ("404 Not Found", "application/json", String::new(), "{\"error\":\"unknown route\"}".into()),
    }
}
