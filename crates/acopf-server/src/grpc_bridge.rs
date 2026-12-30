use crate::http_server::{max_payload_bytes, solve_semaphore};
use acopf_core::{load_grid, verify_solution, AcOpfSolution, SolverConfig, VerificationConfig, VerificationReport};
use acopf_solver::solve_acopf;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Shared path traversal, root containment (`ACOPF_DATA_ROOT`), and regular-file guard for HTTP/WS/gRPC (`GA7`).
pub(crate) fn validate_input_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "-" { return Err("stdin or empty path is not permitted over network RPC".into()); }
    let p = Path::new(trimmed);
    if p.components().any(|c| matches!(c, Component::ParentDir)) { return Err("path traversal ('..') is not permitted".into()); }
    if let Ok(root_raw) = std::env::var("ACOPF_DATA_ROOT") {
        let rt = root_raw.trim();
        if !rt.is_empty() {
            let root = std::fs::canonicalize(rt).map_err(|e| format!("invalid ACOPF_DATA_ROOT: {e}"))?;
            let canon = std::fs::canonicalize(p).map_err(|e| format!("cannot canonicalize input path: {e}"))?;
            if !canon.starts_with(&root) { return Err("input path escapes ACOPF_DATA_ROOT".into()); }
        }
    }
    let meta = std::fs::metadata(p).map_err(|e| format!("cannot stat input path: {e}"))?;
    if !meta.is_file() { return Err("input path must be a regular file".into()); }
    Ok(p.to_path_buf())
}

/// Binary length-prefixed RPC framing (`[method_u8, compressed=0, len_be_u32, json_payload...]`)
/// implementing the `acopf.v1.AcOpfService` contract over a live TCP listener (`#34`, `#35`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GrpcMethod { Health = 1, Solve = 2, Verify = 3 }

impl GrpcMethod {
    pub fn from_u8(b: u8) -> Result<Self, String> {
        match b { 1 => Ok(Self::Health), 2 => Ok(Self::Solve), 3 => Ok(Self::Verify), _ => Err(format!("unknown gRPC method id {b}")) }
    }
}

#[derive(Deserialize)] struct GrpcSolvePayload { path: String, #[serde(default)] config: SolverConfig }
#[derive(Deserialize)] struct GrpcVerifyPayload { path: String, solution: AcOpfSolution }
#[derive(Serialize)] struct GrpcHealthData { service: &'static str, status: &'static str }
#[derive(Serialize)] struct GrpcSolveData { solution: AcOpfSolution, verification: VerificationReport }
#[derive(Serialize)] struct GrpcEnvelope<T: Serialize> { ok: bool, data: Option<T>, error: Option<String> }

pub fn encode_grpc_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + payload.len());
    out.push(0u8);
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

pub async fn serve_grpc(addr: &str) -> Result<(), String> {
    serve_grpc_on_listener(TcpListener::bind(addr).await.map_err(|e| format!("bind grpc {addr}: {e}"))?).await
}

pub async fn serve_grpc_on_listener(listener: TcpListener) -> Result<(), String> {
    loop {
        let (stream, _) = listener.accept().await.map_err(|e| format!("grpc accept: {e}"))?;
        tokio::spawn(async move { let _ = handle_grpc_stream(stream).await; });
    }
}

async fn handle_grpc_stream(mut stream: TcpStream) -> Result<(), String> {
    let mut prefix = [0u8; 6];
    tokio::time::timeout(Duration::from_secs(30), stream.read_exact(&mut prefix))
        .await.map_err(|_| "gRPC prefix read timeout".to_string())?.map_err(|e| e.to_string())?;
    let method = GrpcMethod::from_u8(prefix[0])?;
    if prefix[1] != 0 { return Err("compressed gRPC frames are not supported".into()); }
    let len = u32::from_be_bytes([prefix[2], prefix[3], prefix[4], prefix[5]]) as usize;
    let max_b = max_payload_bytes();
    if len > max_b { return Err(format!("gRPC payload exceeds {max_b} bytes")); }
    let mut frame = Vec::with_capacity(5 + len.min(65_536));
    frame.extend_from_slice(&prefix[1..6]);
    let mut chunk = [0u8; 8192];
    while frame.len() < 5 + len {
        let want = (5 + len - frame.len()).min(chunk.len());
        let n = tokio::time::timeout(Duration::from_secs(30), stream.read(&mut chunk[..want]))
            .await.map_err(|_| "gRPC payload read timeout".to_string())?.map_err(|e| e.to_string())?;
        if n == 0 { return Err("unexpected EOF reading gRPC payload".into()); }
        frame.extend_from_slice(&chunk[..n]);
    }
    let _permit = solve_semaphore().acquire_owned().await.map_err(|e| e.to_string())?;
    let resp = tokio::task::spawn_blocking(move || dispatch_grpc_frame(method, &frame))
        .await.map_err(|e| format!("grpc worker join: {e}"))??;
    stream.write_all(&resp).await.map_err(|e| e.to_string())
}

pub fn dispatch_grpc_frame(method: GrpcMethod, frame: &[u8]) -> Result<Vec<u8>, String> {
    if frame.len() < 5 { return Err("gRPC frame shorter than 5-byte header".into()); }
    if frame[0] != 0 { return Err("compressed gRPC frames are not supported".into()); }
    let len = u32::from_be_bytes([frame[1], frame[2], frame[3], frame[4]]) as usize;
    if frame.len() < 5 + len { return Err(format!("truncated gRPC frame: expected {len} bytes")); }
    let body = &frame[5..5 + len];
    let resp_json = match method {
        GrpcMethod::Health => serde_json::to_vec(&GrpcEnvelope {
            ok: true, data: Some(GrpcHealthData { service: "acopf.v1.AcOpfService", status: "SERVING" }), error: None,
        }),
        GrpcMethod::Solve => {
            let req: GrpcSolvePayload = serde_json::from_slice(body).map_err(|e| e.to_string())?;
            let load = validate_input_path(&req.path).and_then(|p| load_grid(p.to_str().ok_or_else(|| "non-UTF-8 path".to_string())?));
            match load.and_then(|net| {
                let sol = solve_acopf(&net, &req.config)?;
                let ver = verify_solution(&net, &sol, VerificationConfig::default());
                Ok(GrpcSolveData { solution: sol, verification: ver })
            }) {
                Ok(d) => serde_json::to_vec(&GrpcEnvelope { ok: true, data: Some(d), error: None }),
                Err(e) => serde_json::to_vec(&GrpcEnvelope::<()> { ok: false, data: None, error: Some(e) }),
            }
        }
        GrpcMethod::Verify => {
            let req: GrpcVerifyPayload = serde_json::from_slice(body).map_err(|e| e.to_string())?;
            let load = validate_input_path(&req.path).and_then(|p| load_grid(p.to_str().ok_or_else(|| "non-UTF-8 path".to_string())?));
            match load {
                Ok(net) => serde_json::to_vec(&GrpcEnvelope {
                    ok: true, data: Some(verify_solution(&net, &req.solution, VerificationConfig::default())), error: None,
                }),
                Err(e) => serde_json::to_vec(&GrpcEnvelope::<()> { ok: false, data: None, error: Some(e) }),
            }
        }
    }.map_err(|e| e.to_string())?;
    Ok(encode_grpc_frame(&resp_json))
}
