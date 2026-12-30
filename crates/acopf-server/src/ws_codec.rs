use crate::http_server::max_payload_bytes;
use std::io::IoSlice;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Vectored zero-copy 2-buffer TCP write (`#35`: sends header + huge payload without concatenation).
pub async fn write_pair_vectored(stream: &mut TcpStream, mut a: &[u8], mut b: &[u8]) -> Result<(), String> {
    while !a.is_empty() || !b.is_empty() {
        let n = if a.is_empty() { stream.write(b).await } else if b.is_empty() { stream.write(a).await } else { stream.write_vectored(&[IoSlice::new(a), IoSlice::new(b)]).await }.map_err(|e| e.to_string())?;
        if n == 0 { return Err("unexpected EOF writing to socket".into()); }
        if n < a.len() { a = &a[n..]; } else { let rem = n - a.len(); a = &[]; b = &b[rem.min(b.len())..]; }
    }
    Ok(())
}

/// Computes RFC 6455 `Sec-WebSocket-Accept` (`Base64(SHA1(key || WS_GUID))`).
pub fn compute_ws_accept(sec_ws_key: &str) -> String {
    let mut input = Vec::with_capacity(sec_ws_key.len() + WS_GUID.len());
    input.extend_from_slice(sec_ws_key.trim().as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    base64_encode(&sha1(&input))
}

/// 8-byte `u64` word-wise safe WebSocket XOR unmasking (`#35`, `0 unsafe`).
fn unmask_u64(payload: &mut [u8], mask: [u8; 4]) {
    let mask8 = u64::from_ne_bytes([mask[0], mask[1], mask[2], mask[3], mask[0], mask[1], mask[2], mask[3]]);
    let mut chunks = payload.chunks_exact_mut(8);
    for ch in chunks.by_ref() {
        let v = u64::from_ne_bytes(ch.try_into().unwrap()) ^ mask8;
        ch.copy_from_slice(&v.to_ne_bytes());
    }
    for (i, b) in chunks.into_remainder().iter_mut().enumerate() { *b ^= mask[i & 3]; }
}

/// Reads one client-masked RFC 6455 text/binary frame with `64 MiB` default cap (`max_payload_bytes()`), timeout, and `u64` unmasking.
pub async fn read_ws_frame(stream: &mut TcpStream) -> Result<Option<String>, String> {
    let max_b = max_payload_bytes() as u64;
    loop {
        let mut hdr = [0u8; 2];
        let rd = tokio::time::timeout(Duration::from_secs(60), stream.read_exact(&mut hdr)).await;
        if !matches!(rd, Ok(Ok(_))) { return Ok(None); }
        let (fin, opcode) = ((hdr[0] & 0x80) != 0, hdr[0] & 0x0f);
        if opcode == 0x8 { return Ok(None); }
        if !fin { return Err("fragmented WebSocket frames are not supported".into()); }
        let masked = (hdr[1] & 0x80) != 0;
        if !masked { return Err("RFC 6455 requires client WebSocket frames to be masked".into()); }
        let mut len = u64::from(hdr[1] & 0x7f);
        if (opcode & 0x8) != 0 && len > 125 { return Err("control frame payload exceeds 125 bytes".into()); }
        if len == 126 { let mut ext = [0u8; 2]; tokio::time::timeout(Duration::from_secs(30), stream.read_exact(&mut ext)).await.map_err(|_| "WebSocket length read timeout".to_string())?.map_err(|e| e.to_string())?; len = u64::from(u16::from_be_bytes(ext)); }
        else if len == 127 { let mut ext = [0u8; 8]; tokio::time::timeout(Duration::from_secs(30), stream.read_exact(&mut ext)).await.map_err(|_| "WebSocket length read timeout".to_string())?.map_err(|e| e.to_string())?; len = u64::from_be_bytes(ext); }
        if len > max_b { return Err(format!("WebSocket payload exceeds {max_b} bytes")); }
        let mut mask = [0u8; 4]; tokio::time::timeout(Duration::from_secs(30), stream.read_exact(&mut mask)).await.map_err(|_| "WebSocket mask read timeout".to_string())?.map_err(|e| e.to_string())?;
        let (need, mut chunk) = (len as usize, [0u8; 8192]); let mut payload = Vec::with_capacity(need.min(65_536));
        while payload.len() < need {
            let want = (need - payload.len()).min(chunk.len());
            let n = tokio::time::timeout(Duration::from_secs(30), stream.read(&mut chunk[..want])).await.map_err(|_| "WebSocket payload read timeout".to_string())?.map_err(|e| e.to_string())?;
            if n == 0 { return Err("unexpected EOF reading WebSocket payload".into()); }
            payload.extend_from_slice(&chunk[..n]);
        }
        unmask_u64(&mut payload, mask);
        if opcode == 0x9 { write_ws_control_frame(stream, 0x8a, &payload).await?; continue; }
        if opcode == 0xA { continue; }
        return String::from_utf8(payload).map(Some).map_err(|e| format!("invalid UTF-8 WS frame: {e}"));
    }
}

async fn write_ws_control_frame(stream: &mut TcpStream, first_byte: u8, payload: &[u8]) -> Result<(), String> {
    let n = payload.len().min(125);
    write_pair_vectored(stream, &[first_byte, n as u8], &payload[..n]).await
}

/// Writes an unmasked server RFC 6455 text frame via vectored I/O (zero full-payload copy, `#35`).
pub async fn write_ws_text_frame(stream: &mut TcpStream, text: &str) -> Result<(), String> {
    let bytes = text.as_bytes();
    let (mut hdr, hlen) = ([0u8; 10], if bytes.len() < 126 { 2 } else if bytes.len() <= u16::MAX as usize { 4 } else { 10 });
    hdr[0] = 0x81;
    if bytes.len() < 126 { hdr[1] = bytes.len() as u8; }
    else if bytes.len() <= u16::MAX as usize { hdr[1] = 126; hdr[2..4].copy_from_slice(&(bytes.len() as u16).to_be_bytes()); }
    else { hdr[1] = 127; hdr[2..10].copy_from_slice(&(bytes.len() as u64).to_be_bytes()); }
    write_pair_vectored(stream, &hdr[..hlen], bytes).await
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 { w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]); }
        for i in 16..80 { w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1); }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a827999), 20..=39 => (b ^ c ^ d, 0x6ed9eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc), _ => (b ^ c ^ d, 0xca62c1d6),
            };
            let tmp = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            e = d; d = c; c = b.rotate_left(30); b = a; a = tmp;
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b); h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d); h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() { out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes()); }
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8) | u32::from(*chunk.get(2).unwrap_or(&0));
        out.push(TAB[((n >> 18) & 63) as usize] as char); out.push(TAB[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TAB[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TAB[(n & 63) as usize] as char } else { '=' });
    }
    out
}
