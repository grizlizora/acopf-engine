use std::io::BufRead;

const POW10: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

/// Exact 0-ULP IEEE-754 fast float parser (<= 15 sig digits, <= 15 frac digits, no exponent).
#[inline]
pub fn fast_parse_f64(tok: &str) -> Result<f64, String> {
    let b = tok.as_bytes();
    if b.is_empty() { return Err("empty float token".into()); }
    let (mut i, neg) = match b[0] {
        b'-' => (1usize, true),
        b'+' => (1usize, false),
        _ => (0usize, false),
    };
    if i >= b.len() { return Err(format!("invalid float token `{tok}`")); }
    let (mut mant, mut sig, mut frac, mut seen_dot, mut any_digit) = (0u64, 0u32, 0usize, false, false);
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            any_digit = true;
            let d = (c - b'0') as u64;
            if mant != 0 || d != 0 {
                sig += 1;
                if sig > 15 { return fallback_parse(tok); }
                mant = mant * 10 + d;
            }
            if seen_dot { frac += 1; if frac > 15 { return fallback_parse(tok); } }
        } else if c == b'.' && !seen_dot { seen_dot = true; } else { return fallback_parse(tok); }
        i += 1;
    }
    if !any_digit { return fallback_parse(tok); }
    let v = if frac == 0 { mant as f64 } else { (mant as f64) / POW10[frac] };
    Ok(if neg { -v } else { v })
}

#[cold]
fn fallback_parse(tok: &str) -> Result<f64, String> {
    tok.parse::<f64>().map_err(|_| format!("invalid float token `{tok}` in MATPOWER row"))
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum SectionKind { Bus, Gen, Branch, GenCost }

/// Single-pass streaming MATPOWER v2 reader (`BufRead` + reusable `line_buf` and `row_buf`).
pub fn stream_matpower<R: BufRead, F>(mut reader: R, mut on_row: F) -> Result<(String, f64, bool, bool, bool), String>
where
    F: FnMut(SectionKind, &[f64], f64) -> Result<(), String>,
{
    let mut name = String::from("unnamed_case");
    let mut base_mva = 100.0f64;
    let mut line_buf = String::with_capacity(256);
    let mut row_buf: Vec<f64> = Vec::with_capacity(32);
    let mut cur: Option<SectionKind> = None;
    let (mut has_bus, mut has_gen, mut has_branch, mut first_line) = (false, false, false, true);

    loop {
        line_buf.clear();
        let nread = reader.read_line(&mut line_buf).map_err(|e| format!("read error: {e}"))?;
        if nread == 0 { break; }
        let raw_s = if first_line { first_line = false; line_buf.strip_prefix('\u{feff}').unwrap_or(&line_buf) } else { &line_buf };
        let line = match raw_s.find('%') { Some(p) => &raw_s[..p], None => raw_s }.trim();
        if line.is_empty() { continue; }

        if let Some(sec) = cur {
            if let Some(end) = line.find(']') { parse_chunk_into(&line[..end], sec, base_mva, &mut row_buf, &mut on_row)?; cur = None; }
            else { parse_chunk_into(line, sec, base_mva, &mut row_buf, &mut on_row)?; }
            continue;
        }
        if line.starts_with("function ") {
            if let Some(rhs) = line.split('=').nth(1) { let nm = rhs.trim().trim_end_matches(';').trim(); if !nm.is_empty() { name = nm.to_string(); } }
            continue;
        }
        if let Some(rest) = line.strip_prefix("mpc.baseMVA") {
            if let Some(eq) = rest.trim_start().strip_prefix('=') {
                let v = fast_parse_f64(eq.trim().trim_end_matches(';').trim())?;
                if !(v > 0.0 && v.is_finite()) { return Err(format!("invalid baseMVA: {v}")); }
                base_mva = v;
            }
            continue;
        }
        let sec = if line.starts_with("mpc.bus") && !line.starts_with("mpc.bus_") { Some((SectionKind::Bus, "mpc.bus")) }
            else if line.starts_with("mpc.gencost") { Some((SectionKind::GenCost, "mpc.gencost")) }
            else if line.starts_with("mpc.gen") && !line.starts_with("mpc.gen_") { Some((SectionKind::Gen, "mpc.gen")) }
            else if line.starts_with("mpc.branch") { Some((SectionKind::Branch, "mpc.branch")) } else { None };
        if let Some((kind, key)) = sec {
            if let Some(after_eq) = line[key.len()..].trim_start().strip_prefix('=') {
                if let Some(pos) = after_eq.find('[') {
                    match kind { SectionKind::Bus => has_bus = true, SectionKind::Gen => has_gen = true, SectionKind::Branch => has_branch = true, SectionKind::GenCost => {} }
                    let tail = &after_eq[pos + 1..];
                    if let Some(end) = tail.find(']') { parse_chunk_into(&tail[..end], kind, base_mva, &mut row_buf, &mut on_row)?; }
                    else { parse_chunk_into(tail, kind, base_mva, &mut row_buf, &mut on_row)?; cur = Some(kind); }
                }
            }
        }
    }
    if cur.is_some() { return Err("MATPOWER matrix block unclosed".into()); }
    Ok((name, base_mva, has_bus, has_gen, has_branch))
}

fn parse_chunk_into<F>(chunk: &str, sec: SectionKind, base_mva: f64, row_buf: &mut Vec<f64>, on_row: &mut F) -> Result<(), String>
where
    F: FnMut(SectionKind, &[f64], f64) -> Result<(), String>,
{
    for part in chunk.split(';') {
        let cleaned = part.trim();
        if cleaned.is_empty() { continue; }
        row_buf.clear();
        for tok in cleaned.split(|c: char| c.is_ascii_whitespace() || c == ',') {
            if !tok.is_empty() { row_buf.push(fast_parse_f64(tok)?); }
        }
        if !row_buf.is_empty() { on_row(sec, row_buf, base_mva)?; }
    }
    Ok(())
}
