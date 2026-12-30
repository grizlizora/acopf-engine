use crate::network::{Branch, Bus, BusType, Generator, GridNetwork};
use std::collections::HashMap;
use std::path::Path;

/// Parses PSS/E v33 `.raw` file from disk into canonical `GridNetwork`.
pub fn parse_psse_raw_file(path: impl AsRef<Path>) -> Result<GridNetwork, String> {
    let raw = std::fs::read_to_string(path.as_ref()).map_err(|e| format!("read .raw failed: {e}"))?;
    let name = path.as_ref().file_stem().and_then(|s| s.to_str()).unwrap_or("psse_case");
    parse_psse_raw_str(&raw, name)
}

fn next_rec<'a>(lines: &mut std::str::Lines<'a>) -> Option<&'a str> {
    for raw_l in lines.by_ref() {
        let l = strip_comment(raw_l);
        if !l.is_empty() { return (!is_end_section(l)).then_some(l); }
    }
    None
}
fn next_cont<'a>(lines: &mut std::str::Lines<'a>) -> Option<&'a str> {
    for raw_l in lines.by_ref() { let l = strip_comment(raw_l); if !l.is_empty() { return Some(l); } }
    None
}

/// Zero-alloc streaming PSS/E v33 `.raw` parser (`str::lines()` + stack `[&str; 20]`, `#32`).
pub fn parse_psse_raw_str(raw: &str, name: &str) -> Result<GridNetwork, String> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut lines = raw.lines();
    let l0 = lines.next().ok_or("PSS/E .raw too short (missing 3-line header)")?;
    if lines.next().is_none() || lines.next().is_none() { return Err("PSS/E .raw too short (missing 3-line header)".into()); }
    let (h0, n0) = split_csv_arr(strip_comment(l0));
    let base_mva = pf(&h0[..n0], 1, 100.0);
    if !base_mva.is_finite() || base_mva <= 0.0 { return Err("invalid PSS/E base_mva".into()); }
    let est = (raw.len() / 200).clamp(16, 1_048_576);

    let (mut buses, mut id_map, mut ref_bus_idx) = (Vec::with_capacity(est), HashMap::with_capacity(est), 0usize);
    while let Some(l) = next_rec(&mut lines) {
        let (f, nf) = split_csv_arr(l);
        if nf < 4 { continue; }
        let (id, btype) = (pi(&f[..nf], 0, 0) as u32, match pi(&f[..nf], 3, 1) { 1 => BusType::Pq, 2 => BusType::Pv, 3 => BusType::Ref, _ => continue });
        let idx = buses.len(); if btype == BusType::Ref { ref_bus_idx = idx; } id_map.insert(id, idx);
        let (vm, va_deg, vmax, vmin) = (pf(&f[..nf], 7, 1.0), pf(&f[..nf], 8, 0.0), pf(&f[..nf], 9, 1.1), pf(&f[..nf], 10, 0.9));
        buses.push(Bus { id, bus_type: btype, pd: 0.0, qd: 0.0, gs: 0.0, bs: 0.0, vm_init: vm, va_init: va_deg.to_radians(), vmin: vmin.min(vmax), vmax: vmax.max(vmin), base_kv: pf(&f[..nf], 2, 138.0) });
    }
    if buses.is_empty() { return Err("PSS/E .raw contains zero buses".into()); }
    while let Some(l) = next_rec(&mut lines) {
        let (f, nf) = split_csv_arr(l);
        if nf >= 7 && pi(&f[..nf], 2, 1) > 0 { if let Some(&bi) = id_map.get(&(pi(&f[..nf], 0, 0) as u32)) {
            buses[bi].pd += pf(&f[..nf], 5, 0.0) / base_mva; buses[bi].qd += pf(&f[..nf], 6, 0.0) / base_mva;
            if nf >= 11 { buses[bi].gs += pf(&f[..nf], 9, 0.0) / base_mva; buses[bi].bs += pf(&f[..nf], 10, 0.0) / base_mva; }
        } }
    }
    while let Some(l) = next_rec(&mut lines) {
        let (f, nf) = split_csv_arr(l);
        if nf >= 5 && pi(&f[..nf], 2, 1) > 0 { if let Some(&bi) = id_map.get(&(pi(&f[..nf], 0, 0) as u32)) { buses[bi].gs += pf(&f[..nf], 3, 0.0) / base_mva; buses[bi].bs += pf(&f[..nf], 4, 0.0) / base_mva; } }
    }
    let mut generators = Vec::with_capacity((buses.len() / 4).max(8));
    while let Some(l) = next_rec(&mut lines) {
        let (f, nf) = split_csv_arr(l);
        if nf < 7 { continue; }
        let bid = pi(&f[..nf], 0, 0) as u32;
        let Some(&bus_idx) = id_map.get(&bid) else { continue };
        let (pg, qg) = (pf(&f[..nf], 2, 0.0) / base_mva, pf(&f[..nf], 3, 0.0) / base_mva);
        let (qmax, qmin) = (pf(&f[..nf], 4, 9999.0) / base_mva, pf(&f[..nf], 5, -9999.0) / base_mva);
        let (pmax, pmin) = (pf(&f[..nf], 16, 9999.0) / base_mva, pf(&f[..nf], 17, 0.0) / base_mva);
        generators.push(Generator { bus_idx, bus_id: bid, pg_init: pg, qg_init: qg, qmin: qmin.min(qmax), qmax: qmax.max(qmin), pmin: pmin.min(pmax), pmax: pmax.max(pmin), vg_set: pf(&f[..nf], 6, 1.0), status: pi(&f[..nf], 14, 1) > 0, c2_pu: 0.01 * base_mva * base_mva, c1_pu: 20.0 * base_mva, c0: 0.0 });
    }
    let mut branches = Vec::with_capacity(buses.len().saturating_mul(3) / 2);
    while let Some(l) = next_rec(&mut lines) {
        let (f, nf) = split_csv_arr(l);
        if nf < 6 { continue; }
        let (fid, tid) = (pi(&f[..nf], 0, 0).unsigned_abs() as u32, pi(&f[..nf], 1, 0).unsigned_abs() as u32);
        let (Some(&from_idx), Some(&to_idx)) = (id_map.get(&fid), id_map.get(&tid)) else { continue };
        let (r, x, b, st) = (pf(&f[..nf], 3, 0.0), pf(&f[..nf], 4, 0.01), pf(&f[..nf], 5, 0.0), pi(&f[..nf], 13, 1) > 0);
        if st && nf >= 13 { buses[from_idx].gs += pf(&f[..nf], 9, 0.0); buses[from_idx].bs += pf(&f[..nf], 10, 0.0); buses[to_idx].gs += pf(&f[..nf], 11, 0.0); buses[to_idx].bs += pf(&f[..nf], 12, 0.0); }
        let (g_ser, b_ser) = Branch::series_admittance(r, x);
        branches.push(Branch { from_idx, to_idx, from_id: fid, to_id: tid, r, x, b, g_ser, b_ser, tap: 1.0, shift_rad: 0.0, rate_a: pf(&f[..nf], 6, 0.0) / base_mva, angmin_rad: -std::f64::consts::FRAC_PI_3, angmax_rad: std::f64::consts::FRAC_PI_3, status: st });
    }
    while let Some(l1) = next_rec(&mut lines) {
        let (f1, n1) = split_csv_arr(l1);
        let (Some(l2), Some(l3), Some(l4)) = (next_cont(&mut lines), next_cont(&mut lines), next_cont(&mut lines)) else { break };
        if n1 < 4 { continue; }
        if pi(&f1[..n1], 2, 0) != 0 { return Err("unsupported 3-winding transformer in PSS/E .raw (K != 0)".into()); }
        let ((f2, n2), (f3, n3), (f4, n4)) = (split_csv_arr(l2), split_csv_arr(l3), split_csv_arr(l4));
        let (fid, tid) = (pi(&f1[..n1], 0, 0).unsigned_abs() as u32, pi(&f1[..n1], 1, 0).unsigned_abs() as u32);
        let (Some(&from_idx), Some(&to_idx)) = (id_map.get(&fid), id_map.get(&tid)) else { continue };
        let (cw, cz, sbase12) = (pi(&f1[..n1], 4, 1), pi(&f1[..n1], 5, 1), pf(&f2[..n2], 2, base_mva).max(1e-6));
        if cw == 3 || cz == 3 { return Err(format!("unsupported PSS/E transformer CW={cw}/CZ={cz} (only 1 or 2 supported)")); }
        let z_scale = if cz == 2 { base_mva / sbase12 } else { 1.0 };
        let (r, x) = (pf(&f2[..n2], 0, 0.0) * z_scale, pf(&f2[..n2], 1, 0.01) * z_scale);
        let (g_ser, b_ser) = Branch::series_admittance(r, x);
        let (mut w1, mut w2) = (pf(&f3[..n3], 0, 1.0), pf(&f4[..n4], 0, 1.0));
        if cw == 2 { if buses[from_idx].base_kv > 1e-6 { w1 /= buses[from_idx].base_kv; } if buses[to_idx].base_kv > 1e-6 { w2 /= buses[to_idx].base_kv; } }
        if w1.abs() <= 1e-12 { w1 = 1.0; } if w2.abs() <= 1e-12 { w2 = 1.0; }
        let tap = w1 / w2;
        branches.push(Branch { from_idx, to_idx, from_id: fid, to_id: tid, r, x, b: 0.0, g_ser, b_ser, tap, shift_rad: pf(&f3[..n3], 2, 0.0).to_radians(), rate_a: pf(&f3[..n3], 3, 0.0) / base_mva, angmin_rad: -std::f64::consts::FRAC_PI_3, angmax_rad: std::f64::consts::FRAC_PI_3, status: pi(&f1[..n1], 11, 1) > 0 });
    }
    // Skip 10 PSS/E v33 sections (Area..FACTS) to reach Switched Shunt Data (`I,MODSW,ADJM,STAT,...,BINIT`)
    for _ in 0..10 { while next_rec(&mut lines).is_some() {} }
    while let Some(l) = next_rec(&mut lines) {
        let (f, nf) = split_csv_arr(l);
        if nf >= 10 && pi(&f[..nf], 3, 1) > 0 { if let Some(&bi) = id_map.get(&(pi(&f[..nf], 0, 0) as u32)) { buses[bi].bs += pf(&f[..nf], 9, 0.0) / base_mva; } }
    }
    Ok(GridNetwork { name: name.to_string(), base_mva, ref_bus_idx, buses, generators, branches, bus_id_to_idx: id_map })
}

fn strip_comment(line: &str) -> &str {
    let mut q = None::<u8>;
    for (i, &b) in line.as_bytes().iter().enumerate() {
        if q == Some(b) { q = None; } else if q.is_none() && (b == b'\'' || b == b'"') { q = Some(b); } else if q.is_none() && b == b'/' { return line[..i].trim(); }
    }
    line.trim()
}
fn is_end_section(s: &str) -> bool { s == "0" || s.starts_with("0,") || s.starts_with("0 ") || s.starts_with("0\t") || s.eq_ignore_ascii_case("q") }
fn split_csv_arr(s: &str) -> ([&str; 32], usize) {
    let (mut out, mut n, bytes, mut i) = ([""; 32], 0usize, s.as_bytes(), 0usize);
    while i < bytes.len() && n < 32 {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        if i >= bytes.len() { break; }
        if bytes[i] == b',' { out[n] = ""; n += 1; i += 1; continue; }
        let (start, mut q) = (i, None::<u8>);
        while i < bytes.len() {
            let b = bytes[i];
            if q == Some(b) { q = None; } else if q.is_none() && (b == b'\'' || b == b'"') { q = Some(b); }
            else if q.is_none() && (b == b',' || b.is_ascii_whitespace()) { break; }
            i += 1;
        }
        out[n] = s[start..i].trim().trim_matches('\'').trim_matches('"'); n += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        if i < bytes.len() && bytes[i] == b',' { i += 1; }
    }
    (out, n)
}
fn pf(f: &[&str], idx: usize, def: f64) -> f64 { f.get(idx).and_then(|s| s.parse().ok()).unwrap_or(def) }
fn pi(f: &[&str], idx: usize, def: i64) -> i64 { f.get(idx).and_then(|s| s.parse().ok()).unwrap_or(def) }
