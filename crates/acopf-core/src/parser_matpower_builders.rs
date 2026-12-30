use crate::network::{Branch, Generator};
use std::collections::HashMap;

pub fn push_gen_row(
    r: &[f64], bus_map: &HashMap<u32, usize>, base_mva: f64, raw_idx: usize,
    gens: &mut Vec<Generator>, raw_to_kept: &mut Vec<Option<usize>>,
) -> Result<(), String> {
    if r.len() < 10 || !r.iter().all(|v| v.is_finite()) {
        return Err(format!("gen row {raw_idx} invalid length {} or non-finite value", r.len()));
    }
    let bus_id = r[0].round() as u32;
    let Some(&bus_idx) = bus_map.get(&bus_id) else {
        raw_to_kept.push(None);
        return Ok(());
    };
    raw_to_kept.push(Some(gens.len()));
    gens.push(Generator {
        bus_idx, bus_id, pg_init: r[1] / base_mva, qg_init: r[2] / base_mva,
        qmax: r[3] / base_mva, qmin: r[4] / base_mva, vg_set: r[5], status: r[7] > 0.0,
        pmax: r[8] / base_mva, pmin: r[9] / base_mva, c2_pu: 0.0, c1_pu: 0.0, c0: 0.0,
    });
    Ok(())
}

pub fn apply_gencost_row(r: &[f64], base_mva: f64, idx: usize, g: &mut Generator) -> Result<(), String> {
    if r.len() < 4 || !r.iter().all(|v| v.is_finite()) {
        return Err(format!("gencost row {idx} invalid length {} or non-finite value", r.len()));
    }
    let model = r[0].round() as i32;
    if model != 2 {
        return Err(format!("gencost row {idx} uses unsupported model={model} (only polynomial model=2 supported)"));
    }
    let (c2, c1, c0) = match r[3].round() as usize {
        3 if r.len() >= 7 => (r[4] * base_mva * base_mva, r[5] * base_mva, r[6]),
        2 if r.len() >= 6 => (0.0, r[4] * base_mva, r[5]),
        1 if r.len() >= 5 => (0.0, 0.0, r[4]),
        n => return Err(format!("gencost row {idx} invalid polynomial order n={n} with {} cols", r.len())),
    };
    g.c2_pu = c2; g.c1_pu = c1; g.c0 = c0;
    Ok(())
}

pub fn push_branch_row(
    r: &[f64], bus_map: &HashMap<u32, usize>, base_mva: f64, idx: usize, branches: &mut Vec<Branch>,
) -> Result<(), String> {
    if r.len() < 11 || !r.iter().all(|v| v.is_finite()) {
        return Err(format!("branch row {idx} invalid length {} or non-finite value", r.len()));
    }
    let (from_id, to_id) = (r[0].round() as u32, r[1].round() as u32);
    let (Some(&from_idx), Some(&to_idx)) = (bus_map.get(&from_id), bus_map.get(&to_id)) else {
        return Ok(());
    };
    let (g_ser, b_ser) = Branch::series_admittance(r[2], r[3]);
    let tap = if r[8] == 0.0 { 1.0 } else { r[8] };
    if tap <= 1e-12 { return Err(format!("branch row {idx} invalid tap {}", r[8])); }
    let (angmin, angmax) = if r.len() >= 13 && !(r[11] == 0.0 && r[12] == 0.0) {
        (r[11], r[12])
    } else { (-360.0, 360.0) };
    branches.push(Branch {
        from_idx, to_idx, from_id, to_id, r: r[2], x: r[3], b: r[4], g_ser, b_ser, tap,
        shift_rad: r[9].to_radians(), rate_a: r[5] / base_mva,
        angmin_rad: angmin.to_radians(), angmax_rad: angmax.to_radians(), status: r[10] > 0.0,
    });
    Ok(())
}
