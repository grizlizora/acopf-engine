use crate::network::{Branch, Bus, Generator};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// Parses numeric PowerModels object keys ONCE per entry before sorting (`#32`: avoids `O(N log N)` parses).
pub fn sorted_pm_entries(obj: &Map<String, Value>) -> Vec<(u32, &str, &Value)> {
    let mut entries: Vec<(u32, &str, &Value)> = Vec::with_capacity(obj.len());
    for (k, v) in obj { entries.push((k.parse::<u32>().unwrap_or(u32::MAX), k.as_str(), v)); }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(b.1)));
    entries
}

pub fn attach_loads_and_shunts(v: &Value, map: &HashMap<u32, usize>, buses: &mut [Bus], scale: f64) {
    if let Some(loads) = v.get("load").and_then(Value::as_object) {
        for ld in loads.values() {
            if get_i64(ld, "status", 1) <= 0 { continue; }
            if let Some(&idx) = map.get(&(get_i64(ld, "load_bus", 0) as u32)) {
                buses[idx].pd += get_f64(ld, "pd", 0.0) * scale;
                buses[idx].qd += get_f64(ld, "qd", 0.0) * scale;
            }
        }
    }
    if let Some(shunts) = v.get("shunt").and_then(Value::as_object) {
        for sh in shunts.values() {
            if get_i64(sh, "status", 1) <= 0 { continue; }
            if let Some(&idx) = map.get(&(get_i64(sh, "shunt_bus", 0) as u32)) {
                buses[idx].gs += get_f64(sh, "gs", 0.0) * scale;
                buses[idx].bs += get_f64(sh, "bs", 0.0) * scale;
            }
        }
    }
}

pub fn parse_pm_gens(v: &Value, map: &HashMap<u32, usize>, scale: f64, base_mva: f64) -> Result<Vec<Generator>, String> {
    let Some(obj) = v.get("gen").and_then(Value::as_object) else { return Ok(Vec::new()); };
    let entries = sorted_pm_entries(obj);
    let mut gens = Vec::with_capacity(entries.len());
    let cm = if scale == 1.0 { 1.0 } else { base_mva };
    for (_, k, g) in entries {
        if let Some(m) = g.get("model").and_then(Value::as_i64) {
            if m != 2 { return Err(format!("unsupported PowerModels generator cost model {m} on gen {k} (only polynomial model=2 supported)")); }
        }
        let bid = get_i64(g, "gen_bus", 0) as u32;
        let Some(&bus_idx) = map.get(&bid) else { continue };
        let cost = g.get("cost").and_then(Value::as_array);
        let (c2, c1, c0) = match cost.map(|c| c.len()) {
            Some(3) => (val_f64(&cost.unwrap()[0]), val_f64(&cost.unwrap()[1]), val_f64(&cost.unwrap()[2])),
            Some(2) => (0.0, val_f64(&cost.unwrap()[0]), val_f64(&cost.unwrap()[1])),
            Some(1) => (0.0, 0.0, val_f64(&cost.unwrap()[0])),
            Some(0) | None => (0.0, 0.0, 0.0),
            Some(n) => return Err(format!("unsupported PowerModels polynomial cost degree {} on gen {k} (max degree 2)", n - 1)),
        };
        gens.push(Generator {
            bus_idx, bus_id: bid,
            pg_init: get_f64(g, "pg", 0.0) * scale, qg_init: get_f64(g, "qg", 0.0) * scale,
            qmin: get_f64(g, "qmin", -1e6) * scale, qmax: get_f64(g, "qmax", 1e6) * scale,
            pmin: get_f64(g, "pmin", 0.0) * scale, pmax: get_f64(g, "pmax", 1e6) * scale,
            vg_set: get_f64(g, "vg", 1.0), status: get_i64(g, "gen_status", 1) > 0,
            c2_pu: c2 * cm * cm, c1_pu: c1 * cm, c0,
        });
    }
    Ok(gens)
}

pub fn parse_pm_branches(v: &Value, map: &HashMap<u32, usize>, buses: &mut [Bus], scale: f64, per_unit: bool) -> Result<Vec<Branch>, String> {
    let Some(obj) = v.get("branch").and_then(Value::as_object) else { return Ok(Vec::new()); };
    let entries = sorted_pm_entries(obj);
    let mut out = Vec::with_capacity(entries.len());
    let (def_lo, def_hi) = if per_unit { (-std::f64::consts::PI, std::f64::consts::PI) } else { (-180.0, 180.0) };
    let to_rad = |a: f64| if per_unit { a } else { a.to_radians() };
    for (_, k, br) in entries {
        let (fid, tid) = (get_i64(br, "f_bus", 0) as u32, get_i64(br, "t_bus", 0) as u32);
        let (Some(&from_idx), Some(&to_idx)) = (map.get(&fid), map.get(&tid)) else { continue };
        let (r, x) = (get_f64(br, "br_r", 0.0), get_f64(br, "br_x", 0.01));
        let (g_ser, b_ser) = Branch::series_admittance(r, x);
        let raw_tap = get_f64(br, "tap", 1.0);
        let tap = if raw_tap == 0.0 { 1.0 } else { raw_tap };
        if !tap.is_finite() || tap <= 1e-12 { return Err(format!("PowerModels branch {k} invalid tap {raw_tap}")); }
        let status = get_i64(br, "br_status", 1) > 0;
        if status { buses[from_idx].gs += get_f64(br, "g_fr", 0.0); buses[to_idx].gs += get_f64(br, "g_to", 0.0); }
        out.push(Branch {
            from_idx, to_idx, from_id: fid, to_id: tid, r, x,
            b: get_f64(br, "b_fr", 0.0) + get_f64(br, "b_to", 0.0),
            g_ser, b_ser, tap,
            shift_rad: to_rad(get_f64(br, "shift", 0.0)),
            rate_a: get_f64(br, "rate_a", 0.0) * scale,
            angmin_rad: to_rad(get_f64(br, "angmin", def_lo)),
            angmax_rad: to_rad(get_f64(br, "angmax", def_hi)),
            status,
        });
    }
    Ok(out)
}

pub fn get_f64(v: &Value, key: &str, default: f64) -> f64 { v.get(key).and_then(Value::as_f64).unwrap_or(default) }
pub fn get_i64(v: &Value, key: &str, default: i64) -> i64 { v.get(key).and_then(Value::as_i64).unwrap_or(default) }
fn val_f64(v: &Value) -> f64 { v.as_f64().unwrap_or(0.0) }
