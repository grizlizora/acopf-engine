use crate::network::{Bus, BusType, GridNetwork};
use crate::parser_json_pm::{
    attach_loads_and_shunts, get_f64, get_i64, parse_pm_branches, parse_pm_gens, sorted_pm_entries,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

pub fn to_json_pretty<T: Serialize>(value: &T) -> Result<String, String> {
    serde_json::to_string_pretty(value).map_err(|e| format!("JSON serialize error: {e}"))
}

fn validate_canonical(net: GridNetwork) -> Result<GridNetwork, String> {
    if !(net.base_mva > 0.0 && net.base_mva.is_finite()) { return Err(format!("invalid baseMVA: {}", net.base_mva)); }
    let nb = net.buses.len();
    if nb > 0 && net.ref_bus_idx >= nb { return Err(format!("ref_bus_idx {} out of range (nb={nb})", net.ref_bus_idx)); }
    for (i, b) in net.buses.iter().enumerate() {
        if ![b.pd, b.qd, b.gs, b.bs, b.vm_init, b.va_init, b.vmin, b.vmax, b.base_kv].iter().all(|v| v.is_finite()) { return Err(format!("bus {i} contains non-finite float")); }
    }
    for (g, gen) in net.generators.iter().enumerate() {
        if gen.bus_idx >= nb { return Err(format!("generator {g} bus_idx {} >= nb ({nb})", gen.bus_idx)); }
        if ![gen.pg_init, gen.qg_init, gen.qmin, gen.qmax, gen.pmin, gen.pmax, gen.vg_set, gen.c2_pu, gen.c1_pu, gen.c0].iter().all(|v| v.is_finite()) { return Err(format!("generator {g} contains non-finite float")); }
    }
    for (e, br) in net.branches.iter().enumerate() {
        if br.from_idx >= nb || br.to_idx >= nb { return Err(format!("branch {e} endpoint out of range (nb={nb})")); }
        if ![br.r, br.x, br.b, br.g_ser, br.b_ser, br.tap, br.shift_rad, br.rate_a, br.angmin_rad, br.angmax_rad].iter().all(|v| v.is_finite()) { return Err(format!("branch {e} contains non-finite float")); }
        if br.tap <= 1e-12 { return Err(format!("branch {e} invalid tap {}", br.tap)); }
    }
    Ok(net)
}

/// Parses either canonical `GridNetwork` JSON or PowerModels JSON (`#32`: guards direct struct parse with `"buses"`).
pub fn from_json_str(raw: &str) -> Result<GridNetwork, String> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    if raw.contains("\"buses\"") {
        if let Ok(net) = serde_json::from_str::<GridNetwork>(raw) {
            return validate_canonical(net);
        }
    }
    let val: Value = serde_json::from_str(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    from_json_value(&val)
}

/// Zero-re-stringify parser directly from a `serde_json::Value` (`#32`).
pub fn from_json_value(v: &Value) -> Result<GridNetwork, String> {
    if v.get("buses").is_some() && v.get("branches").is_some() {
        if let Ok(net) = GridNetwork::deserialize(v) {
            return validate_canonical(net);
        }
    }
    parse_powermodels_json(v)
}

fn parse_powermodels_json(v: &Value) -> Result<GridNetwork, String> {
    let base_mva = v.get("baseMVA").and_then(Value::as_f64).unwrap_or(100.0);
    if !(base_mva > 0.0 && base_mva.is_finite()) { return Err(format!("invalid baseMVA: {base_mva}")); }
    let name = v.get("name").and_then(Value::as_str).unwrap_or("json_case").to_string();
    let per_unit = v.get("per_unit").and_then(Value::as_bool).unwrap_or(true);
    let scale = if per_unit { 1.0 } else { 1.0 / base_mva };

    let bus_obj = v.get("bus").and_then(Value::as_object).ok_or("missing `bus` object")?;
    let entries = sorted_pm_entries(bus_obj);
    let mut buses = Vec::with_capacity(entries.len());
    let mut bus_id_to_idx = HashMap::with_capacity(entries.len());
    let mut ref_bus_idx = 0usize;
    for (key_id, _, b) in entries {
        let btype = match get_i64(b, "bus_type", 1) {
            1 => BusType::Pq,
            2 => BusType::Pv,
            3 => BusType::Ref,
            _ => continue,
        };
        let id = get_i64(b, "bus_i", i64::from(key_id)) as u32;
        let idx = buses.len();
        if btype == BusType::Ref { ref_bus_idx = idx; }
        bus_id_to_idx.insert(id, idx);
        let raw_va = get_f64(b, "va", 0.0);
        buses.push(Bus {
            id, bus_type: btype,
            pd: get_f64(b, "pd", 0.0) * scale, qd: get_f64(b, "qd", 0.0) * scale,
            gs: get_f64(b, "gs", 0.0) * scale, bs: get_f64(b, "bs", 0.0) * scale,
            vm_init: get_f64(b, "vm", 1.0), va_init: if per_unit { raw_va } else { raw_va.to_radians() },
            vmin: get_f64(b, "vmin", 0.9), vmax: get_f64(b, "vmax", 1.1), base_kv: get_f64(b, "base_kv", 1.0),
        });
    }
    attach_loads_and_shunts(v, &bus_id_to_idx, &mut buses, scale);
    let generators = parse_pm_gens(v, &bus_id_to_idx, scale, base_mva)?;
    let branches = parse_pm_branches(v, &bus_id_to_idx, &mut buses, scale, per_unit)?;
    validate_canonical(GridNetwork { name, base_mva, ref_bus_idx, buses, generators, branches, bus_id_to_idx })
}
