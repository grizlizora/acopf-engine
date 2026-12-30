use crate::network::{Branch, Bus, BusType, Generator, GridNetwork};
use crate::parser_matpower_builders::{apply_gencost_row, push_branch_row, push_gen_row};
use crate::parser_matpower_sections::{stream_matpower, SectionKind};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor};
use std::path::Path;

/// 1-pass streaming MATPOWER v2 file parser (`BufReader` 64 KiB, pre-sized from file size, `#32`).
pub fn parse_matpower_file<P: AsRef<Path>>(path: P) -> Result<GridNetwork, String> {
    let file = File::open(path.as_ref())
        .map_err(|e| format!("failed reading {}: {e}", path.as_ref().display()))?;
    let bytes_hint = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    parse_matpower_reader(BufReader::with_capacity(65_536, file), bytes_hint)
}

pub fn parse_matpower_str(content: &str) -> Result<GridNetwork, String> {
    parse_matpower_reader(Cursor::new(content.as_bytes()), content.len())
}

#[derive(Default)]
struct DeferredRows { vals: Vec<f64>, offs: Vec<usize> }
impl DeferredRows {
    fn push(&mut self, r: &[f64]) {
        if self.offs.is_empty() { self.offs.push(0); }
        self.vals.extend_from_slice(r);
        self.offs.push(self.vals.len());
    }
    fn iter(&self) -> impl Iterator<Item = &[f64]> {
        self.offs.windows(2).map(|w| &self.vals[w[0]..w[1]])
    }
}

fn parse_matpower_reader<R: BufRead>(reader: R, bytes_hint: usize) -> Result<GridNetwork, String> {
    let est_buses = (bytes_hint / 180).clamp(16, 1_048_576);
    let mut buses: Vec<Bus> = Vec::with_capacity(est_buses);
    let mut bus_map: HashMap<u32, usize> = HashMap::with_capacity(est_buses);
    let mut ref_idx: Option<usize> = None;
    let mut generators: Vec<Generator> = Vec::with_capacity((est_buses / 4).max(8));
    let mut gen_raw_to_kept: Vec<Option<usize>> = Vec::with_capacity((est_buses / 4).max(8));
    let mut branches: Vec<Branch> = Vec::with_capacity(est_buses.saturating_mul(3) / 2);
    let mut cost_idx = 0usize;
    let (mut def_gen, mut def_br, mut def_cost) = (DeferredRows::default(), DeferredRows::default(), DeferredRows::default());

    let (name, base_mva, has_bus, has_gen, has_br) = stream_matpower(reader, |sec, r, bm| {
        match sec {
            SectionKind::Bus => push_bus_row(r, bm, &mut buses, &mut bus_map, &mut ref_idx),
            SectionKind::Gen => {
                if !buses.is_empty() && def_gen.offs.is_empty() {
                    push_gen_row(r, &bus_map, bm, gen_raw_to_kept.len(), &mut generators, &mut gen_raw_to_kept)
                } else { def_gen.push(r); Ok(()) }
            }
            SectionKind::Branch => {
                if !buses.is_empty() && def_br.offs.is_empty() {
                    push_branch_row(r, &bus_map, bm, branches.len(), &mut branches)
                } else { def_br.push(r); Ok(()) }
            }
            SectionKind::GenCost => {
                if !generators.is_empty() && def_gen.offs.is_empty() && def_cost.offs.is_empty() {
                    let res = if let Some(&Some(gi)) = gen_raw_to_kept.get(cost_idx) {
                        apply_gencost_row(r, bm, cost_idx, &mut generators[gi])
                    } else { Ok(()) };
                    cost_idx += 1;
                    res
                } else { def_cost.push(r); Ok(()) }
            }
        }
    })?;

    if !(base_mva > 0.0 && base_mva.is_finite()) { return Err(format!("invalid baseMVA: {base_mva}")); }
    if !has_bus { return Err("MATPOWER matrix `mpc.bus` not found or unclosed".into()); }
    if !has_gen { return Err("MATPOWER matrix `mpc.gen` not found or unclosed".into()); }
    if !has_br { return Err("MATPOWER matrix `mpc.branch` not found or unclosed".into()); }

    for r in def_gen.iter() { push_gen_row(r, &bus_map, base_mva, gen_raw_to_kept.len(), &mut generators, &mut gen_raw_to_kept)?; }
    for r in def_br.iter() { push_branch_row(r, &bus_map, base_mva, branches.len(), &mut branches)?; }
    for r in def_cost.iter() {
        if let Some(&Some(gi)) = gen_raw_to_kept.get(cost_idx) { apply_gencost_row(r, base_mva, cost_idx, &mut generators[gi])?; }
        cost_idx += 1;
    }
    Ok(GridNetwork { name, base_mva, ref_bus_idx: ref_idx.unwrap_or(0), buses, generators, branches, bus_id_to_idx: bus_map })
}

fn push_bus_row(
    r: &[f64], base_mva: f64, buses: &mut Vec<Bus>, map: &mut HashMap<u32, usize>, ref_idx: &mut Option<usize>,
) -> Result<(), String> {
    if r.len() < 13 { return Err(format!("bus row expected >=13 cols, got {}", r.len())); }
    let btype = match r[1].round() as i32 { 1 => BusType::Pq, 2 => BusType::Pv, 3 => BusType::Ref, _ => BusType::Isolated };
    if btype == BusType::Isolated { return Ok(()); }
    let id = r[0].round() as u32;
    let idx = buses.len();
    if btype == BusType::Ref && ref_idx.is_none() { *ref_idx = Some(idx); }
    map.insert(id, idx);
    buses.push(Bus {
        id, bus_type: btype, pd: r[2] / base_mva, qd: r[3] / base_mva, gs: r[4] / base_mva, bs: r[5] / base_mva,
        vm_init: r[7], va_init: r[8].to_radians(), base_kv: r[9], vmax: r[11], vmin: r[12],
    });
    Ok(())
}
