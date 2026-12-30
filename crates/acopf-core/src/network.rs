use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BusType {
    Pq = 1,
    Pv = 2,
    Ref = 3,
    Isolated = 4,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bus {
    pub id: u32,
    pub bus_type: BusType,
    pub pd: f64,
    pub qd: f64,
    pub gs: f64,
    pub bs: f64,
    pub vm_init: f64,
    pub va_init: f64,
    pub vmin: f64,
    pub vmax: f64,
    pub base_kv: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Generator {
    pub bus_idx: usize,
    pub bus_id: u32,
    pub pg_init: f64,
    pub qg_init: f64,
    pub qmin: f64,
    pub qmax: f64,
    pub pmin: f64,
    pub pmax: f64,
    pub vg_set: f64,
    pub status: bool,
    pub c2_pu: f64,
    pub c1_pu: f64,
    pub c0: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Branch {
    pub from_idx: usize,
    pub to_idx: usize,
    pub from_id: u32,
    pub to_id: u32,
    pub r: f64,
    pub x: f64,
    pub b: f64,
    pub g_ser: f64,
    pub b_ser: f64,
    pub tap: f64,
    pub shift_rad: f64,
    pub rate_a: f64,
    pub angmin_rad: f64,
    pub angmax_rad: f64,
    pub status: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridNetwork {
    pub name: String,
    pub base_mva: f64,
    pub ref_bus_idx: usize,
    pub buses: Vec<Bus>,
    pub generators: Vec<Generator>,
    pub branches: Vec<Branch>,
    pub bus_id_to_idx: HashMap<u32, usize>,
}

impl Branch {
    pub fn series_admittance(r: f64, x: f64) -> (f64, f64) {
        let (ar, ax) = (r.abs(), x.abs());
        if ar == 0.0 && ax == 0.0 { return (0.0, 0.0); }
        // Smith scaling prevents overflow/underflow in r^2 + x^2
        if ar >= ax {
            let t = x / r;
            let d = r + x * t;
            (1.0 / d, -t / d)
        } else {
            let t = r / x;
            let d = x + r * t;
            (t / d, -1.0 / d)
        }
    }

    pub fn impedance_norm(&self) -> f64 {
        self.r.hypot(self.x)
    }
}
