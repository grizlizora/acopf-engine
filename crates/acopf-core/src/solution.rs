pub use crate::config::{GpuMode, SolverConfig};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolveStatus {
    Optimal,
    FeasibleSuboptimal,
    MaxIterations,
    Infeasible,
    InfeasibleStall,
    NumericalFailure,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KktTriple {
    pub lambda_p: Vec<f64>,
    pub lambda_q: Vec<f64>,
    pub z_v_low: Vec<f64>,
    pub z_v_high: Vec<f64>,
    pub z_pg_low: Vec<f64>,
    pub z_pg_high: Vec<f64>,
    pub z_qg_low: Vec<f64>,
    pub z_qg_high: Vec<f64>,
    pub active_mask: Vec<bool>,
    #[serde(default)]
    pub lambda_th_f: Vec<f64>,
    #[serde(default)]
    pub lambda_th_t: Vec<f64>,
    #[serde(default)]
    pub lambda_ang_hi: Vec<f64>,
    #[serde(default)]
    pub lambda_ang_lo: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveMetrics {
    pub status: SolveStatus,
    pub objective_cost: f64,
    #[serde(default)]
    pub iterations_coarse_ipm: usize,
    pub iterations_ipm: usize,
    pub iterations_pdas: usize,
    pub wall_time_ms: f64,
    pub max_p_mismatch: f64,
    pub max_q_mismatch: f64,
    pub max_kkt_residual: f64,
    pub td_compressed_buses: usize,
    pub warmstart_gate: String,
    pub woodbury_updates: usize,
    pub anti_cycle_rollbacks: usize,
    #[serde(default)]
    pub nnz_l: usize,
    #[serde(default)]
    pub p6_reflux_drift_i128: i128,
    #[serde(default)]
    pub p7_snb_activations: usize,
    #[serde(default)]
    pub p7_min_ipr: f64,
    #[serde(default)]
    pub p7_load_shed_fraction: f64,
}

/// Certified rigorous global dual lower bound produced by Plugin P1+H1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualCertificate {
    pub c_dual_safe: f64,
    pub c_primal: f64,
    pub optimality_gap_pct: f64,
    pub h1_harmonic_norm: f64,
    pub neg_lmp_edges: usize,
    pub n_trees: usize,
    pub farkas_ray_detected: bool,
    pub valid_lower_bound: bool,
}

/// Per-branch AC power flow, loading percentage, and I^2R / I^2X losses in physical MW / MVAr.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchFlowReport {
    pub branch_idx: usize, pub from_bus: u32, pub to_bus: u32,
    pub pf_mw: f64, pub qf_mvar: f64, pub pt_mw: f64, pub qt_mvar: f64,
    pub loading_pct: f64, pub p_loss_mw: f64, pub q_loss_mvar: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcOpfSolution {
    pub vm: Vec<f64>,
    pub va: Vec<f64>,
    pub pg: Vec<f64>,
    pub qg: Vec<f64>,
    #[serde(default)]
    pub lmp_p_per_mwh: Vec<f64>,
    #[serde(default)]
    pub lmp_q_per_mvar: Vec<f64>,
    #[serde(default)]
    pub branch_flows: Vec<BranchFlowReport>,
    #[serde(default)]
    pub total_p_loss_mw: f64,
    #[serde(default)]
    pub total_q_loss_mvar: f64,
    pub kkt: Option<KktTriple>,
    pub metrics: SolveMetrics,
    #[serde(default)]
    pub dual_certificate: Option<DualCertificate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub feasible: bool,
    pub has_nan_or_inf: bool,
    pub max_p_mismatch: f64,
    pub mean_p_mismatch: f64,
    pub max_q_mismatch: f64,
    pub mean_q_mismatch: f64,
    pub max_vm_violation: f64,
    pub max_pg_violation: f64,
    pub max_qg_violation: f64,
    pub max_thermal_violation: f64,
    pub max_angle_violation: f64,
    pub ref_angle_violation: f64,
    pub total_cost: f64,
    pub worst_bus_id: u32,
    pub worst_branch_idx: Option<usize>,
    pub failure_reasons: Vec<String>,
}
