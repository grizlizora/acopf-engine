use crate::branch_physics::{branch_flows, BranchFlow};
use crate::network::GridNetwork;
use crate::solution::{AcOpfSolution, BranchFlowReport};
use rayon::prelude::*;
use std::fmt::Write;

/// Populates user-facing positive LMPs (`+LMP = -kkt.lambda_p / base_mva`) and per-branch MW/MVAr flows
/// & total network losses (`include_flows = None` defaults `true` for `nb <= 10_000`).
pub fn populate_user_outputs(net: &GridNetwork, sol: &mut AcOpfSolution, include_flows: Option<bool>) {
    populate_user_outputs_with_flows(net, sol, include_flows, None);
}

/// Populates `+LMP` and branch flow reports using optional precomputed (e.g. GPU-batched) `BranchFlow`s.
pub fn populate_user_outputs_with_flows(
    net: &GridNetwork, sol: &mut AcOpfSolution, include_flows: Option<bool>, precomputed: Option<&[BranchFlow]>,
) {
    let (nb, base_mva) = (net.buses.len(), net.base_mva.max(1e-9));
    if sol.lmp_p_per_mwh.len() != nb || sol.lmp_q_per_mvar.len() != nb {
        if let Some(kkt) = &sol.kkt {
            if kkt.lambda_p.len() == nb && kkt.lambda_q.len() == nb {
                if nb >= 10_000 {
                    sol.lmp_p_per_mwh = kkt.lambda_p.par_iter().map(|&v| -v / base_mva).collect();
                    sol.lmp_q_per_mvar = kkt.lambda_q.par_iter().map(|&v| -v / base_mva).collect();
                } else {
                    sol.lmp_p_per_mwh = kkt.lambda_p.iter().map(|&v| -v / base_mva).collect();
                    sol.lmp_q_per_mvar = kkt.lambda_q.iter().map(|&v| -v / base_mva).collect();
                }
            }
        }
    }
    let want_flows = include_flows.unwrap_or(nb <= 10_000);
    if !want_flows || sol.vm.len() != nb || sol.va.len() != nb {
        sol.branch_flows.clear();
        sol.total_p_loss_mw = 0.0;
        sol.total_q_loss_mvar = 0.0;
        return;
    }
    let (mut flows, mut tot_p, mut tot_q) = (Vec::with_capacity(net.branches.len()), 0.0f64, 0.0f64);
    for (e, br) in net.branches.iter().enumerate() {
        if !br.status || br.from_idx >= nb || br.to_idx >= nb || !br.tap.is_finite() || br.tap <= 1e-12 { continue; }
        let fl = precomputed.and_then(|p| p.get(e).copied()).unwrap_or_else(|| {
            branch_flows(br, sol.vm[br.from_idx], sol.vm[br.to_idx], sol.va[br.from_idx], sol.va[br.to_idx])
        });
        let (pf, qf, pt, qt) = (fl.p_f * base_mva, fl.q_f * base_mva, fl.p_t * base_mva, fl.q_t * base_mva);
        let (p_loss, q_loss) = (pf + pt, qf + qt);
        tot_p += p_loss; tot_q += q_loss;
        let s_max = fl.p_f.hypot(fl.q_f).max(fl.p_t.hypot(fl.q_t));
        let loading_pct = if br.rate_a > 0.0 { 100.0 * s_max / br.rate_a } else { 0.0 };
        flows.push(BranchFlowReport {
            branch_idx: e, from_bus: br.from_id, to_bus: br.to_id,
            pf_mw: pf, qf_mvar: qf, pt_mw: pt, qt_mvar: qt,
            loading_pct, p_loss_mw: p_loss, q_loss_mvar: q_loss,
        });
    }
    sol.branch_flows = flows;
    sol.total_p_loss_mw = tot_p;
    sol.total_q_loss_mvar = tot_q;
}

/// Deterministic CSV export of bus voltages/LMPs, generator dispatches, and branch flows.
pub fn solution_to_csv(net: &GridNetwork, sol: &AcOpfSolution) -> String {
    let mut out = String::with_capacity(net.buses.len() * 64 + net.branches.len() * 80);
    let base_mva = net.base_mva;
    let _ = writeln!(out, "section,index,id_a,id_b,v1,v2,v3,v4,v5,v6");
    for (i, b) in net.buses.iter().enumerate() {
        let lp = sol.lmp_p_per_mwh.get(i).copied().unwrap_or(0.0);
        let lq = sol.lmp_q_per_mvar.get(i).copied().unwrap_or(0.0);
        let vm = sol.vm.get(i).copied().unwrap_or(0.0);
        let va = sol.va.get(i).copied().unwrap_or(0.0).to_degrees();
        let _ = writeln!(out, "bus,{i},{},0,{vm:.8},{va:.6},{lp:.6},{lq:.6},{:.4},{:.4}", b.id, b.pd * base_mva, b.qd * base_mva);
    }
    for (g, gen) in net.generators.iter().enumerate() {
        let pg = sol.pg.get(g).copied().unwrap_or(0.0) * base_mva;
        let qg = sol.qg.get(g).copied().unwrap_or(0.0) * base_mva;
        let _ = writeln!(out, "gen,{g},{},0,{pg:.6},{qg:.6},{:.6},{:.6},{:.6},{:.6}",
            gen.bus_id, gen.pmin * base_mva, gen.pmax * base_mva, gen.qmin * base_mva, gen.qmax * base_mva);
    }
    for bf in &sol.branch_flows {
        let _ = writeln!(out, "branch,{},{},{},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6}",
            bf.branch_idx, bf.from_bus, bf.to_bus, bf.pf_mw, bf.qf_mvar, bf.pt_mw, bf.qt_mvar, bf.loading_pct, bf.p_loss_mw);
    }
    out
}
