use crate::fas_coarsen::{CoarseHierarchy, CoarsenLevel};
use crate::nlp_model::{push_interior_eps, AcOpfModel, PrimalDualState};
use acopf_core::{AcOpfSolution, GridNetwork};
use std::collections::HashMap;

/// Prolongates coarse solution upward through `CoarseHierarchy` with closed-form 2x2 local
/// `(Delta theta_uv, Delta V_uv)` recovery on every contracted `InternalEdge` + Fenchel dispatch.
pub fn prolongate_hierarchy(
    fine_net: &GridNetwork, fine_model: &AcOpfModel<'_>, hier: &CoarseHierarchy, c_sol: &AcOpfSolution,
) -> PrimalDualState {
    let n_lvls = hier.levels.len();
    let mut vm = c_sol.vm.clone();
    let mut va = c_sol.va.clone();
    let mut pg = c_sol.pg.clone();
    let mut qg = c_sol.qg.clone();
    let mut lam_p = c_sol.kkt.as_ref().map(|k| k.lambda_p.clone());
    let mut lam_q = c_sol.kkt.as_ref().map(|k| k.lambda_q.clone());

    for l in (0..n_lvls).rev() {
        let lvl = &hier.levels[l];
        let parent_net = if l == 0 { fine_net } else { &hier.levels[l - 1].net };
        let (nvm, nva, npg, nqg, nlp, nlq) = prolongate_one_level(
            parent_net, lvl, &vm, &va, &pg, &qg, lam_p.as_deref(), lam_q.as_deref(), c_sol.metrics.max_kkt_residual,
        );
        vm = nvm; va = nva; pg = npg; qg = nqg; lam_p = nlp; lam_q = nlq;
    }

    let mut st = fine_model.initial_state();
    let (nb, ng, inv_sf) = (fine_model.nb, fine_model.active_gens.len(), 1.0 / fine_model.obj_scale);
    let ref_va = va[fine_net.ref_bus_idx];
    for i in 0..nb {
        st.x[i] = va[i] - ref_va;
        st.x[nb + i] = push_interior_eps(vm[i], fine_model.lb[nb + i], fine_model.ub[nb + i], fine_model.is_fixed[nb + i], 1e-6);
    }
    st.x[fine_net.ref_bus_idx] = 0.0;
    for (k, &gi) in fine_model.active_gens.iter().enumerate() {
        let (pi, qi) = (2 * nb + k, 2 * nb + ng + k);
        st.x[pi] = push_interior_eps(pg[gi], fine_model.lb[pi], fine_model.ub[pi], fine_model.is_fixed[pi], 1e-6);
        st.x[qi] = push_interior_eps(qg[gi], fine_model.lb[qi], fine_model.ub[qi], fine_model.is_fixed[qi], 1e-6);
    }
    if let (Some(lp), Some(lq)) = (lam_p, lam_q) {
        for i in 0..nb {
            st.lam_e[i] = lp[i] * inv_sf;
            st.lam_e[nb + i] = lq[i] * inv_sf;
        }
    }
    st
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prolongate_one_level(
    fine: &GridNetwork, lvl: &CoarsenLevel,
    c_vm: &[f64], c_va: &[f64], c_pg: &[f64], c_qg: &[f64],
    c_lp: Option<&[f64]>, c_lq: Option<&[f64]>, c_kkt: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Option<Vec<f64>>, Option<Vec<f64>>) {
    let nb = fine.buses.len();
    let (mut vm, mut va) = (vec![1.0; nb], vec![0.0; nb]);
    for i in 0..nb {
        let ci = lvl.bus_map[i];
        vm[i] = c_vm[ci].clamp(fine.buses[i].vmin, fine.buses[i].vmax);
        va[i] = c_va[ci];
    }

    // Fenchel marginal-cost disaggregation for generators sharing a coarse supernode
    let mut pg = vec![0.0; fine.generators.len()];
    let mut qg = vec![0.0; fine.generators.len()];
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for (gi, g) in fine.generators.iter().enumerate() {
        if g.status { groups.entry(lvl.bus_map[g.bus_idx]).or_default().push(gi); }
    }
    for (ci, members) in groups {
        let lmp_opt = c_lp.and_then(|v| v.get(ci).copied()).map(|l| -l);
        for gi in members {
            let (g, pg_c) = (&fine.generators[gi], c_pg[lvl.gen_map[gi]]);
            pg[gi] = match lmp_opt {
                Some(lmp) if g.c2_pu > 1e-6 && lmp.is_finite() => {
                    let unc = ((lmp - g.c1_pu) / (2.0 * g.c2_pu)).clamp(g.pmin, g.pmax);
                    if c_kkt < 1e-4 { unc } else { 0.5 * pg_c + 0.5 * unc }
                }
                _ => pg_c,
            };
            qg[gi] = c_qg[lvl.gen_map[gi]];
        }
    }

    // Closed-form 2x2 local (Delta theta_uv, Delta V_uv) recovery on every contracted InternalEdge
    let (mut p_inj, mut q_inj) = (vec![0.0; nb], vec![0.0; nb]);
    for (i, b) in fine.buses.iter().enumerate() { p_inj[i] = -b.pd; q_inj[i] = -b.qd; }
    for (gi, g) in fine.generators.iter().enumerate() {
        if g.status { p_inj[g.bus_idx] += pg[gi]; q_inj[g.bus_idx] += qg[gi]; }
    }
    for ie in &lvl.internal_edges {
        let br = &fine.branches[ie.branch_idx];
        let ci = lvl.bus_map[ie.u];
        let v_u0 = c_vm[ci];
        let v_v0 = c_vm[ci] / ie.tap;
        let v_avg = 0.5 * (v_u0 + v_v0).max(0.5);
        let dp = 0.5 * (p_inj[ie.u] - p_inj[ie.v]);
        let dq = 0.5 * (q_inj[ie.u] - q_inj[ie.v]);
        let (r, x) = (br.r, br.x);
        let d_theta = ((x * dp - r * dq) / (v_avg * v_avg)).clamp(-0.08, 0.08);
        let d_v = ((r * dp + x * dq) / v_avg).clamp(-0.04, 0.04);
        va[ie.u] = c_va[ci] + 0.5 * d_theta;
        va[ie.v] = (c_va[ci] - ie.shift_rad) - 0.5 * d_theta;
        vm[ie.u] = (v_u0 + 0.5 * d_v).clamp(fine.buses[ie.u].vmin, fine.buses[ie.u].vmax);
        vm[ie.v] = (v_v0 - 0.5 * d_v).clamp(fine.buses[ie.v].vmin, fine.buses[ie.v].vmax);
    }

    let lp = c_lp.map(|v| (0..nb).map(|i| v[lvl.bus_map[i]]).collect());
    let lq = c_lq.map(|v| (0..nb).map(|i| v[lvl.bus_map[i]]).collect());
    (vm, va, pg, qg, lp, lq)
}
