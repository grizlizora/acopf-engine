use acopf_core::GridNetwork;

#[derive(Debug, Clone, Copy)]
pub enum IneqKind {
    ThermalFrom { branch_idx: usize, active_pos: usize, th_scale: f64, th_rhs: f64 },
    ThermalTo { branch_idx: usize, active_pos: usize, th_scale: f64, th_rhs: f64 },
    AngleUpper { branch_idx: usize, limit: f64 },
    AngleLower { branch_idx: usize, limit: f64 },
}

#[derive(Debug, Clone)]
pub struct AcOpfModel<'a> {
    pub net: &'a GridNetwork, pub nb: usize, pub active_gens: Vec<usize>, pub active_branches: Vec<usize>,
    pub nx: usize, pub me: usize, pub mi: usize, pub ineqs: Vec<IneqKind>,
    pub je_branch_offset: usize, pub ji_ptr: Vec<usize>,
    pub lb: Vec<f64>, pub ub: Vec<f64>, pub has_lb: Vec<bool>, pub has_ub: Vec<bool>, pub is_fixed: Vec<bool>,
    pub obj_scale: f64, pub narrow_corridor_tol: f64,
}

#[derive(Debug, Clone)]
pub struct PrimalDualState {
    pub x: Vec<f64>, pub lam_e: Vec<f64>, pub lam_i: Vec<f64>,
    pub s_i: Vec<f64>, pub z_l: Vec<f64>, pub z_u: Vec<f64>,
}

/// Owned reusable AC-OPF model metadata (`10E.1` / `#15`): zero-alloc bind/unbind across T&D FAS iterations.
#[derive(Debug, Clone)]
pub struct CoreModelData {
    pub nb: usize, pub active_gens: Vec<usize>, pub active_branches: Vec<usize>, pub nx: usize, pub me: usize, pub mi: usize,
    pub ineqs: Vec<IneqKind>, pub je_branch_offset: usize, pub ji_ptr: Vec<usize>,
    pub lb: Vec<f64>, pub ub: Vec<f64>, pub has_lb: Vec<bool>, pub has_ub: Vec<bool>, pub is_fixed: Vec<bool>,
    pub obj_scale: f64, pub narrow_corridor_tol: f64,
}
impl CoreModelData {
    pub fn bind(self, net: &GridNetwork) -> AcOpfModel<'_> {
        let Self { nb, active_gens, active_branches, nx, me, mi, ineqs, je_branch_offset, ji_ptr, lb, ub, has_lb, has_ub, is_fixed, obj_scale, narrow_corridor_tol } = self;
        AcOpfModel { net, nb, active_gens, active_branches, nx, me, mi, ineqs, je_branch_offset, ji_ptr, lb, ub, has_lb, has_ub, is_fixed, obj_scale, narrow_corridor_tol }
    }
}
impl<'a> AcOpfModel<'a> {
    pub fn into_data(self) -> CoreModelData {
        let Self { nb, active_gens, active_branches, nx, me, mi, ineqs, je_branch_offset, ji_ptr, lb, ub, has_lb, has_ub, is_fixed, obj_scale, narrow_corridor_tol, .. } = self;
        CoreModelData { nb, active_gens, active_branches, nx, me, mi, ineqs, je_branch_offset, ji_ptr, lb, ub, has_lb, has_ub, is_fixed, obj_scale, narrow_corridor_tol }
    }
    pub fn new(net: &'a GridNetwork) -> Self {
        let nb = net.buses.len();
        let active_gens: Vec<usize> = net.generators.iter().enumerate().filter(|(_, g)| g.status).map(|(i, _)| i).collect();
        let active_branches: Vec<usize> = net.branches.iter().enumerate().filter(|(_, b)| b.status).map(|(i, _)| i).collect();
        let (ng, nx, me) = (active_gens.len(), 2 * nb + 2 * active_gens.len(), 2 * nb + 1);
        let ineqs = collect_ineqs(net, &active_branches);
        let mi = ineqs.len();
        // Precompute exact fixed-slot Jacobian offsets (`#15`)
        let shunt_nnz: usize = net.buses.iter().map(|b| usize::from(b.gs != 0.0) + usize::from(b.bs != 0.0)).sum();
        let je_branch_offset = shunt_nnz + 1 + 2 * ng;
        let mut ji_ptr = Vec::with_capacity(mi + 1);
        ji_ptr.push(0);
        for &kind in &ineqs {
            let add = match kind { IneqKind::ThermalFrom { .. } | IneqKind::ThermalTo { .. } => 4, _ => 2 };
            ji_ptr.push(*ji_ptr.last().unwrap() + add);
        }
        let (mut lb, mut ub) = (vec![f64::NEG_INFINITY; nx], vec![f64::INFINITY; nx]);
        let (mut has_lb, mut has_ub, mut is_fixed) = (vec![false; nx], vec![false; nx], vec![false; nx]);
        let mut q_spans: Vec<f64> = active_gens.iter()
            .map(|&gi| (net.generators[gi].qmax - net.generators[gi].qmin).abs())
            .filter(|&s| s > 1e-12 && s.is_finite()).collect();
        q_spans.sort_unstable_by(f64::total_cmp);
        let tol = 1e-8 * q_spans.get(q_spans.len() / 2).copied().unwrap_or(1.0).max(1.0);
        for (i, bus) in net.buses.iter().enumerate() {
            set_box(nb + i, bus.vmin, bus.vmax, tol, &mut lb, &mut ub, &mut has_lb, &mut has_ub, &mut is_fixed);
        }
        let mut max_grad = 1.0f64;
        for (k, &gi) in active_gens.iter().enumerate() {
            let g = &net.generators[gi];
            set_box(2 * nb + k, g.pmin, g.pmax, tol, &mut lb, &mut ub, &mut has_lb, &mut has_ub, &mut is_fixed);
            set_box(2 * nb + ng + k, g.qmin, g.qmax, tol, &mut lb, &mut ub, &mut has_lb, &mut has_ub, &mut is_fixed);
            max_grad = max_grad.max((2.0 * g.c2_pu * 0.5 * (if g.pmin < 0.0 && g.pmax > 0.0 { g.pmin.abs() + g.pmax.abs() } else { g.pmin + g.pmax }) + g.c1_pu).abs());
        }
        Self {
            net, nb, active_gens, active_branches, nx, me, mi, ineqs, je_branch_offset, ji_ptr,
            lb, ub, has_lb, has_ub, is_fixed, obj_scale: (max_grad / 10.0).max(1.0), narrow_corridor_tol: tol,
        }
    }

    pub fn initial_state(&self) -> PrimalDualState {
        let mut x = vec![0.0; self.nx];
        let ng = self.active_gens.len();
        for (i, bus) in self.net.buses.iter().enumerate() {
            let v0 = if bus.vm_init.is_finite() && bus.vm_init > 0.5 { bus.vm_init } else { 1.0 };
            x[self.nb + i] = push_interior(v0, self.lb[self.nb + i], self.ub[self.nb + i], self.is_fixed[self.nb + i]);
        }
        crate::ipm_init::relax_gauge_harmonic(self, &mut x);
        for (k, &gi) in self.active_gens.iter().enumerate() {
            let g = &self.net.generators[gi];
            let (pi, qi) = (2 * self.nb + k, 2 * self.nb + ng + k);
            x[pi] = push_interior(0.5 * (g.pmin + g.pmax), self.lb[pi], self.ub[pi], self.is_fixed[pi]);
            x[qi] = push_interior(0.5 * (g.qmin + g.qmax), self.lb[qi], self.ub[qi], self.is_fixed[qi]);
        }
        let (mut z_l, mut z_u) = (vec![0.0; self.nx], vec![0.0; self.nx]);
        for i in 0..self.nx { if !self.is_fixed[i] { if self.has_lb[i] { z_l[i] = 1.0; } if self.has_ub[i] { z_u[i] = 1.0; } } }
        PrimalDualState { x, lam_e: vec![0.0; self.me], lam_i: vec![1.0; self.mi], s_i: vec![0.5; self.mi], z_l, z_u }
    }
}
fn collect_ineqs(net: &GridNetwork, active_branches: &[usize]) -> Vec<IneqKind> {
    let mut ineqs = Vec::new();
    for (active_pos, &e) in active_branches.iter().enumerate() {
        let br = &net.branches[e];
        if br.rate_a > 0.0 && br.rate_a.is_finite() {
            let (th_scale, th_rhs) = (1.0 / (br.rate_a * br.rate_a), 1.0);
            ineqs.push(IneqKind::ThermalFrom { branch_idx: e, active_pos, th_scale, th_rhs });
            ineqs.push(IneqKind::ThermalTo { branch_idx: e, active_pos, th_scale, th_rhs });
        }
        if br.angmax_rad < std::f64::consts::PI - 1e-3 { ineqs.push(IneqKind::AngleUpper { branch_idx: e, limit: br.angmax_rad }); }
        if br.angmin_rad > -std::f64::consts::PI + 1e-3 { ineqs.push(IneqKind::AngleLower { branch_idx: e, limit: br.angmin_rad }); }
    }
    ineqs
}

#[allow(clippy::too_many_arguments)]
fn set_box(idx: usize, l: f64, u: f64, tol: f64, lb: &mut [f64], ub: &mut [f64], has_lb: &mut [bool], has_ub: &mut [bool], fixed: &mut [bool]) {
    lb[idx] = l; ub[idx] = u; has_lb[idx] = l.is_finite(); has_ub[idx] = u.is_finite();
    if has_lb[idx] && has_ub[idx] && (u - l).abs() <= tol { fixed[idx] = true; }
}

pub fn push_interior(val: f64, l: f64, u: f64, fixed: bool) -> f64 {
    if fixed || u - l <= 1e-7 { return 0.5 * (l + u); }
    let margin = (0.05 * (u - l)).min(0.1);
    val.clamp(l + margin, u - margin)
}

pub fn push_interior_eps(val: f64, l: f64, u: f64, fixed: bool, eps: f64) -> f64 {
    if fixed || u - l <= 2.0 * eps { return 0.5 * (l + u); }
    let m = eps.min(0.05 * (u - l));
    val.clamp(l + m, u - m)
}
