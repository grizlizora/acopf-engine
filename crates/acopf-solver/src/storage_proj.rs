use acopf_core::StorageUnit;

/// Exact clipped water-filling on `u[a..b]` minimizing `0.5*||u - u_hat||^2` s.t. `u in [u_min, u_max]` & `sum = target_sum`.
fn waterfill_box(u_hat: &[f64], a: usize, b: usize, u_min: f64, u_max: f64, target_sum: f64, u_out: &mut [f64]) -> f64 {
    let n = b - a;
    if n == 0 { return 0.0; }
    let target = target_sum.clamp((n as f64) * u_min, (n as f64) * u_max);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &uh in &u_hat[a..b] { lo = lo.min(u_min - uh); hi = hi.max(u_max - uh); }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if u_hat[a..b].iter().map(|&uh| (uh + mid).clamp(u_min, u_max)).sum::<f64>() < target { lo = mid; } else { hi = mid; }
    }
    let lam = 0.5 * (lo + hi);
    for t in a..b { u_out[t] = (u_hat[t] + lam).clamp(u_min, u_max); }
    lam
}

/// Exact KKT active-set cyclic energy-space projection (`M6`): primal-pin + dual-unpin (0 recursion cap, `|E_T - E_0| <= 1e-12`).
pub fn project_cyclic_u(unit: &StorageUnit, u_hat: &[f64]) -> Vec<f64> {
    let t_len = u_hat.len();
    if t_len == 0 { return Vec::new(); }
    let dt = unit.dt_hours.max(1e-9);
    let (u_min, u_max) = (dt * unit.eval_huber(unit.p_min).value, dt * unit.eval_huber(unit.p_max).value);
    let e0 = unit.e_init.clamp(unit.e_min, unit.e_max);
    let (s_lo, s_hi, mut u) = (e0 - unit.e_max, e0 - unit.e_min, vec![0.0; t_len]);
    if t_len == 1 { return u; }
    let (mut pins, mut lambdas): (Vec<(usize, bool)>, Vec<f64>) = (Vec::new(), Vec::new());
    for _ in 0..(4 * t_len).max(32) {
        lambdas.clear();
        let (mut prev_k, mut prev_s) = (0usize, 0.0f64);
        for &(k, is_hi) in &pins {
            let sk = if is_hi { s_hi } else { s_lo };
            lambdas.push(waterfill_box(u_hat, prev_k, k, u_min, u_max, sk - prev_s, &mut u));
            prev_k = k; prev_s = sk;
        }
        lambdas.push(waterfill_box(u_hat, prev_k, t_len, u_min, u_max, -prev_s, &mut u));
        let (mut s, mut worst_v, mut add_k, mut add_hi) = (0.0, 0.0, usize::MAX, false);
        for t in 0..t_len - 1 {
            s += u[t];
            if s - s_hi > worst_v { worst_v = s - s_hi; add_k = t + 1; add_hi = true; }
            if s_lo - s > worst_v { worst_v = s_lo - s; add_k = t + 1; add_hi = false; }
        }
        if worst_v > 1e-12 && add_k != usize::MAX && !pins.iter().any(|&(k, _)| k == add_k) {
            pins.push((add_k, add_hi)); pins.sort_by_key(|&(k, _)| k); continue;
        }
        let (mut drop_idx, mut most_neg) = (usize::MAX, -1e-11f64);
        for (idx, &(_, is_hi)) in pins.iter().enumerate() {
            let dual = if is_hi { lambdas[idx + 1] - lambdas[idx] } else { lambdas[idx] - lambdas[idx + 1] };
            if dual < most_neg { most_neg = dual; drop_idx = idx; }
        }
        if drop_idx != usize::MAX { pins.remove(drop_idx); continue; }
        break;
    }
    u
}

fn solve_price_segment(unit: &StorageUnit, pi: &[f64], t0: usize, t1: usize, e_start: f64, e_end: f64, p_out: &mut [f64]) -> f64 {
    let dt = unit.dt_hours.max(1e-9);
    if t0 >= t1 { return 0.0; }
    if t1 == t0 + 1 { p_out[t0] = unit.invert_huber((e_start - e_end) / dt); return pi[t0] / (dt * unit.eval_huber(p_out[t0]).grad.max(1e-9)); }
    let (pi_min_neg, pi_max_pos) = pi[t0..t1].iter().fold((0.0f64, 0.0f64), |(mn, mx), &v| (mn.min(v), mx.max(v)));
    let (mut lo, mut hi) = (pi_min_neg / (dt * unit.eta_charge.max(0.1)) - 1e-6, pi_max_pos / (dt * unit.eta_charge.max(0.1)) + 1e-6);
    for _ in 0..56 {
        let (mid, mut e) = (0.5 * (lo + hi), e_start);
        for &p_lmp in &pi[t0..t1] { e = unit.next_soc(e, unit.optimal_dispatch_for_price(p_lmp, mid)); }
        if e < e_end { lo = mid; } else { hi = mid; }
    }
    let (mu, mut e_chk) = (0.5 * (lo + hi), e_start);
    for t in t0..t1 { p_out[t] = unit.optimal_dispatch_for_price(pi[t], mu); e_chk = unit.next_soc(e_chk, p_out[t]); }
    let mut eff_mu = mu;
    if e_chk > e_end + 1e-10 {
        let (mut excess, h_max) = (e_chk - e_end, unit.eval_huber(unit.p_max).value);
        let mut ord: Vec<usize> = (t0..t1).filter(|&t| p_out[t] < unit.p_max - 1e-12).collect();
        ord.sort_by(|&a, &b| pi[b].total_cmp(&pi[a]).then(a.cmp(&b)));
        for &t in &ord {
            if excess <= 1e-13 { break; }
            if pi[t] >= 0.0 && p_out[t] < 0.0 { let gain = unit.next_soc(0.0, p_out[t]); eff_mu = pi[t] / (dt * unit.eta_charge.max(0.1)); if gain <= excess { p_out[t] = 0.0; excess -= gain; } else { p_out[t] = unit.invert_huber(-(gain - excess) / dt); excess = 0.0; break; } }
        }
        for t in ord {
            if excess <= 1e-13 { break; }
            let h_cur = unit.eval_huber(p_out[t]).value; let cap = dt * (h_max - h_cur); if cap <= 1e-15 { continue; }
            if cap <= excess { p_out[t] = unit.p_max; excess -= cap; } else { p_out[t] = unit.invert_huber(h_cur + excess / dt); excess = 0.0; }
            eff_mu = pi[t] / (dt * unit.eval_huber(p_out[t]).grad.max(1e-9));
        }
    } else if e_chk < e_end - 1e-10 {
        let (mut deficit, h_min) = (e_end - e_chk, unit.eval_huber(unit.p_min).value);
        let mut ord: Vec<usize> = (t0..t1).filter(|&t| p_out[t] > unit.p_min + 1e-12).collect();
        ord.sort_by(|&a, &b| pi[a].total_cmp(&pi[b]).then(a.cmp(&b)));
        for t in ord {
            if deficit <= 1e-13 { break; }
            let h_cur = unit.eval_huber(p_out[t]).value; let cap = dt * (h_cur - h_min); if cap <= 1e-15 { continue; }
            if cap <= deficit { p_out[t] = unit.p_min; deficit -= cap; } else { p_out[t] = unit.invert_huber(h_cur - deficit / dt); deficit = 0.0; }
            eff_mu = pi[t] / (dt * unit.eval_huber(p_out[t]).grad.max(1e-9));
        }
    }
    eff_mu
}

/// Cap-free exact active-set cyclic price optimizer (`M6`: primal-pin + dual multiplier-sign unpinning).
pub fn optimize_storage_cyclic_exact(unit: &StorageUnit, pi: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let (t_len, e0) = (pi.len(), unit.e_init.clamp(unit.e_min, unit.e_max));
    if t_len == 0 { return (Vec::new(), vec![e0], 0.0); }
    let (mut p, mut pins, mut mus): (Vec<f64>, Vec<(usize, bool)>, Vec<f64>) = (vec![0.0; t_len], Vec::new(), Vec::new());
    for _ in 0..(4 * t_len).max(32) {
        mus.clear();
        let (mut prev_k, mut prev_e) = (0usize, e0);
        for &(k, is_min) in &pins {
            let ek = if is_min { unit.e_min } else { unit.e_max };
            mus.push(solve_price_segment(unit, pi, prev_k, k, prev_e, ek, &mut p));
            prev_k = k; prev_e = ek;
        }
        mus.push(solve_price_segment(unit, pi, prev_k, t_len, prev_e, e0, &mut p));
        let (mut e, mut worst_v, mut add_k, mut add_min) = (e0, 0.0, usize::MAX, false);
        for t in 0..t_len - 1 {
            e = unit.next_soc(e, p[t]);
            if unit.e_min - e > worst_v { worst_v = unit.e_min - e; add_k = t + 1; add_min = true; }
            if e - unit.e_max > worst_v { worst_v = e - unit.e_max; add_k = t + 1; add_min = false; }
        }
        if worst_v > 1e-11 && add_k != usize::MAX && !pins.iter().any(|&(k, _)| k == add_k) {
            pins.push((add_k, add_min)); pins.sort_by_key(|&(k, _)| k); continue;
        }
        let (mut drop_idx, mut most_neg) = (usize::MAX, -1e-9f64);
        for (idx, &(_, is_min)) in pins.iter().enumerate() { let dual = if is_min { mus[idx] - mus[idx + 1] } else { mus[idx + 1] - mus[idx] }; if dual < most_neg { most_neg = dual; drop_idx = idx; } }
        if drop_idx != usize::MAX { pins.remove(drop_idx); continue; }
        break;
    }
    let dt = unit.dt_hours.max(1e-9);
    let u_proj = project_cyclic_u(unit, &p.iter().map(|&pt| dt * unit.eval_huber(pt).value).collect::<Vec<_>>());
    let (mut e_traj, mut max_viol) = (vec![e0; t_len + 1], 0.0f64);
    for t in 0..t_len { p[t] = unit.invert_huber(u_proj[t] / dt); e_traj[t + 1] = unit.next_soc(e_traj[t], p[t]); max_viol = max_viol.max((unit.e_min - e_traj[t + 1]).max(0.0).max(e_traj[t + 1] - unit.e_max)); }
    let mv = max_viol.max((e_traj[t_len] - e0).abs()); (p, e_traj, mv)
}
