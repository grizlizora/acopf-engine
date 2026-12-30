#!/usr/bin/env python3
"""Pure symbolic SymPy proofs of the 5 mathematical soundness theorems in Plugin P1+H1.

Run: uv run --with sympy python3 python/prove_p1_h1_invariants.py
"""
from __future__ import annotations

import sympy as sp


def prove_theorem_1_zero_sum_voltage_split() -> None:
    """Theorem 1: v_ref / mu_w node-edge diagonal redistribution is an exact zero-sum identity."""
    vi, vj, ai, aj, du, dv, nw_u, nw_v = sp.symbols("vi vj ai aj du dv nw_u nw_v", real=True)
    orig = (nw_u * vi**2 + nw_v * vj**2) + (ai * vi**2 + aj * vj**2)
    shifted = ((nw_u - du) * vi**2 + (nw_v - dv) * vj**2) + ((ai + du) * vi**2 + (aj + dv) * vj**2)
    assert sp.simplify(orig - shifted) == 0

    # Specifically verify the `v_ref` shift formula from `p1_safe_dual.rs:95`:
    c0, vu, vv = sp.symbols("c0 vu vv", real=True, positive=True)
    dai = -sp.Rational(1, 2) * c0 * vv / vu - ai
    daj = -sp.Rational(1, 2) * c0 * vu / vv - aj
    # 1) Exact zero-sum Lagrangian preservation:
    l_orig = nw_u * vi**2 + nw_v * vj**2 + ai * vi**2 + aj * vj**2 + c0 * vi * vj
    l_shift = (nw_u - dai) * vi**2 + (nw_v - daj) * vj**2 + (ai + dai) * vi**2 + (aj + daj) * vj**2 + c0 * vi * vj
    assert sp.simplify(l_orig - l_shift) == 0
    # 2) At (vi, vj) = (vu, vv), the shifted edge quadratic vanishes identically:
    q_edge = (ai + dai) * vi**2 + (aj + daj) * vj**2 + c0 * vi * vj
    assert sp.simplify(q_edge.subs({vi: vu, vj: vv})) == 0
    # 3) Moreover, its gradient wrt (vi, vj) vanishes at (vu, vv) (exact first-order cancellation!):
    assert sp.simplify(sp.diff(q_edge, vi).subs({vi: vu, vj: vv})) == 0
    assert sp.simplify(sp.diff(q_edge, vj).subs({vi: vu, vj: vv})) == 0
    print("[Theorem 1] v_ref / mu_w zero-sum invariance + exact first-order cancellation: PROVEN (0)")


def prove_theorem_2_q_plus_r_decomposition() -> None:
    """Theorem 2: q_lb + r_lb decomposition is exact & r(p, d) is affine in p=vi*vj -> min at p_lo or p_hi."""
    vi, vj, d, ai, aj, ac, a_s, c0, nu, p, p_lo, p_hi, t = sp.symbols(
        "vi vj d ai aj ac a_s c0 nu p p_lo p_hi t", real=True
    )
    edge = ai * vi**2 + aj * vj**2 + vi * vj * (ac * sp.cos(d) + a_s * sp.sin(d)) + nu * d
    q_part = ai * vi**2 + aj * vj**2 + c0 * vi * vj
    r_part = vi * vj * (ac * sp.cos(d) + a_s * sp.sin(d) - c0) + nu * d
    assert sp.simplify(edge - (q_part + r_part)) == 0

    # For fixed d, r(p, d) is affine in p -> d^2 r / dp^2 == 0 identically:
    r_of_p = p * (ac * sp.cos(d) + a_s * sp.sin(d) - c0) + nu * d
    assert sp.simplify(sp.diff(r_of_p, p, 2)) == 0
    # Therefore for any convex combination p = (1-t)*p_lo + t*p_hi, r(p,d) == (1-t)*r(p_lo,d) + t*r(p_hi,d):
    p_conv = (1 - t) * p_lo + t * p_hi
    assert sp.simplify(r_of_p.subs(p, p_conv) - ((1 - t) * r_of_p.subs(p, p_lo) + t * r_of_p.subs(p, p_hi))) == 0
    print("[Theorem 2] Exact q_lb + r_lb decomposition & affine-in-p endpoint minimization: PROVEN (0)")


def prove_theorem_3_hyperbola_four_quadrants() -> None:
    """Theorem 3: Hyperbola f(u) = ai*u + aj*p^2/u (u = vi^2 > 0) convexity/concavity in all 4 (ai, aj) quadrants."""
    u, p, ai, aj = sp.symbols("u p ai aj", real=True, positive=True)
    # Parameterize u = vi^2 > 0 on constraint vi * vj = p => vj^2 = p^2 / u.
    # For general real signs s_i, s_j in {-1, +1}:
    s_i, s_j = sp.symbols("s_i s_j", real=True)
    f = s_i * ai * u + s_j * aj * p**2 / u
    df = sp.diff(f, u)
    d2f = sp.diff(f, u, 2)
    assert sp.simplify(d2f - 2 * s_j * aj * p**2 / u**3) == 0
    # Quadrant (+,+): d2f > 0 (strictly convex), unique interior min u* = p * sqrt(aj / ai), f(u*) = 2*p*sqrt(ai*aj):
    u_star = p * sp.sqrt(aj / ai)
    assert sp.simplify(df.subs({s_i: 1, s_j: 1, u: u_star})) == 0
    assert sp.simplify(f.subs({s_i: 1, s_j: 1, u: u_star}) - 2 * p * sp.sqrt(ai * aj)) == 0
    # Quadrant (-,-): d2f < 0 (strictly concave) => minimum on any interval [u_lo, u_hi] lies strictly at endpoints!
    assert sp.simplify(d2f.subs({s_i: -1, s_j: -1}) + 2 * aj * p**2 / u**3) == 0
    # Quadrant (+,-): df = ai + aj*p^2/u^2 > 0 (strictly increasing) => min at u_lo!
    assert sp.simplify(df.subs({s_i: 1, s_j: -1}) - (ai + aj * p**2 / u**2)) == 0
    # Quadrant (-,+): df = -ai - aj*p^2/u^2 < 0 (strictly decreasing) => min at u_hi!
    assert sp.simplify(df.subs({s_i: -1, s_j: 1}) + (ai + aj * p**2 / u**2)) == 0
    print("[Theorem 3] Hyperbola curvature & monotonicity across all 4 (a_i, a_j) quadrants: PROVEN (0)")


def prove_theorem_4_kvl_cycle_and_shor_hermitian() -> None:
    """Theorem 4: KVL cycle identity nu*(d + shift) == 0, edge_lagrangian_coeffs exactness, & Shor real embedding."""
    # 4a) 3-cycle KVL identity with arbitrary phase shifters phi_12, phi_23, phi_31 and uniform cycle flow nu:
    t1, t2, t3, phi12, phi23, phi31, nu = sp.symbols("t1 t2 t3 phi12 phi23 phi31 nu", real=True)
    d12, d23, d31 = t1 - t2 - phi12, t2 - t3 - phi23, t3 - t1 - phi31
    cycle_sum = nu * (d12 + phi12) + nu * (d23 + phi23) + nu * (d31 + phi31)
    assert sp.simplify(cycle_sum) == 0

    # 4b) `edge_lagrangian_coeffs` exact algebraic equality to lam_pi*pf + lam_qi*qf + lam_pj*pt + lam_qj*qt:
    vi, vj, d, g, b, bch, tap, lpi, lqi, lpj, lqj = sp.symbols(
        "vi vj d g b bch tap lpi lqi lpj lqj", real=True, positive=True
    )
    b_sh = b + bch / 2
    inv_t = 1 / tap
    c, s = sp.cos(d), sp.sin(d)
    pf = g * inv_t**2 * vi**2 - vi * vj * inv_t * (g * c + b * s)
    qf = -b_sh * inv_t**2 * vi**2 - vi * vj * inv_t * (g * s - b * c)
    pt = g * vj**2 - vi * vj * inv_t * (g * c - b * s)
    qt = -b_sh * vj**2 + vi * vj * inv_t * (g * s + b * c)
    lag_direct = lpi * pf + lqi * qf + lpj * pt + lqj * qt
    a_i = (lpi * g - lqi * b_sh) * inv_t**2
    a_j = lpj * g - lqj * b_sh
    a_c = (-(lpi + lpj) * g + (lqi + lqj) * b) * inv_t
    a_s = ((-lpi + lpj) * b + (-lqi + lqj) * g) * inv_t
    lag_edge = a_i * vi**2 + a_j * vj**2 + vi * vj * (a_c * c + a_s * s)
    assert sp.simplify(sp.expand(lag_direct - lag_edge)) == 0

    # 4c) Shor Hermitian phase-shift real embedding (`p1_shor_psd.rs:30,64`):
    ti, tj, shift, ac, a_s_sym = sp.symbols("ti tj shift ac a_s_sym", real=True)
    ac_p = ac * sp.cos(shift) - a_s_sym * sp.sin(shift)
    as_p = ac * sp.sin(shift) + a_s_sym * sp.cos(shift)
    h_re, h_im = sp.Rational(1, 2) * ac_p, sp.Rational(1, 2) * as_p
    xu, yu = vi * sp.cos(ti), vi * sp.sin(ti)
    xv, yv = vj * sp.cos(tj), vj * sp.sin(tj)
    # Quadratic form [xu, xv, yu, yv] * M * [xu, xv, yu, yv]^T with M_{u,v}=h_re, M_{nb+u,nb+v}=h_re, M_{nb+u,v}=h_im, M_{u,nb+v}=-h_im
    q_real = 2 * h_re * (xu * xv + yu * yv) + 2 * h_im * (yu * xv - xu * yv)
    polar_edge = vi * vj * (ac * sp.cos(ti - tj - shift) + a_s_sym * sp.sin(ti - tj - shift))
    assert sp.simplify(sp.trigsimp(q_real - polar_edge)) == 0
    print("[Theorem 4] KVL cycle nu*shift, edge_lagrangian_coeffs, & Shor Hermitian real embedding: PROVEN (0)")


def prove_theorem_5_coffrin_lnc_cuts() -> None:
    """Theorem 5: Coffrin LNC-1 & LNC-2 are valid everywhere on [l_u,u_u]x[l_v,u_v]x[delta_L,delta_U]."""
    x, y, lu, uu, lv, uv, ch, c = sp.symbols("x y lu uu lv uv ch c", real=True, positive=True)
    sig_u, sig_v = lu + uu, lv + uv
    # LNC-1: f1(x, y, ch) = sig_u*sig_v*ch*x*y - uv*ch*sig_v*x^2 - uu*ch*sig_u*y^2 - uu*uv*ch*(lu*lv - uu*uv)
    f1 = sig_u * sig_v * ch * x * y - uv * ch * sig_v * x**2 - uu * ch * sig_u * y**2 - uu * uv * ch * (lu * lv - uu * uv)
    # 1) Exact vanishing at 3 corners and non-negative product at (lu, lv):
    assert sp.simplify(f1.subs({x: uu, y: uv})) == 0
    assert sp.simplify(f1.subs({x: lu, y: uv})) == 0
    assert sp.simplify(f1.subs({x: uu, y: lv})) == 0
    assert sp.simplify(f1.subs({x: lu, y: lv}) - ch * (uu**2 - lu**2) * (uv**2 - lv**2)) == 0
    # 2) Strictly concave in x (fixed y) and in y (fixed x) -> rectangle minimum strictly at the 4 corners!
    assert sp.simplify(sp.diff(f1, x, 2) + 2 * uv * ch * sig_v) == 0
    assert sp.simplify(sp.diff(f1, y, 2) + 2 * uu * ch * sig_u) == 0

    # LNC-2: f2(x, y, ch) = sig_u*sig_v*ch*x*y - lv*ch*sig_v*x^2 - lu*ch*sig_u*y^2 - lu*lv*ch*(uu*uv - lu*lv)
    f2 = sig_u * sig_v * ch * x * y - lv * ch * sig_v * x**2 - lu * ch * sig_u * y**2 - lu * lv * ch * (uu * uv - lu * lv)
    assert sp.simplify(f2.subs({x: lu, y: lv})) == 0
    assert sp.simplify(f2.subs({x: uu, y: lv})) == 0
    assert sp.simplify(f2.subs({x: lu, y: uv})) == 0
    assert sp.simplify(f2.subs({x: uu, y: uv}) - ch * (uu**2 - lu**2) * (uv**2 - lv**2)) == 0
    assert sp.simplify(sp.diff(f2, x, 2) + 2 * lv * ch * sig_v) == 0
    assert sp.simplify(sp.diff(f2, y, 2) + 2 * lu * ch * sig_u) == 0

    # 3) Monotonicity in cos(delta - delta_bar) = c >= ch > 0 (holds even when ch is rounded down via next_down()):
    f1_gen = sig_u * sig_v * c * x * y - uv * ch * sig_v * x**2 - uu * ch * sig_u * y**2 - uu * uv * ch * (lu * lv - uu * uv)
    assert sp.simplify(f1_gen - f1 - sig_u * sig_v * (c - ch) * x * y) == 0
    f2_gen = sig_u * sig_v * c * x * y - lv * ch * sig_v * x**2 - lu * ch * sig_u * y**2 - lu * lv * ch * (uu * uv - lu * lv)
    assert sp.simplify(f2_gen - f2 - sig_u * sig_v * (c - ch) * x * y) == 0
    print("[Theorem 5] Coffrin LNC-1 & LNC-2 4-corner concavity & c>=ch.next_down() soundness: PROVEN (0)")


def main() -> int:
    prove_theorem_1_zero_sum_voltage_split()
    prove_theorem_2_q_plus_r_decomposition()
    prove_theorem_3_hyperbola_four_quadrants()
    prove_theorem_4_kvl_cycle_and_shor_hermitian()
    prove_theorem_5_coffrin_lnc_cuts()
    print("[prove_p1_h1_invariants] ALL 5 P1+H1 SOUNDNESS THEOREMS PROVEN SYMBOLICALLY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
