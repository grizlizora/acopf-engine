"""Formal SymPy analytical invariant proofs (C15) + end-to-end Python FFI tests."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sympy as sp

from acopf import solve_matpower, verify_matpower

def _resolve_pglib_dir() -> Path:
    env = os.environ.get("PGLIB_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    repo = Path(__file__).resolve().parents[2]
    local = repo / "data" / "pglib-opf"
    if local.is_dir():
        return local
    return repo.parent / "дослідження_AC-OPF" / "код_github" / "pglib-opf"

PGLIB_DIR = _resolve_pglib_dir()


def test_sympy_model_tex_branch_flow_and_gradients() -> None:
    vi, vj, ti, tj, g, b, bc, tau, phi = sp.symbols("vi vj ti tj g b bc tau phi", real=True, positive=True)
    delta = ti - tj - phi
    pf = g * vi**2 / tau**2 - (vi * vj / tau) * (g * sp.cos(delta) + b * sp.sin(delta))
    qf = -(b + bc / 2) * vi**2 / tau**2 - (vi * vj / tau) * (g * sp.sin(delta) - b * sp.cos(delta))

    # Compare symbolic partial derivatives against branch_physics.rs closed-form expressions
    dpf_dti_code = (vi * vj / tau) * (g * sp.sin(delta) - b * sp.cos(delta))
    dqf_dti_code = -(vi * vj / tau) * (g * sp.cos(delta) + b * sp.sin(delta))
    assert sp.simplify(sp.diff(pf, ti) - dpf_dti_code) == 0
    assert sp.simplify(sp.diff(qf, ti) - dqf_dti_code) == 0
    assert sp.simplify(sp.diff(pf, tj) + dpf_dti_code) == 0


def test_sympy_p5_hv_loss_shift_non_negativity_lemma() -> None:
    r1, x1, r2, x2 = sp.symbols("r1 x1 r2 x2", positive=True)
    # 2-segment radial feeder: H_v[k, m] = 2(r_m R_anc + x_m X_anc) - I[m on k](r_m^2 + x_m^2)
    h11 = sp.simplify(2 * (r1 * r1 + x1 * x1) - (r1**2 + x1**2))
    h21 = sp.simplify(2 * (r1 * r1 + x1 * x1) - (r1**2 + x1**2))
    h12 = sp.simplify(2 * (r2 * r1 + x2 * x1))
    h22 = sp.simplify(2 * (r2 * (r1 + r2) + x2 * (x1 + x2)) - (r2**2 + x2**2))
    for expr in (h11, h21, h12, h22):
        assert expr.is_positive is True, f"H_v entry not strictly positive: {expr}"


def test_sympy_p3_fischer_burmeister_box_jacobian_strictly_negative() -> None:
    q, qmin, qmax, w, eps = sp.symbols("q qmin qmax w eps", real=True)
    a1, b1 = qmax - q, -w
    phi1 = a1 + b1 - sp.sqrt(a1**2 + b1**2 + eps**2)
    a2, b2 = q - qmin, -phi1
    psi = -(a2 + b2 - sp.sqrt(a2**2 + b2**2 + eps**2))
    d_dq = sp.diff(psi, q)
    d_dw = sp.diff(psi, w)
    for qv in (-1.2, -1.0, 0.0, 1.0, 1.2):
        for wv in (-1.5, 0.0, 1.5):
            subs = {q: qv, qmin: -1.0, qmax: 1.0, w: wv, eps: 1e-2}
            assert float(d_dq.evalf(subs=subs)) < 0.0
            assert float(d_dw.evalf(subs=subs)) < 0.0


def test_sympy_h4_kolafa_aspc_odd_moments_and_lagrange5_order() -> None:
    # Kolafa k=4 (6 points): all odd moments vanish identically (time-reversible)
    b_k4 = [sp.Rational(22, 7), sp.Rational(-55, 14), sp.Rational(55, 21),
            sp.Rational(-22, 21), sp.Rational(5, 21), sp.Rational(-1, 42)]
    assert sum(b_k4) == 1
    for p in (1, 3, 5):
        assert sum(b_k4[j - 1] * (-j) ** p for j in range(1, 7)) == 0

    # Lagrange-5 (5 points): exact for polynomials up to degree 4 -> O(dt^5) error
    w_l5 = [5, -10, 10, -5, 1]
    assert sum(w_l5) == 1
    for p in range(1, 5):
        assert sum(w_l5[j - 1] * (-j) ** p for j in range(1, 6)) == 0


def test_python_ffi_end_to_end_case14_and_case118() -> None:
    for rel, expected in [("pglib_opf_case14_ieee.m", 2178.1), ("pglib_opf_case118_ieee.m", 97214.0)]:
        path = PGLIB_DIR / rel
        res = solve_matpower(path)
        assert res["ok"] is True
        ver = res["verification"]
        assert ver["feasible"] is True
        assert ver["max_p_mismatch"] < 1e-9
        assert ver["max_q_mismatch"] < 1e-9
        assert math.isclose(ver["total_cost"], expected, rel_tol=5e-3)
        # Re-verify independently through FFI verify endpoint
        v2 = verify_matpower(path, res["solution"])
        assert v2["ok"] is True and v2["verification"]["feasible"] is True
