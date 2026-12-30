#!/usr/bin/env python3
"""Independent complex-phasor AC-OPF, KKT, & SymPy 16-partial / 10-Hessian formal oracle.

Runs completely outside Rust (complex Y_br = V*I*, SymPy exact symbolic differentiation)
against `acopf solve <grid.m> --certify --gpu-mode cpu` outputs on PGLib-OPF.
Run: uv run --with sympy --with numpy --with scipy python3 python/verify_independent_oracle.py
"""
from __future__ import annotations

import cmath
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent / "acopf"))
from independent_verify import parse_matpower  # noqa: E402


def verify_sympy_branch_jacobian_hessian() -> None:
    """Verify all 16 first partials and 10 Hessian entries of pi-model branch flows symbolically."""
    vi, vj, ti, tj, g, b, bch, tap, shift = sp.symbols("vi vj ti tj g b bch tap shift", real=True, positive=True)
    # Textbook complex phasor formulation: V_f = vi * exp(I*ti), V_t = vj * exp(I*tj), T = tap * exp(I*shift)
    y_ser = g + sp.I * b
    y_sh = sp.I * bch / 2
    vf = vi * sp.exp(sp.I * ti)
    vt = vj * sp.exp(sp.I * tj)
    t_c = tap * sp.exp(sp.I * shift)
    # Standard MATPOWER pi-model admittance:
    # I_f = (y_ser + y_sh)/(tap^2) * V_f - y_ser / conj(T) * V_t
    # I_t = -y_ser / T * V_f + (y_ser + y_sh) * V_t
    i_f = (y_ser + y_sh) / (tap ** 2) * vf - y_ser / sp.conjugate(t_c) * vt
    i_t = -y_ser / t_c * vf + (y_ser + y_sh) * vt
    s_f = sp.expand_complex(vf * sp.conjugate(i_f))
    s_t = sp.expand_complex(vt * sp.conjugate(i_t))
    pf_c, qf_c = sp.re(s_f), sp.im(s_f)
    pt_c, qt_c = sp.re(s_t), sp.im(s_t)

    # Rust `branch_physics.rs` polar expressions:
    b_sh = b + bch / 2
    inv_t = 1 / tap
    d = ti - tj - shift
    c, s = sp.cos(d), sp.sin(d)
    vivj_t = vi * vj * inv_t
    pf_r = g * inv_t ** 2 * vi ** 2 - vivj_t * (g * c + b * s)
    qf_r = -b_sh * inv_t ** 2 * vi ** 2 - vivj_t * (g * s - b * c)
    pt_r = g * vj ** 2 - vivj_t * (g * c - b * s)
    qt_r = -b_sh * vj ** 2 + vivj_t * (g * s + b * c)

    for name, diff_expr in [("p_f", pf_c - pf_r), ("q_f", qf_c - qf_r), ("p_t", pt_c - pt_r), ("q_t", qt_c - qt_r)]:
        assert sp.simplify(sp.trigsimp(diff_expr)) == 0, f"Flow mismatch for {name}"

    # Verify all 16 first partial derivatives in `branch_grads_from_flow_sc`
    f_pc, f_ps, t_pc, t_ps = g * c + b * s, g * s - b * c, g * c - b * s, g * s + b * c
    rust_grads = [
        (pf_r, ti, vivj_t * f_ps), (pf_r, tj, -vivj_t * f_ps),
        (pf_r, vi, 2 * g * inv_t ** 2 * vi - vj * inv_t * f_pc), (pf_r, vj, -vi * inv_t * f_pc),
        (qf_r, ti, -vivj_t * f_pc), (qf_r, tj, vivj_t * f_pc),
        (qf_r, vi, -2 * b_sh * inv_t ** 2 * vi - vj * inv_t * f_ps), (qf_r, vj, -vi * inv_t * f_ps),
        (pt_r, ti, vivj_t * t_ps), (pt_r, tj, -vivj_t * t_ps),
        (pt_r, vi, -vj * inv_t * t_pc), (pt_r, vj, 2 * g * vj - vi * inv_t * t_pc),
        (qt_r, ti, vivj_t * t_pc), (qt_r, tj, -vivj_t * t_pc),
        (qt_r, vi, vj * inv_t * t_ps), (qt_r, vj, -2 * b_sh * vj + vi * inv_t * t_ps),
    ]
    for expr, var, rust_d in rust_grads:
        assert sp.simplify(sp.diff(expr, var) - rust_d) == 0, f"Jacobian mismatch wrt {var}"

    # Verify all 10 unique upper-triangle Hessian entries symbolically (`sp.simplify == 0`) AND numerically at (tap=1.05, shift=0.14, b=0.06)
    w_pf, w_qf, w_pt, w_qt = sp.symbols("wpf wqf wpt wqt", real=True)
    lag_r = w_pf * pf_r + w_qf * qf_r + w_pt * pt_r + w_qt * qt_r
    lag_c_expr = w_pf * pf_c + w_qf * qf_c + w_pt * pt_c + w_qt * qt_c
    vars4 = [ti, tj, vi, vj]
    for i in range(4):
        for j in range(i, 4):
            assert sp.simplify(sp.trigsimp(sp.diff(lag_c_expr, vars4[i], vars4[j]) - sp.diff(lag_r, vars4[i], vars4[j]))) == 0
    pt_vals = {
        vi: 1.03, vj: 0.97, ti: 0.21, tj: -0.08, g: 2.35, b: -8.12,
        bch: 0.06, tap: 1.05, shift: 0.14, w_pf: 12.5, w_qf: -3.4, w_pt: 11.8, w_qt: 2.9,
    }
    h_sym = np.array([[float(sp.diff(lag_r, u, v).subs(pt_vals)) for v in vars4] for u in vars4])
    lag_c = sp.lambdify(vars4, lag_c_expr.subs({k: v for k, v in pt_vals.items() if k not in vars4}), "numpy")
    x0 = np.array([pt_vals[v] for v in vars4], dtype=float)
    eps = 1e-4
    h_fd = np.zeros((4, 4))
    for i in range(4):
        for j in range(i, 4):
            ei, ej = np.zeros(4), np.zeros(4)
            ei[i] = eps; ej[j] = eps
            v = (lag_c(*(x0 + ei + ej)) - lag_c(*(x0 + ei - ej)) - lag_c(*(x0 - ei + ej)) + lag_c(*(x0 - ei - ej))) / (4 * eps * eps)
            h_fd[i, j] = h_fd[j, i] = v
    max_hess_err = float(np.max(np.abs(h_sym - h_fd)))
    assert max_hess_err < 1e-5, f"Hessian FD mismatch: {max_hess_err}"
    print(f"[sympy-oracle] 4 complex flows + 16 Jacobian + 10 Hessian EXACT (0); FD max_err={max_hess_err:.2e} PASS")


def verify_complex_phasor_case(bin_path: Path, m_path: Path) -> None:
    proc = subprocess.run(
        [str(bin_path), "solve", str(m_path), "--certify", "--gpu-mode", "cpu"],
        capture_output=True, text=True, check=True,
    )
    out = json.loads(proc.stdout)
    sol = out["solution"]
    net = parse_matpower(m_path)
    vm, va, pg, qg = sol["vm"], sol["va"], sol["pg"], sol["qg"]
    nb, ng = len(net["buses"]), len(net["gens"])
    V = np.array([vm[i] * cmath.exp(1j * va[i]) for i in range(nb)], dtype=np.complex128)
    S_inj = np.zeros(nb, dtype=np.complex128)
    for i, b in enumerate(net["buses"]):
        S_inj[i] = -(b["pd"] + 1j * b["qd"]) - (b["gs"] - 1j * b["bs"]) * (vm[i] ** 2)
    cost_py = 0.0
    for k, g in enumerate(net["gens"]):
        if not g["status"]:
            assert abs(pg[k]) <= 1e-7 and abs(qg[k]) <= 1e-7
            continue
        S_inj[g["bus"]] += pg[k] + 1j * qg[k]
        assert g["pmin"] - 1e-7 <= pg[k] <= g["pmax"] + 1e-7
        assert g["qmin"] - 1e-7 <= qg[k] <= g["qmax"] + 1e-7
        cost_py += g["c2"] * pg[k] ** 2 + g["c1"] * pg[k] + g["c0"]
    max_th = 0.0
    for br in net["branches"]:
        if not br["status"]:
            continue
        u, v = br["u"], br["v"]
        y_ser = complex(br["g"], br["b"])
        y_sh = complex(0.0, 0.5 * br["bch"])
        t_c = br["tap"] * cmath.exp(1j * br["shift"])
        i_f = (y_ser + y_sh) / (br["tap"] ** 2) * V[u] - y_ser / t_c.conjugate() * V[v]
        i_t = -y_ser / t_c * V[u] + (y_ser + y_sh) * V[v]
        sf, st = V[u] * i_f.conjugate(), V[v] * i_t.conjugate()
        S_inj[u] -= sf
        S_inj[v] -= st
        if br["rate_a"] > 0.0:
            max_th = max(max_th, abs(sf) - br["rate_a"], abs(st) - br["rate_a"])
    max_p = float(np.max(np.abs(S_inj.real)))
    max_q = float(np.max(np.abs(S_inj.imag)))
    cost_err = abs(out["verification"]["total_cost"] - cost_py)
    assert max_p < 1e-8 and max_q < 1e-8, f"{m_path.name}: KCL fail P={max_p} Q={max_q}"
    assert max_th <= 1e-7, f"{m_path.name}: thermal fail {max_th}"
    assert cost_err < 1e-11 * max(1.0, abs(cost_py)), f"{m_path.name}: cost err {cost_err}"

    # Verify KKT dual feasibility & complementarity on active generators
    kkt = sol.get("kkt")
    max_comp = 0.0
    if kkt and len(kkt.get("lambda_p", [])) == nb:
        lmp_p = [-x for x in kkt["lambda_p"]]
        for k, g in enumerate(net["gens"]):
            if not g["status"]:
                continue
            grad_p = 2.0 * g["c2"] * pg[k] + g["c1"] - lmp_p[g["bus"]]
            # Stationarity + box complementarity: if strictly interior, grad_p ~ 0; at lb, grad_p >= -tol; at ub, grad_p <= tol
            dl, du = pg[k] - g["pmin"], g["pmax"] - pg[k]
            if dl > 1e-4 and du > 1e-4:
                max_comp = max(max_comp, abs(grad_p))
            elif dl <= 1e-4 and du > 1e-4:
                max_comp = max(max_comp, max(0.0, -grad_p))
            elif du <= 1e-4 and dl > 1e-4:
                max_comp = max(max_comp, max(0.0, grad_p))
        assert max_comp < 1e-3 * max(1.0, max(abs(x) for x in lmp_p)), f"{m_path.name}: KKT stationarity {max_comp}"

    cert = sol.get("dual_certificate")
    assert cert is not None and cert["valid_lower_bound"], f"{m_path.name}: missing/invalid cert"
    assert cert["c_dual_safe"] <= cost_py + 1e-9, f"{m_path.name}: c_dual_safe {cert['c_dual_safe']} > cost {cost_py}"
    print(f"[phasor-oracle] {m_path.name}: PASS cost={cost_py:.2f} err={cost_err:.2e} "
          f"P={max_p:.2e} Q={max_q:.2e} kkt_gen={max_comp:.2e} cert_gap={cert['optimality_gap_pct']:.3f}%")


def main() -> int:
    verify_sympy_branch_jacobian_hessian()
    root = Path(__file__).resolve().parents[1]
    exe = "acopf.exe" if sys.platform == "win32" else "acopf"
    bin_path = root / "target" / "release" / exe
    if not bin_path.exists():
        subprocess.run(["cargo", "build", "--offline", "--release", "-p", "acopf-cli"], cwd=root, check=True)
    env_dir = os.environ.get("PGLIB_DIR")
    pglib_cands = [
        Path(env_dir) if env_dir else None,
        root / "data" / "pglib-opf",
        root.parent / "дослідження_AC-OPF" / "код_github" / "pglib-opf",
    ]
    pglib = next((p for p in pglib_cands if p is not None and p.is_dir()), None)
    assert pglib is not None, "PGLib-OPF directory not found (set PGLIB_DIR or clone into data/pglib-opf)"
    cases = [
        "pglib_opf_case14_ieee.m",
        "api/pglib_opf_case14_ieee__api.m",
        "sad/pglib_opf_case14_ieee__sad.m",
        "pglib_opf_case30_ieee.m",
        "pglib_opf_case118_ieee.m",
        "api/pglib_opf_case118_ieee__api.m",
        "sad/pglib_opf_case118_ieee__sad.m",
    ]
    for rel in cases:
        verify_complex_phasor_case(bin_path, pglib / rel)
    print(f"[independent-oracle] ALL {len(cases)} PGLib cases + SymPy Jacobian/Hessian PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
