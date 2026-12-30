#!/usr/bin/env python3
"""Zero-dependency pure-Python stdlib AC-OPF Kirchhoff verifier (NO Rust FFI, NO numpy)."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path


def _extract_matrix(text: str, name: str) -> list[list[float]]:
    m = re.search(rf"mpc\.{name}\s*=\s*\[(.*?)\];", text, re.S)
    if not m:
        raise ValueError(f"missing mpc.{name}")
    rows: list[list[float]] = []
    for raw in re.split(r"[;\n]+", m.group(1)):
        line = raw.split("%", 1)[0].strip()
        if not line:
            continue
        vals = [float(t) for t in line.replace(",", " ").split()]
        if vals:
            rows.append(vals)
    return rows


def parse_matpower(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)", text)
    base_mva = float(m.group(1)) if m else 100.0
    buses, bus_map, ref_idx = [], {}, 0
    for r in _extract_matrix(text, "bus"):
        btype = int(round(r[1]))
        if btype == 4:
            continue
        bid = int(round(r[0]))
        if btype == 3 and not any(b["type"] == 3 for b in buses):
            ref_idx = len(buses)
        bus_map[bid] = len(buses)
        buses.append({
            "id": bid, "type": btype, "pd": r[2] / base_mva, "qd": r[3] / base_mva,
            "gs": r[4] / base_mva, "bs": r[5] / base_mva, "vmax": r[11], "vmin": r[12],
        })
    gens, gen_kept = [], []
    for r in _extract_matrix(text, "gen"):
        bid = int(round(r[0]))
        if bid not in bus_map:
            gen_kept.append(None)
            continue
        gen_kept.append(len(gens))
        gens.append({
            "bus": bus_map[bid], "qmax": r[3] / base_mva, "qmin": r[4] / base_mva,
            "status": r[7] > 0.0, "pmax": r[8] / base_mva, "pmin": r[9] / base_mva,
            "c2": 0.0, "c1": 0.0, "c0": 0.0,
        })
    for idx, r in enumerate(_extract_matrix(text, "gencost")):
        if idx >= len(gen_kept) or gen_kept[idx] is None:
            continue
        if int(round(r[0])) != 2:
            raise ValueError(f"unsupported gencost model {r[0]}")
        n = int(round(r[3]))
        g = gens[gen_kept[idx]]
        if n == 3:
            g["c2"], g["c1"], g["c0"] = r[4] * base_mva * base_mva, r[5] * base_mva, r[6]
        elif n == 2:
            g["c1"], g["c0"] = r[4] * base_mva, r[5]
        elif n == 1:
            g["c0"] = r[4]
    branches = []
    for r in _extract_matrix(text, "branch"):
        fi, ti = int(round(r[0])), int(round(r[1]))
        if fi not in bus_map or ti not in bus_map:
            continue
        rx, xx = r[2], r[3]
        denom = rx * rx + xx * xx
        if denom == 0.0 or not math.isfinite(denom):
            raise ValueError(f"degenerate zero-impedance branch ({fi}->{ti})")
        tap = 1.0 if r[8] == 0.0 else r[8]
        amin, amax = (-360.0, 360.0) if (len(r) < 13 or (r[11] == 0.0 and r[12] == 0.0)) else (r[11], r[12])
        branches.append({
            "u": bus_map[fi], "v": bus_map[ti], "g": rx / denom, "b": -xx / denom,
            "bch": r[4], "rate_a": r[5] / base_mva, "tap": tap,
            "shift": math.radians(r[9]), "status": r[10] > 0.0,
            "angmin": math.radians(amin), "angmax": math.radians(amax),
        })
    return {"base_mva": base_mva, "ref_idx": ref_idx, "buses": buses, "gens": gens, "branches": branches}


def verify_dump_file(dump_path: Path) -> tuple[bool, str]:
    d = json.loads(dump_path.read_text(encoding="utf-8"))
    net = parse_matpower(Path(d["matpower_path"]))
    vm, va, pg, qg = d["vm"], d["va"], d["pg"], d["qg"]
    nb, ng = len(net["buses"]), len(net["gens"])
    if len(vm) != nb or len(va) != nb or len(pg) != ng or len(qg) != ng:
        return False, f"{d['case_id']}: shape mismatch"
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (*vm, *va, *pg, *qg)):
        return False, f"{d['case_id']}: non-finite solution value"
    p_bal = [0.0] * nb
    q_bal = [0.0] * nb
    max_vm = max_pg = max_qg = max_th = max_ang = total_cost = 0.0
    for i, b in enumerate(net["buses"]):
        v = vm[i]
        p_bal[i] = -b["pd"] - b["gs"] * v * v
        q_bal[i] = -b["qd"] + b["bs"] * v * v
        max_vm = max(max_vm, b["vmin"] - v, v - b["vmax"])
    for g_idx, g in enumerate(net["gens"]):
        if not g["status"]:
            max_pg = max(max_pg, abs(pg[g_idx]))
            max_qg = max(max_qg, abs(qg[g_idx]))
            continue
        p, q = pg[g_idx], qg[g_idx]
        p_bal[g["bus"]] += p
        q_bal[g["bus"]] += q
        max_pg = max(max_pg, g["pmin"] - p, p - g["pmax"])
        max_qg = max(max_qg, g["qmin"] - q, q - g["qmax"])
        total_cost += g["c2"] * p * p + g["c1"] * p + g["c0"]
    for br in net["branches"]:
        if not br["status"]:
            continue
        u, v = br["u"], br["v"]
        vi, vj, g_s, b_s, inv_t = vm[u], vm[v], br["g"], br["b"], 1.0 / br["tap"]
        b_sh = b_s + 0.5 * br["bch"]
        ang = va[u] - va[v] - br["shift"]
        c, s = math.cos(ang), math.sin(ang)
        pf = g_s * (vi * inv_t) ** 2 - (vi * vj * inv_t) * (g_s * c + b_s * s)
        qf = -b_sh * (vi * inv_t) ** 2 - (vi * vj * inv_t) * (g_s * s - b_s * c)
        pt = g_s * vj * vj - (vi * vj * inv_t) * (g_s * c - b_s * s)
        qt = -b_sh * vj * vj + (vi * vj * inv_t) * (g_s * s + b_s * c)
        p_bal[u] -= pf; q_bal[u] -= qf; p_bal[v] -= pt; q_bal[v] -= qt
        if br["rate_a"] > 0.0:
            max_th = max(max_th, math.hypot(pf, qf) - br["rate_a"], math.hypot(pt, qt) - br["rate_a"])
        dt = va[u] - va[v]
        max_ang = max(max_ang, br["angmin"] - dt, dt - br["angmax"])
    all_fin = all(math.isfinite(v) for v in (*p_bal, *q_bal, max_vm, max_pg, max_qg, max_th, max_ang, total_cost, d["cost_rs"]))
    max_p = max(abs(x) for x in p_bal) if all_fin else float("nan")
    max_q = max(abs(x) for x in q_bal) if all_fin else float("nan")
    ref_v = max(abs(va[i]) for i, b in enumerate(net["buses"]) if i == net["ref_idx"] or b["type"] == 3)
    cost_err = abs(d["cost_rs"] - total_cost)
    ok = (all_fin and math.isfinite(ref_v) and math.isfinite(cost_err)
          and max_p <= 1e-8 and max_q <= 1e-8 and max_vm <= 1e-7 and max_pg <= 1e-7 and max_qg <= 1e-7
          and max_th <= 1e-7 and max_ang <= 1e-7 and ref_v <= 1e-7
          and cost_err <= 1e-6 * max(1.0, abs(total_cost)))
    if d.get("c_dual_safe") is not None and (not math.isfinite(d["c_dual_safe"]) or d["c_dual_safe"] > total_cost + 1e-9):
        ok = False
    msg = (f"[py-independent] {d['case_id']}: {'PASS' if ok else 'FAIL'} "
           f"cost_py={total_cost:.2f} (diff={cost_err:.2e}) max_P={max_p:.2e} max_Q={max_q:.2e} th={max_th:.2e}")
    return ok, msg


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: independent_verify.py <dump_dir_or_json>", file=sys.stderr)
        return 2
    target = Path(argv[1])
    files = sorted(target.glob("*.json")) if target.is_dir() else [target]
    if not files:
        print(f"No JSON solution files found in {target}", file=sys.stderr)
        return 2
    all_ok = True
    for fp in files:
        ok, msg = verify_dump_file(fp)
        print(msg)
        all_ok = all_ok and ok
    print(f"[py-independent] Verified {len(files)} cases: {'ALL PASS' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
