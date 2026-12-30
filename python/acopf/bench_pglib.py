"""PGLib-OPF cost-parity & local CPU benchmark runner (atomic JSON + CSV logs)."""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

from acopf import solve_matpower

TIER_CASES = [
    ("pglib_opf_case14_ieee", "pglib_opf_case14_ieee.m"),
    ("pglib_opf_case14_ieee__api", "api/pglib_opf_case14_ieee__api.m"),
    ("pglib_opf_case14_ieee__sad", "sad/pglib_opf_case14_ieee__sad.m"),
    ("pglib_opf_case30_ieee", "pglib_opf_case30_ieee.m"),
    ("pglib_opf_case118_ieee", "pglib_opf_case118_ieee.m"),
    ("pglib_opf_case118_ieee__api", "api/pglib_opf_case118_ieee__api.m"),
    ("pglib_opf_case118_ieee__sad", "sad/pglib_opf_case118_ieee__sad.m"),
    ("pglib_opf_case300_ieee", "pglib_opf_case300_ieee.m"),
    ("pglib_opf_case300_ieee__api", "api/pglib_opf_case300_ieee__api.m"),
    ("pglib_opf_case300_ieee__sad", "sad/pglib_opf_case300_ieee__sad.m"),
    ("pglib_opf_case1354_pegase", "pglib_opf_case1354_pegase.m"),
]


def parse_baseline_md(baseline_path: Path) -> dict[str, float]:
    ref: dict[str, float] = {}
    pat = re.compile(r"^\|\s*(pglib_opf_[^\s|]+)\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*[^|]+\|\s*([0-9.eE+-]+)\s*\|")
    for line in baseline_path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            ref[m.group(1)] = float(m.group(2))
    return ref


def git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "uncommitted"


def run_benchmark(pglib_dir: Path, out_dir: Path | None = None) -> dict[str, Any]:
    baselines = parse_baseline_md(pglib_dir / "BASELINE.md")
    rows: list[dict[str, Any]] = []
    for case_id, rel in TIER_CASES:
        res = solve_matpower(pglib_dir / rel)
        assert res["ok"], f"{case_id} failed: {res.get('error')}"
        sol, ver = res["solution"], res["verification"]
        base_cost = baselines.get(case_id, float("nan"))
        gap_pct = 100.0 * (ver["total_cost"] - base_cost) / base_cost if base_cost == base_cost else float("nan")
        rows.append({
            "case": case_id,
            "feasible_gs1": ver["feasible"],
            "cost": round(ver["total_cost"], 2),
            "baseline_ipopt_cost": base_cost,
            "gap_vs_baseline_pct": round(gap_pct, 4),
            "wall_time_ms": round(sol["metrics"]["wall_time_ms"], 2),
            "iters_coarse_ipm": sol["metrics"]["iterations_coarse_ipm"],
            "iters_ipm": sol["metrics"]["iterations_ipm"],
            "iters_pdas": sol["metrics"]["iterations_pdas"],
            "woodbury_updates": sol["metrics"]["woodbury_updates"],
            "max_pq_mismatch": max(ver["max_p_mismatch"], ver["max_q_mismatch"]),
            "warmstart_gate": sol["metrics"]["warmstart_gate"],
        })
    if resource is not None:
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mb = round(rss_kb / (1024 * 1024 if sys.platform == "darwin" else 1024), 2)
    else:
        peak_rss_mb = 0.0
    report = {
        "engine": "acopf-engine",
        "git_sha": git_sha(Path(__file__).resolve().parents[2]),
        "seed": 42,
        "cpu_only": True,
        "cost_reference_only": "PGLib-OPF BASELINE.md v23.07 (no cross-hardware runtime ratios)",
        "peak_rss_mb": peak_rss_mb,
        "results": rows,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "pglib_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (out_dir / "pglib_benchmark.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return report


if __name__ == "__main__":
    engine_root = Path(__file__).resolve().parents[2]
    env_dir = os.environ.get("PGLIB_DIR")
    candidates = [
        Path(env_dir) if env_dir else None,
        engine_root / "data" / "pglib-opf",
        engine_root.parent / "дослідження_AC-OPF" / "код_github" / "pglib-opf",
    ]
    pglib = next((p for p in candidates if p is not None and p.is_dir()), candidates[-1])
    out = engine_root / "benchmarks"
    rep = run_benchmark(pglib, out)
    print(json.dumps(rep, indent=2))
