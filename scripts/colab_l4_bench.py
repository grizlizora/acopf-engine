#!/usr/bin/env python3
"""Universal NVIDIA L4 / Vulkan GPU benchmark & 6-gate verification runner for acopf-engine.

Stdlib-only Python 3. Works on Google Colab (NVIDIA L4), Linux GPU servers, and local macOS/Linux
machines (pass --allow-cpu-fallback on non-NVIDIA/CPU hosts). Supports git clones and zip bundles.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

U64_MAX_SENTINEL = 1_000_000_000_000


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        text=True,
        capture_output=capture,
        check=check,
    )


def try_output(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        cp = run_cmd(cmd, cwd=cwd, check=False, capture=True)
        return (cp.stdout or "").strip() if cp.returncode == 0 else ""
    except OSError:
        return ""


def find_repo_root() -> Path:
    here = Path(__file__).resolve().parent.parent
    if (here / "Cargo.toml").is_file() and (here / "crates" / "acopf-cli").is_dir():
        return here
    cwd = Path.cwd().resolve()
    for cand in [cwd, *cwd.parents]:
        if (cand / "Cargo.toml").is_file() and (cand / "crates" / "acopf-cli").is_dir():
            return cand
    raise SystemExit("ERROR: Could not locate acopf-engine Cargo.toml root.")


def ensure_linux_vulkan_tools() -> dict[str, Any]:
    icd_paths = [
        Path("/usr/share/vulkan/icd.d/nvidia_icd.json"),
        Path("/etc/vulkan/icd.d/nvidia_icd.json"),
    ]
    installed_pkgs = False
    auto_icd_written = False
    auto_icd_lib = None
    if platform.system() == "Linux":
        nv_lib_dir = Path("/usr/lib64-nvidia")
        if nv_lib_dir.is_dir():
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            parts = [p for p in cur_ld.split(":") if p]
            if str(nv_lib_dir) not in parts:
                os.environ["LD_LIBRARY_PATH"] = f"{nv_lib_dir}:{cur_ld}" if cur_ld else str(nv_lib_dir)
        has_vulkaninfo = shutil.which("vulkaninfo") is not None
        has_libvulkan = any(
            Path(p).exists()
            for p in (
                "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
                "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
                "/usr/lib64/libvulkan.so.1",
            )
        )
        if (not has_vulkaninfo or not has_libvulkan) and shutil.which("apt-get"):
            print("[preflight] Installing libvulkan1 vulkan-tools via apt-get...")
            env = {"DEBIAN_FRONTEND": "noninteractive"}
            run_cmd(["apt-get", "update", "-qq"], env=env, check=False, capture=True)
            cp = run_cmd(
                ["apt-get", "install", "-y", "-qq", "libvulkan1", "vulkan-tools"],
                env=env,
                check=False,
                capture=True,
            )
            installed_pkgs = cp.returncode == 0
        has_nvidia = bool(try_output(["nvidia-smi", "-L"]))
        vk_now = try_output(["vulkaninfo", "--summary"])
        if has_nvidia and "nvidia" not in vk_now.lower():
            use_egl = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0").is_file() and not Path("/dev/nvidia-modeset").exists()
            auto_icd_lib = "libEGL_nvidia.so.0" if use_egl else "libGLX_nvidia.so.0"
            icd_target = Path("/etc/vulkan/icd.d/nvidia_icd.json")
            try:
                icd_target.parent.mkdir(parents=True, exist_ok=True)
                icd_payload = {
                    "file_format_version": "1.0.0",
                    "ICD": {"library_path": auto_icd_lib, "api_version": "1.3.289"},
                }
                icd_target.write_text(json.dumps(icd_payload, indent=2) + "\n", encoding="utf-8")
                os.environ["VK_ICD_FILENAMES"] = str(icd_target)
                auto_icd_written = True
                print(f"[preflight] Configured headless Vulkan ICD -> {icd_target} ({auto_icd_lib})")
            except OSError as exc:
                print(f"[preflight] WARN: could not write {icd_target}: {exc}", file=sys.stderr)
    return {
        "apt_installed_vulkan": installed_pkgs,
        "auto_icd_written": auto_icd_written,
        "auto_icd_lib": auto_icd_lib,
        "vk_icd_filenames": os.environ.get("VK_ICD_FILENAMES"),
        "nvidia_icd_present": any(p.is_file() for p in icd_paths),
        "nvidia_icd_paths": [str(p) for p in icd_paths if p.is_file()],
    }


def collect_hardware_telemetry(root: Path) -> dict[str, Any]:
    vk_setup = ensure_linux_vulkan_tools()
    lscpu_raw = try_output(["lscpu"])
    cpu_model = platform.processor() or "unknown"
    vcpus = os.cpu_count() or 1
    for line in lscpu_raw.splitlines():
        if line.lower().startswith("model name:"):
            cpu_model = line.split(":", 1)[1].strip()
        elif line.lower().startswith("cpu(s):"):
            try:
                vcpus = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    if cpu_model in ("", "unknown", "arm") and platform.system() == "Darwin":
        cpu_model = try_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu_model

    nvidia_raw = try_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader",
        ]
    )
    nvidia_gpus: list[dict[str, str]] = []
    for line in nvidia_raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            nvidia_gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total": parts[2],
                    "pcie_gen": parts[3],
                    "pcie_width": parts[4],
                }
            )
    vk_summary = try_output(["vulkaninfo", "--summary"])
    git_sha = try_output(["git", "rev-parse", "--short", "HEAD"], cwd=root) or "unknown"
    return {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "vcpus": vcpus,
        "nvidia_smi_detected": bool(nvidia_gpus),
        "nvidia_gpus": nvidia_gpus,
        "vulkan_summary": vk_summary[:4000],
        "vulkan_setup": vk_setup,
        "git_sha": git_sha,
    }


def ensure_rust_toolchain() -> None:
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.is_dir() and str(cargo_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{cargo_bin}:{os.environ.get('PATH', '')}"
    if shutil.which("cargo"):
        return
    print("[bootstrap] Installing Rust toolchain via rustup...")
    subprocess.run(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
        shell=True,
        check=True,
    )
    os.environ["PATH"] = f"{cargo_bin}:{os.environ.get('PATH', '')}"
    if not shutil.which("cargo"):
        raise SystemExit("ERROR: cargo still unavailable after rustup install.")


def ensure_pglib_dir(root: Path, explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("PGLIB_DIR"):
        candidates.append(Path(os.environ["PGLIB_DIR"]))
    candidates.extend(
        [
            root / "data" / "pglib-opf",
            root.parent / "дослідження_AC-OPF" / "код_github" / "pglib-opf",
        ]
    )
    for c in candidates:
        if (c / "BASELINE.md").is_file():
            return c.resolve()
    target = root / "data" / "pglib-opf"
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[bootstrap] Cloning PGLib-OPF v23.07 into {target}...")
    run_cmd(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            "v23.07",
            "https://github.com/power-grid-lib/pglib-opf.git",
            str(target),
        ],
        check=True,
        capture=False,
    )
    return target.resolve()


def run_timed_json_cmd(
    cmd: list[str], cwd: Path, env: dict[str, str] | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cp = run_cmd(cmd, cwd=cwd, env=env, check=True, capture=True)
    wall_ms = (time.perf_counter() - t0) * 1e3
    parsed = json.loads(cp.stdout)
    return {"wall_time_ms": round(wall_ms, 3), "data": parsed}


def run_cargo_test_step(
    args: list[str], cwd: Path, env: dict[str, str] | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cp = run_cmd(["cargo", "test", "--release", *args], cwd=cwd, env=env, check=False, capture=True)
    wall_ms = (time.perf_counter() - t0) * 1e3
    return {
        "cmd": "cargo test --release " + " ".join(args),
        "returncode": cp.returncode,
        "passed": cp.returncode == 0,
        "wall_time_ms": round(wall_ms, 3),
        "stdout_tail": "\n".join((cp.stdout or "").splitlines()[-25:]),
        "stderr_tail": "\n".join((cp.stderr or "").splitlines()[-15:]),
    }


def merge_ab_scaling(f64_rep: dict[str, Any], df64_rep: dict[str, Any]) -> list[dict[str, Any]]:
    df_map = {(r["kernel"], r["label"]): r for r in df64_rep.get("sweep", [])}
    merged: list[dict[str, Any]] = []
    for r64 in f64_rep.get("sweep", []):
        key = (r64["kernel"], r64["label"])
        rdf = df_map.get(key)
        gpu_f64 = r64["gpu"]["median_ms"]
        gpu_df64 = rdf["gpu"]["median_ms"] if rdf else None
        df64_vs_f64 = (gpu_f64 / max(gpu_df64, 1e-9)) if gpu_df64 is not None else None
        merged.append(
            {
                "kernel": r64["kernel"],
                "label": r64["label"],
                "work_items": r64["work_items"],
                "cpu_median_ms": round(r64["cpu"]["median_ms"], 4),
                "gpu_f64_median_ms": round(gpu_f64, 4),
                "speedup_f64": round(r64["speedup"], 4),
                "cv_f64_pct": round(r64["gpu"]["cv_pct"], 2),
                "gpu_df64_median_ms": round(gpu_df64, 4) if gpu_df64 is not None else None,
                "speedup_df64": round(rdf["speedup"], 4) if rdf else None,
                "cv_df64_pct": round(rdf["gpu"]["cv_pct"], 2) if rdf else None,
                "df64_vs_f64_speedup": round(df64_vs_f64, 4) if df64_vs_f64 is not None else None,
            }
        )
    return merged


def evaluate_six_gates(
    hw: dict[str, Any],
    gpu_info: dict[str, Any],
    f64_rep: dict[str, Any],
    df64_rep: dict[str, Any],
    ab_table: list[dict[str, Any]],
    rust_tests: list[dict[str, Any]],
    prove_ext: dict[str, Any],
    allow_cpu_fallback: bool,
    tier2_ref: dict[str, Any] | None = None,
    tier3_ref: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    gates: list[dict[str, Any]] = []

    # Gate 1: Adapter authenticity
    avail = bool(gpu_info.get("available"))
    vendor = str(gpu_info.get("vendor", ""))
    backend = str(gpu_info.get("backend", ""))
    dev_name = str(gpu_info.get("device_name", ""))
    is_nvidia_vulkan = avail and vendor == "NVIDIA" and backend == "Vulkan"
    if is_nvidia_vulkan and "L4" in dev_name.upper():
        g1_status, g1_detail = "PASS", f"Verified NVIDIA L4 on Vulkan ({dev_name})"
    elif is_nvidia_vulkan:
        g1_status, g1_detail = "PASS", f"Verified NVIDIA Vulkan adapter ({dev_name})"
    elif avail and allow_cpu_fallback:
        g1_status, g1_detail = "WARN", f"Non-NVIDIA GPU accepted via --allow-cpu-fallback ({vendor}/{backend}: {dev_name})"
    elif allow_cpu_fallback:
        g1_status, g1_detail = "WARN", "CPU fallback accepted via --allow-cpu-fallback"
    else:
        g1_status, g1_detail = "FAIL", f"Expected NVIDIA/Vulkan GPU, got available={avail} {vendor}/{backend} ({dev_name})"
    gates.append({"gate": "1_adapter_authenticity", "status": g1_status, "detail": g1_detail})

    # Gate 2: Numerical parity (primary gate + diagnostic df64 transparency)
    has_f64 = bool(f64_rep.get("adapter", {}).get("has_f64"))
    p64_ok = bool(f64_rep.get("all_parity_passed"))
    pdf_ok = bool(df64_rep.get("all_parity_passed"))
    primary_tests_ok = all(t["passed"] for t in rust_tests if t.get("primary", True))
    diag_tests_ok = all(t["passed"] for t in rust_tests if not t.get("primary", True))
    ext_ok = bool(prove_ext.get("passed"))
    fn_primary = sum(int(r.get("false_negatives", 0)) for r in f64_rep.get("parity", []))
    fn_diag = sum(int(r.get("false_negatives", 0)) for r in df64_rep.get("parity", []))
    primary_ok = p64_ok and primary_tests_ok and ext_ok and fn_primary == 0 and fn_diag == 0 and (has_f64 or pdf_ok)
    diag_ok = pdf_ok and diag_tests_ok and fn_diag == 0
    if primary_ok and diag_ok:
        g2_status = "PASS"
    elif primary_ok and has_f64 and fn_diag == 0:
        g2_status = "WARN"
    else:
        g2_status = "FAIL"
    gates.append(
        {
            "gate": "2_numerical_parity",
            "status": g2_status,
            "detail": f"has_f64={has_f64} f64_parity={p64_ok} df64_parity={pdf_ok} fn_primary={fn_primary} fn_diag={fn_diag} primary_tests={primary_tests_ok} diag_tests={diag_tests_ok} prove_external_14={ext_ok}",
        }
    )

    # Gate 3: Zero steady-state allocations
    d64 = int(f64_rep.get("memory_hygiene", {}).get("pool_allocs_delta", -1))
    ddf = int(df64_rep.get("memory_hygiene", {}).get("pool_allocs_delta", -1))
    g3_ok = d64 == 0 and ddf == 0
    gates.append(
        {
            "gate": "3_zero_steady_state_allocs",
            "status": "PASS" if g3_ok else "FAIL",
            "detail": f"pool_allocs_delta f64={d64}, df64={ddf} (expected 0)",
        }
    )

    # Gate 4: Noise / jitter guard (CV <= 15%)
    cvs = [
        float(r["gpu"]["cv_pct"])
        for rep in (f64_rep, df64_rep)
        for r in rep.get("sweep", [])
    ]
    max_cv = max(cvs) if cvs else 0.0
    g4_status = "PASS" if max_cv <= 15.0 else "WARN"
    g4_detail = (
        f"max GPU CV={max_cv:.2f}% <= 15.0%"
        if max_cv <= 15.0
        else f"max GPU CV={max_cv:.2f}% > 15.0% (Colab noisy-neighbor jitter detected)"
    )
    gates.append({"gate": "4_noise_jitter_guard", "status": g4_status, "detail": g4_detail})

    # Gate 5: Transparent Ada f64 vs df64 comparison
    df64_faster = [
        f"{r['kernel']}({r['label']}): {r['df64_vs_f64_speedup']:.2f}x"
        for r in ab_table
        if r["df64_vs_f64_speedup"] is not None and r["df64_vs_f64_speedup"] > 1.05
    ]
    if f64_rep["adapter"].get("has_f64") and df64_faster:
        g5_detail = "df64 faster than native f64 (Ada 1:64 FP64 throttle) on: " + "; ".join(df64_faster[:6])
    elif f64_rep["adapter"].get("has_f64"):
        g5_detail = "Native f64 matched or beat df64 across sweep."
    else:
        g5_detail = "Adapter lacks SHADER_F64; both passes executed df64/f32."
    gates.append({"gate": "5_ada_f64_vs_df64_transparency", "status": "PASS", "detail": g5_detail})

    # Gate 6: GpuMode::Auto sanity (never routes < 1.0x kernels to GPU)
    bad_auto: list[str] = []
    op_fields = [
        ("dot", "thresh_dot", "dot_best_speedup"),
        ("spmv", "thresh_spmv", "spmv_best_speedup"),
        ("branch_batch", "thresh_branch_batch", "branch_best_speedup"),
        ("n1_lodf", "thresh_n1_lodf", "n1_best_speedup"),
        ("td_fbs", "thresh_td_fbs", "td_best_speedup"),
    ]
    for tag, rep in (("f64", f64_rep), ("df64", df64_rep)):
        cal = rep.get("calibration") or {}
        for op, tf, sf in op_fields:
            th = int(cal.get(tf, U64_MAX_SENTINEL))
            sp = float(cal.get(sf, 0.0))
            if sp < 1.0 and th < U64_MAX_SENTINEL:
                bad_auto.append(f"{tag}:{op}(sp={sp:.3f},thresh={th})")
    g6_ok = not bad_auto
    gates.append(
        {
            "gate": "6_gpu_mode_auto_sanity",
            "status": "PASS" if g6_ok else "FAIL",
            "detail": "All <1.0x kernels disabled in GpuMode::Auto"
            if g6_ok
            else f"Sub-1.0x kernels enabled in Auto: {', '.join(bad_auto)}",
        }
    )

    tier_ok = True
    if tier2_ref is not None and not tier2_ref.get("passed"):
        tier_ok = False
    if tier3_ref is not None and not tier3_ref.get("passed"):
        tier_ok = False
    if tier2_ref is not None or tier3_ref is not None:
        gates.append(
            {
                "gate": "7_cpu_tier2_tier3_ref",
                "status": "PASS" if tier_ok else "FAIL",
                "detail": f"tier2={tier2_ref.get('passed') if tier2_ref else 'skipped'} tier3={tier3_ref.get('passed') if tier3_ref else 'skipped'}",
            }
        )

    required_ok = tier_ok and all(g["status"] != "FAIL" for g in gates)
    return gates, required_ok


def canonical_sha256(obj: dict[str, Any]) -> str:
    body = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def print_summary_tables(summary: dict[str, Any]) -> None:
    print("\n=== ACOPF GPU A/B Scaling Table (f64 vs df64) ===")
    print("| Kernel | Size | CPU (ms) | GPU f64 (ms) | Spd f64 | GPU df64 (ms) | Spd df64 | df64/f64 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in summary["ab_scaling_table"]:
        df_ms = f"{r['gpu_df64_median_ms']:.3f}" if r["gpu_df64_median_ms"] is not None else "N/A"
        df_sp = f"{r['speedup_df64']:.2f}x" if r["speedup_df64"] is not None else "N/A"
        df_vs = f"{r['df64_vs_f64_speedup']:.2f}x" if r["df64_vs_f64_speedup"] is not None else "N/A"
        print(
            f"| {r['kernel']} | {r['label']} | {r['cpu_median_ms']:.3f} | "
            f"{r['gpu_f64_median_ms']:.3f} | {r['speedup_f64']:.2f}x | "
            f"{df_ms} | {df_sp} | {df_vs} |"
        )
    print("\n=== 6-Gate Correlation & Anomaly Audit ===")
    for g in summary["audit_gates"]:
        print(f"  [{g['status']:4s}] {g['gate']}: {g['detail']}")
    print(f"\n[colab-l4] report_sha256={summary['report_sha256']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="ACOPF NVIDIA L4 / Vulkan GPU Verification Suite")
    ap.add_argument("--allow-cpu-fallback", action="store_true", help="Allow non-NVIDIA or CPU-only hosts")
    ap.add_argument("--iters", type=int, default=5, help="Timed iterations per sweep point (default: 5)")
    ap.add_argument("--pglib-dir", default=None, help="Path to pglib-opf repository")
    ap.add_argument("--out", default="benchmarks/gpu_l4_verified_summary.json", help="Output summary JSON")
    ap.add_argument("--skip-cpu-tier3", action="store_true", help="Skip Tier-2/Tier-3 CPU reference tests")
    args = ap.parse_args()

    root = find_repo_root()
    hw = collect_hardware_telemetry(root)
    ensure_rust_toolchain()
    pglib_dir = ensure_pglib_dir(root, args.pglib_dir)

    print("[build] Building release acopf-cli...")
    run_cmd(["cargo", "build", "--release", "-p", "acopf-cli"], cwd=root, check=True, capture=False)
    bin_path = root / "target" / "release" / "acopf"

    # Hard Anti-Fraud Gate #1
    gpu_info = json.loads(run_cmd([str(bin_path), "gpu-info"], cwd=root, check=True, capture=True).stdout)
    avail = bool(gpu_info.get("available"))
    vendor = str(gpu_info.get("vendor", ""))
    backend = str(gpu_info.get("backend", ""))
    print(f"[gate-1] acopf gpu-info -> available={avail} vendor={vendor} backend={backend} name={gpu_info.get('device_name')}")
    if not args.allow_cpu_fallback:
        if not avail:
            print("ABORT [Anti-Fraud Gate #1]: GPU adapter unavailable (pass --allow-cpu-fallback to override).", file=sys.stderr)
            return 1
        if hw["nvidia_smi_detected"] and (vendor != "NVIDIA" or backend != "Vulkan"):
            print(f"ABORT [Anti-Fraud Gate #1]: NVIDIA host requires vendor=NVIDIA & backend=Vulkan, got {vendor}/{backend}.", file=sys.stderr)
            return 1

    # 1. Dual-pass A/B acopf bench-gpu in isolated TemporaryDirectory (zero stale /tmp risk)
    with tempfile.TemporaryDirectory(prefix="acopf_bench_") as td:
        tmp_dir = Path(td)
        f64_path, df64_path = tmp_dir / "bench_f64.json", tmp_dir / "bench_df64.json"
        print("[bench-gpu] Pass 1/2: ACOPF_GPU_PRECISION=f64 (PRIMARY)")
        run_cmd([str(bin_path), "bench-gpu", "--iters", str(args.iters), "--out", str(f64_path)], cwd=root, env={"ACOPF_GPU_PRECISION": "f64"}, check=True, capture=False)
        f64_rep = json.loads(f64_path.read_text(encoding="utf-8"))
        has_f64 = bool(f64_rep.get("adapter", {}).get("has_f64"))

        print("[bench-gpu] Pass 2/2: ACOPF_GPU_PRECISION=df64" + (" (DIAGNOSTIC)" if has_f64 else " (PRIMARY)"))
        cp_df = run_cmd([str(bin_path), "bench-gpu", "--iters", str(args.iters), "--out", str(df64_path)], cwd=root, env={"ACOPF_GPU_PRECISION": "df64"}, check=not has_f64, capture=False)
        if cp_df.returncode != 0:
            if not df64_path.is_file():
                raise RuntimeError(f"bench-gpu df64 exited {cp_df.returncode} without writing {df64_path}")
            print(f"[bench-gpu] WARN: diagnostic df64 pass exited {cp_df.returncode} on has_f64=true GPU; continuing full suite.")
        df64_rep = json.loads(df64_path.read_text(encoding="utf-8"))

    # 2. Rust GPU unit/integration & E2E tests (tagged primary vs diagnostic)
    test_specs = [
        (["-p", "acopf-gpu", "--test", "test_gpu_backend", "--test", "test_gpu_parity_and_pool"], "f64"),
        (["-p", "acopf-gpu", "--test", "test_gpu_backend", "--test", "test_gpu_parity_and_pool"], "df64"),
        (["-p", "acopf-solver", "--test", "test_gpu_e2e"], "f64"),
        (["-p", "acopf-solver", "--test", "test_gpu_e2e"], "df64"),
    ]
    rust_tests: list[dict[str, Any]] = []
    for targs, prec in test_specs:
        res = run_cargo_test_step(targs, root, {"ACOPF_GPU_PRECISION": prec})
        res["precision"] = prec
        res["primary"] = (prec == "f64") or (not has_f64)
        rust_tests.append(res)

    # 4. E2E workloads on the same host
    print("[e2e] Running td-1m CPU vs Auto (f64 & df64)...")
    td_base = [str(bin_path), "bench", "--suite", "td-1m", "--pglib-dir", str(pglib_dir)]
    e2e_td_1m = {
        "cpu": run_timed_json_cmd([*td_base, "--gpu-mode", "cpu"], root),
        "auto_f64": run_timed_json_cmd([*td_base, "--gpu-mode", "auto"], root, {"ACOPF_GPU_PRECISION": "f64"}),
        "auto_df64": run_timed_json_cmd([*td_base, "--gpu-mode", "auto"], root, {"ACOPF_GPU_PRECISION": "df64"}),
    }

    print("[e2e] Running n1_case10000 CPU vs Auto (f64 & df64)...")
    n1_case = pglib_dir / "pglib_opf_case10000_goc.m"
    n1_base = [str(bin_path), "screen-n1", str(n1_case), "--limit", "10"]
    e2e_n1 = {
        "cpu": run_timed_json_cmd([*n1_base, "--gpu-mode", "cpu"], root),
        "auto_f64": run_timed_json_cmd([*n1_base, "--gpu-mode", "auto"], root, {"ACOPF_GPU_PRECISION": "f64"}),
        "auto_df64": run_timed_json_cmd([*n1_base, "--gpu-mode", "auto"], root, {"ACOPF_GPU_PRECISION": "df64"}),
    }

    print("[e2e] Running ./start.sh prove-external (14 cases + pure-Python verifier)...")
    t_ext = time.perf_counter()
    cp_ext = run_cmd(["bash", str(root / "start.sh"), "prove-external", "--pglib-dir", str(pglib_dir)], cwd=root, check=False, capture=True)
    prove_ext = {
        "passed": cp_ext.returncode == 0,
        "returncode": cp_ext.returncode,
        "wall_time_ms": round((time.perf_counter() - t_ext) * 1e3, 3),
        "stdout_tail": "\n".join((cp_ext.stdout or "").splitlines()[-22:]),
    }

    tier2_ref = None
    tier3_ref = None
    if not args.skip_cpu_tier3:
        print("[e2e] Running CPU Tier-2 & Tier-3 reference tests...")
        tier2_ref = run_cargo_test_step(
            ["-p", "acopf-solver", "--test", "test_pglib_tier2_perf", "--", "--ignored", "--nocapture"],
            root,
            {"ACOPF_PERF_SCALE": "3.0"},
        )
        tier3_ref = run_cargo_test_step(["-p", "acopf-solver", "--test", "test_large_scale_grids", "--", "--include-ignored", "--test-threads=1", "--nocapture"], root)

    ab_table = merge_ab_scaling(f64_rep, df64_rep)
    audit_gates, required_ok = evaluate_six_gates(
        hw, gpu_info, f64_rep, df64_rep, ab_table, rust_tests, prove_ext, args.allow_cpu_fallback, tier2_ref, tier3_ref
    )

    summary: dict[str, Any] = {
        "engine": "acopf-engine",
        "git_sha": hw["git_sha"],
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "zero_posthoc_offset": True,
        "hardware": hw,
        "cold_init_ms": {"f64": f64_rep["cold_init_ms"], "df64": df64_rep["cold_init_ms"]},
        "adapter": {"f64": f64_rep["adapter"], "df64": df64_rep["adapter"]},
        "parity": {"f64": f64_rep["parity"], "df64": df64_rep["parity"]},
        "ab_scaling_table": ab_table,
        "memory_hygiene": {"f64": f64_rep["memory_hygiene"], "df64": df64_rep["memory_hygiene"]},
        "calibration": {"f64": f64_rep["calibration"], "df64": df64_rep["calibration"]},
        "e2e_workloads": {
            "rust_gpu_tests": rust_tests,
            "td_1m": e2e_td_1m,
            "n1_case10000": e2e_n1,
            "prove_external": prove_ext,
            "tier2_cpu_ref": tier2_ref,
            "tier3_cpu_ref": tier3_ref,
        },
        "audit_gates": audit_gates,
        "all_required_gates_passed": required_ok,
        "report_sha256": "",
    }
    summary["report_sha256"] = canonical_sha256(summary)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_summary_tables(summary)
    print(f"[colab-l4] Wrote verified summary -> {out_path}")
    return 0 if required_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
