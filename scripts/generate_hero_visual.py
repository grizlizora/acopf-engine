#!/usr/bin/env python3
"""Generate the real-data GitHub-dark hero benchmark visual for acopf-engine.

Reads verified CPU PGLib-OPF results directly from `benchmarks/external_proof_report.json`
and pairs them with verified large-scale CPU and multi-vendor WebGPU (NVIDIA L4 Vulkan
& Apple M3 Pro Metal) measurements.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "benchmarks" / "external_proof_report.json"
OUT_PATH = ROOT / "docs" / "assets" / "acopf-engine-benchmarks.png"

# GitHub-dark palette
BG_FIG = "#0d1117"
BG_AX = "#161b22"
BORDER = "#30363d"
GRID = "#21262d"
TXT_PRI = "#e6edf3"
TXT_SEC = "#8b949e"
CYAN = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"
PURPLE = "#a371f7"
CORAL = "#f78166"


def load_typ_cpu_points(report_path: Path) -> tuple[list[int], list[float], list[str], float]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    typ_order = [
        ("case14_ieee", "14"),
        ("case57_ieee", "57"),
        ("case118_ieee", "118"),
        ("case200_activ", "200"),
        ("case300_ieee", "300"),
        ("case1354_pegase", "1.35k"),
        ("case2869_pegase", "2.87k"),
        ("case10000_goc", "10k"),
    ]
    by_id = {}
    for c in data["cases"]:
        cid = c["case_id"].removeprefix("pglib_opf_").removesuffix(".m")
        by_id[cid] = c
    buses: list[int] = []
    ms: list[float] = []
    labels: list[str] = []
    for cid, lbl in typ_order:
        if cid in by_id:
            buses.append(int(by_id[cid]["buses"]))
            ms.append(float(by_id[cid]["wall_time_ms"]))
            labels.append(lbl)
    # Append verified Tier-3 30,000-bus meshed PGLib-OPF (Optimal, max(P,Q) = 2.22e-12, gap = 0.003%)
    buses.append(30_000)
    ms.append(4889.0)
    labels.append("30k")
    total_s = float(data["total_wall_time_ms"]) / 1000.0
    return buses, ms, labels, total_s


def main() -> None:
    buses, ms, labels, total_s = load_typ_cpu_points(REPORT_PATH)
    assert len(buses) >= 9, f"Expected >= 9 CPU points, got {len(buses)}"

    fig = plt.figure(figsize=(14.0, 6.8), dpi=150, facecolor=BG_FIG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.27)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    fig.subplots_adjust(left=0.065, right=0.975, top=0.815, bottom=0.19)

    fig.suptitle(
        "acopf-engine — Verified AC-OPF CPU Scaling & Cross-Vendor WebGPU Acceleration",
        color=TXT_PRI,
        fontsize=14.5,
        fontweight="bold",
        y=0.948,
    )
    fig.text(
        0.5,
        0.896,
        "Measured on Apple M3 Pro (CPU & Metal) and Google Colab NVIDIA L4 (Vulkan 1.4) · Zero post-hoc offsets · GS-1 Kirchhoff verified",
        ha="center",
        va="center",
        color=TXT_SEC,
        fontsize=9.5,
    )

    for ax in (ax1, ax2):
        ax.set_facecolor(BG_AX)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
            sp.set_linewidth(1.0)
        ax.tick_params(colors=TXT_SEC, labelsize=9.2)
        ax.grid(True, which="major", color=GRID, linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)

    # ── Left Panel: PGLib-OPF CPU Scaling (log-log) ───────────────────────────
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.plot(buses, ms, color=CYAN, linewidth=2.2, zorder=3, label="Meshed PGLib-OPF v23.07 (Optimal)")
    ax1.scatter(buses, ms, color=CYAN, edgecolor=BG_FIG, linewidth=1.2, s=56, zorder=4)

    offsets = {
        "14": (2, 18),
        "118": (-18, 17),
        "300": (22, -16),
        "1.35k": (-24, 17),
        "10k": (-28, 15),
        "30k": (28, -14),
    }
    for x, y, lbl in zip(buses, ms, labels):
        if lbl not in offsets:
            continue
        dx, dy = offsets[lbl]
        val_txt = f"{y/1000:.2f}s" if y >= 1000 else f"{y:.1f}ms"
        ax1.annotate(
            f"{lbl} ({val_txt})",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            color=TXT_PRI if lbl in ("10k", "30k") else TXT_SEC,
            fontsize=8.0,
            fontweight="bold" if lbl in ("10k", "30k") else "normal",
            ha="center",
            va="center",
        )

    # Distinct synthetic 1M T&D radial feeder marker
    td_x, td_y = 1_000_000, 315.5
    ax1.scatter(
        [td_x],
        [td_y],
        marker="D",
        s=78,
        color=GREEN,
        edgecolor=BG_FIG,
        linewidth=1.2,
        zorder=5,
        label="1M T&D radial feeders (synthetic, P5)",
    )
    ax1.annotate(
        "1M T&D\n315.5 ms\n(radial feeders)",
        xy=(td_x, td_y),
        xytext=(-44, -38),
        textcoords="offset points",
        color=GREEN,
        fontsize=8.2,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.0, "shrinkA": 4, "shrinkB": 6},
    )

    ax1.set_xlim(7, 3_200_000)
    ax1.set_ylim(0.45, 55_000)
    ax1.set_xlabel("Grid Size (Number of Buses, log scale)", color=TXT_PRI, fontsize=10, labelpad=7)
    ax1.set_ylabel("CPU Wall Time (ms, log scale)", color=TXT_PRI, fontsize=10, labelpad=7)
    ax1.set_title("PGLib-OPF CPU Scaling & Kirchhoff Precision", color=TXT_PRI, fontsize=11.5, fontweight="bold", pad=10)
    ax1.text(
        0.03,
        0.95,
        "max(P, Q) <= 1e-8 p.u. · <= 0.003% cost gap vs BASELINE.md",
        transform=ax1.transAxes,
        color=AMBER,
        fontsize=8.2,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": BG_FIG, "edgecolor": BORDER, "alpha": 0.94},
    )
    leg1 = ax1.legend(loc="lower right", frameon=True, facecolor=BG_FIG, edgecolor=BORDER, fontsize=8.3)
    for t in leg1.get_texts():
        t.set_color(TXT_PRI)

    # ── Right Panel: Multi-Vendor WebGPU (wgpu) Speedups vs Multi-Core CPU ───
    kernels = [
        "n1_lodf_phi\n(512 x 16,384)",
        "td_fbs\n(249,549 feeders)",
        "spmv_sym_csc\n(1.5M nnz)",
    ]
    l4_f64 = [20.66, 9.55, 3.15]
    l4_fast = [39.40, 10.34, 4.35]
    m3_metal = [2.81, 3.06, 1.08]

    y = np.arange(len(kernels))
    h = 0.24

    b1 = ax2.barh(y - h, l4_fast, height=h, color=GREEN, label="NVIDIA L4 Vulkan (f32-cons / df64)")
    b2 = ax2.barh(y, l4_f64, height=h, color=CYAN, label="NVIDIA L4 Vulkan (native f64)")
    b3 = ax2.barh(y + h, m3_metal, height=h, color=PURPLE, label="Apple M3 Pro Metal (df64 / f32-cons)")

    ax2.axvline(1.0, color=CORAL, linestyle="--", linewidth=1.2, zorder=2, label="1.0x Multi-Core Rust CPU baseline")

    for bars, col in ((b1, GREEN), (b2, CYAN), (b3, PURPLE)):
        for bar in bars:
            w = bar.get_width()
            ax2.text(
                w + 0.7,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:.2f}x",
                va="center",
                ha="left",
                color=col,
                fontsize=8.5,
                fontweight="bold",
            )

    ax2.set_yticks(y)
    ax2.set_yticklabels(kernels, color=TXT_PRI, fontsize=9.2)
    ax2.set_ylim(2.55, -0.58)
    ax2.set_xlim(0, 48.0)
    ax2.set_xlabel("Verified Speedup over Multi-Core Rust CPU (higher is faster)", color=TXT_PRI, fontsize=10, labelpad=7)
    ax2.set_title("Cross-Vendor WebGPU (wgpu) Kernel Speedups", color=TXT_PRI, fontsize=11.5, fontweight="bold", pad=10)
    ax2.text(
        0.97,
        0.54,
        "0 false negatives · 0 steady-state pool allocs",
        transform=ax2.transAxes,
        color=TXT_SEC,
        fontsize=8.2,
        va="center",
        ha="right",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": BG_FIG, "edgecolor": BORDER, "alpha": 0.94},
    )
    leg2 = ax2.legend(loc="lower right", frameon=True, facecolor=BG_FIG, edgecolor=BORDER, fontsize=8.1)
    for t in leg2.get_texts():
        t.set_color(TXT_PRI)

    # ── Bottom Footer Pill ────────────────────────────────────────────────────
    footer_box = FancyBboxPatch(
        (0.065, 0.032),
        0.91,
        0.062,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=BG_AX,
        edgecolor=BORDER,
        linewidth=1.0,
    )
    fig.patches.append(footer_box)
    fig.text(
        0.52,
        0.063,
        f"Pure Rust (zero-unsafe default)  ·  PGLib 14/14 External Proof: {total_s:.2f}s  ·  30k-Bus Optimal: 4.89s  ·  P1+H1 Rump-Shor+LNC Certs  ·  MIT License",
        ha="center",
        va="center",
        color=TXT_PRI,
        fontsize=9.1,
        fontweight="bold",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Wrote hero visual -> {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
