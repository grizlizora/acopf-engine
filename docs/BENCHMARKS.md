# Benchmarks (Honest CPU & Cross-Vendor GPU Methodology)

All CPU measurements below are recorded on a single Apple Silicon laptop CPU (Apple M3 Pro, `GpuMode::Cpu`, `seed = 42`, `0` post-hoc cost offsets, verified on the **full uncompressed grid** by `acopf_core::verify_solution`). GPU measurements are recorded live on Google Colab **NVIDIA L4 (Vulkan 1.4.312)** and local **Apple M3 Pro (Metal)**.

> **Methodology Notice:** Official PGLib-OPF `v23.07` `BASELINE.md` reference costs are used strictly for **objective-cost parity**. We explicitly **do not** report cross-hardware timing ratios against `BASELINE.md` Ipopt wall-clock times because they were measured on different CPUs and linear solvers.

**Raw Provenance Artifacts:**
- [benchmarks/external_proof_report.json](../benchmarks/external_proof_report.json)
- [benchmarks/pglib_benchmark.json](../benchmarks/pglib_benchmark.json)
- [benchmarks/pglib_benchmark.csv](../benchmarks/pglib_benchmark.csv)
- [calibrated_profile.json](../calibrated_profile.json)

---

## Verified CPU Matrix (`prove-external` 14-Case + Tier-3 + Experimental 78k)

| Benchmark Case | Buses | Status | Cost Gap vs. PGLib `BASELINE.md` | `max(P, Q)` Mismatch (p.u.) | Wall Time (CPU) | Notes |
|---|---:|---|---:|---:|---:|---|
| `pglib_opf_case14_ieee` | 14 | `Optimal` | `-0.0009%` | `5.89e-11` | `1.0–1.4 ms` | `P1+H1` cert gap `0.004%` |
| `pglib_opf_case57_ieee` | 57 | `Optimal` | `+0.0009%` | `1.99e-14` | `1.0 ms` | `P1+H1` exact-SDP cert gap `0.020%` |
| `pglib_opf_case118_ieee` | 118 | `Optimal` | `-0.0004%` | `6.97e-14` | `5.7–6.6 ms` | `P1+H1` exact-SDP cert gap `0.051%` |
| `pglib_opf_case200_activ` | 200 | `Optimal` | `-0.0016%` | `5.38e-13` | `8.5 ms` | `P1+H1` cert gap `0.001%` |
| `pglib_opf_case300_ieee` | 300 | `Optimal` | `-0.0000%` | `9.27e-13` | `8.2–8.8 ms` | `P1+H1` exact-SDP cert gap `0.180%` |
| `pglib_opf_case1354_pegase` | 1,354 | `Optimal` | `+0.0035%` | `1.94e-12` | `93.2–96.0 ms` | `P1+H1` exact-SDP cert gap `1.550%` (`24` iters) |
| `pglib_opf_case2000_goc` | 2,000 | `Optimal` | `Tier-2 PASS` | `6.50e-13` | `87.5–95.3 ms` | `18` IPM iters (`Tier-2` gate) |
| `pglib_opf_case2869_pegase` | 2,869 | `Optimal` | `-0.0004%` | `6.44e-11` | `199.7–204.3 ms` | `22` IPM iters (`Tier-2` gate) |
| `pglib_opf_case10000_goc` | 10,000 | `Optimal` | `+0.0023%` | `8.70e-13` | `816.5–884.3 ms` | `38` IPM iters (`nnz_L = 668,710`, `drift = 0`) |
| `pglib_opf_case30000_goc` | 30,000 | `Optimal` | `+0.003%` | `2.22e-12` | `4.89 s` | `73` IPM iters (`nnz_L = 1,868,499`, `drift = 0`, `require_optimal = true`) |
| `pglib_opf_case78484_epigrids` | 78,478 | `MaxIterations` | Experimental | `6.17e-08` | `79.42 s` | `160` IPM iters, `1.95 GB` peak RSS, `nnz_L = 12,134,407` (`feas=false`, above `1e-8`) |
| `1M T&D` (`case2000_goc` + radial feeders) | 1,000,000 | `Optimal` | n/a (synthetic) | `8.96e-09` | `315.5–316.3 ms` | `998,196` radial buses compressed (`P5` atomic wave-parallel SoA), verified uncompressed |

---

## 9-Case Large Blind PGLib Sweep (`1888..13659` Buses)

| Case | Buses | `GS-1` Feasible | Status | Gap vs. `BASELINE.md` | `max(P, Q)` | IPM Iters | Wall Time |
|---|---:|---|---|---:|---:|---:|---:|
| `pglib_opf_case1888_rte` | 1,888 | `true` | `Optimal` | `+0.0022%` | `6.24e-12` | 27 | `157.7 ms` |
| `pglib_opf_case2383wp_k` | 2,383 | `true` | `Optimal` | `-0.0004%` | `3.90e-11` | 24 | `163.8 ms` |
| `pglib_opf_case2869_pegase__api` | 2,869 | `true` | `Optimal` | `-0.0004%` | `6.93e-12` | 25 | `216.1 ms` |
| `pglib_opf_case2869_pegase__sad` | 2,869 | `true` | `Optimal` | `-0.0010%` | `5.89e-11` | 24 | `214.7 ms` |
| `pglib_opf_case3120sp_k` | 3,120 | `true` | `Optimal` | `-0.0014%` | `9.72e-12` | 64 | `561.4 ms` |
| `pglib_opf_case4661_sdet` | 4,661 | `false` | `MaxIterations` | `+13.7728%` | `1.14e-05` | 100 | `4.61 s` |
| `pglib_opf_case6470_rte` | 6,470 | `true` | `Optimal` | `-0.0013%` | `5.16e-12` | 23 | `338.2 ms` |
| `pglib_opf_case9241_pegase` | 9,241 | `true` | `Optimal` | `-0.0001%` | `4.59e-12` | 26 | `689.9 ms` |
| `pglib_opf_case13659_pegase` | 13,659 | `true` | `FeasibleSuboptimal` | `+0.0005%` | `1.87e-09` | 100 | `9.04 s` |

**Summary:** `8/9` passed `GS-1` + `|gap| <= 0.25%` (`7/9` `Optimal` + `case13659_pegase` `feas=true`, `pq = 1.87e-09`, `gap = +0.0005%`, `9.04 s`); `pglib_opf_case4661_sdet` (`pq = 1.14e-05`, `4.61 s`) remains open.

---

## `P1+H1` Dual Certificates vs. Shor SDP / `BASELINE.md` (`typ` / `api` / `sad`)

All `P1+H1` bounds are Rump/Higham IEEE-754 verified (`C_dual_safe <= C_primal`, `valid_lower_bound = true`, `farkas_ray_detected = false`, `100%` Beat-`QC` sweep, `prove-external = 4.96–5.20 s`):
- Typical (`typ`) grids reach the exact-SDP floor: `case14 = 0.004%`, `case57 = 0.020%`, `case200 = 0.001%`, `case118 = 0.051%`, `case300 = 0.180%`, `case1354 = 1.550%`.
- Stressed angle/thermal (`api`/`sad`) grids with Chordal Clique-Tree Dual ALM + LNC-1/LNC-2: `case14__api = 0.000%`, `case14__sad = 0.091%`, `case118__sad = 1.854%`, `case118__api = 11.181%`, `case300__api = 0.106%`, `case300__sad = 0.216%`.
- Zero-leakage LGFO calibration (`pglib-lgfo-v3`, family-disjoint `TRAIN`/`VAL`/`BLIND` + 8 random canaries, [calibrated_profile.json](../calibrated_profile.json)): `ipm_accepted = false`, `p1_alm_accepted = false` (honestly retains baseline defaults when no candidate clears the 6-criteria paired blind gate).

---

## Verified Cross-Vendor GPU Benchmarks (NVIDIA L4 Vulkan 1.4 & Apple M3 Pro Metal)

Hardware-measured WebGPU (`wgpu`) speedups vs. multi-core Rust CPU (`all_parity_passed = true` on primary precision, `pool_allocs_delta = 0`, `0` false negatives):

| Kernel | Peak Workload | NVIDIA L4 Vulkan (`f64` / `f32-df64`) | Apple M3 Pro Metal (`df64` / `f32-cons`) |
|---|---|---:|---:|
| `n1_lodf_phi` | `512 × 16,384` | **`20.66×` (`0.415 ms` `f64`) / `39.40×` (`0.220 ms` `f32`)** | **`2.81×`** (`1.30–1.32 ms`, `0` FN) |
| `td_fbs` | `249,549` feeders | **`9.55×` (`1.494 ms` `f64`) / `10.34×` (`1.410 ms` `df64`)** | **`3.06×–5.61×`** (`1.66–2.82 ms`) |
| `spmv_sym_csc` | `1,500,000` nnz | **`3.15×` (`1.759 ms` `f64`) / `4.35×` (`1.253 ms` `df64`)** | **`1.08×`** (`1.54–1.55 ms`, SELL-32-σ) |
| `branch_batch` | `12,706 × 24` | PCIe-bound (`GpuMode::Auto` routes CPU) | `0.29×` (`GpuMode::Auto` routes CPU) |
| `dot` | `4,194,304` | PCIe-bound (`GpuMode::Auto` routes CPU) | `0.29×` (`GpuMode::Auto` routes CPU) |

---

## Reproducing Locally

```bash
# 14-case official PGLib-OPF external proof + pure-Python stdlib cross-verification (< 60 s)
./start.sh prove-external --check-determinism

# Release Tier-2 performance & P1+H1 certificate gates
cargo test --release -p acopf-solver --test test_pglib_tier2_perf release_pglib_tier2_perf_gate -- --ignored --nocapture
cargo test --release -p acopf-solver --test test_dual_certificates release_p1_h1_certificate_tier2 -- --ignored --nocapture

# Release Tier-3 large-scale gates (1M T&D, 10k, 30k)
cargo test --release -p acopf-solver --test test_large_scale_grids release_tier3_1m_td -- --ignored --nocapture
cargo test --release -p acopf-solver --test test_large_scale_grids release_tier3_10k -- --ignored --nocapture
cargo test --release -p acopf-solver --test test_large_scale_grids release_tier3_30k -- --ignored --nocapture

# Large blind PGLib sweep (1888..13659 buses, typ/api/sad)
cargo test --release -p acopf-solver --test test_blind_pglib_and_formats release_phase27_large_blind_pglib -- --ignored --nocapture
```
