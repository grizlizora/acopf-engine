# acopf-engine

[![CI](https://github.com/grizlizora/acopf-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/grizlizora/acopf-engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/grizlizora/acopf-engine?logo=github&logoColor=white)](https://github.com/grizlizora/acopf-engine/releases/tag/v0.1.0)
[![Open in Colab](https://img.shields.io/badge/Open_in_Colab-NVIDIA_L4-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/grizlizora/acopf-engine/blob/main/notebooks/colab_l4_bench.ipynb)
[![30k-Bus AC-OPF](https://img.shields.io/badge/30k--Bus_AC--OPF-4.89s_Optimal-3fb950)](docs/BENCHMARKS.md)
[![Rust](https://img.shields.io/badge/Rust-Edition_2021-DEA584?logo=rust&logoColor=white)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](python/pyproject.toml)
[![WebGPU](https://img.shields.io/badge/WebGPU-WGSL_f64%2Fdf64-005A9C?logo=vulkan&logoColor=white)](crates/acopf-gpu/Cargo.toml)
[![TypeScript](https://img.shields.io/badge/MCP-TypeScript-3178C6?logo=typescript&logoColor=white)](mcp/src/mcp_server.ts)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`acopf-engine` is a deterministic, zero-`unsafe` (default build) pure-Rust primal-dual interior-point AC Optimal Power Flow (AC-OPF) engine with independent exact Kirchhoff verification (`GS-1`), rigorous Rump-Shor + LNC dual lower-bound certificates (`P1+H1`), radial T&D compression (`P5`), N-1 contingency screening, and cross-vendor WebGPU (`wgpu`) acceleration. It is built for power-systems engineers, grid operators, and optimization researchers who need auditable, zero-Docker AC-OPF execution across CPU and Vulkan/Metal/DX12 GPUs without proprietary solver or CUDA lock-in.

![acopf-engine Verified Benchmarks](docs/assets/acopf-engine-benchmarks.png)

---

## Documentation Index

| Document | Purpose |
|---|---|
| [VERIFY.md](VERIFY.md) | Offline verification: pure-Python stdlib Kirchhoff oracle, SymPy proofs, and 7-gate GPU audit |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full verified CPU (`14`–`30k` + `1M T&D`), 9-case blind sweep, `P1+H1` gaps, and L4/Metal GPU tables |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | CLI, Rust crates, Python/C-ABI FFI, REST + gRPC server, and MCP server integration |
| [docs/FAQ.md](docs/FAQ.md) | Honest comparisons, verification guarantees, hardware scope, and common questions |
| [llms.txt](llms.txt) | Machine-readable repository summary, verified metrics, and scope boundaries |
| [notebooks/colab_l4_bench.ipynb](notebooks/colab_l4_bench.ipynb) | 1-click Google Colab NVIDIA L4 Vulkan dual-pass benchmark & audit notebook |
| [CITATION.cff](CITATION.cff) / [codemeta.json](codemeta.json) / [.zenodo.json](.zenodo.json) | Citation, Schema.org `SoftwareSourceCode`, and Zenodo archival metadata |

---

## Architecture

```text
  MATPOWER .m / PSS/E .raw / PowerModels JSON
                       │
                       ▼
           acopf-core (CSR Graph & Physics)
                       │
       ┌───────────────┼───────────────┐
       ▼               ▼               ▼
  acopf-linalg    acopf-solver     acopf-gpu
 (AMD/ND + SQD   (Mehrotra IPM +  (WebGPU wgpu
  Supernodal     P1+H1 Rump-Shor   f64 / df64 /
    LDL^T)       + P5 T&D + N-1)   f32-cons)
       └───────────────┼───────────────┘
                       ▼
        GS-1 Independent Kirchhoff Verifier
                       │
                       ▼
    CLI · Python · C-ABI · REST+gRPC · MCP Server
```

---

## Quick Start

```bash
# 1. Fast workspace suite: Rust tests + Python pytest + MCP TypeScript tests (< 5 s)
./start.sh verify-fast

# 2. 14-case official PGLib-OPF (v23.07) external proof + pure-Python stdlib Kirchhoff verifier
./start.sh prove-external

# 3. Solve a grid with optional rigorous P1+H1 dual lower-bound certificate
./start.sh solve data/pglib-opf/pglib_opf_case118_ieee.m --certify

# 4. Cross-vendor WebGPU (Vulkan / Metal / DX12) 6-kernel parity + scaling sweep
./start.sh bench-gpu --iters 5 --out /tmp/bench_gpu.json

# 5. Full NVIDIA L4 / Vulkan A/B benchmark & 7-gate correlation audit
./start.sh colab-l4
```

If `data/pglib-opf` is not present locally, clone PGLib-OPF `v23.07` once:
`git clone --depth 1 --branch v23.07 https://github.com/power-grid-lib/pglib-opf.git data/pglib-opf`

---

## Verified Highlights

| Benchmark / Workload | Hardware | Verified Result | Exact Precision / Caveat |
|---|---|---|---|
| **PGLib-OPF 14-case external proof** | Apple M3 Pro CPU | **14/14 `Optimal`** (`4.96–5.20 s` total) | `max(P,Q) <= 1e-8` p.u., `diff = 0.00e+00` vs stdlib Python |
| **`case10000_goc` / `case30000_goc`** | Apple M3 Pro CPU | **`816–884 ms`** / **`4.89 s`** (`73` iters) | `pq = 8.7e-13` / `2.2e-12`, `<= 0.003%` vs `BASELINE.md` |
| **9-case Large Blind PGLib (`1.8k`–`13.6k`)** | Apple M3 Pro CPU | **`8/9` `GS-1` PASS** (`case13659` `1.87e-9`) | `case4661_sdet` remains open (`pq = 1.14e-5`) |
| **`P1+H1` Dual Lower Bounds** | Apple M3 Pro CPU | **`100%` Beat-`QC`** (`case57 = 0.020%`, `case118 = 0.051%`) | `C_dual_safe <= C_primal`, 5 SymPy symbolic proofs |
| **`1M T&D` Synthetic Radial Feeders** | Apple M3 Pro CPU | **`315.5 ms`** (`998,196` radial buses compressed) | `pq = 8.97e-9` uncompressed; **not** a 1M meshed grid |
| **WebGPU `n1_lodf_phi` (`512×16,384`)** | NVIDIA L4 Vulkan / M3 Pro Metal | **`20.66×` `f64` / `39.40×` `f32`** (L4) · **`2.81×`** (Metal) | `0` false negatives, `0` steady-state pool allocs |
| **WebGPU `td_fbs` (`249,549` feeders)** | NVIDIA L4 Vulkan / M3 Pro Metal | **`9.55×` `f64` / `10.34×` `df64`** (L4) · **`3.06×`** (Metal) | `< 1e-11` primary parity, `0` pool allocs |
| **WebGPU `spmv_sym_csc` (`1.5M` nnz)** | NVIDIA L4 Vulkan / M3 Pro Metal | **`3.15×` `f64` / `4.35×` `df64`** (L4) · **`1.08×`** (Metal) | SELL-32-σ coalesced, `< 1e-11` parity |

Full tables and raw JSON provenance links: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Verification Status Matrix

- **Live Hardware Verified:** Apple M3 Pro (CPU & Metal), Google Colab NVIDIA L4 (Vulkan 1.4.312), 14/14 PGLib-OPF `v23.07` external proof cross-checked by zero-dependency Python (`python/acopf/independent_verify.py`), 5 symbolic SymPy theorems (`python/prove_p1_h1_invariants.py`), and 7-gate L4 audit.
- **Static / ABI / CI Verified:** C-ABI (`crates/acopf-ffi`), REST & length-prefixed gRPC bridge (`crates/acopf-server`), MCP TypeScript server (`mcp/`), and 4-platform GitHub Actions CI (`ubuntu-latest`, `ubuntu-24.04-arm`, `macos-latest`, `windows-latest`).

---

## Honest Scope & Limitations

- **Open / experimental cases:** `pglib_opf_case4661_sdet` remains open (`MaxIterations`, `pq = 1.14e-5`); `pglib_opf_case78484_epigrids` (`78k` meshed) is experimental (`79.4 s`, `1.95 GB` RSS, `max_P = 6.17e-8`, above the `1e-8` `GS-1` gate).
- **Synthetic `1M T&D`:** Consists of `case2000_goc` transmission backbone + `998,196` radial distribution buses, **not** a 1M-bus meshed transmission network.
- **No cross-hardware Ipopt speed claims:** PGLib `BASELINE.md` reference costs are used strictly for objective-cost parity; no same-hardware wall-clock race against Ipopt/HSL `MA57` or CUDA `MadNLP` is claimed.
- **Zero-leakage calibration:** `calibrated_profile.json` honestly retains `ipm_accepted = false` and `p1_alm_accepted = false` because no tuned candidate cleared all 6 paired blind acceptance criteria over baseline defaults.

---

## Design Inspirations & Mathematical Lineage

`acopf-engine` builds on primal-dual interior-point methods with predictor-corrector centrality (Mehrotra), sparse supernodal symmetric quasi-definite `LDL^T` factorization with AMD/Nested Dissection ordering, exact polar power-flow formulations and LNC-1/LNC-2 relaxation cuts (*PowerModels.jl*), and verified IEEE-754 floating-point error bounds for rigorous dual lower certificates (Neumaier-Shcherbina, Rump, Higham).

## References & Primary Literature

1. Babaeinejadsarookolaee et al., *The Power Grid Library for Benchmarking AC Optimal Power Flow Algorithms* (PGLib-OPF `v23.07`), arXiv:1908.02788.
2. Coffrin, Bent, Sundar, Ng, Lubin, *PowerModels.jl: An Open-Source Framework for Exploring Power Flow Formulations*, PSCC 2018 (and LNC-1/LNC-2 convex envelope cuts).
3. Mehrotra, *On the Implementation of a Primal-Dual Interior Point Method*, SIAM J. Optim. 2(4), 1992.
4. Neumaier & Shcherbina, *Safe Bounds in Linear and Mixed-Integer Linear Programming*, Math. Program. 99, 2004.
5. Rump, *Verification Methods: Rigorous Results Using Floating-Point Arithmetic*, Acta Numerica 19, 2010; Higham, *Accuracy and Stability of Numerical Algorithms*, SIAM, 2002.

---

## License & Citation

Released under the [MIT License](LICENSE). If you use `acopf-engine` in academic or engineering work, please cite it using [CITATION.cff](CITATION.cff).
