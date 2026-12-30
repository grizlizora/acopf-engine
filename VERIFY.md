# Independent Verification Guide

Every verification step below is reproducible offline on a standard CPU and requires zero Docker containers.

---

## 1. Zero-Dependency Pure-Python Kirchhoff Cross-Check (`< 60 s`)

`./start.sh prove-external` runs the Rust `acopf` binary on the 14-case official PGLib-OPF `v23.07` matrix (`typ`/`api`/`sad`, `14` to `10,000` buses), writes a SHA-256-signed report to `benchmarks/external_proof_report.json`, dumps raw `(vm, va, pg, qg)` vectors to a temporary directory, and immediately passes them to `python/acopf/independent_verify.py` — a **169-line Python stdlib-only verifier** (`math`, `re`, `json`, `sys`, `pathlib`, zero Rust FFI, zero NumPy) that re-parses the raw `.m` files from disk and checks every Kirchhoff power balance, bound, thermal limit, angle limit, cost, and `c_dual_safe <= cost_py`:

```bash
./start.sh prove-external --check-determinism
```

---

## 2. Independent Complex-Phasor + SymPy Symbolic Formal Oracles

```bash
# Complex admittance Y_br = V*I* oracle + KKT stationarity + SymPy 16-partial Jacobian & 10-partial Hessian check
uv run --with sympy --with numpy --with scipy python3 python/verify_independent_oracle.py

# Pure symbolic SymPy proofs (`sp.simplify(...) == 0`) of all 5 P1+H1 soundness theorems (including Theorem 5 Coffrin LNC-1/LNC-2)
uv run --with sympy python3 python/prove_p1_h1_invariants.py
```

---

## 3. Fast Unit, Fuzz, Determinism & Multi-Format Suite (`< 5 s`)

```bash
./start.sh verify-fast
```

This runs:
- Full Rust workspace unit & integration tests (including 500-trial quadrant + 24-grid `P1+H1` fuzzing in `test_dual_certificate_fuzz.rs`, bit-exact determinism & parallel-vs-serial SQD/verifier parity in `test_cpu_determinism.rs`, blind PGLib/PSS/E `.raw`/`case33bw`/ERCOT 24h benchmarks in `test_blind_pglib_and_formats.rs`, and SHA-256 calibration tamper rejection in `test_calibration_blind.rs`).
- Python binding tests (`pytest -q python/tests`).
- MCP TypeScript server tests (`node --experimental-strip-types --test mcp/test/mcp_server.test.ts`).

---

## 4. Zero-Leakage Calibration Audit

```bash
# Run offline zero-leakage LGFO v3 calibration (`pglib-lgfo-v3`: disjoint grid families across TRAIN / VAL / BLIND + 8 random canaries)
cargo run --release -p acopf-solver --example calibrate_profile

# Verify baseline vs calibrated_profile.json vs 8 random canaries on unseen blind split
cargo test --release -p acopf-solver --test test_calibration_blind -- --ignored --nocapture
```

---

## 5. NVIDIA L4 / Vulkan GPU Hardware Verification & 7-Gate Correlation Audit

`acopf-gpu` supports `ACOPF_GPU_PRECISION=auto|f64|df64` so discrete Vulkan GPUs (such as NVIDIA L4 Ada Lovelace) can be A/B audited across native `SHADER_F64` (`f64`) and software double-float / conservative-`f32` (`df64`) paths without touching any CPU solver math:

```bash
# Standalone 6-kernel GPU parity + 15-point scaling sweep (SHA-256 signed JSON)
./start.sh bench-gpu --iters 5 --out /tmp/bench_gpu.json

# Full NVIDIA L4 / Vulkan dual-pass A/B + E2E + 7-Gate Correlation Audit
# (Or open notebooks/colab_l4_bench.ipynb on Google Colab L4 GPU)
./start.sh colab-l4
```

`scripts/colab_l4_bench.py` enforces 7 explicit audit gates and emits a canonical SHA-256 signed `benchmarks/gpu_l4_verified_summary.json` (`zero_posthoc_offset: true`):
1. **Adapter Authenticity (Anti-Fraud Gate #1):** Aborts non-zero if `available != true` (or on NVIDIA hosts if `vendor != "NVIDIA"` or `backend != "Vulkan"`) unless `--allow-cpu-fallback` is passed explicitly.
2. **Numerical Parity:** All 6 GPU kernels (`dot`, `spmv_sym_csc`, `branch_batch`, `n1_lodf`, `n1_lodf_phi`, `td_fbs`) pass CPU parity BEFORE timing (`< 1e-11` for `f64`/`df64`, `0` false negatives + `<= 3e-5` over-bound for `f32`), alongside `test_gpu_backend`, `test_gpu_parity_and_pool`, `test_gpu_e2e`, and 14/14 `./start.sh prove-external`.
3. **Zero Steady-State Allocations:** `pool_allocs_delta == 0` across all timed iterations in both `f64` and `df64` sweeps.
4. **Noise / Jitter Guard:** Flags `CV > 15%` to expose Colab noisy-neighbor jitter honestly.
5. **Transparent Ada `f64` vs `df64` Comparison:** Reports side-by-side `df64/f64` speedups to surface Ada Lovelace `1:64` FP64 throttling transparently.
6. **`GpuMode::Auto` Sanity:** Verifies calibrated `GpuMode::Auto` never routes `< 1.0×` kernels to GPU.
7. **CPU Tier-2 & Tier-3 Reference Verification:** Verifies `test_pglib_tier2_perf` and `test_large_scale_grids` pass on the host alongside the GPU audit.
