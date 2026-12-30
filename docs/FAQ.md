# Frequently Asked Questions

### 1. How does `acopf-engine` compare to PowerModels.jl + Ipopt/MA57, pandapower, and MadNLP?
`acopf-engine` is a standalone, zero-`unsafe` (default build) Rust solver with its own sparse supernodal SQD `LDL^T` linear solver and WebGPU (`wgpu`) kernels—requiring no Julia runtime, no proprietary HSL `MA57` license, and no NVIDIA CUDA lock-in. On official PGLib-OPF `v23.07`, it matches PowerModels.jl/Ipopt `BASELINE.md` reference costs within `<= 0.003%` on `14`–`30,000` buses (`case30000_goc` Optimal in `4.89 s`, `pq = 2.22e-12`). We explicitly do **not** claim same-hardware wall-clock speedup over local Ipopt/MA57 or CUDA `MadNLP` on A100/H100; `BASELINE.md` is used strictly for objective-cost parity.

### 2. What do `GS-1` Kirchhoff verification and `P1+H1` dual certificates actually guarantee?
`GS-1` (`acopf_core::verify_solution`, cross-checked by the 169-line stdlib-only `python/acopf/independent_verify.py`) independently recomputes exact polar AC branch flows, bus P/Q Kirchhoff balances (`<= 1e-8` p.u.), thermal limits, voltage/generator bounds, and total cost from raw grid inputs with zero solver internals. `P1+H1` computes a mathematically sound global lower bound (`C_dual_safe <= C_primal`) using Chordal Rump-Shor PSD verification, Coffrin LNC-1/LNC-2 cuts, `i128` Q40 accumulation, and Higham IEEE-754 rounding margins—backed by 5 symbolic SymPy proofs (`python/prove_p1_h1_invariants.py`).

### 3. Is the `1M T&D` benchmark a 1,000,000-bus meshed transmission grid?
No. The `1M T&D` benchmark (`315.5 ms`, `pq = 8.96e-9`) combines the `case2000_goc` meshed transmission backbone with `998,196` synthetic radial distribution feeder buses compressed via exact `P5` wave-parallel T&D reduction and verified uncompressed across all `1,000,000` buses. The largest verified meshed transmission grid is `case30000_goc` (`30,000` buses, `Optimal` in `4.89 s`).

### 4. Why are `case4661_sdet` and `case78484_epigrids` listed as open / experimental?
Every benchmark table in this repository reports failures and open cases honestly without hiding them. In the 9-case large blind PGLib sweep (`1,888`–`13,659` buses), `8/9` pass `GS-1` (`<= 1e-8`), while `pglib_opf_case4661_sdet` hits `MaxIterations` at `pq = 1.14e-5`. Similarly, `pglib_opf_case78484_epigrids` (`78,478` meshed buses) runs end-to-end in `79.4 s` (`1.95 GB` RSS) reaching `max_P = 6.17e-8`, which is slightly above our strict `1e-8` `GS-1` gate.

### 5. Why use WebGPU (`wgpu`) `f64`/`df64` instead of CUDA?
WebGPU (`wgpu`) runs natively on Vulkan (NVIDIA, AMD, Intel on Linux/Windows), Metal (Apple Silicon), and DX12 (Windows) from a single zero-`unsafe` Rust codebase with zero vendor SDK lock-in. On hardware with `SHADER_F64` (e.g., NVIDIA L4 Vulkan), kernels run native IEEE-754 `f64` (`n1_lodf_phi` `20.66×`, `td_fbs` `9.55×`, `spmv_sym_csc` `3.15×`, `< 1e-11` parity); on `f32`-only GPUs (e.g., Apple Metal), compensated double-float (`df64`) and conservative `f32` (`0` false negatives) preserve full accuracy (`4.2e-16` on `td_fbs`). `GpuMode::Auto` calibrates each kernel at runtime so PCIe-bound operations (`dot`, `branch_batch`) stay on CPU.

### 6. Why does `calibrated_profile.json` keep `ipm_accepted = false` and `p1_alm_accepted = false`?
Our zero-leakage LGFO v3 calibration harness (`test_calibration_blind.rs`) evaluates candidate parameter profiles on family-disjoint `TRAIN`/`VAL`/`BLIND` splits plus 8 random canaries. Because no tuned candidate cleared all 6 paired blind acceptance criteria over the hand-derived mathematical defaults, the gate honestly rejected them and retained the defaults rather than overfitting to benchmark grids.

### 7. How do I reproduce the external proof and GPU audit in one command?
Run `./start.sh prove-external --check-determinism` for the 14-case PGLib-OPF external proof + pure-Python stdlib cross-check (`< 60 s` on CPU). For GPU parity and scaling, run `./start.sh bench-gpu --iters 5 --out /tmp/bench_gpu.json` locally, or `./start.sh colab-l4` (or `notebooks/colab_l4_bench.ipynb`) on an NVIDIA L4 host.
