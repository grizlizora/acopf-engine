# Integration Guide

`acopf-engine` exposes five production interfaces over the same deterministic Rust core: CLI, Rust workspace crates, Python/C-ABI FFI, REST + gRPC serving, and an MCP server for AI agents.

---

## 1. Command-Line Interface (`acopf`, `./start.sh`, `./start.ps1`)

Supported input formats: MATPOWER `.m`, PSS/E v33 `.raw`, PowerModels.jl / canonical `.json`, and stdin (`-`). Output formats: JSON (default) and CSV (`--format csv`).

```bash
# Solve with independent GS-1 Kirchhoff verification and optional P1+H1 dual certificate
./start.sh solve data/pglib-opf/pglib_opf_case118_ieee.m --certify --format json

# Verify an existing solution JSON independently
./start.sh verify data/pglib-opf/pglib_opf_case118_ieee.m solution.json

# Compute a rigorous P1+H1 dual lower-bound certificate for a solution
./start.sh certify data/pglib-opf/pglib_opf_case118_ieee.m solution.json

# Multi-period coupled storage dispatch (ASPC warm-start)
./start.sh series t0.m t1.m t2.m --storage storage.json

# N-1 contingency screening (CPU, Auto, or GPU WebGPU LODF)
./start.sh screen-n1 data/pglib-opf/pglib_opf_case2000_goc.m --limit 10 --gpu-mode auto

# Inspect detected WebGPU adapter & calibrated thresholds
./start.sh gpu-info

# Run 6-kernel GPU parity & scaling sweep
./start.sh bench-gpu --iters 5 --out /tmp/bench_gpu.json
```

On Windows PowerShell, use `.\start.ps1` with identical subcommands.

---

## 2. Rust Workspace Crates

The workspace is split into focused crates:
- `acopf-core`: MATPOWER `.m` / PSS/E `.raw` / JSON parsers, CSR graph, exact branch physics, and `verify_solution` (`GS-1`).
- `acopf-linalg`: AMD / Nested Dissection ordering, supernodal SQD `LDL^T`, Ruiz equilibration, Woodbury updates, and GMRES-IR.
- `acopf-solver`: Mehrotra IPM, Filter-SOC line search, `P1+H1` Rump-Shor + LNC certificates, `P5` T&D radial compression, `P7` SNB collapse handling, `P8` storage, and N-1 screening.
- `acopf-gpu`: Cross-vendor WebGPU (`wgpu`) kernels (`f64`/`df64`/`f32`) with automatic runtime calibration (`GpuMode::Cpu | Auto | Gpu`).

```rust
use acopf_core::{load_grid_from_path, verify_solution, GpuMode, SolverConfig, VerificationConfig};
use acopf_solver::solve_acopf;

let net = load_grid_from_path("data/pglib-opf/pglib_opf_case118_ieee.m")?;
let mut cfg = SolverConfig::default();
cfg.gpu_mode = GpuMode::Auto; // Cpu | Auto | Gpu
let sol = solve_acopf(&net, &cfg)?;
let report = verify_solution(&net, &sol, VerificationConfig::default());
assert!(report.feasible);
```

To build without WebGPU (CPU-only): `cargo build --release --no-default-features -p acopf-cli`.

---

## 3. Python Package (`python/acopf`) & C-ABI (`crates/acopf-ffi`)

Build the shared C-ABI library once:

```bash
cargo build --release -p acopf-ffi
```

This produces `target/release/libacopf_ffi.{dylib,so}` (or `acopf_ffi.dll` on Windows) exporting panic-safe `extern "C"` entrypoints (`acopf_solve_file_json`, `acopf_verify_file_json`, `acopf_certify_file_json`, `acopf_screen_n1_file_json`, `acopf_gpu_info_json`, `acopf_free_string`).

Use the thin Python wrapper (`python/acopf`) or run the zero-dependency stdlib Kirchhoff verifier:

```bash
PYTHONPATH=python python3 -c "import acopf; print(acopf.gpu_info())"
python3 python/acopf/independent_verify.py /path/to/dumped_solutions
```

---

## 4. REST & gRPC Server (`crates/acopf-server`)

Start the dual-protocol server:

```bash
./start.sh serve --http 127.0.0.1:8080 --grpc 127.0.0.1:50051
```

Key HTTP endpoints:
- `GET /v1/health` — liveness check (bypasses `solve_semaphore()` so probes never stall under load)
- `GET /v1/gpu-info` — detected WebGPU adapter & calibration thresholds
- `POST /v1/solve` — accepts `{"path": "..."}` or inline `matpower` / `psse_raw` / `network_json`; supports `Accept: application/json` or `Accept: text/csv` (with `X-Acopf-Status` and `X-Acopf-Feasible` headers)
- `POST /v1/verify`, `POST /v1/certify`, `POST /v1/n1`, `POST /v1/series`
- `POST /v1/stream` (SSE) & `GET /v1/ws` (WebSocket)

Security controls: `ACOPF_DATA_ROOT` confines file paths (blocking `..` and symlink escapes), `ACOPF_MAX_BODY_BYTES` caps payloads (default 64 MiB), and `ACOPF_MAX_CONCURRENT_SOLVES` bounds concurrency. Protobuf contract reference: [crates/acopf-server/proto/acopf.proto](../crates/acopf-server/proto/acopf.proto).

---

## 5. MCP Server (`mcp/`)

Connect AI agents over stdio using Node.js 24+ (no build step required):

```bash
./start.sh mcp
```

Tool contract schema: [mcp/schemas/acopf_contract.schema.json](../mcp/schemas/acopf_contract.schema.json). Run the MCP protocol test suite with:

```bash
node --experimental-strip-types --test mcp/test/mcp_server.test.ts
```
