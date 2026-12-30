#ifndef ACOPF_GPU_H
#define ACOPF_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* backend_name;
    int32_t has_cuda;
    int32_t has_metal;
    int32_t simd_width_f64;
} AcopfGpuInfo;

AcopfGpuInfo acopf_gpu_backend_info(void);

/// Symmetric upper-triangular CSC SpMV: y = A * x (zero business logic, pure P2 numerical kernel).
int32_t acopf_gpu_sym_spmv(
    size_t n,
    const size_t* col_ptr,
    const size_t* row_idx,
    const double* values,
    const double* x,
    double* y
);

/// Compensated Ozaki-style Kahan/Ogita dot product for FP64 residual checks in GMRES-IR.
double acopf_gpu_ozaki_dot(size_t n, const double* a, const double* b);

/// Batched 2x2 Schur complement elimination for K contingencies (`S_k = D_k - B_k * A_k^-1 * B_k^T`).
int32_t acopf_gpu_batched_schur_2x2(
    size_t batch_k,
    const double* a00,
    const double* a01,
    const double* a11,
    const double* b0,
    const double* b1,
    const double* d_in,
    double* s_out
);

#ifdef __cplusplus
}
#endif

#endif // ACOPF_GPU_H
