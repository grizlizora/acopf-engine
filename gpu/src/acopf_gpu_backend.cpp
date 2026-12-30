#include "acopf_gpu.h"
#include <cmath>

extern "C" {

/// Honest hardware capability report: never claims CUDA or Metal unless device kernels are linked.
AcopfGpuInfo acopf_gpu_backend_info(void) {
    AcopfGpuInfo info;
    info.backend_name = "cpp-cpu-simd-fallback";
    info.has_cuda = 0;
    info.has_metal = 0;
#if defined(__aarch64__)
    info.simd_width_f64 = 2; // ARM64 NEON 128-bit
#elif defined(__AVX512F__)
    info.simd_width_f64 = 8;
#elif defined(__AVX2__)
    info.simd_width_f64 = 4;
#else
    info.simd_width_f64 = 2;
#endif
    return info;
}

int32_t acopf_gpu_sym_spmv(
    size_t n,
    const size_t* col_ptr,
    const size_t* row_idx,
    const double* values,
    const double* x,
    double* y
) {
    if (!col_ptr || !row_idx || !values || !x || !y) {
        return -1;
    }
    for (size_t i = 0; i < n; ++i) {
        y[i] = 0.0;
    }
    for (size_t j = 0; j < n; ++j) {
        const double xj = x[j];
        const size_t start = col_ptr[j];
        const size_t end = col_ptr[j + 1];
        double acc_j = y[j];
        for (size_t p = start; p < end; ++p) {
            const size_t i = row_idx[p];
            const double v = values[p];
            if (i == j) {
                acc_j += v * xj;
            } else {
                y[i] += v * xj;
                acc_j += v * x[i];
            }
        }
        y[j] = acc_j;
    }
    return 0;
}

double acopf_gpu_ozaki_dot(size_t n, const double* a, const double* b) {
    if (!a || !b) {
        return 0.0;
    }
    // Ogita-Rump-Oishi TwoProd + TwoSum compensated dot product (~106-bit effective precision)
    double sum = 0.0;
    double corr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double prod = a[i] * b[i];
        const double err_p = std::fma(a[i], b[i], -prod);
        const double t = sum + prod;
        const double z = t - sum;
        const double err_s = (sum - (t - z)) + (prod - z);
        sum = t;
        corr += err_s + err_p;
    }
    return sum + corr;
}

int32_t acopf_gpu_batched_schur_2x2(
    size_t batch_k,
    const double* a00,
    const double* a01,
    const double* a11,
    const double* b0,
    const double* b1,
    const double* d_in,
    double* s_out
) {
    if (!a00 || !a01 || !a11 || !b0 || !b1 || !d_in || !s_out) {
        return -1;
    }
    for (size_t k = 0; k < batch_k; ++k) {
        const double det = a00[k] * a11[k] - a01[k] * a01[k];
        if (!std::isfinite(det) || std::fabs(det) < 1e-18) {
            return -2;
        }
        const double inv_det = 1.0 / det;
        const double y0 = (a11[k] * b0[k] - a01[k] * b1[k]) * inv_det;
        const double y1 = (-a01[k] * b0[k] + a00[k] * b1[k]) * inv_det;
        s_out[k] = d_in[k] - (b0[k] * y0 + b1[k] * y1);
    }
    return 0;
}

} // extern "C"
