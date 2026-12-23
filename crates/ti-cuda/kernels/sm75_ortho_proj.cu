#include <stdint.h>

#define ORTHO_PROJ_MAX_RANK 8

__device__ __forceinline__ float ortho_warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float ortho_dot4_fma(float4 xv, const float4* bp, size_t i, float acc) {
    const float4 bv = __ldg(bp + i);
    acc = fmaf(xv.x, bv.x, acc);
    acc = fmaf(xv.y, bv.y, acc);
    acc = fmaf(xv.z, bv.z, acc);
    acc = fmaf(xv.w, bv.w, acc);
    return acc;
}

__device__ __forceinline__ float4 ortho_sub4_fma(float4 xv, float cj, const float4* bp, size_t i) {
    const float4 bv = __ldg(bp + i);
    xv.x = fmaf(-cj, bv.x, xv.x);
    xv.y = fmaf(-cj, bv.y, xv.y);
    xv.z = fmaf(-cj, bv.z, xv.z);
    xv.w = fmaf(-cj, bv.w, xv.w);
    return xv;
}

extern "C" __global__ void k_ortho_proj_f32(
    float* __restrict__ x,
    const float* __restrict__ basis,
    const float* __restrict__ thresh,
    const float* __restrict__ row_scales,
    int nt,
    int n_streams,
    int d,
    int rank,
    int half_space
) {
    const int row = (int)blockIdx.x;
    if (nt <= 0 || n_streams <= 0 || d <= 0 || rank <= 0 || rank > ORTHO_PROJ_MAX_RANK) {
        return;
    }
    const int total_rows = nt * n_streams;
    if (row >= total_rows) {
        return;
    }
    const int tok = row / n_streams;
    const float scale = row_scales[tok];
    if (scale == 0.0f) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t ds = (size_t)d;
    float* x_row = x + (size_t)row * ds;

    __shared__ float warp_sums[ORTHO_PROJ_MAX_RANK][8];
    __shared__ float coeffs[ORTHO_PROJ_MAX_RANK];

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;

    const bool aligned4 = (((d & 3) == 0)
        && ((((uintptr_t)x_row) & 15u) == 0u)
        && ((((uintptr_t)basis) & 15u) == 0u));

    if (aligned4) {
        const int d4 = d >> 2;
        const size_t d4s = (size_t)d4;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* b4 = reinterpret_cast<const float4*>(basis);
        for (int i = tid; i < d4; i += 256) {
            const float4 xv = x4[i];
            const size_t is = (size_t)i;
            if (rank > 0) a0 = ortho_dot4_fma(xv, b4, is, a0);
            if (rank > 1) a1 = ortho_dot4_fma(xv, b4 + d4s, is, a1);
            if (rank > 2) a2 = ortho_dot4_fma(xv, b4 + (size_t)2 * d4s, is, a2);
            if (rank > 3) a3 = ortho_dot4_fma(xv, b4 + (size_t)3 * d4s, is, a3);
            if (rank > 4) a4 = ortho_dot4_fma(xv, b4 + (size_t)4 * d4s, is, a4);
            if (rank > 5) a5 = ortho_dot4_fma(xv, b4 + (size_t)5 * d4s, is, a5);
            if (rank > 6) a6 = ortho_dot4_fma(xv, b4 + (size_t)6 * d4s, is, a6);
            if (rank > 7) a7 = ortho_dot4_fma(xv, b4 + (size_t)7 * d4s, is, a7);
        }
    } else {
        for (int i = tid; i < d; i += 256) {
            const float xv = x_row[i];
            const size_t is = (size_t)i;
            if (rank > 0) a0 = fmaf(xv, __ldg(basis + is), a0);
            if (rank > 1) a1 = fmaf(xv, __ldg(basis + ds + is), a1);
            if (rank > 2) a2 = fmaf(xv, __ldg(basis + (size_t)2 * ds + is), a2);
            if (rank > 3) a3 = fmaf(xv, __ldg(basis + (size_t)3 * ds + is), a3);
            if (rank > 4) a4 = fmaf(xv, __ldg(basis + (size_t)4 * ds + is), a4);
            if (rank > 5) a5 = fmaf(xv, __ldg(basis + (size_t)5 * ds + is), a5);
            if (rank > 6) a6 = fmaf(xv, __ldg(basis + (size_t)6 * ds + is), a6);
            if (rank > 7) a7 = fmaf(xv, __ldg(basis + (size_t)7 * ds + is), a7);
        }
    }

    if (rank > 0) {
        const float s = ortho_warp_reduce_sum(a0);
        if (lane == 0) warp_sums[0][warp] = s;
    }
    if (rank > 1) {
        const float s = ortho_warp_reduce_sum(a1);
        if (lane == 0) warp_sums[1][warp] = s;
    }
    if (rank > 2) {
        const float s = ortho_warp_reduce_sum(a2);
        if (lane == 0) warp_sums[2][warp] = s;
    }
    if (rank > 3) {
        const float s = ortho_warp_reduce_sum(a3);
        if (lane == 0) warp_sums[3][warp] = s;
    }
    if (rank > 4) {
        const float s = ortho_warp_reduce_sum(a4);
        if (lane == 0) warp_sums[4][warp] = s;
    }
    if (rank > 5) {
        const float s = ortho_warp_reduce_sum(a5);
        if (lane == 0) warp_sums[5][warp] = s;
    }
    if (rank > 6) {
        const float s = ortho_warp_reduce_sum(a6);
        if (lane == 0) warp_sums[6][warp] = s;
    }
    if (rank > 7) {
        const float s = ortho_warp_reduce_sum(a7);
        if (lane == 0) warp_sums[7][warp] = s;
    }
    __syncthreads();

    if (tid < ORTHO_PROJ_MAX_RANK) {
        if (tid < rank) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                total += warp_sums[tid][w];
            }
            float c = total;
            if (half_space != 0) {
                const float th = (thresh != 0) ? __ldg(thresh + tid) : 0.0f;
                const float excess = total - th;
                c = (excess > 0.0f) ? excess : 0.0f;
            }
            coeffs[tid] = scale * c;
        } else {
            coeffs[tid] = 0.0f;
        }
    }
    __syncthreads();

    const float c0 = coeffs[0];
    const float c1 = coeffs[1];
    const float c2 = coeffs[2];
    const float c3 = coeffs[3];
    const float c4 = coeffs[4];
    const float c5 = coeffs[5];
    const float c6 = coeffs[6];
    const float c7 = coeffs[7];

    if (c0 == 0.0f && c1 == 0.0f && c2 == 0.0f && c3 == 0.0f
        && c4 == 0.0f && c5 == 0.0f && c6 == 0.0f && c7 == 0.0f) {
        return;
    }

    if (aligned4) {
        const int d4 = d >> 2;
        const size_t d4s = (size_t)d4;
        float4* x4 = reinterpret_cast<float4*>(x_row);
        const float4* b4 = reinterpret_cast<const float4*>(basis);
        for (int i = tid; i < d4; i += 256) {
            float4 xv = x4[i];
            const size_t is = (size_t)i;
            if (c0 != 0.0f) xv = ortho_sub4_fma(xv, c0, b4, is);
            if (c1 != 0.0f) xv = ortho_sub4_fma(xv, c1, b4 + d4s, is);
            if (c2 != 0.0f) xv = ortho_sub4_fma(xv, c2, b4 + (size_t)2 * d4s, is);
            if (c3 != 0.0f) xv = ortho_sub4_fma(xv, c3, b4 + (size_t)3 * d4s, is);
            if (c4 != 0.0f) xv = ortho_sub4_fma(xv, c4, b4 + (size_t)4 * d4s, is);
            if (c5 != 0.0f) xv = ortho_sub4_fma(xv, c5, b4 + (size_t)5 * d4s, is);
            if (c6 != 0.0f) xv = ortho_sub4_fma(xv, c6, b4 + (size_t)6 * d4s, is);
            if (c7 != 0.0f) xv = ortho_sub4_fma(xv, c7, b4 + (size_t)7 * d4s, is);
            x4[i] = xv;
        }
    } else {
        for (int i = tid; i < d; i += 256) {
            float xv = x_row[i];
            const size_t is = (size_t)i;
            if (c0 != 0.0f) xv = fmaf(-c0, __ldg(basis + is), xv);
            if (c1 != 0.0f) xv = fmaf(-c1, __ldg(basis + ds + is), xv);
            if (c2 != 0.0f) xv = fmaf(-c2, __ldg(basis + (size_t)2 * ds + is), xv);
            if (c3 != 0.0f) xv = fmaf(-c3, __ldg(basis + (size_t)3 * ds + is), xv);
            if (c4 != 0.0f) xv = fmaf(-c4, __ldg(basis + (size_t)4 * ds + is), xv);
            if (c5 != 0.0f) xv = fmaf(-c5, __ldg(basis + (size_t)5 * ds + is), xv);
            if (c6 != 0.0f) xv = fmaf(-c6, __ldg(basis + (size_t)6 * ds + is), xv);
            if (c7 != 0.0f) xv = fmaf(-c7, __ldg(basis + (size_t)7 * ds + is), xv);
            x_row[i] = xv;
        }
    }
}
