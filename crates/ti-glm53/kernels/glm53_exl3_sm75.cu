#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t exl3_dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float exl3_f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t exl3_f32_to_f16_bits_rne(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ uint16_t exl3_e4m3_to_f16_bits(uint8_t b) {
    uint16_t sign = (uint16_t)(b & 0x80u) << 8;
    int exp = (int)((b >> 3) & 0x0Fu);
    uint16_t man = (uint16_t)(b & 0x07u);
    if (exp == 15 && man == 7u) {
        return (uint16_t)(sign | 0x7E00u);
    }
    if (exp == 0) {
        if (man == 0u) {
            return sign;
        }
        int e = -9;
        uint16_t m = man;
        while ((m & 0x08u) == 0u) {
            m = (uint16_t)(m << 1);
            e -= 1;
        }
        uint16_t f16_exp = (uint16_t)((e + 18) << 10);
        uint16_t f16_man = (uint16_t)((m & 0x07u) << 7);
        return (uint16_t)(sign | f16_exp | f16_man);
    }
    uint16_t f16_exp = (uint16_t)((exp + 8) << 10);
    uint16_t f16_man = (uint16_t)(man << 7);
    return (uint16_t)(sign | f16_exp | f16_man);
}

__device__ __forceinline__ uint8_t exl3_f32_to_e4m3_rne_sat(float v) {
    uint32_t bits = __float_as_uint(v);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    int exp = (int)((bits >> 23) & 0xFFu);
    uint32_t man = bits & 0x007FFFFFu;
    if (exp == 255) {
        return (uint8_t)(sign | ((man != 0u) ? 0x7Fu : 0x7Eu));
    }
    int exp32 = exp - 127;
    if (exp32 < -10) {
        return sign;
    }
    if (exp32 == -10) {
        return (uint8_t)(sign | ((man != 0u) ? 1u : 0u));
    }
    if (exp32 <= -7) {
        uint32_t shift = (uint32_t)(-6 - exp32);
        uint32_t full_m = (1u << 23) | man;
        uint32_t rshift = 20u + shift;
        uint32_t q = full_m >> rshift;
        uint32_t rem = full_m & ((1u << rshift) - 1u);
        uint32_t half = 1u << (rshift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            q += 1u;
        }
        if (q >= 8u) {
            return (uint8_t)(sign | (1u << 3));
        }
        return (uint8_t)(sign | q);
    }
    int exp8 = exp32 + 7;
    if (exp8 > 15) {
        return (uint8_t)(sign | 0x7Eu);
    }
    uint32_t q = man >> 20;
    uint32_t rem = man & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (q & 1u) != 0u)) {
        q += 1u;
        if (q >= 8u) {
            q = 0u;
            exp8 += 1;
        }
    }
    if (exp8 > 15 || (exp8 == 15 && q >= 7u)) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((uint32_t)exp8 << 3) | q);
}

__device__ __forceinline__ uint16_t exl3_mul1_lut_entry(uint32_t t, int codebook_id) {
    uint32_t tc = (t > 1020u) ? 1020u : t;
    float s = exl3_f16_bits_to_f32((uint16_t)(0x6400u + tc));
    float a = exl3_f16_bits_to_f32(0x1EEEu);
    float b = exl3_f16_bits_to_f32(0xC931u);
    uint16_t f16_b = exl3_f32_to_f16_bits_rne(fmaf(s, a, b));
    if (codebook_id == 0) {
        uint8_t e8 = exl3_f32_to_e4m3_rne_sat(exl3_f16_bits_to_f32(f16_b));
        return exl3_e4m3_to_f16_bits(e8);
    }
    return f16_b;
}

__device__ __forceinline__ uint16_t exl3_read_state_u16(const uint8_t* tile, int bits, int idx) {
    int n_words = 16 * bits;
    int bit_pos = idx * bits;
    int w0 = bit_pos >> 4;
    int w1 = (w0 + 1 == n_words) ? 0 : (w0 + 1);
    int shift = bit_pos & 15;
    int b0 = w0 << 1;
    int b1 = w1 << 1;
    uint32_t lo = (uint32_t)tile[b0] | ((uint32_t)tile[b0 + 1] << 8);
    uint32_t hi = (uint32_t)tile[b1] | ((uint32_t)tile[b1 + 1] << 8);
    return (uint16_t)(((lo | (hi << 16)) >> shift) & 0xFFFFu);
}

__device__ __forceinline__ uint16_t exl3_decode_f16_bits(
    uint16_t q,
    int codebook_id,
    const uint16_t* s_mul1_f16
) {
    if (codebook_id <= 1) {
        uint32_t h = (uint32_t)q * 0x83DCD12Du;
        uint32_t t = exl3_dp4a_u32(h, 0x01010101u, 0u);
        return s_mul1_f16[t];
    }
    uint32_t x = (codebook_id == 2)
        ? ((uint32_t)q * 0xCBAC1FEDu)
        : ((uint32_t)q * 89226354u + 64248484u);
    uint32_t b = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float sum = exl3_f16_bits_to_f32((uint16_t)(b & 0xFFFFu))
        + exl3_f16_bits_to_f32((uint16_t)(b >> 16));
    return exl3_f32_to_f16_bits_rne(sum);
}

__device__ __forceinline__ float exl3_warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

extern "C" {

__global__ void k_exl3_mul1_gemv_m1(
    const uint8_t* __restrict__ trellis,
    const float* __restrict__ x_rot,
    float* __restrict__ out_z,
    int k,
    int n,
    int bits,
    int codebook_id
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int nt = (int)blockIdx.x;
    if (nt >= n_tiles || k_tiles <= 0 || bits <= 0) {
        return;
    }

    __shared__ uint16_t s_mul1_f16[1024];
    __shared__ float s_reduce[8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1) {
        for (int t = tid; t < 1024; t += (int)blockDim.x) {
            s_mul1_f16[t] = exl3_mul1_lut_entry((uint32_t)t, codebook_id);
        }
    }
    __syncthreads();

    const int tile_bytes = 32 * bits;
    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int idx_base = lane * 8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int kt = wid; kt < k_tiles; kt += 8) {
        const uint8_t* tile = trellis + ((size_t)(kt * n_tiles + nt) * (size_t)tile_bytes);
        const int k_off = kt << 4;
        const float x0 = x_rot[k_off + r0];
        const float x1 = x_rot[k_off + r1];
        const float x2 = x_rot[k_off + r2];
        const float x3 = x_rot[k_off + r3];

        float w0 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 0), codebook_id, s_mul1_f16));
        float w1 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 1), codebook_id, s_mul1_f16));
        float w2 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 2), codebook_id, s_mul1_f16));
        float w3 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 3), codebook_id, s_mul1_f16));
        acc0 = fmaf(w0, x0, acc0);
        acc0 = fmaf(w1, x1, acc0);
        acc0 = fmaf(w2, x2, acc0);
        acc0 = fmaf(w3, x3, acc0);

        float w4 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 4), codebook_id, s_mul1_f16));
        float w5 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 5), codebook_id, s_mul1_f16));
        float w6 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 6), codebook_id, s_mul1_f16));
        float w7 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 7), codebook_id, s_mul1_f16));
        acc1 = fmaf(w4, x0, acc1);
        acc1 = fmaf(w5, x1, acc1);
        acc1 = fmaf(w6, x2, acc1);
        acc1 = fmaf(w7, x3, acc1);
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    if ((lane & 3) == 0) {
        s_reduce[wid][c0] = acc0;
        s_reduce[wid][c1] = acc1;
    }
    __syncthreads();

    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[w][tid];
        }
        out_z[(nt << 4) + tid] = tot;
    }
}

__global__ void k_exl3_mul1_gemv_batch(
    const uint8_t* __restrict__ trellis,
    const float* __restrict__ x_rot_batch,
    float* __restrict__ out_z_batch,
    int m_batch,
    int k,
    int n,
    int bits,
    int codebook_id
) {
    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int nt = (int)blockIdx.x;
    if (nt >= n_tiles || k_tiles <= 0 || bits <= 0 || m_batch <= 0 || m_batch > 8) {
        return;
    }

    __shared__ uint16_t s_mul1_f16[1024];
    __shared__ float s_reduce[8][8][16];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1) {
        for (int t = tid; t < 1024; t += (int)blockDim.x) {
            s_mul1_f16[t] = exl3_mul1_lut_entry((uint32_t)t, codebook_id);
        }
    }
    __syncthreads();

    const int tile_bytes = 32 * bits;
    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int idx_base = lane * 8;

    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int kt = wid; kt < k_tiles; kt += 8) {
        const uint8_t* tile = trellis + ((size_t)(kt * n_tiles + nt) * (size_t)tile_bytes);
        const int k_off = kt << 4;

        float w0 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 0), codebook_id, s_mul1_f16));
        float w1 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 1), codebook_id, s_mul1_f16));
        float w2 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 2), codebook_id, s_mul1_f16));
        float w3 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 3), codebook_id, s_mul1_f16));
        float w4 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 4), codebook_id, s_mul1_f16));
        float w5 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 5), codebook_id, s_mul1_f16));
        float w6 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 6), codebook_id, s_mul1_f16));
        float w7 = exl3_f16_bits_to_f32(exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 7), codebook_id, s_mul1_f16));

        for (int m = 0; m < m_batch; m++) {
            const float* xm = x_rot_batch + ((size_t)m * (size_t)k) + k_off;
            const float x0 = xm[r0];
            const float x1 = xm[r1];
            const float x2 = xm[r2];
            const float x3 = xm[r3];
            acc0[m] = fmaf(w0, x0, acc0[m]);
            acc0[m] = fmaf(w1, x1, acc0[m]);
            acc0[m] = fmaf(w2, x2, acc0[m]);
            acc0[m] = fmaf(w3, x3, acc0[m]);
            acc1[m] = fmaf(w4, x0, acc1[m]);
            acc1[m] = fmaf(w5, x1, acc1[m]);
            acc1[m] = fmaf(w6, x2, acc1[m]);
            acc1[m] = fmaf(w7, x3, acc1[m]);
        }
    }

    for (int m = 0; m < m_batch; m++) {
        float v0 = acc0[m];
        float v1 = acc1[m];
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
        if ((lane & 3) == 0) {
            s_reduce[m][wid][c0] = v0;
            s_reduce[m][wid][c1] = v1;
        }
    }
    __syncthreads();

    if (tid < m_batch * 16) {
        const int m = tid >> 4;
        const int col = tid & 15;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_reduce[m][w][col];
        }
        out_z_batch[(size_t)m * (size_t)n + (size_t)((nt << 4) + col)] = tot;
    }
}

__global__ void k_exl3_reconstruct_f16(
    const uint8_t* __restrict__ trellis,
    uint16_t* __restrict__ out_f16_kn,
    int k,
    int n,
    int bits,
    int codebook_id
) {
    __shared__ uint16_t s_mul1_f16[1024];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (codebook_id <= 1) {
        for (int t = tid; t < 1024; t += (int)blockDim.x) {
            s_mul1_f16[t] = exl3_mul1_lut_entry((uint32_t)t, codebook_id);
        }
    }
    __syncthreads();

    const int k_tiles = k >> 4;
    const int n_tiles = n >> 4;
    const int total_tiles = k_tiles * n_tiles;
    const int tile_id = ((int)blockIdx.x << 3) + wid;
    if (tile_id >= total_tiles || n_tiles <= 0 || bits <= 0) {
        return;
    }

    const int kt = tile_id / n_tiles;
    const int nt = tile_id - kt * n_tiles;
    const int tile_bytes = 32 * bits;
    const uint8_t* tile = trellis + ((size_t)tile_id * (size_t)tile_bytes);

    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int idx_base = lane * 8;
    const int k_base = kt << 4;
    const int n_base = nt << 4;

    out_f16_kn[(size_t)(k_base + r0) * (size_t)n + (size_t)(n_base + c0)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 0), codebook_id, s_mul1_f16);
    out_f16_kn[(size_t)(k_base + r1) * (size_t)n + (size_t)(n_base + c0)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 1), codebook_id, s_mul1_f16);
    out_f16_kn[(size_t)(k_base + r2) * (size_t)n + (size_t)(n_base + c0)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 2), codebook_id, s_mul1_f16);
    out_f16_kn[(size_t)(k_base + r3) * (size_t)n + (size_t)(n_base + c0)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 3), codebook_id, s_mul1_f16);
    out_f16_kn[(size_t)(k_base + r0) * (size_t)n + (size_t)(n_base + c1)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 4), codebook_id, s_mul1_f16);
    out_f16_kn[(size_t)(k_base + r1) * (size_t)n + (size_t)(n_base + c1)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 5), codebook_id, s_mul1_f16);
    out_f16_kn[(size_t)(k_base + r2) * (size_t)n + (size_t)(n_base + c1)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 6), codebook_id, s_mul1_f16);
    out_f16_kn[(size_t)(k_base + r3) * (size_t)n + (size_t)(n_base + c1)] =
        exl3_decode_f16_bits(exl3_read_state_u16(tile, bits, idx_base + 7), codebook_id, s_mul1_f16);
}

__global__ void k_fwht128_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale_pre,
    const float* __restrict__ scale_post,
    float* __restrict__ out,
    int total_elems,
    int vec_dim
) {
    const int n_blocks = total_elems >> 7;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = ((int)blockIdx.x << 3) + wid;
    if (blk >= n_blocks) {
        return;
    }

    const int base = blk << 7;
    const int i0 = base + lane;
    const int i1 = i0 + 32;
    const int i2 = i0 + 64;
    const int i3 = i0 + 96;

    const int vec_blocks = (vec_dim >= 128) ? (vec_dim >> 7) : n_blocks;
    const int s_base = (blk % vec_blocks) << 7;
    const int s0 = s_base + lane;
    const int s1 = s0 + 32;
    const int s2 = s0 + 64;
    const int s3 = s0 + 96;

    float v0 = x[i0];
    float v1 = x[i1];
    float v2 = x[i2];
    float v3 = x[i3];

    if (scale_pre != nullptr) {
        v0 *= scale_pre[s0];
        v1 *= scale_pre[s1];
        v2 *= scale_pre[s2];
        v3 *= scale_pre[s3];
    }

    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool is_lo = (lane & s) == 0;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, s);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, s);
        v0 = is_lo ? (v0 + p0) : (p0 - v0);
        v1 = is_lo ? (v1 + p1) : (p1 - v1);
        v2 = is_lo ? (v2 + p2) : (p2 - v2);
        v3 = is_lo ? (v3 + p3) : (p3 - v3);
    }

    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;

    const float inv_sqrt_128 = 0.0883883476f;
    float r0 = (a0 + a2) * inv_sqrt_128;
    float r1 = (a1 + a3) * inv_sqrt_128;
    float r2 = (a0 - a2) * inv_sqrt_128;
    float r3 = (a1 - a3) * inv_sqrt_128;

    if (scale_post != nullptr) {
        r0 *= scale_post[s0];
        r1 *= scale_post[s1];
        r2 *= scale_post[s2];
        r3 *= scale_post[s3];
    }

    out[i0] = r0;
    out[i1] = r1;
    out[i2] = r2;
    out[i3] = r3;
}

__global__ void k_fp8_e4m3_b128_gemv(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scale_inv,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    __shared__ uint16_t s_e4m3_to_f16[256];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 256) {
        s_e4m3_to_f16[tid] = exl3_e4m3_to_f16_bits((uint8_t)tid);
    }
    __syncthreads();

    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }

    const int scale_cols = (cols + 127) >> 7;
    const int br = row >> 7;
    const float* s_row = scale_inv + ((size_t)br * (size_t)scale_cols);
    const uint8_t* w_row = qweight + ((size_t)row * (size_t)cols);

    float row_acc = 0.0f;
    for (int bc = 0; bc < scale_cols; bc++) {
        const float s = s_row[bc];
        const int c0 = bc << 7;
        const int c1 = (c0 + 128 < cols) ? (c0 + 128) : cols;
        float blk_acc = 0.0f;
        for (int c = c0 + lane; c < c1; c += 32) {
            float w = exl3_f16_bits_to_f32(s_e4m3_to_f16[w_row[c]]);
            blk_acc = fmaf(w, x[c], blk_acc);
        }
        row_acc = fmaf(blk_acc, s, row_acc);
    }

    row_acc = exl3_warp_reduce_sum_f32(row_acc);
    if (lane == 0) {
        out[row] = row_acc;
    }
}

__global__ void k_int8_g64_gemv(
    const int8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = ((int)blockIdx.x << 3) + wid;
    if (row >= rows) {
        return;
    }

    const int n_groups = cols >> 6;
    const int8_t* w_row = qweight + ((size_t)row * (size_t)cols);
    const uint16_t* s_row = scales_f16 + ((size_t)row * (size_t)n_groups);

    float row_acc = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const float s = exl3_f16_bits_to_f32(s_row[g]);
        const int c0 = (g << 6) + lane;
        const int c1 = c0 + 32;
        float g_acc = fmaf((float)w_row[c0], x[c0], (float)w_row[c1] * x[c1]);
        row_acc = fmaf(g_acc, s, row_acc);
    }

    row_acc = exl3_warp_reduce_sum_f32(row_acc);
    if (lane == 0) {
        out[row] = row_acc;
    }
}

}
