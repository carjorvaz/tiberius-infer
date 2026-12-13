pub const ORACLE_MUL1_MULT: u32 = 0x83DC_D12D;
pub const ORACLE_MCG_MULT: u32 = 0xCBAC_1FED;
pub const ORACLE_3INST_MULT: u32 = 89_226_354;
pub const ORACLE_3INST_ADD: u32 = 64_248_484;
pub const ORACLE_MUL1_S_BASE_F16: u16 = 0x6400;
pub const ORACLE_MUL1_A_F16: u16 = 0x1EEE;
pub const ORACLE_MUL1_B_F16: u16 = 0xC931;
pub const ORACLE_MUL1_MAX_T: usize = 1020;
pub const ORACLE_HAD_BLOCK: usize = 128;
pub const ORACLE_BAND_TILES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleTrellisCode {
    Mul1F16,
    Mul1E4m3,
    Mcg,
    ThreeInst,
}

pub fn oracle_f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return if (bits & 0x8000) != 0 { -0.0 } else { 0.0 };
        }
        return sign * (frac as f64) * 2.0f64.powi(-24);
    }
    if exp == 31 {
        if frac == 0 {
            return sign * f64::INFINITY;
        }
        return f64::NAN;
    }
    sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
}

pub fn oracle_f64_to_f16_bits_rne(x: f64) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign_bit: u16 = if x.is_sign_negative() { 0x8000 } else { 0 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign_bit;
    }
    if ax.is_infinite() || ax >= 65520.0 {
        return sign_bit | 0x7C00;
    }
    let mut lo = 0u16;
    let mut hi = 0x7BFFu16;
    if oracle_f16_bits_to_f64(hi) <= ax {
        lo = hi;
    } else {
        while lo + 1 < hi {
            let mid = lo + ((hi - lo) >> 1);
            if oracle_f16_bits_to_f64(mid) <= ax {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    let lo_v = oracle_f16_bits_to_f64(lo);
    let hi_bits = if lo == 0x7BFF { 0x7C00u16 } else { lo + 1 };
    let hi_v = if lo == 0x7BFF { 65536.0 } else { oracle_f16_bits_to_f64(hi_bits) };
    let d_lo = ax - lo_v;
    let d_hi = hi_v - ax;
    let best_bits = if d_lo < d_hi {
        lo
    } else if d_hi < d_lo {
        hi_bits
    } else if (lo & 1) == 0 {
        lo
    } else {
        hi_bits
    };
    sign_bit | best_bits
}

pub fn oracle_round_to_f16_f64(x: f64) -> f64 {
    oracle_f16_bits_to_f64(oracle_f64_to_f16_bits_rne(x))
}

pub fn oracle_fma_f16_bits(a_bits: u16, b_bits: u16, c_bits: u16) -> u16 {
    let a = oracle_f16_bits_to_f64(a_bits);
    let b = oracle_f16_bits_to_f64(b_bits);
    let c = oracle_f16_bits_to_f64(c_bits);
    oracle_f64_to_f16_bits_rne(a * b + c)
}

pub fn oracle_e4m3_to_f64(code: u8) -> f64 {
    let sign = if (code & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((code >> 3) & 0x0F) as i32;
    let frac = (code & 0x07) as u32;
    if exp == 15 && frac == 7 {
        return f64::NAN;
    }
    if exp == 0 {
        if frac == 0 {
            return if (code & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        return sign * (frac as f64) * 2.0f64.powi(-9);
    }
    sign * (1.0 + (frac as f64) / 8.0) * 2.0f64.powi(exp - 7)
}

pub fn oracle_f64_to_e4m3_rne_sat(x: f64) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign_bit: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign_bit;
    }
    if ax >= 448.0 {
        return sign_bit | 0x7E;
    }
    let mut best_code = 0u8;
    let mut best_dist = f64::INFINITY;
    for mag in 0u8..=0x7Eu8 {
        let v = oracle_e4m3_to_f64(mag);
        let d = (ax - v).abs();
        if d < best_dist || (d == best_dist && (mag & 1) == 0 && (best_code & 1) == 1) {
            best_dist = d;
            best_code = mag;
        }
    }
    sign_bit | best_code
}

pub fn oracle_mul1_t(q: u16) -> usize {
    let h = (q as u32).wrapping_mul(ORACLE_MUL1_MULT);
    let mut t = 0usize;
    for byte in 0..4u32 {
        t += ((h >> (8 * byte)) & 0xFF) as usize;
    }
    t
}

pub fn oracle_mul1_f16_bits_from_t(t: usize) -> u16 {
    assert!(t <= ORACLE_MUL1_MAX_T);
    let s_bits = ORACLE_MUL1_S_BASE_F16 + (t as u16);
    oracle_fma_f16_bits(s_bits, ORACLE_MUL1_A_F16, ORACLE_MUL1_B_F16)
}

pub fn oracle_mul1_e4m3_from_t(t: usize) -> (u8, u16, f64) {
    let v_f16_bits = oracle_mul1_f16_bits_from_t(t);
    let v_f64 = oracle_f16_bits_to_f64(v_f16_bits);
    let e4m3 = oracle_f64_to_e4m3_rne_sat(v_f64);
    let v_e4m3 = oracle_e4m3_to_f64(e4m3);
    let v_e4m3_f16_bits = oracle_f64_to_f16_bits_rne(v_e4m3);
    (e4m3, v_e4m3_f16_bits, v_e4m3)
}

fn oracle_hash_pair_sum_f16(h: u32) -> f64 {
    let b = 0x3B60_3B60u32 ^ (h & 0x8FFF_8FFFu32);
    let lo = oracle_f16_bits_to_f64((b & 0xFFFF) as u16);
    let hi = oracle_f16_bits_to_f64((b >> 16) as u16);
    oracle_round_to_f16_f64(lo + hi)
}

pub fn oracle_mcg_f64(q: u16) -> f64 {
    oracle_hash_pair_sum_f16((q as u32).wrapping_mul(ORACLE_MCG_MULT))
}

pub fn oracle_three_inst_f64(q: u16) -> f64 {
    oracle_hash_pair_sum_f16(
        (q as u32)
            .wrapping_mul(ORACLE_3INST_MULT)
            .wrapping_add(ORACLE_3INST_ADD),
    )
}

pub struct OracleCodebook {
    code: OracleTrellisCode,
    mul1_table: Vec<f64>,
}

impl OracleCodebook {
    pub fn new(code: OracleTrellisCode) -> Self {
        let mul1_table = match code {
            OracleTrellisCode::Mul1F16 => (0..=ORACLE_MUL1_MAX_T)
                .map(|t| oracle_f16_bits_to_f64(oracle_mul1_f16_bits_from_t(t)))
                .collect(),
            OracleTrellisCode::Mul1E4m3 => (0..=ORACLE_MUL1_MAX_T)
                .map(|t| oracle_mul1_e4m3_from_t(t).2)
                .collect(),
            OracleTrellisCode::Mcg | OracleTrellisCode::ThreeInst => Vec::new(),
        };
        Self { code, mul1_table }
    }

    pub fn value(&self, q: u16) -> f64 {
        match self.code {
            OracleTrellisCode::Mul1F16 | OracleTrellisCode::Mul1E4m3 => {
                self.mul1_table[oracle_mul1_t(q)]
            }
            OracleTrellisCode::Mcg => oracle_mcg_f64(q),
            OracleTrellisCode::ThreeInst => oracle_three_inst_f64(q),
        }
    }
}

pub fn oracle_codebook_value_f64(q: u16, code: OracleTrellisCode) -> f64 {
    match code {
        OracleTrellisCode::Mul1F16 => {
            oracle_f16_bits_to_f64(oracle_mul1_f16_bits_from_t(oracle_mul1_t(q)))
        }
        OracleTrellisCode::Mul1E4m3 => oracle_mul1_e4m3_from_t(oracle_mul1_t(q)).2,
        OracleTrellisCode::Mcg => oracle_mcg_f64(q),
        OracleTrellisCode::ThreeInst => oracle_three_inst_f64(q),
    }
}

pub fn oracle_tile_words_from_bytes(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .chunks(2)
        .map(|ch| (ch[0] as u16) | ((ch[1] as u16) << 8))
        .collect()
}

pub fn oracle_trellis_read_q16(tile_u16: &[u16], bits: u8, idx: usize) -> u16 {
    assert!(matches!(bits, 2 | 3 | 4 | 6 | 8));
    let n_words = 16 * (bits as usize);
    assert_eq!(tile_u16.len(), n_words);
    assert!(idx < 256);
    let total_bits = 256 * (bits as usize);
    let start_bit = (idx * (bits as usize)) % total_bits;
    let mut q = 0u16;
    for b in 0..16usize {
        let bit_pos = (start_bit + b) % total_bits;
        let word = tile_u16[bit_pos / 16];
        let bit = (word >> (bit_pos % 16)) & 1;
        q |= bit << b;
    }
    q
}

pub fn oracle_tile_local_kn(idx: usize) -> (usize, usize) {
    assert!(idx < 256);
    let lane = idx / 8;
    let slot = idx % 8;
    let row_pair = (lane % 4) * 2;
    let local_k = row_pair + (slot % 2) + if (slot / 2) % 2 == 1 { 8 } else { 0 };
    let local_n = lane / 4 + if slot >= 4 { 8 } else { 0 };
    (local_k, local_n)
}

pub fn oracle_decode_trellis_tile_kn_f64(
    tile_u16: &[u16],
    bits: u8,
    cb: &OracleCodebook,
) -> [f64; 256] {
    let mut out = [0.0f64; 256];
    for idx in 0..256usize {
        let q = oracle_trellis_read_q16(tile_u16, bits, idx);
        let (lk, ln) = oracle_tile_local_kn(idx);
        out[lk * 16 + ln] = cb.value(q);
    }
    out
}

pub fn oracle_swizzle_8band_tiles(
    tiles_kn: &[u16],
    k_tiles: usize,
    n_tiles: usize,
    bits: u8,
) -> Vec<u16> {
    let tile_words = 16 * (bits as usize);
    assert_eq!(tiles_kn.len(), k_tiles * n_tiles * tile_words);
    let mut out = Vec::with_capacity(tiles_kn.len());
    let mut nt_base = 0usize;
    while nt_base < n_tiles {
        let band_nt = (n_tiles - nt_base).min(ORACLE_BAND_TILES);
        for kt in 0..k_tiles {
            for sub in 0..band_nt {
                let src = (kt * n_tiles + nt_base + sub) * tile_words;
                out.extend_from_slice(&tiles_kn[src..src + tile_words]);
            }
        }
        nt_base += band_nt;
    }
    out
}

pub fn oracle_fwht128_f64(x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len() % ORACLE_HAD_BLOCK, 0);
    let inv_sqrt = 1.0f64 / (ORACLE_HAD_BLOCK as f64).sqrt();
    let mut out = vec![0.0f64; x.len()];
    for blk in 0..(x.len() / ORACLE_HAD_BLOCK) {
        let base = blk * ORACLE_HAD_BLOCK;
        for i in 0..ORACLE_HAD_BLOCK {
            let mut acc = 0.0f64;
            for j in 0..ORACLE_HAD_BLOCK {
                let sign = if ((i & j).count_ones() & 1) == 0 {
                    1.0f64
                } else {
                    -1.0f64
                };
                acc += sign * x[base + j];
            }
            out[base + i] = acc * inv_sqrt;
        }
    }
    out
}

pub fn oracle_trellis_reconstruct_t_nk_f64(
    tiles_kn: &[u16],
    k_dim: usize,
    n_dim: usize,
    bits: u8,
    code: OracleTrellisCode,
) -> Vec<f64> {
    assert_eq!(k_dim % 16, 0);
    assert_eq!(n_dim % 16, 0);
    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    let tile_words = 16 * (bits as usize);
    assert_eq!(tiles_kn.len(), k_tiles * n_tiles * tile_words);
    let cb = OracleCodebook::new(code);
    let mut t_mat = vec![0.0f64; n_dim * k_dim];
    for kt in 0..k_tiles {
        for nt in 0..n_tiles {
            let off = (kt * n_tiles + nt) * tile_words;
            let vals = oracle_decode_trellis_tile_kn_f64(&tiles_kn[off..off + tile_words], bits, &cb);
            for local_k in 0..16usize {
                for local_n in 0..16usize {
                    let n = nt * 16 + local_n;
                    let k = kt * 16 + local_k;
                    t_mat[n * k_dim + k] = vals[local_k * 16 + local_n];
                }
            }
        }
    }
    t_mat
}

pub fn oracle_trellis_tt_x_f64(
    tiles_kn: &[u16],
    k_dim: usize,
    n_dim: usize,
    bits: u8,
    code: OracleTrellisCode,
    x_rot: &[f64],
) -> Vec<f64> {
    assert_eq!(x_rot.len(), k_dim);
    let t_mat = oracle_trellis_reconstruct_t_nk_f64(tiles_kn, k_dim, n_dim, bits, code);
    (0..n_dim)
        .map(|n| {
            t_mat[n * k_dim..(n + 1) * k_dim]
                .iter()
                .zip(x_rot.iter())
                .map(|(&t, &x)| t * x)
                .sum()
        })
        .collect()
}

pub fn oracle_trellis_matvec_f64(
    tiles_kn: &[u16],
    k_dim: usize,
    n_dim: usize,
    bits: u8,
    code: OracleTrellisCode,
    suh: &[f64],
    svh: &[f64],
    x: &[f64],
) -> Vec<f64> {
    assert_eq!(suh.len(), k_dim);
    assert_eq!(x.len(), k_dim);
    assert_eq!(svh.len(), n_dim);
    let scaled_x: Vec<f64> = x.iter().zip(suh.iter()).map(|(&xi, &si)| xi * si).collect();
    let x_rot = oracle_fwht128_f64(&scaled_x);
    let z = oracle_trellis_tt_x_f64(tiles_kn, k_dim, n_dim, bits, code, &x_rot);
    let y_rot = oracle_fwht128_f64(&z);
    y_rot.iter().zip(svh.iter()).map(|(&yi, &si)| yi * si).collect()
}

pub fn oracle_trellis_dense_w_nk_f64(
    tiles_kn: &[u16],
    k_dim: usize,
    n_dim: usize,
    bits: u8,
    code: OracleTrellisCode,
    suh: &[f64],
    svh: &[f64],
) -> Vec<f64> {
    let t_mat = oracle_trellis_reconstruct_t_nk_f64(tiles_kn, k_dim, n_dim, bits, code);
    let mut left = vec![0.0f64; n_dim * k_dim];
    for n in 0..n_dim {
        let row = oracle_fwht128_f64(&t_mat[n * k_dim..(n + 1) * k_dim]);
        for k in 0..k_dim {
            left[n * k_dim + k] = row[k] * suh[k];
        }
    }
    let mut w = vec![0.0f64; n_dim * k_dim];
    let mut col_buf = vec![0.0f64; n_dim];
    for k in 0..k_dim {
        for n in 0..n_dim {
            col_buf[n] = left[n * k_dim + k];
        }
        let col_rot = oracle_fwht128_f64(&col_buf);
        for n in 0..n_dim {
            w[n * k_dim + k] = col_rot[n] * svh[n];
        }
    }
    w
}

pub fn oracle_fused_gate_up_silu_f64(
    gate_tiles_kn: &[u16],
    up_tiles_kn: &[u16],
    k_dim: usize,
    n_dim: usize,
    gate_bits: u8,
    up_bits: u8,
    code: OracleTrellisCode,
    suh: &[f64],
    svh_gate: &[f64],
    svh_up: &[f64],
    x: &[f64],
) -> Vec<f64> {
    let gate = oracle_trellis_matvec_f64(
        gate_tiles_kn,
        k_dim,
        n_dim,
        gate_bits,
        code,
        suh,
        svh_gate,
        x,
    );
    let up = oracle_trellis_matvec_f64(up_tiles_kn, k_dim, n_dim, up_bits, code, suh, svh_up, x);
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect()
}

pub fn oracle_fp8_e4m3_block128_matvec_f64(
    w_e4m3: &[u8],
    scales: &[f64],
    rows: usize,
    cols: usize,
    x: &[f64],
) -> Vec<f64> {
    assert_eq!(w_e4m3.len(), rows * cols);
    assert_eq!(x.len(), cols);
    let sb_rows = rows.div_ceil(128);
    let sb_cols = cols.div_ceil(128);
    assert_eq!(scales.len(), sb_rows * sb_cols);
    let mut y = vec![0.0f64; rows];
    for r in 0..rows {
        let sr = r / 128;
        let mut acc = 0.0f64;
        for c in 0..cols {
            let s = scales[sr * sb_cols + c / 128];
            acc += oracle_e4m3_to_f64(w_e4m3[r * cols + c]) * s * x[c];
        }
        y[r] = acc;
    }
    y
}

pub fn oracle_int8_g64_matvec_f64(
    w_i8: &[i8],
    scales_f16: &[u16],
    rows: usize,
    cols: usize,
    x: &[f64],
) -> Vec<f64> {
    assert_eq!(cols % 64, 0);
    let groups = cols / 64;
    assert_eq!(w_i8.len(), rows * cols);
    assert_eq!(scales_f16.len(), rows * groups);
    assert_eq!(x.len(), cols);
    let mut y = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            let s = oracle_f16_bits_to_f64(scales_f16[r * groups + c / 64]);
            acc += (w_i8[r * cols + c] as f64) * s * x[c];
        }
        y[r] = acc;
    }
    y
}
