pub const ORACLE_MUL1_MULT: u32 = 0x83DC_D12D;
pub const ORACLE_MCG_MULT: u32 = 0xCBAC_1FED;
pub const ORACLE_3INST_MULT: u32 = 89_226_354;
pub const ORACLE_3INST_ADD: u32 = 64_248_484;
pub const ORACLE_PMUL1X_M1: u32 = 0x1375_5EC1;
pub const ORACLE_PMUL1X_M2: u32 = 0xF8D9_B559;
pub const ORACLE_MUL1_S_BASE_F16: u16 = 0x6400;
pub const ORACLE_MUL1_A_F16: u16 = 0x1EEE;
pub const ORACLE_MUL1_B_F16: u16 = 0xC931;
pub const ORACLE_MUL1_MAX_T: usize = 1020;
pub const ORACLE_HAD_BLOCK: usize = 128;
pub const ORACLE_BAND_TILES: usize = 4;

pub const FORMAT_MD_SHA256_MCG_F16: &str =
    "95383563929baa9d1ae5de0be22490284382673620bdd85929feea7bdbef04a9";
pub const FORMAT_MD_SHA256_MCG_E4M3: &str =
    "852259a151b9d7c4d8cc6b7537ba5f548e78681488e926953c04e94b275591b9";
pub const FORMAT_MD_SHA256_MUL1_F16: &str =
    "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8";
pub const FORMAT_MD_SHA256_MUL1_E4M3: &str =
    "ee3283e85586daec879a03d2cf93b7f33e8f3400b1c2b55e9eb4563f152a45cc";
pub const FORMAT_MD_SHA256_MUL1_F16_I16: &str =
    "85abd370a7531193db8b9df21a70a0a4dd870464ea74d7f33fff5db3213b929b";

pub const FORMAT_MD_TILE_MCG_K2: &str = "8dde4d941e508fa7";
pub const FORMAT_MD_TILE_MCG_K3: &str = "640c2065964c409d";
pub const FORMAT_MD_TILE_MCG_K4: &str = "43b9bff37b64f579";
pub const FORMAT_MD_TILE_MCG_F16_K6: &str = "626bfe33614027e1";
pub const FORMAT_MD_TILE_MUL1_K2: &str = "5828c7200d079dad";
pub const FORMAT_MD_TILE_MUL1_K3: &str = "eaa28e21af3b58e2";
pub const FORMAT_MD_TILE_MUL1_K4: &str = "e24c0798dc46e799";
pub const FORMAT_MD_TILE_MUL1_F16_K6: &str = "8194763e86479b2e";
pub const FORMAT_MD_TILE_PMUL1X_K4: &str = "79d9ba536e499ff0";
pub const FORMAT_MD_TILE_PMUL1X_F16_K6: &str = "aebf5b38d2a71e33";

const ORACLE_SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn oracle_sha256(msg: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = Vec::with_capacity(msg.len() + 72);
    padded.extend_from_slice(msg);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&((msg.len() as u64) * 8).to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ORACLE_SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let delta = [a, b, c, d, e, f, g, hh];
        for i in 0..8 {
            h[i] = h[i].wrapping_add(delta[i]);
        }
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub fn oracle_sha256_hex(msg: &[u8]) -> String {
    let digest = oracle_sha256(msg);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleTrellisCode {
    Mul1E4m3,
    Mul1F16Exact,
    Mul1F16Hfma,
    Mcg,
    McgE4m3,
    ThreeInst,
    Pmul1x,
    Pmul1xF16Exact,
}

impl OracleTrellisCode {
    pub const fn is_pair(self) -> bool {
        matches!(self, Self::Pmul1x | Self::Pmul1xF16Exact)
    }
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

pub fn oracle_e8m0_to_f64(code: u8) -> f64 {
    if code == 255 {
        f64::NAN
    } else {
        2.0f64.powi((code as i32) - 127)
    }
}

pub fn oracle_mul1_t(q: u16) -> usize {
    let h = (q as u32).wrapping_mul(ORACLE_MUL1_MULT);
    ((h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)) as usize
}

pub fn oracle_pmul1x_sums(w20: u32) -> (usize, usize) {
    let w = w20 & 0xF_FFFF;
    let x1 = w.wrapping_mul(ORACLE_PMUL1X_M1);
    let x2 = w.wrapping_mul(ORACLE_PMUL1X_M2);
    let s0 = (x1 & 0xFF) + ((x1 >> 8) & 0xFF) + ((x2 >> 16) & 0xFF) + ((x2 >> 24) & 0xFF);
    let s1 = ((x1 >> 16) & 0xFF) + ((x1 >> 24) & 0xFF) + (x2 & 0xFF) + ((x2 >> 8) & 0xFF);
    (s0 as usize, s1 as usize)
}

pub fn oracle_mul1_f16_bits_from_t(t: usize) -> u16 {
    assert!(t <= ORACLE_MUL1_MAX_T);
    let s_bits = ORACLE_MUL1_S_BASE_F16 + (t as u16);
    oracle_fma_f16_bits(s_bits, ORACLE_MUL1_A_F16, ORACLE_MUL1_B_F16)
}

pub fn oracle_mul1_f16_exact_from_t(t: usize) -> f64 {
    assert!(t <= ORACLE_MUL1_MAX_T);
    ((t as i32) - 510) as f64 * oracle_f16_bits_to_f64(ORACLE_MUL1_A_F16)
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

pub fn oracle_mcg_e4m3_f64(q: u16) -> f64 {
    oracle_e4m3_to_f64(oracle_f64_to_e4m3_rne_sat(oracle_mcg_f64(q)))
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
            OracleTrellisCode::Mul1F16Hfma => (0..=ORACLE_MUL1_MAX_T)
                .map(|t| oracle_f16_bits_to_f64(oracle_mul1_f16_bits_from_t(t)))
                .collect(),
            OracleTrellisCode::Mul1F16Exact | OracleTrellisCode::Pmul1xF16Exact => (0..=ORACLE_MUL1_MAX_T)
                .map(oracle_mul1_f16_exact_from_t)
                .collect(),
            OracleTrellisCode::Mul1E4m3 | OracleTrellisCode::Pmul1x => (0..=ORACLE_MUL1_MAX_T)
                .map(|t| oracle_mul1_e4m3_from_t(t).2)
                .collect(),
            OracleTrellisCode::Mcg | OracleTrellisCode::McgE4m3 | OracleTrellisCode::ThreeInst => {
                Vec::new()
            }
        };
        Self { code, mul1_table }
    }

    pub fn value(&self, q: u16) -> f64 {
        match self.code {
            OracleTrellisCode::Mul1F16Hfma
            | OracleTrellisCode::Mul1F16Exact
            | OracleTrellisCode::Mul1E4m3 => self.mul1_table[oracle_mul1_t(q)],
            OracleTrellisCode::Mcg => oracle_mcg_f64(q),
            OracleTrellisCode::McgE4m3 => oracle_mcg_e4m3_f64(q),
            OracleTrellisCode::ThreeInst => oracle_three_inst_f64(q),
            OracleTrellisCode::Pmul1x | OracleTrellisCode::Pmul1xF16Exact => {
                panic!("pair codebook requires value_pair")
            }
        }
    }

    pub fn value_pair(&self, w20: u32) -> (f64, f64) {
        assert!(self.code.is_pair());
        let (s0, s1) = oracle_pmul1x_sums(w20);
        (self.mul1_table[s0], self.mul1_table[s1])
    }
}

pub fn oracle_tile_bits_msb(tile_bytes: &[u8], bits: u8) -> Vec<u8> {
    assert!(matches!(bits, 2 | 3 | 4 | 6 | 8));
    let expected = 32 * (bits as usize);
    assert_eq!(tile_bytes.len(), expected);
    let mut stream = Vec::with_capacity(256 * (bits as usize));
    for ch in tile_bytes.chunks_exact(4) {
        let w = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        for b in (0..32).rev() {
            stream.push(((w >> b) & 1) as u8);
        }
    }
    stream
}

pub fn oracle_ring_state_msb(stream_bits: &[u8], end_excl: usize, width: usize) -> u32 {
    let total = stream_bits.len();
    assert!(total > 0 && width <= 32);
    let mut acc = 0u32;
    for k in 0..width {
        let pos = (end_excl + total - width + k) % total;
        acc = (acc << 1) | (stream_bits[pos] as u32);
    }
    acc
}

pub fn oracle_trellis_read_q16_bytes(tile_bytes: &[u8], bits: u8, idx: usize) -> u16 {
    assert!(idx < 256);
    let stream = oracle_tile_bits_msb(tile_bytes, bits);
    oracle_ring_state_msb(&stream, (idx + 1) * (bits as usize), 16) as u16
}

pub fn oracle_trellis_read_w20_bytes(tile_bytes: &[u8], bits: u8, pair_idx: usize) -> u32 {
    assert!(pair_idx < 128);
    let stream = oracle_tile_bits_msb(tile_bytes, bits);
    oracle_ring_state_msb(&stream, (pair_idx + 1) * 2 * (bits as usize), 20)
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
    tile_bytes: &[u8],
    bits: u8,
    cb: &OracleCodebook,
) -> [f64; 256] {
    let stream = oracle_tile_bits_msb(tile_bytes, bits);
    let mut out = [0.0f64; 256];
    if cb.code.is_pair() {
        for p in 0..128usize {
            let w = oracle_ring_state_msb(&stream, (p + 1) * 2 * (bits as usize), 20);
            let (v0, v1) = cb.value_pair(w);
            let (lk0, ln0) = oracle_tile_local_kn(2 * p);
            let (lk1, ln1) = oracle_tile_local_kn(2 * p + 1);
            out[lk0 * 16 + ln0] = v0;
            out[lk1 * 16 + ln1] = v1;
        }
    } else {
        for idx in 0..256usize {
            let q = oracle_ring_state_msb(&stream, (idx + 1) * (bits as usize), 16) as u16;
            let (lk, ln) = oracle_tile_local_kn(idx);
            out[lk * 16 + ln] = cb.value(q);
        }
    }
    out
}

pub fn oracle_format_md_synthetic_tile_bytes(bits: u8) -> Vec<u8> {
    (0..(32 * (bits as usize)))
        .map(|j| ((37 * j + 11) & 0xFF) as u8)
        .collect()
}

pub fn oracle_format_md_tile_sha256_prefix(bits: u8, code: OracleTrellisCode) -> String {
    let raw = oracle_format_md_synthetic_tile_bytes(bits);
    let cb = OracleCodebook::new(code);
    let vals = oracle_decode_trellis_tile_kn_f64(&raw, bits, &cb);
    let mut bytes = Vec::with_capacity(256 * 4);
    for v in vals {
        bytes.extend_from_slice(&(v as f32).to_le_bytes());
    }
    oracle_sha256_hex(&bytes)[..16].to_string()
}

pub fn oracle_swizzle_8band_bytes(
    tiles_kn: &[u8],
    k_tiles: usize,
    n_tiles: usize,
    bits: u8,
) -> Vec<u8> {
    let tile_bytes = 32 * (bits as usize);
    assert_eq!(tiles_kn.len(), k_tiles * n_tiles * tile_bytes);
    let mut out = Vec::with_capacity(tiles_kn.len());
    let mut nt_base = 0usize;
    while nt_base < n_tiles {
        let band_nt = (n_tiles - nt_base).min(ORACLE_BAND_TILES);
        for kt in 0..k_tiles {
            for sub in 0..band_nt {
                let src = (kt * n_tiles + nt_base + sub) * tile_bytes;
                out.extend_from_slice(&tiles_kn[src..src + tile_bytes]);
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
    tiles_kn: &[u8],
    k_dim: usize,
    n_dim: usize,
    bits: u8,
    code: OracleTrellisCode,
) -> Vec<f64> {
    assert_eq!(k_dim % 16, 0);
    assert_eq!(n_dim % 16, 0);
    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    let tile_bytes = 32 * (bits as usize);
    assert_eq!(tiles_kn.len(), k_tiles * n_tiles * tile_bytes);
    let cb = OracleCodebook::new(code);
    let mut t_mat = vec![0.0f64; n_dim * k_dim];
    for kt in 0..k_tiles {
        for nt in 0..n_tiles {
            let off = (kt * n_tiles + nt) * tile_bytes;
            let vals = oracle_decode_trellis_tile_kn_f64(&tiles_kn[off..off + tile_bytes], bits, &cb);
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
    tiles_kn: &[u8],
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
    tiles_kn: &[u8],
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
    tiles_kn: &[u8],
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
    gate_tiles_kn: &[u8],
    up_tiles_kn: &[u8],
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

pub fn oracle_mxfp8_matvec_f64(
    w_e4m3: &[u8],
    e8m0: &[u8],
    rows: usize,
    cols: usize,
    x: &[f64],
) -> Vec<f64> {
    assert_eq!(cols % 32, 0);
    let blocks = cols / 32;
    assert_eq!(w_e4m3.len(), rows * cols);
    assert_eq!(e8m0.len(), rows * blocks);
    assert_eq!(x.len(), cols);
    let mut y = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            let s = oracle_e8m0_to_f64(e8m0[r * blocks + c / 32]);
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

pub fn oracle_lowrank_residual_f64(
    lowrank_a: &[f64],
    lowrank_b: &[f64],
    hidden: usize,
    rank: usize,
    x: &[f64],
) -> Vec<f64> {
    assert_eq!(lowrank_a.len(), hidden * rank);
    assert_eq!(lowrank_b.len(), rank * hidden);
    assert_eq!(x.len(), hidden);
    let mut mid = vec![0.0f64; rank];
    for r in 0..rank {
        let mut acc = 0.0f64;
        for i in 0..hidden {
            acc += x[i] * lowrank_a[i * rank + r];
        }
        mid[r] = acc;
    }
    let mut out = vec![0.0f64; hidden];
    for j in 0..hidden {
        let mut acc = 0.0f64;
        for r in 0..rank {
            acc += mid[r] * lowrank_b[r * hidden + j];
        }
        out[j] = acc;
    }
    out
}

pub fn oracle_exlr8_expand_side_scales_f64(signs: &[i8], block_scales_f16: &[u16]) -> Vec<f64> {
    assert_eq!(signs.len() % 128, 0);
    assert_eq!(block_scales_f16.len(), signs.len() / 128);
    signs
        .iter()
        .enumerate()
        .map(|(i, &sgn)| (sgn as f64) * oracle_f16_bits_to_f64(block_scales_f16[i / 128]))
        .collect()
}

pub fn oracle_exlr8_reorder_unit_out_major_to_kn(
    units_bytes: &[u8],
    k_dim: usize,
    n_dim: usize,
    bits: u8,
) -> Vec<u8> {
    assert_eq!(k_dim % 16, 0);
    assert_eq!(n_dim % 128, 0);
    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    let n_units = n_dim / 128;
    let tb = 32 * (bits as usize);
    assert_eq!(units_bytes.len(), n_units * k_tiles * 8 * tb);
    let mut out = vec![0u8; k_tiles * n_tiles * tb];
    for u in 0..n_units {
        let u_base = u * k_tiles * 8 * tb;
        for kt in 0..k_tiles {
            for c in 0..8usize {
                let nt = u * 8 + c;
                let src = u_base + (kt * 8 + c) * tb;
                let dst = (kt * n_tiles + nt) * tb;
                out[dst..dst + tb].copy_from_slice(&units_bytes[src..src + tb]);
            }
        }
    }
    out
}

pub fn oracle_exlr8_reorder_unit_in_major_to_kn(
    units_bytes: &[u8],
    k_dim: usize,
    n_dim: usize,
    bits: u8,
) -> Vec<u8> {
    assert_eq!(k_dim % 128, 0);
    assert_eq!(n_dim % 128, 0);
    let k_tiles = k_dim / 16;
    let n_tiles = n_dim / 16;
    let k_units = k_dim / 128;
    let n_blocks = n_dim / 128;
    let tb = 32 * (bits as usize);
    assert_eq!(units_bytes.len(), k_units * n_blocks * 64 * tb);
    let mut out = vec![0u8; k_tiles * n_tiles * tb];
    for u in 0..k_units {
        let u_base = u * n_blocks * 64 * tb;
        for b in 0..n_blocks {
            for r in 0..8usize {
                for c in 0..8usize {
                    let kt = u * 8 + r;
                    let nt = b * 8 + c;
                    let src = u_base + ((b * 8 + r) * 8 + c) * tb;
                    let dst = (kt * n_tiles + nt) * tb;
                    out[dst..dst + tb].copy_from_slice(&units_bytes[src..src + tb]);
                }
            }
        }
    }
    out
}

pub fn oracle_exlr8_unit128_out_major_matvec_f64(
    units: &[(&[u8], u8, OracleTrellisCode, &[f64])],
    signs_in: &[i8],
    svh: &[f64],
    k_dim: usize,
    x: &[f64],
) -> Vec<f64> {
    assert_eq!(k_dim % ORACLE_HAD_BLOCK, 0);
    assert_eq!(signs_in.len(), k_dim);
    assert_eq!(x.len(), k_dim);
    let n_out = units.len() * ORACLE_HAD_BLOCK;
    assert_eq!(svh.len(), n_out);
    let n_blocks = k_dim / ORACLE_HAD_BLOCK;
    let mut out = Vec::with_capacity(n_out);
    for (u, &(u_bytes, bits, code, su_block)) in units.iter().enumerate() {
        assert!(su_block.is_empty() || su_block.len() == n_blocks);
        let suh_u: Vec<f64> = (0..k_dim)
            .map(|i| {
                let sc = if su_block.is_empty() {
                    1.0
                } else {
                    su_block[i / ORACLE_HAD_BLOCK]
                };
                (signs_in[i] as f64) * sc
            })
            .collect();
        let svh_u = &svh[u * ORACLE_HAD_BLOCK..(u + 1) * ORACLE_HAD_BLOCK];
        let y_u = oracle_trellis_matvec_f64(u_bytes, k_dim, ORACLE_HAD_BLOCK, bits, code, &suh_u, svh_u, x);
        out.extend_from_slice(&y_u);
    }
    out
}

pub fn oracle_exlr8_unit128_in_major_down_f64(
    units: &[(&[u8], u8, OracleTrellisCode)],
    suh_down: &[f64],
    signs_out: &[i8],
    sv_block_down: &[f64],
    n_out: usize,
    act: &[f64],
) -> Vec<f64> {
    assert_eq!(n_out % ORACLE_HAD_BLOCK, 0);
    let k_inter = units.len() * ORACLE_HAD_BLOCK;
    assert_eq!(suh_down.len(), k_inter);
    assert_eq!(act.len(), k_inter);
    assert_eq!(signs_out.len(), n_out);
    let n_blocks = n_out / ORACLE_HAD_BLOCK;
    assert!(sv_block_down.is_empty() || sv_block_down.len() == n_blocks);

    let mut z_total = vec![0.0f64; n_out];
    for (u, &(u_bytes, bits, code)) in units.iter().enumerate() {
        let base = u * ORACLE_HAD_BLOCK;
        let scaled: Vec<f64> = (0..ORACLE_HAD_BLOCK)
            .map(|i| act[base + i] * suh_down[base + i])
            .collect();
        let act_rot = oracle_fwht128_f64(&scaled);
        let kn_u = oracle_exlr8_reorder_unit_in_major_to_kn(u_bytes, ORACLE_HAD_BLOCK, n_out, bits);
        let z_u = oracle_trellis_tt_x_f64(&kn_u, ORACLE_HAD_BLOCK, n_out, bits, code, &act_rot);
        for j in 0..n_out {
            z_total[j] += z_u[j];
        }
    }
    let y_rot = oracle_fwht128_f64(&z_total);
    (0..n_out)
        .map(|j| {
            let sv = if sv_block_down.is_empty() {
                1.0
            } else {
                sv_block_down[j / ORACLE_HAD_BLOCK]
            };
            y_rot[j] * sv * (signs_out[j] as f64)
        })
        .collect()
}

pub fn oracle_exlr8_unit128_expert_mlp_f64(
    gate_units: &[(&[u8], u8, OracleTrellisCode, &[f64])],
    up_units: &[(&[u8], u8, OracleTrellisCode, &[f64])],
    down_units: &[(&[u8], u8, OracleTrellisCode)],
    signs_in: &[i8],
    signs_out: &[i8],
    svh_gate: &[f64],
    svh_up: &[f64],
    suh_down: &[f64],
    sv_block_down: &[f64],
    hidden_dim: usize,
    x: &[f64],
) -> Vec<f64> {
    let gate = oracle_exlr8_unit128_out_major_matvec_f64(gate_units, signs_in, svh_gate, hidden_dim, x);
    let up = oracle_exlr8_unit128_out_major_matvec_f64(up_units, signs_in, svh_up, hidden_dim, x);
    let act: Vec<f64> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    oracle_exlr8_unit128_in_major_down_f64(
        down_units,
        suh_down,
        signs_out,
        sv_block_down,
        hidden_dim,
        &act,
    )
}
