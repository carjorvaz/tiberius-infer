pub const TU102_SM_COUNT: usize = 68;
pub const MLA_KEY_BLOCK_TOKENS: usize = 32;
pub const MLA_DOMINANT_ROWS_CAP: usize = 4;
pub const HY4_MAX_SPLIT_KV: usize = 32;
pub const HY4_DECODE_GRAPH_CACHE_CAP: usize = 16;
pub const HY4_DFLY_GRAPH_CACHE_CAP: usize = 16;
pub const HY4_DFLY_TOPN_GRAPH_CACHE_CAP: usize = 32;
pub const HY4_DSA_SPLIT_BUCKETS: &[usize] = &[1, 4, 8, 16, 32];
pub const HY4_SWA_SPLIT_BUCKETS: &[usize] = &[1, 2, 4, 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MlaSplitProfile {
    Uniform,
    SingleRow,
    Adaptive,
    DominantPrefix(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MlaSplitPlan {
    pub profile: MlaSplitProfile,
    pub prefix_rows: usize,
    pub prefix_splits: usize,
    pub suffix_splits: usize,
}

impl MlaSplitPlan {
    #[inline]
    pub fn should_split_prefix_suffix(self, total_m: usize) -> bool {
        matches!(self.profile, MlaSplitProfile::DominantPrefix(_))
            && self.prefix_rows > 0
            && self.prefix_rows < total_m
            && self.prefix_splits > self.suffix_splits
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecodeGraphKey {
    pub m: usize,
    pub sparse: bool,
    pub dsa_profile: MlaSplitProfile,
    pub dsa_prefix_splits: u8,
    pub dsa_suffix_splits: u8,
    pub swa_profile: MlaSplitProfile,
    pub swa_prefix_splits: u8,
    pub swa_suffix_splits: u8,
}

impl DecodeGraphKey {
    #[inline]
    pub fn from_plans(m: usize, sparse: bool, dsa: MlaSplitPlan, swa: MlaSplitPlan) -> Self {
        let (dsa_profile, dsa_pre, dsa_suf) = if dsa.should_split_prefix_suffix(m) {
            (dsa.profile, dsa.prefix_splits, dsa.suffix_splits)
        } else {
            (MlaSplitProfile::Uniform, dsa.suffix_splits, dsa.suffix_splits)
        };
        let (swa_profile, swa_pre, swa_suf) = if swa.should_split_prefix_suffix(m) {
            (swa.profile, swa.prefix_splits, swa.suffix_splits)
        } else {
            (MlaSplitProfile::Uniform, swa.suffix_splits, swa.suffix_splits)
        };
        Self {
            m,
            sparse,
            dsa_profile,
            dsa_prefix_splits: dsa_pre.min(u8::MAX as usize) as u8,
            dsa_suffix_splits: dsa_suf.min(u8::MAX as usize) as u8,
            swa_profile,
            swa_prefix_splits: swa_pre.min(u8::MAX as usize) as u8,
            swa_suffix_splits: swa_suf.min(u8::MAX as usize) as u8,
        }
    }
}

#[inline]
pub fn quantize_hy4_splits(target: usize, cap: usize, is_swa: bool) -> usize {
    let limit = target.min(cap).max(1);
    let buckets = if is_swa {
        HY4_SWA_SPLIT_BUCKETS
    } else {
        HY4_DSA_SPLIT_BUCKETS
    };
    let mut best = 1usize;
    for &b in buckets {
        if b <= limit {
            best = b;
        } else {
            break;
        }
    }
    best
}

#[inline]
pub fn mla_context_blocks(tokens: usize) -> usize {
    tokens.max(1).div_ceil(MLA_KEY_BLOCK_TOKENS)
}

pub fn classify_mla_split_profile(context_lengths: &[usize]) -> MlaSplitProfile {
    if context_lengths.is_empty() {
        return MlaSplitProfile::Uniform;
    }
    if context_lengths.len() == 1 {
        return MlaSplitProfile::SingleRow;
    }

    let mut min_blocks = usize::MAX;
    let mut max_blocks = 0usize;
    for &t in context_lengths {
        let b = mla_context_blocks(t);
        if b < min_blocks {
            min_blocks = b;
        }
        if b > max_blocks {
            max_blocks = b;
        }
    }

    let uniform_factor = if context_lengths.len() < 4 { 8usize } else { 2usize };
    if max_blocks <= min_blocks.saturating_mul(uniform_factor) {
        return MlaSplitProfile::Uniform;
    }

    if context_lengths.len() < 4 {
        return MlaSplitProfile::Adaptive;
    }

    if context_lengths
        .windows(2)
        .any(|w| mla_context_blocks(w[0]) < mla_context_blocks(w[1]))
    {
        return MlaSplitProfile::Adaptive;
    }

    let dominant_rows = context_lengths
        .iter()
        .take_while(|&&t| mla_context_blocks(t).saturating_mul(2) > max_blocks)
        .count();

    if dominant_rows == 0
        || dominant_rows > MLA_DOMINANT_ROWS_CAP
        || dominant_rows >= context_lengths.len()
    {
        MlaSplitProfile::Adaptive
    } else {
        MlaSplitProfile::DominantPrefix(dominant_rows as u8)
    }
}

#[inline]
fn align256(n: usize) -> usize {
    n.saturating_add(255) & !255
}

pub fn hy4_scratch_max_splits(m_slice: usize, nh: usize, scratch_bytes: usize) -> usize {
    if m_slice == 0 || nh == 0 {
        return 1;
    }
    let rows_heads = m_slice.saturating_mul(nh);
    let mut best = 1usize;
    for sp in 2..=HY4_MAX_SPLIT_KV {
        let slots = rows_heads.saturating_mul(sp);
        let acc = align256(slots.saturating_mul(512).saturating_mul(4));
        let ml = align256(slots.saturating_mul(4));
        if acc.saturating_add(ml.saturating_mul(2)) <= scratch_bytes {
            best = sp;
        } else {
            break;
        }
    }
    best
}

pub fn plan_hy4_mla_split_k(
    context_lengths: &[usize],
    nh: usize,
    is_swa: bool,
    scratch_bytes: usize,
) -> MlaSplitPlan {
    let n = context_lengths.len();
    if n == 0 {
        return MlaSplitPlan {
            profile: MlaSplitProfile::Uniform,
            prefix_rows: 0,
            prefix_splits: 1,
            suffix_splits: 1,
        };
    }

    let profile = classify_mla_split_profile(context_lengths);
    let head_tiles = nh.max(16).div_ceil(16);
    let max_all_blocks = context_lengths
        .iter()
        .map(|&t| mla_context_blocks(t))
        .max()
        .unwrap_or(1)
        .max(1);
    let uniform_cap = if is_swa { 4usize } else { 8usize };

    match profile {
        MlaSplitProfile::SingleRow => {
            let cap = hy4_scratch_max_splits(1, nh, scratch_bytes)
                .min(if is_swa { 8usize } else { HY4_MAX_SPLIT_KV })
                .min(max_all_blocks)
                .max(1);
            let sp = quantize_hy4_splits(TU102_SM_COUNT / head_tiles, cap, is_swa);
            MlaSplitPlan {
                profile,
                prefix_rows: 1,
                prefix_splits: sp,
                suffix_splits: sp,
            }
        }
        MlaSplitProfile::Uniform => {
            let cap = hy4_scratch_max_splits(n, nh, scratch_bytes)
                .min(uniform_cap)
                .min(max_all_blocks)
                .max(1);
            let sp = quantize_hy4_splits(
                TU102_SM_COUNT / head_tiles.saturating_mul(n).max(1),
                cap,
                is_swa,
            );
            MlaSplitPlan {
                profile,
                prefix_rows: n,
                prefix_splits: sp,
                suffix_splits: sp,
            }
        }
        MlaSplitProfile::Adaptive => {
            let cap_batch = hy4_scratch_max_splits(n, nh, scratch_bytes)
                .min(uniform_cap)
                .min(max_all_blocks)
                .max(1);
            let sp_batch = quantize_hy4_splits(
                TU102_SM_COUNT / head_tiles.saturating_mul(n).max(1),
                cap_batch,
                is_swa,
            );
            let cap_single = hy4_scratch_max_splits(1, nh, scratch_bytes)
                .min(if is_swa { 8usize } else { HY4_MAX_SPLIT_KV })
                .min(max_all_blocks)
                .max(1);
            let sp_hi = quantize_hy4_splits(TU102_SM_COUNT / head_tiles, cap_single, is_swa)
                .max(sp_batch.min(cap_single));
            MlaSplitPlan {
                profile,
                prefix_rows: n,
                prefix_splits: sp_hi,
                suffix_splits: sp_batch,
            }
        }
        MlaSplitProfile::DominantPrefix(dom) => {
            let k = (dom as usize).clamp(1, n.saturating_sub(1).max(1));
            let suf = n.saturating_sub(k).max(1);
            let max_prefix_blocks = context_lengths[..k]
                .iter()
                .map(|&t| mla_context_blocks(t))
                .max()
                .unwrap_or(1)
                .max(1);
            let max_suffix_blocks = context_lengths[k..]
                .iter()
                .map(|&t| mla_context_blocks(t))
                .max()
                .unwrap_or(1)
                .max(1);

            let cap_prefix = hy4_scratch_max_splits(k, nh, scratch_bytes)
                .min(if is_swa { 8usize } else { HY4_MAX_SPLIT_KV })
                .min(max_prefix_blocks)
                .max(1);
            let prefix_sp = quantize_hy4_splits(
                TU102_SM_COUNT / head_tiles.saturating_mul(k).max(1),
                cap_prefix,
                is_swa,
            );

            let cap_suffix = hy4_scratch_max_splits(suf, nh, scratch_bytes)
                .min(4usize)
                .min(max_suffix_blocks)
                .max(1);
            let suffix_sp = quantize_hy4_splits(
                TU102_SM_COUNT / head_tiles.saturating_mul(suf).max(1),
                cap_suffix,
                is_swa,
            );

            MlaSplitPlan {
                profile,
                prefix_rows: k,
                prefix_splits: prefix_sp,
                suffix_splits: suffix_sp,
            }
        }
    }
}

pub fn hy4_layer_context_lengths(
    positions: &[i32],
    is_swa: bool,
    window: usize,
    sparse_decode: bool,
    index_topk: usize,
    out: &mut [usize],
) -> usize {
    let n = positions.len().min(out.len());
    for i in 0..n {
        let len = (positions[i].max(0) as usize).saturating_add(1);
        out[i] = if is_swa {
            len.min(window.max(1))
        } else if sparse_decode {
            len.min(index_topk.max(1))
        } else {
            len
        };
    }
    n
}
