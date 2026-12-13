pub const TU102_SM_COUNT: usize = 68;
pub const MLA_KEY_BLOCK_TOKENS: u64 = 32;
pub const MLA_DOMINANT_ROWS_CAP: usize = 4;
pub const DSV41_MAX_SPLIT_KV: usize = 16;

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

#[inline]
pub fn mla_context_blocks(tokens: u64) -> u64 {
    tokens.max(1).div_ceil(MLA_KEY_BLOCK_TOKENS)
}

pub fn classify_mla_split_profile(context_lengths: &[u64]) -> MlaSplitProfile {
    if context_lengths.is_empty() {
        return MlaSplitProfile::Uniform;
    }
    if context_lengths.len() == 1 {
        return MlaSplitProfile::SingleRow;
    }

    let mut min_blocks = u64::MAX;
    let mut max_blocks = 0u64;
    for &t in context_lengths {
        let b = mla_context_blocks(t);
        if b < min_blocks {
            min_blocks = b;
        }
        if b > max_blocks {
            max_blocks = b;
        }
    }

    let uniform_factor = if context_lengths.len() < 4 { 8u64 } else { 2u64 };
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

pub fn dsv41_stage_max_splits(
    sub_m: usize,
    nh: usize,
    hd: usize,
    use_r2_tc: bool,
    stage_cap_bytes: usize,
) -> usize {
    let elem_bytes = if use_r2_tc { 2usize } else { 4usize };
    let rows_heads = sub_m.max(1).saturating_mul(nh.max(1));
    let mut best = 1usize;
    for sp in 2..=DSV41_MAX_SPLIT_KV {
        let acc = align256(rows_heads.saturating_mul(sp).saturating_mul(hd).saturating_mul(elem_bytes));
        let ml = align256(rows_heads.saturating_mul(sp).saturating_mul(4));
        if acc.saturating_add(ml.saturating_mul(2)) <= stage_cap_bytes {
            best = sp;
        } else {
            break;
        }
    }
    best
}

pub fn plan_dsv41_split_k(
    context_lengths: &[u64],
    q_tiles: usize,
    use_r2_tc: bool,
    stage_cap_bytes: usize,
    nh: usize,
    hd: usize,
) -> MlaSplitPlan {
    let profile = classify_mla_split_profile(context_lengths);
    let qt = q_tiles.max(1);
    let n = context_lengths.len().max(1);
    let hw_cap = dsv41_stage_max_splits(1, nh, hd, use_r2_tc, stage_cap_bytes).max(1);
    let min_sp = 2usize.min(hw_cap);
    let sm_budget = if use_r2_tc {
        TU102_SM_COUNT
    } else {
        TU102_SM_COUNT * 2
    };

    match profile {
        MlaSplitProfile::SingleRow => {
            let sp = (sm_budget / qt).clamp(min_sp, hw_cap);
            MlaSplitPlan {
                profile,
                prefix_rows: 1,
                prefix_splits: sp,
                suffix_splits: sp,
            }
        }
        MlaSplitProfile::Uniform => {
            let hi = hw_cap.min(8).max(min_sp);
            let sp = (sm_budget / qt.saturating_mul(n).max(1)).clamp(min_sp, hi);
            MlaSplitPlan {
                profile,
                prefix_rows: n,
                prefix_splits: sp,
                suffix_splits: sp,
            }
        }
        MlaSplitProfile::Adaptive => {
            let hi = (sm_budget / qt).clamp(min_sp, hw_cap);
            let lo_cap = hw_cap.min(4).max(min_sp);
            let lo = (sm_budget / qt.saturating_mul(n).max(1)).clamp(min_sp, lo_cap);
            MlaSplitPlan {
                profile,
                prefix_rows: n,
                prefix_splits: hi,
                suffix_splits: lo,
            }
        }
        MlaSplitProfile::DominantPrefix(dom) => {
            let k = (dom as usize).clamp(1, n.saturating_sub(1).max(1));
            let suf = n.saturating_sub(k).max(1);
            let prefix_sp = (sm_budget / qt.saturating_mul(k).max(1)).clamp(min_sp, hw_cap);
            let suf_cap = hw_cap.min(4).max(min_sp);
            let suffix_sp = (sm_budget / qt.saturating_mul(suf).max(1)).clamp(min_sp, suf_cap);
            MlaSplitPlan {
                profile,
                prefix_rows: k,
                prefix_splits: prefix_sp,
                suffix_splits: suffix_sp,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dsv41_run_split_k(
    plan: MlaSplitPlan,
    run_idx: usize,
    run_ctx: u64,
    batch_max_ctx: u64,
    run_m: usize,
    run_k_est: usize,
    q_tiles: usize,
    use_r2_tc: bool,
    stage_cap_bytes: usize,
    nh: usize,
    hd: usize,
) -> usize {
    let stage_cap = dsv41_stage_max_splits(run_m, nh, hd, use_r2_tc, stage_cap_bytes).max(1);
    let min_sp = 2usize.min(stage_cap);
    let tile_k = if use_r2_tc { 16usize } else { 8usize };
    let work_splits = run_k_est.div_ceil(tile_k).max(min_sp);
    let qt = q_tiles.max(1);
    let sm_run_cap = if use_r2_tc {
        if run_m <= 1 {
            stage_cap
        } else {
            let hi = stage_cap.min(8).max(min_sp);
            (TU102_SM_COUNT / qt.saturating_mul(run_m).max(1)).clamp(min_sp, hi)
        }
    } else {
        (TU102_SM_COUNT * 2 / qt.saturating_mul(run_m).max(1)).clamp(min_sp, stage_cap)
    };

    let target_cap = match plan.profile {
        MlaSplitProfile::SingleRow => plan.prefix_splits.min(sm_run_cap),
        MlaSplitProfile::Uniform => {
            if run_m <= 1 {
                sm_run_cap.min(plan.prefix_splits.max(4))
            } else {
                sm_run_cap
            }
        }
        MlaSplitProfile::DominantPrefix(dom) => {
            let k = dom as usize;
            if run_idx < k {
                plan.prefix_splits.max(sm_run_cap).min(stage_cap)
            } else {
                plan.suffix_splits.min(sm_run_cap)
            }
        }
        MlaSplitProfile::Adaptive => {
            let max_b = mla_context_blocks(batch_max_ctx);
            let cur_b = mla_context_blocks(run_ctx);
            if cur_b.saturating_mul(2) > max_b {
                plan.prefix_splits.min(sm_run_cap)
            } else {
                plan.suffix_splits.min(sm_run_cap)
            }
        }
    };

    let upper = target_cap.min(stage_cap).max(min_sp);
    work_splits.clamp(min_sp, upper)
}
