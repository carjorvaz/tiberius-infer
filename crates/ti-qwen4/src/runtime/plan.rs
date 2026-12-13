use crate::runtime::{DECODE_BATCH_MAX, QSA_TOPK_MAX_CELLS};

pub const QSA_DOMINANT_MIN_CELLS: usize = 256;
pub const QSA_DOMINANT_RATIO_NUM: usize = 4;
pub const MOE_GROUPED_TILE_M: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaSplitProfile {
    SingleRow {
        n_splits: usize,
    },
    Uniform {
        n_splits: usize,
    },
    DominantPrefix {
        dominant_rows: usize,
        dom_splits: usize,
        rest_splits: usize,
    },
}

#[inline]
pub const fn qsa_effective_cells(pos: usize) -> usize {
    let n_kv = pos.saturating_add(1);
    if n_kv > QSA_TOPK_MAX_CELLS {
        QSA_TOPK_MAX_CELLS
    } else {
        n_kv
    }
}

#[inline]
pub const fn qsa_single_row_splits(eff_cells: usize, max_splits: usize) -> usize {
    let cap = if max_splits == 0 { 1 } else { max_splits };
    if eff_cells >= 1024 {
        cap
    } else if eff_cells >= 256 {
        if cap < 16 {
            cap
        } else {
            16
        }
    } else if eff_cells >= 64 {
        if cap < 4 {
            cap
        } else {
            4
        }
    } else {
        1
    }
}

pub fn plan_qsa_split_profile(eff_cells: &[usize], max_splits: usize) -> QsaSplitProfile {
    let cap = max_splits.max(1);
    let m = eff_cells.len();
    if m == 0 {
        return QsaSplitProfile::Uniform { n_splits: 1 };
    }
    if m == 1 {
        return QsaSplitProfile::SingleRow {
            n_splits: qsa_single_row_splits(eff_cells[0], cap),
        };
    }
    if m > cap {
        return QsaSplitProfile::Uniform { n_splits: 1 };
    }
    let uniform_splits = (cap / m).max(1);
    let mut max_c = 0usize;
    let mut min_c = usize::MAX;
    for &c in eff_cells {
        if c > max_c {
            max_c = c;
        }
        if c < min_c {
            min_c = c;
        }
    }
    if max_c >= QSA_DOMINANT_MIN_CELLS
        && max_c >= min_c.max(1).saturating_mul(QSA_DOMINANT_RATIO_NUM)
    {
        let dom_thresh = (max_c / 2).max(QSA_DOMINANT_MIN_CELLS);
        let mut dom_cnt = 0usize;
        let mut rest_max_c = 0usize;
        for &c in eff_cells {
            if c >= dom_thresh {
                dom_cnt += 1;
            } else if c > rest_max_c {
                rest_max_c = c;
            }
        }
        if dom_cnt >= 1 && dom_cnt < m {
            let rest_cnt = m - dom_cnt;
            let rest_splits = if rest_max_c >= QSA_DOMINANT_MIN_CELLS
                && cap
                    >= dom_cnt
                        .saturating_mul(uniform_splits + 1)
                        .saturating_add(rest_cnt.saturating_mul(2))
            {
                2
            } else {
                1
            };
            let dom_budget = cap.saturating_sub(rest_cnt.saturating_mul(rest_splits));
            let dom_splits = dom_budget / dom_cnt;
            if dom_splits > uniform_splits {
                return QsaSplitProfile::DominantPrefix {
                    dominant_rows: dom_cnt,
                    dom_splits,
                    rest_splits,
                };
            }
        }
    }
    QsaSplitProfile::Uniform {
        n_splits: uniform_splits,
    }
}

pub fn assign_qsa_row_splits(
    eff_cells: &[usize],
    max_splits: usize,
) -> (
    QsaSplitProfile,
    [usize; DECODE_BATCH_MAX],
    [usize; DECODE_BATCH_MAX],
    usize,
) {
    let m = eff_cells.len().min(DECODE_BATCH_MAX);
    let slice = &eff_cells[..m];
    let profile = plan_qsa_split_profile(slice, max_splits);
    let mut splits = [0usize; DECODE_BATCH_MAX];
    let mut offsets = [0usize; DECODE_BATCH_MAX];
    let mut total = 0usize;
    match profile {
        QsaSplitProfile::SingleRow { n_splits } => {
            if m > 0 {
                splits[0] = n_splits;
                offsets[0] = 0;
                total = n_splits;
            }
        }
        QsaSplitProfile::Uniform { n_splits } => {
            for t in 0..m {
                splits[t] = n_splits;
                offsets[t] = total;
                total = total.saturating_add(n_splits);
            }
        }
        QsaSplitProfile::DominantPrefix {
            dom_splits,
            rest_splits,
            ..
        } => {
            let mut max_c = 0usize;
            for &c in slice {
                if c > max_c {
                    max_c = c;
                }
            }
            let dom_thresh = (max_c / 2).max(QSA_DOMINANT_MIN_CELLS);
            for t in 0..m {
                let sp = if slice[t] >= dom_thresh {
                    dom_splits
                } else {
                    rest_splits
                };
                splits[t] = sp;
                offsets[t] = total;
                total = total.saturating_add(sp);
            }
        }
    }
    (profile, splits, offsets, total)
}

#[inline]
pub const fn moe_grouped_chunk_grid_bound(
    routed_rows: usize,
    n_experts: usize,
    tile_m: usize,
) -> usize {
    if routed_rows == 0 || n_experts == 0 || tile_m == 0 {
        return 0;
    }
    let extra = routed_rows.saturating_sub(n_experts) / tile_m;
    let bound = n_experts.saturating_add(extra);
    if routed_rows < bound {
        routed_rows
    } else {
        bound
    }
}
