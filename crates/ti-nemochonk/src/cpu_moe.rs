use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use core::sync::atomic::{AtomicU64, Ordering};
use std::path::Path;

use ti_cpu::worker_pool::{PinnedWorkerPool, WorkerPoolRef};
use ti_moe::profile::{load_profile_counts_any, rank_layer_experts, save_expert_profile};

use crate::config::{
    NemoChonkConfig, RouterBiasSpace, NEMOCHONK_RELU2_TANH_CLAMP, NEMOCHONK_ROUTER_NORM_EPS,
};
use crate::quants::{
    axpy_f32, matmul_mxfp4_r4_f32_exact, matmul_mxfp4_r4_q8_1, matmul_mxfp4_raw_f32_exact,
    matmul_mxfp4_raw_q8_1, quantize_dequant_q8_1_inplace, quantize_row_q8_1,
    relu2_tanh_clamp_inplace, sigmoid_f32, BlockMxfp4R4, BlockQ8_1, BLOCK_MXFP4_BYTES, QK_MXFP4,
    R4_GROUP_ROWS,
};
use crate::repack_r4::{
    ColdDaxExpertView, ColMajorMxfp4WDown, Mxfp4R4Matrix, NemochonkArenaExpertView,
    NemochonkCpuArena, OptaneDaxDirectStore, SparseWDownStats,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuMoePrecision {
    FastQ8_1,
    FastQ8_1Mid,
    ExactF32,
}

impl CpuMoePrecision {
    #[inline]
    pub const fn uses_q8_1_input(self) -> bool {
        matches!(self, Self::FastQ8_1 | Self::FastQ8_1Mid)
    }

    #[inline]
    pub const fn quantizes_mid_q8_1(self) -> bool {
        matches!(self, Self::FastQ8_1Mid)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuMoeDispatchStats {
    pub experts_evaluated: usize,
    pub tokens_evaluated: usize,
    pub wdown_stats: SparseWDownStats,
    pub wup_bytes_read: usize,
    pub zone_a_experts: usize,
    pub zone_a_bytes_read: usize,
    pub optane_hits: usize,
    pub optane_bytes_read: usize,
}

impl CpuMoeDispatchStats {
    #[inline]
    pub const fn total_weight_bytes_read(&self) -> usize {
        self.zone_a_bytes_read.saturating_add(self.optane_bytes_read)
    }

    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.experts_evaluated += other.experts_evaluated;
        self.tokens_evaluated += other.tokens_evaluated;
        self.wdown_stats.total_cols += other.wdown_stats.total_cols;
        self.wdown_stats.active_cols += other.wdown_stats.active_cols;
        self.wdown_stats.skipped_cols += other.wdown_stats.skipped_cols;
        self.wdown_stats.bytes_read += other.wdown_stats.bytes_read;
        self.wdown_stats.dense_bytes += other.wdown_stats.dense_bytes;
        self.wup_bytes_read += other.wup_bytes_read;
        self.zone_a_experts += other.zone_a_experts;
        self.zone_a_bytes_read += other.zone_a_bytes_read;
        self.optane_hits += other.optane_hits;
        self.optane_bytes_read += other.optane_bytes_read;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TierMeta {
    wup_bytes: usize,
    raw_wdown_bytes: usize,
    is_optane: bool,
}

enum TieredExpertView<'a> {
    ZoneA(NemochonkArenaExpertView<'a>),
    OptaneDax(ColdDaxExpertView<'a>),
}

fn lookup_tiered_expert<'a>(
    arena: Option<&'a NemochonkCpuArena>,
    dax: Option<&'a OptaneDaxDirectStore>,
    layer: usize,
    eid: usize,
) -> Result<TieredExpertView<'a>, String> {
    if let Some(view) = arena.and_then(|a| a.get_expert(layer, eid)) {
        return Ok(TieredExpertView::ZoneA(view));
    }
    if let Some(store) = dax {
        if let Some(cold) = store.get_expert_checked(layer, eid)? {
            return Ok(TieredExpertView::OptaneDax(cold));
        }
    }
    Err(format!(
        "missing expert (layer={layer}, eid={eid}) in NemochonkCpuArena and OptaneDaxDirectStore"
    ))
}

pub fn route_nemochonk_topk(
    logits: &[f32],
    bias: &[f32],
    bias_space: RouterBiasSpace,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    out: &mut [(usize, f32)],
) -> Result<(), String> {
    let n = logits.len();
    if n == 0 || top_k == 0 || top_k > n {
        return Err(format!(
            "invalid NemoChonk router dims: n_expert={n} top_k={top_k}"
        ));
    }
    if bias.len() != n {
        return Err(format!(
            "NemoChonk router bias len {} != n_expert {n}",
            bias.len()
        ));
    }
    if out.len() != top_k {
        return Err(format!(
            "NemoChonk router out len {} != top_k {top_k}",
            out.len()
        ));
    }
    if !routed_scaling_factor.is_finite() {
        return Err(format!(
            "NemoChonk router non-finite routed_scaling_factor {routed_scaling_factor}"
        ));
    }

    const STACK_TOPK_MAX: usize = 32;
    let mut stack_best = [(0usize, f64::NEG_INFINITY, 0.0f64); STACK_TOPK_MAX];
    let mut heap_best: Vec<(usize, f64, f64)>;
    let best: &mut [(usize, f64, f64)] = if top_k <= STACK_TOPK_MAX {
        &mut stack_best[..top_k]
    } else {
        heap_best = vec![(0usize, f64::NEG_INFINITY, 0.0f64); top_k];
        &mut heap_best[..top_k]
    };

    let mut filled = 0usize;
    for e in 0..n {
        let logit = logits[e];
        let prob = sigmoid_f32(logit) as f64;
        let sel = match bias_space {
            RouterBiasSpace::Score => prob + (bias[e] as f64),
            RouterBiasSpace::Logit => (logit as f64) + (bias[e] as f64),
        };
        let is_better = |a_sel: f64, a_id: usize, b_sel: f64, b_id: usize| -> bool {
            match a_sel.total_cmp(&b_sel) {
                core::cmp::Ordering::Greater => true,
                core::cmp::Ordering::Less => false,
                core::cmp::Ordering::Equal => a_id < b_id,
            }
        };

        if filled < top_k {
            let mut pos = filled;
            while pos > 0 && is_better(sel, e, best[pos - 1].1, best[pos - 1].0) {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (e, sel, prob);
            filled += 1;
        } else if is_better(sel, e, best[top_k - 1].1, best[top_k - 1].0) {
            let mut pos = top_k - 1;
            while pos > 0 && is_better(sel, e, best[pos - 1].1, best[pos - 1].0) {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (e, sel, prob);
        }
    }

    let scale = if norm_topk_prob {
        let mut sum_w = 0.0f64;
        for item in best.iter() {
            sum_w += item.2;
        }
        let denom = sum_w.max(NEMOCHONK_ROUTER_NORM_EPS as f64);
        (routed_scaling_factor as f64) / denom
    } else {
        routed_scaling_factor as f64
    };

    for j in 0..top_k {
        out[j] = (best[j].0, (best[j].2 * scale) as f32);
    }
    Ok(())
}

pub fn route_nemochonk_topk_vec(
    logits: &[f32],
    bias: &[f32],
    bias_space: RouterBiasSpace,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<Vec<(usize, f32)>, String> {
    let mut out = vec![(0usize, 0.0f32); top_k];
    route_nemochonk_topk(
        logits,
        bias,
        bias_space,
        top_k,
        norm_topk_prob,
        routed_scaling_factor,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_routed_expert_m1(
    expert: NemochonkArenaExpertView<'_>,
    z: &[f32],
    z_q8: &[BlockQ8_1],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_buf: &mut [f32],
    out_buf: &mut [f32],
) -> Result<SparseWDownStats, String> {
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    if z.len() != dl || inter_buf.len() != fe || out_buf.len() != dl {
        return Err(format!(
            "eval_routed_expert_m1 dim mismatch: z={} (exp {dl}) inter={} (exp {fe}) out={} (exp {dl})",
            z.len(),
            inter_buf.len(),
            out_buf.len()
        ));
    }
    let nb = dl / QK_MXFP4;
    if precision.uses_q8_1_input() {
        matmul_mxfp4_r4_q8_1(expert.w_up_r4, fe, nb, 0, fe, z_q8, 1, inter_buf, fe)?;
    } else {
        matmul_mxfp4_r4_f32_exact(expert.w_up_r4, fe, nb, 0, fe, z, inter_buf)?;
    }
    let _active = relu2_tanh_clamp_inplace(inter_buf, relu2_clamp);
    if precision.quantizes_mid_q8_1() {
        let _active_q8 = quantize_dequant_q8_1_inplace(inter_buf)?;
    }
    expert.w_down_col.sparse_matvec_into(inter_buf, out_buf)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_owned_expert_m1(
    w_up: &Mxfp4R4Matrix,
    w_down: &ColMajorMxfp4WDown,
    z: &[f32],
    z_q8: &mut [BlockQ8_1],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_buf: &mut [f32],
    out_buf: &mut [f32],
) -> Result<SparseWDownStats, String> {
    if w_up.cols != w_down.out_dim || w_up.rows != w_down.inter_dim {
        return Err(format!(
            "eval_owned_expert_m1 matrix shape mismatch: up={}x{} down={}x{}",
            w_up.rows, w_up.cols, w_down.out_dim, w_down.inter_dim
        ));
    }
    if precision.uses_q8_1_input() {
        quantize_row_q8_1(z, z_q8)?;
    }
    let view = NemochonkArenaExpertView {
        latent_dim: w_up.cols,
        inter_dim: w_up.rows,
        w_up_r4: &w_up.blocks,
        w_down_col: w_down.as_view(),
    };
    eval_routed_expert_m1(view, z, z_q8, precision, relu2_clamp, inter_buf, out_buf)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_routed_expert_batch(
    expert: NemochonkArenaExpertView<'_>,
    z_rows: &[f32],
    z_q8_rows: &[BlockQ8_1],
    m: usize,
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_rows: &mut [f32],
    out_rows: &mut [f32],
) -> Result<SparseWDownStats, String> {
    if m == 0 {
        return Ok(SparseWDownStats::default());
    }
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    let nb = dl / QK_MXFP4;
    if (!precision.uses_q8_1_input() && z_rows.len() < m * dl)
        || (precision.uses_q8_1_input() && z_q8_rows.len() < m * nb)
        || inter_rows.len() < m * fe
        || out_rows.len() < m * dl
    {
        return Err("eval_routed_expert_batch buffer too small".to_string());
    }
    if precision.uses_q8_1_input() {
        matmul_mxfp4_r4_q8_1(
            expert.w_up_r4,
            fe,
            nb,
            0,
            fe,
            z_q8_rows,
            m,
            inter_rows,
            fe,
        )?;
    } else {
        for t in 0..m {
            matmul_mxfp4_r4_f32_exact(
                expert.w_up_r4,
                fe,
                nb,
                0,
                fe,
                &z_rows[t * dl..(t + 1) * dl],
                &mut inter_rows[t * fe..(t + 1) * fe],
            )?;
        }
    }
    let _active = relu2_tanh_clamp_inplace(&mut inter_rows[..m * fe], relu2_clamp);
    if precision.quantizes_mid_q8_1() {
        let _active_q8 = quantize_dequant_q8_1_inplace(&mut inter_rows[..m * fe])?;
    }
    expert.w_down_col.sparse_matmul_into_batch(
        &inter_rows[..m * fe],
        m,
        &mut out_rows[..m * dl],
        dl,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_cold_dax_expert_m1(
    expert: ColdDaxExpertView<'_>,
    z: &[f32],
    z_q8: &[BlockQ8_1],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_buf: &mut [f32],
    out_buf: &mut [f32],
) -> Result<(SparseWDownStats, usize), String> {
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    if z.len() != dl || inter_buf.len() != fe || out_buf.len() != dl {
        return Err(format!(
            "eval_cold_dax_expert_m1 dim mismatch: z={} (exp {dl}) inter={} (exp {fe}) out={} (exp {dl})",
            z.len(),
            inter_buf.len(),
            out_buf.len()
        ));
    }
    let nb = dl / QK_MXFP4;
    if precision.uses_q8_1_input() {
        matmul_mxfp4_raw_q8_1(expert.raw_w_up, fe, nb, 0, fe, z_q8, 1, inter_buf, fe)?;
    } else {
        matmul_mxfp4_raw_f32_exact(expert.raw_w_up, fe, nb, 0, fe, z, inter_buf)?;
    }
    let _active = relu2_tanh_clamp_inplace(inter_buf, relu2_clamp);
    if precision.quantizes_mid_q8_1() {
        let _active_q8 = quantize_dequant_q8_1_inplace(inter_buf)?;
    }
    expert.sparse_wdown_matvec_into(inter_buf, out_buf)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_cold_dax_expert_batch(
    expert: ColdDaxExpertView<'_>,
    z_rows: &[f32],
    z_q8_rows: &[BlockQ8_1],
    m: usize,
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_rows: &mut [f32],
    out_rows: &mut [f32],
) -> Result<(SparseWDownStats, usize), String> {
    if m == 0 {
        return Ok((SparseWDownStats::default(), 0));
    }
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    let nb = dl / QK_MXFP4;
    if (!precision.uses_q8_1_input() && z_rows.len() < m * dl)
        || (precision.uses_q8_1_input() && z_q8_rows.len() < m * nb)
        || inter_rows.len() < m * fe
        || out_rows.len() < m * dl
    {
        return Err("eval_cold_dax_expert_batch buffer too small".to_string());
    }
    if precision.uses_q8_1_input() {
        matmul_mxfp4_raw_q8_1(
            expert.raw_w_up,
            fe,
            nb,
            0,
            fe,
            z_q8_rows,
            m,
            inter_rows,
            fe,
        )?;
    } else {
        for t in 0..m {
            matmul_mxfp4_raw_f32_exact(
                expert.raw_w_up,
                fe,
                nb,
                0,
                fe,
                &z_rows[t * dl..(t + 1) * dl],
                &mut inter_rows[t * fe..(t + 1) * fe],
            )?;
        }
    }
    let _active = relu2_tanh_clamp_inplace(&mut inter_rows[..m * fe], relu2_clamp);
    if precision.quantizes_mid_q8_1() {
        let _active_q8 = quantize_dequant_q8_1_inplace(&mut inter_rows[..m * fe])?;
    }
    expert.sparse_wdown_matmul_into_batch(&inter_rows[..m * fe], m, &mut out_rows[..m * dl], dl)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RowTileTask {
    slot: usize,
    row_start: usize,
    row_end: usize,
    is_first_tile: bool,
    is_full_slice: bool,
}

fn push_aligned_row_tiles(
    dst: &mut Vec<RowTileTask>,
    slot: usize,
    total_rows: usize,
    n_tiles: usize,
    align: usize,
) {
    if total_rows == 0 {
        return;
    }
    let max_chunks = total_rows.div_ceil(align).max(1);
    let chunks = n_tiles.clamp(1, max_chunks);
    if chunks <= 1 {
        dst.push(RowTileTask {
            slot,
            row_start: 0,
            row_end: total_rows,
            is_first_tile: true,
            is_full_slice: true,
        });
        return;
    }
    let step = total_rows.div_ceil(chunks).div_ceil(align) * align;
    let mut r0 = 0usize;
    let mut first = true;
    while r0 < total_rows {
        let r1 = (r0 + step).min(total_rows);
        dst.push(RowTileTask {
            slot,
            row_start: r0,
            row_end: r1,
            is_first_tile: first,
            is_full_slice: r0 == 0 && r1 == total_rows,
        });
        first = false;
        r0 = r1;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_expert_up_rows_into(
    view: &TieredExpertView<'_>,
    z_rows: &[f32],
    z_q8_rows: &[BlockQ8_1],
    m: usize,
    row_start: usize,
    row_end: usize,
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    inter_dst: &mut [f32],
) -> Result<(usize, bool), String> {
    let r_len = row_end - row_start;
    match view {
        TieredExpertView::ZoneA(v) => {
            let dl = v.latent_dim;
            let nb = dl / QK_MXFP4;
            let blk_start = (row_start / R4_GROUP_ROWS) * nb;
            let blk_end = row_end.div_ceil(R4_GROUP_ROWS) * nb;
            let sub_blocks = &v.w_up_r4[blk_start..blk_end];
            if precision.uses_q8_1_input() {
                matmul_mxfp4_r4_q8_1(sub_blocks, r_len, nb, 0, r_len, z_q8_rows, m, inter_dst, r_len)?;
            } else {
                for t in 0..m {
                    matmul_mxfp4_r4_f32_exact(
                        sub_blocks,
                        r_len,
                        nb,
                        0,
                        r_len,
                        &z_rows[t * dl..(t + 1) * dl],
                        &mut inter_dst[t * r_len..(t + 1) * r_len],
                    )?;
                }
            }
            let _active = relu2_tanh_clamp_inplace(&mut inter_dst[..m * r_len], relu2_clamp);
            if precision.quantizes_mid_q8_1() {
                let _active_q8 = quantize_dequant_q8_1_inplace(&mut inter_dst[..m * r_len])?;
            }
            Ok((v.w_up_r4.len() * core::mem::size_of::<BlockMxfp4R4>(), false))
        }
        TieredExpertView::OptaneDax(cold) => {
            let dl = cold.latent_dim;
            let nb = dl / QK_MXFP4;
            let row_bytes = nb * BLOCK_MXFP4_BYTES;
            let sub_raw = &cold.raw_w_up[row_start * row_bytes..row_end * row_bytes];
            if precision.uses_q8_1_input() {
                matmul_mxfp4_raw_q8_1(sub_raw, r_len, nb, 0, r_len, z_q8_rows, m, inter_dst, r_len)?;
            } else {
                for t in 0..m {
                    matmul_mxfp4_raw_f32_exact(
                        sub_raw,
                        r_len,
                        nb,
                        0,
                        r_len,
                        &z_rows[t * dl..(t + 1) * dl],
                        &mut inter_dst[t * r_len..(t + 1) * r_len],
                    )?;
                }
            }
            let _active = relu2_tanh_clamp_inplace(&mut inter_dst[..m * r_len], relu2_clamp);
            if precision.quantizes_mid_q8_1() {
                let _active_q8 = quantize_dequant_q8_1_inplace(&mut inter_dst[..m * r_len])?;
            }
            Ok((cold.raw_w_up.len(), true))
        }
    }
}

#[derive(Clone, Debug)]
pub struct CpuMoeScratch {
    pub latent_dim: usize,
    pub inter_dim: usize,
    pub max_slots: usize,
    pub q8_z: Vec<BlockQ8_1>,
    pub slot_inter: Vec<f32>,
    pub slot_out: Vec<f32>,
    pub slot_stats: Vec<SparseWDownStats>,
    pub slot_errs: Vec<Option<String>>,
    slot_tier: Vec<TierMeta>,
    slot_is_optane: Vec<bool>,
    up_tasks: Vec<RowTileTask>,
    down_tasks: Vec<RowTileTask>,
    task_errs: Vec<Option<String>>,
    down_tile_stats: Vec<SparseWDownStats>,
    down_tile_raw_bytes: Vec<usize>,
}

impl CpuMoeScratch {
    pub fn new(latent_dim: usize, inter_dim: usize, max_slots: usize) -> Result<Self, String> {
        if latent_dim == 0 || latent_dim % QK_MXFP4 != 0 || inter_dim == 0 || max_slots == 0 {
            return Err(format!(
                "invalid CpuMoeScratch dims: dl={latent_dim} fe={inter_dim} slots={max_slots}"
            ));
        }
        let nb = latent_dim / QK_MXFP4;
        let init_tasks = max_slots.saturating_mul(6).max(16);
        Ok(Self {
            latent_dim,
            inter_dim,
            max_slots,
            q8_z: vec![BlockQ8_1::default(); nb],
            slot_inter: vec![0.0f32; max_slots * inter_dim],
            slot_out: vec![0.0f32; max_slots * latent_dim],
            slot_stats: vec![SparseWDownStats::default(); max_slots],
            slot_errs: vec![None; max_slots],
            slot_tier: vec![TierMeta::default(); max_slots],
            slot_is_optane: vec![false; max_slots],
            up_tasks: Vec::with_capacity(init_tasks),
            down_tasks: Vec::with_capacity(init_tasks),
            task_errs: vec![None; init_tasks],
            down_tile_stats: vec![SparseWDownStats::default(); init_tasks],
            down_tile_raw_bytes: vec![0usize; init_tasks],
        })
    }

    pub fn ensure_slots(&mut self, slots: usize) {
        if slots > self.max_slots {
            self.max_slots = slots;
            self.slot_inter.resize(slots * self.inter_dim, 0.0);
            self.slot_out.resize(slots * self.latent_dim, 0.0);
            self.slot_stats.resize(slots, SparseWDownStats::default());
            self.slot_errs.resize(slots, None);
            self.slot_tier.resize(slots, TierMeta::default());
            self.slot_is_optane.resize(slots, false);
        }
    }

    fn ensure_task_cap(&mut self, n_tasks: usize) {
        if n_tasks > self.task_errs.len() {
            self.task_errs.resize(n_tasks, None);
        }
        if n_tasks > self.down_tile_stats.len() {
            self.down_tile_stats.resize(n_tasks, SparseWDownStats::default());
            self.down_tile_raw_bytes.resize(n_tasks, 0);
        }
    }

    pub fn last_m1_schedule_slots(&self) -> Vec<(usize, usize, usize)> {
        self.up_tasks
            .iter()
            .map(|t| (t.slot, t.row_start, t.row_end))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchExpertRoute {
    pub token_idx: usize,
    pub slot_idx: usize,
    pub expert_id: usize,
    pub weight: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExpertGroupSpan {
    expert_id: usize,
    start: usize,
    len: usize,
    is_optane: bool,
}

#[derive(Clone, Debug)]
pub struct CpuMoeBatchScratch {
    pub latent_dim: usize,
    pub inter_dim: usize,
    pub max_tokens: usize,
    pub max_routes: usize,
    all_q8: Vec<BlockQ8_1>,
    q_errs: Vec<Option<String>>,
    sorted_routes: Vec<BatchExpertRoute>,
    groups: Vec<ExpertGroupSpan>,
    group_z: Vec<f32>,
    group_q8: Vec<BlockQ8_1>,
    group_inter: Vec<f32>,
    group_out: Vec<f32>,
    group_stats: Vec<SparseWDownStats>,
    group_tier: Vec<TierMeta>,
    group_errs: Vec<Option<String>>,
    scatter_order: Vec<(usize, usize, f32)>,
    tok_offsets: Vec<usize>,
    tok_cursors: Vec<usize>,
    last_unique_experts: usize,
    up_tasks: Vec<RowTileTask>,
    down_tasks: Vec<RowTileTask>,
    task_errs: Vec<Option<String>>,
    down_tile_stats: Vec<SparseWDownStats>,
    down_tile_raw_bytes: Vec<usize>,
    tile_scratch: Vec<f32>,
}

impl CpuMoeBatchScratch {
    pub fn new(
        latent_dim: usize,
        inter_dim: usize,
        max_tokens: usize,
        max_routes: usize,
    ) -> Result<Self, String> {
        if latent_dim == 0
            || latent_dim % QK_MXFP4 != 0
            || inter_dim == 0
            || max_tokens == 0
            || max_routes == 0
        {
            return Err(format!(
                "invalid CpuMoeBatchScratch dims: dl={latent_dim} fe={inter_dim} tokens={max_tokens} routes={max_routes}"
            ));
        }
        let nb = latent_dim / QK_MXFP4;
        let q8_toks = max_tokens
            .checked_mul(nb)
            .ok_or_else(|| "CpuMoeBatchScratch all_q8 overflow".to_string())?;
        let z_len = max_routes
            .checked_mul(latent_dim)
            .ok_or_else(|| "CpuMoeBatchScratch group_z overflow".to_string())?;
        let q8_routes = max_routes
            .checked_mul(nb)
            .ok_or_else(|| "CpuMoeBatchScratch group_q8 overflow".to_string())?;
        let inter_len = max_routes
            .checked_mul(inter_dim)
            .ok_or_else(|| "CpuMoeBatchScratch group_inter overflow".to_string())?;
        let init_tasks = max_routes.saturating_mul(4).max(32);
        Ok(Self {
            latent_dim,
            inter_dim,
            max_tokens,
            max_routes,
            all_q8: vec![BlockQ8_1::default(); q8_toks],
            q_errs: vec![None; max_tokens],
            sorted_routes: Vec::with_capacity(max_routes),
            groups: Vec::with_capacity(max_routes),
            group_z: vec![0.0f32; z_len],
            group_q8: vec![BlockQ8_1::default(); q8_routes],
            group_inter: vec![0.0f32; inter_len],
            group_out: vec![0.0f32; z_len],
            group_stats: vec![SparseWDownStats::default(); max_routes],
            group_tier: vec![TierMeta::default(); max_routes],
            group_errs: vec![None; max_routes],
            scatter_order: vec![(0, 0, 0.0); max_routes],
            tok_offsets: vec![0usize; max_tokens + 1],
            tok_cursors: vec![0usize; max_tokens],
            last_unique_experts: 0,
            up_tasks: Vec::with_capacity(init_tasks),
            down_tasks: Vec::with_capacity(init_tasks),
            task_errs: vec![None; init_tasks],
            down_tile_stats: vec![SparseWDownStats::default(); init_tasks],
            down_tile_raw_bytes: vec![0usize; init_tasks],
            tile_scratch: Vec::new(),
        })
    }

    pub fn ensure_capacity(&mut self, tokens: usize, routes: usize) {
        let nb = self.latent_dim / QK_MXFP4;
        if tokens > self.max_tokens {
            self.max_tokens = tokens;
            self.all_q8.resize(tokens * nb, BlockQ8_1::default());
            self.q_errs.resize(tokens, None);
            self.tok_offsets.resize(tokens + 1, 0);
            self.tok_cursors.resize(tokens, 0);
        }
        if routes > self.max_routes {
            self.max_routes = routes;
            if self.sorted_routes.capacity() < routes {
                let cur_len = self.sorted_routes.len();
                self.sorted_routes.reserve(routes.saturating_sub(cur_len));
            }
            if self.groups.capacity() < routes {
                let cur_len = self.groups.len();
                self.groups.reserve(routes.saturating_sub(cur_len));
            }
            self.scatter_order.resize(routes, (0, 0, 0.0));
            self.group_z.resize(routes * self.latent_dim, 0.0);
            self.group_q8.resize(routes * nb, BlockQ8_1::default());
            self.group_inter.resize(routes * self.inter_dim, 0.0);
            self.group_out.resize(routes * self.latent_dim, 0.0);
            self.group_stats.resize(routes, SparseWDownStats::default());
            self.group_tier.resize(routes, TierMeta::default());
            self.group_errs.resize(routes, None);
        }
    }

    fn ensure_task_cap(&mut self, n_tasks: usize) {
        if n_tasks > self.task_errs.len() {
            self.task_errs.resize(n_tasks, None);
        }
        if n_tasks > self.down_tile_stats.len() {
            self.down_tile_stats.resize(n_tasks, SparseWDownStats::default());
            self.down_tile_raw_bytes.resize(n_tasks, 0);
        }
    }

    fn ensure_tile_scratch(&mut self, elems: usize) {
        if elems > self.tile_scratch.len() {
            self.tile_scratch.resize(elems, 0.0);
        }
    }

    #[inline]
    pub fn last_unique_experts(&self) -> usize {
        self.last_unique_experts
    }

    pub fn last_group_schedule_eids(&self) -> Vec<(usize, bool)> {
        self.groups
            .iter()
            .map(|g| (g.expert_id, g.is_optane))
            .collect()
    }
}

struct SyncMutPtr<T>(*mut T);

// SAFETY: Parallel workers access strictly disjoint element ranges indexed by unique job IDs under parallel_for.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

#[derive(Clone, Copy)]
enum ParExec<'a> {
    Serial,
    Pool(&'a PinnedWorkerPool),
    BgPool(&'a WorkerPoolRef),
}

impl<'a> ParExec<'a> {
    #[inline]
    fn from_opt(pool: Option<&'a PinnedWorkerPool>) -> Self {
        match pool {
            Some(p) if p.n_threads() > 1 => Self::Pool(p),
            _ => Self::Serial,
        }
    }

    #[inline]
    fn n_threads(&self) -> usize {
        match self {
            Self::Serial => 1,
            Self::Pool(p) => p.n_threads(),
            Self::BgPool(p) => p.n_threads(),
        }
    }

    fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        match self {
            Self::Serial => {
                for i in 0..items {
                    func(ctx, i);
                }
            }
            Self::Pool(p) => p.parallel_for(items, ctx, func),
            Self::BgPool(p) => p.parallel_for_workers(items, ctx, func),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_m1_exec(
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    layer: usize,
    z: &[f32],
    experts: &[(usize, f32)],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    y_lat_out: &mut [f32],
    accumulate: bool,
    scratch: &mut CpuMoeScratch,
    exec: ParExec<'_>,
) -> Result<CpuMoeDispatchStats, String> {
    let dl = scratch.latent_dim;
    let fe = scratch.inter_dim;
    if z.len() != dl || y_lat_out.len() != dl {
        return Err(format!(
            "dispatch_m1 dim mismatch: z={} out={} expected {dl}",
            z.len(),
            y_lat_out.len()
        ));
    }
    if !accumulate {
        y_lat_out.fill(0.0);
    }
    if experts.is_empty() {
        return Ok(CpuMoeDispatchStats::default());
    }

    let k = experts.len();
    scratch.ensure_slots(k);
    scratch.up_tasks.clear();
    scratch.down_tasks.clear();
    if precision.uses_q8_1_input() {
        quantize_row_q8_1(z, &mut scratch.q8_z)?;
    }

    let n_threads = exec.n_threads();
    let has_dax = dax.is_some();
    let mut n_optane = 0usize;
    if has_dax {
        for (slot, &(eid, _)) in experts.iter().enumerate() {
            let is_opt = !arena.is_some_and(|a| a.contains_expert(layer, eid));
            scratch.slot_is_optane[slot] = is_opt;
            if is_opt {
                n_optane += 1;
            }
        }
    }
    let use_row_tiled = has_dax && n_threads > 1 && (n_optane > 0 || k < n_threads);

    if use_row_tiled {
        let n_za = k.saturating_sub(n_optane);
        let opt_up_tiles = if n_optane <= 2 { 6usize } else { 4usize };
        let opt_dn_tiles = if n_optane <= 2 { 6usize } else { 4usize };
        let target_tasks = n_threads.saturating_mul(2);
        let opt_up_est = n_optane.saturating_mul(opt_up_tiles);
        let za_up_tiles = if n_za > 0 && opt_up_est + n_za < target_tasks {
            target_tasks
                .saturating_sub(opt_up_est)
                .div_ceil(n_za)
                .clamp(1, 4)
        } else {
            1usize
        };
        let opt_dn_est = n_optane.saturating_mul(opt_dn_tiles);
        let za_dn_tiles = if n_za > 0 && opt_dn_est + n_za < target_tasks {
            target_tasks
                .saturating_sub(opt_dn_est)
                .div_ceil(n_za)
                .clamp(1, 4)
        } else {
            1usize
        };

        for slot in 0..k {
            if scratch.slot_is_optane[slot] {
                push_aligned_row_tiles(&mut scratch.up_tasks, slot, fe, opt_up_tiles, QK_MXFP4);
                push_aligned_row_tiles(&mut scratch.down_tasks, slot, dl, opt_dn_tiles, QK_MXFP4);
            }
        }
        for slot in 0..k {
            if !scratch.slot_is_optane[slot] {
                push_aligned_row_tiles(&mut scratch.up_tasks, slot, fe, za_up_tiles, QK_MXFP4);
                push_aligned_row_tiles(&mut scratch.down_tasks, slot, dl, za_dn_tiles, QK_MXFP4);
            }
        }

        let n_up = scratch.up_tasks.len();
        let n_dn = scratch.down_tasks.len();
        scratch.ensure_task_cap(n_up.max(n_dn));
        for e in &mut scratch.task_errs[..n_up] {
            *e = None;
        }
        for tm in &mut scratch.slot_tier[..k] {
            *tm = TierMeta::default();
        }
        for st in &mut scratch.slot_stats[..k] {
            *st = SparseWDownStats::default();
        }

        struct ParM1UpCtx<'a> {
            arena: Option<&'a NemochonkCpuArena>,
            dax: Option<&'a OptaneDaxDirectStore>,
            layer: usize,
            z: &'a [f32],
            z_q8: &'a [BlockQ8_1],
            experts: &'a [(usize, f32)],
            tasks: &'a [RowTileTask],
            precision: CpuMoePrecision,
            relu2_clamp: f32,
            fe: usize,
            inter_ptr: SyncMutPtr<f32>,
            tier_ptr: SyncMutPtr<TierMeta>,
            errs_ptr: SyncMutPtr<Option<String>>,
        }

        fn worker_m1_up(ctx: &ParM1UpCtx<'_>, t_idx: usize) {
            let task = ctx.tasks[t_idx];
            let (eid, _) = ctx.experts[task.slot];
            let view = match lookup_tiered_expert(ctx.arena, ctx.dax, ctx.layer, eid) {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_up guarantees exclusive mutable access to errs_ptr[t_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                    return;
                }
            };
            let r_len = task.row_end - task.row_start;
            // SAFETY: Tasks partition [slot*fe..(slot+1)*fe] into strictly disjoint [row_start..row_end] slices.
            let inter_sl = unsafe {
                core::slice::from_raw_parts_mut(
                    ctx.inter_ptr.0.add(task.slot * ctx.fe + task.row_start),
                    r_len,
                )
            };
            match eval_expert_up_rows_into(
                &view,
                ctx.z,
                ctx.z_q8,
                1,
                task.row_start,
                task.row_end,
                ctx.precision,
                ctx.relu2_clamp,
                inter_sl,
            ) {
                Ok((wup_bytes, is_optane)) => {
                    if task.is_first_tile {
                        // SAFETY: Exactly one task per slot has is_first_tile == true, granting exclusive write to tier_ptr[slot].
                        unsafe {
                            *ctx.tier_ptr.0.add(task.slot) = TierMeta {
                                wup_bytes,
                                raw_wdown_bytes: 0,
                                is_optane,
                            };
                        }
                    }
                }
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_up guarantees exclusive write to errs_ptr[t_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                }
            }
        }

        let up_ctx = ParM1UpCtx {
            arena,
            dax,
            layer,
            z,
            z_q8: &scratch.q8_z,
            experts,
            tasks: &scratch.up_tasks,
            precision,
            relu2_clamp,
            fe,
            inter_ptr: SyncMutPtr(scratch.slot_inter.as_mut_ptr()),
            tier_ptr: SyncMutPtr(scratch.slot_tier.as_mut_ptr()),
            errs_ptr: SyncMutPtr(scratch.task_errs.as_mut_ptr()),
        };
        exec.parallel_for(n_up, &up_ctx, worker_m1_up);
        for e in &mut scratch.task_errs[..n_up] {
            if let Some(err) = e.take() {
                return Err(err);
            }
        }

        for e in &mut scratch.task_errs[..n_dn] {
            *e = None;
        }

        struct ParM1DownCtx<'a> {
            arena: Option<&'a NemochonkCpuArena>,
            dax: Option<&'a OptaneDaxDirectStore>,
            layer: usize,
            experts: &'a [(usize, f32)],
            tasks: &'a [RowTileTask],
            slot_inter: &'a [f32],
            dl: usize,
            fe: usize,
            out_ptr: SyncMutPtr<f32>,
            tile_stats_ptr: SyncMutPtr<SparseWDownStats>,
            tile_raw_b_ptr: SyncMutPtr<usize>,
            errs_ptr: SyncMutPtr<Option<String>>,
        }

        fn worker_m1_down(ctx: &ParM1DownCtx<'_>, t_idx: usize) {
            let task = ctx.tasks[t_idx];
            let (eid, _) = ctx.experts[task.slot];
            let view = match lookup_tiered_expert(ctx.arena, ctx.dax, ctx.layer, eid) {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_dn guarantees exclusive write to errs_ptr[t_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                    return;
                }
            };
            let inter_sl = &ctx.slot_inter[task.slot * ctx.fe..(task.slot + 1) * ctx.fe];
            let o_len = task.row_end - task.row_start;
            // SAFETY: Down tasks partition [slot*dl..(slot+1)*dl] into strictly disjoint [row_start..row_end] slices.
            let out_sl = unsafe {
                core::slice::from_raw_parts_mut(
                    ctx.out_ptr.0.add(task.slot * ctx.dl + task.row_start),
                    o_len,
                )
            };
            let res = match view {
                TieredExpertView::ZoneA(v) => v
                    .w_down_col
                    .sparse_matvec_rows_into(inter_sl, task.row_start, task.row_end, out_sl)
                    .map(|st| (st, 0usize)),
                TieredExpertView::OptaneDax(cold) => cold.sparse_wdown_matvec_rows_into(
                    inter_sl,
                    task.row_start,
                    task.row_end,
                    out_sl,
                ),
            };
            match res {
                Ok((st, raw_b)) => {
                    // SAFETY: Unique t_idx in 0..n_dn guarantees exclusive writes to tile_stats_ptr[t_idx] and tile_raw_b_ptr[t_idx].
                    unsafe {
                        *ctx.tile_stats_ptr.0.add(t_idx) = st;
                        *ctx.tile_raw_b_ptr.0.add(t_idx) = raw_b;
                    }
                }
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_dn guarantees exclusive write to errs_ptr[t_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                }
            }
        }

        let dn_ctx = ParM1DownCtx {
            arena,
            dax,
            layer,
            experts,
            tasks: &scratch.down_tasks,
            slot_inter: &scratch.slot_inter,
            dl,
            fe,
            out_ptr: SyncMutPtr(scratch.slot_out.as_mut_ptr()),
            tile_stats_ptr: SyncMutPtr(scratch.down_tile_stats.as_mut_ptr()),
            tile_raw_b_ptr: SyncMutPtr(scratch.down_tile_raw_bytes.as_mut_ptr()),
            errs_ptr: SyncMutPtr(scratch.task_errs.as_mut_ptr()),
        };
        exec.parallel_for(n_dn, &dn_ctx, worker_m1_down);
        for e in &mut scratch.task_errs[..n_dn] {
            if let Some(err) = e.take() {
                return Err(err);
            }
        }

        for (t_idx, task) in scratch.down_tasks.iter().enumerate() {
            let st = scratch.down_tile_stats[t_idx];
            let dst_st = &mut scratch.slot_stats[task.slot];
            if task.is_first_tile {
                dst_st.total_cols = st.total_cols;
                dst_st.active_cols = st.active_cols;
                dst_st.skipped_cols = st.skipped_cols;
                dst_st.dense_bytes = st.dense_bytes;
            }
            dst_st.bytes_read = dst_st.bytes_read.saturating_add(st.bytes_read);
            scratch.slot_tier[task.slot].raw_wdown_bytes = scratch.slot_tier[task.slot]
                .raw_wdown_bytes
                .saturating_add(scratch.down_tile_raw_bytes[t_idx]);
        }
    } else if n_threads > 1 && k > 1 {
        for e in &mut scratch.slot_errs[..k] {
            *e = None;
        }

        struct ParM1Ctx<'a> {
            arena: Option<&'a NemochonkCpuArena>,
            dax: Option<&'a OptaneDaxDirectStore>,
            layer: usize,
            z: &'a [f32],
            z_q8: &'a [BlockQ8_1],
            experts: &'a [(usize, f32)],
            precision: CpuMoePrecision,
            relu2_clamp: f32,
            dl: usize,
            fe: usize,
            inter_ptr: SyncMutPtr<f32>,
            out_ptr: SyncMutPtr<f32>,
            stats_ptr: SyncMutPtr<SparseWDownStats>,
            tier_ptr: SyncMutPtr<TierMeta>,
            errs_ptr: SyncMutPtr<Option<String>>,
        }

        fn worker_m1(ctx: &ParM1Ctx<'_>, slot: usize) {
            let (eid, _) = ctx.experts[slot];
            let view = match lookup_tiered_expert(ctx.arena, ctx.dax, ctx.layer, eid) {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: Unique slot in 0..k guarantees exclusive mutable access to errs_ptr[slot].
                    unsafe {
                        *ctx.errs_ptr.0.add(slot) = Some(e);
                    }
                    return;
                }
            };
            // SAFETY: Unique slot in 0..k references disjoint [slot*fe .. (slot+1)*fe] and [slot*dl .. (slot+1)*dl] slices.
            let (inter_sl, out_sl) = unsafe {
                (
                    core::slice::from_raw_parts_mut(ctx.inter_ptr.0.add(slot * ctx.fe), ctx.fe),
                    core::slice::from_raw_parts_mut(ctx.out_ptr.0.add(slot * ctx.dl), ctx.dl),
                )
            };
            let eval_res = match view {
                TieredExpertView::ZoneA(v) => {
                    let wup_b = v.w_up_r4.len() * core::mem::size_of::<BlockMxfp4R4>();
                    eval_routed_expert_m1(
                        v,
                        ctx.z,
                        ctx.z_q8,
                        ctx.precision,
                        ctx.relu2_clamp,
                        inter_sl,
                        out_sl,
                    )
                    .map(|st| {
                        (
                            st,
                            TierMeta {
                                wup_bytes: wup_b,
                                raw_wdown_bytes: 0,
                                is_optane: false,
                            },
                        )
                    })
                }
                TieredExpertView::OptaneDax(cold) => {
                    let wup_b = cold.raw_w_up.len();
                    eval_cold_dax_expert_m1(
                        cold,
                        ctx.z,
                        ctx.z_q8,
                        ctx.precision,
                        ctx.relu2_clamp,
                        inter_sl,
                        out_sl,
                    )
                    .map(|(st, raw_dn_b)| {
                        (
                            st,
                            TierMeta {
                                wup_bytes: wup_b,
                                raw_wdown_bytes: raw_dn_b,
                                is_optane: true,
                            },
                        )
                    })
                }
            };
            match eval_res {
                Ok((st, tm)) => {
                    // SAFETY: Unique slot in 0..k guarantees exclusive writes to stats_ptr[slot] and tier_ptr[slot].
                    unsafe {
                        *ctx.stats_ptr.0.add(slot) = st;
                        *ctx.tier_ptr.0.add(slot) = tm;
                    }
                }
                Err(e) => {
                    // SAFETY: Unique slot in 0..k guarantees exclusive write to errs_ptr[slot].
                    unsafe {
                        *ctx.errs_ptr.0.add(slot) = Some(e);
                    }
                }
            }
        }

        let ctx = ParM1Ctx {
            arena,
            dax,
            layer,
            z,
            z_q8: &scratch.q8_z,
            experts,
            precision,
            relu2_clamp,
            dl,
            fe,
            inter_ptr: SyncMutPtr(scratch.slot_inter.as_mut_ptr()),
            out_ptr: SyncMutPtr(scratch.slot_out.as_mut_ptr()),
            stats_ptr: SyncMutPtr(scratch.slot_stats.as_mut_ptr()),
            tier_ptr: SyncMutPtr(scratch.slot_tier.as_mut_ptr()),
            errs_ptr: SyncMutPtr(scratch.slot_errs.as_mut_ptr()),
        };
        exec.parallel_for(k, &ctx, worker_m1);

        for e in &mut scratch.slot_errs[..k] {
            if let Some(err) = e.take() {
                return Err(err);
            }
        }
    } else {
        for (slot, &(eid, _)) in experts.iter().enumerate() {
            let view = lookup_tiered_expert(arena, dax, layer, eid)?;
            let inter_sl = &mut scratch.slot_inter[slot * fe..(slot + 1) * fe];
            let out_sl = &mut scratch.slot_out[slot * dl..(slot + 1) * dl];
            match view {
                TieredExpertView::ZoneA(v) => {
                    let wup_b = v.w_up_r4.len() * core::mem::size_of::<BlockMxfp4R4>();
                    scratch.slot_stats[slot] = eval_routed_expert_m1(
                        v,
                        z,
                        &scratch.q8_z,
                        precision,
                        relu2_clamp,
                        inter_sl,
                        out_sl,
                    )?;
                    scratch.slot_tier[slot] = TierMeta {
                        wup_bytes: wup_b,
                        raw_wdown_bytes: 0,
                        is_optane: false,
                    };
                }
                TieredExpertView::OptaneDax(cold) => {
                    let wup_b = cold.raw_w_up.len();
                    let (st, raw_dn_b) = eval_cold_dax_expert_m1(
                        cold,
                        z,
                        &scratch.q8_z,
                        precision,
                        relu2_clamp,
                        inter_sl,
                        out_sl,
                    )?;
                    scratch.slot_stats[slot] = st;
                    scratch.slot_tier[slot] = TierMeta {
                        wup_bytes: wup_b,
                        raw_wdown_bytes: raw_dn_b,
                        is_optane: true,
                    };
                }
            }
        }
    }

    let mut agg = CpuMoeDispatchStats {
        experts_evaluated: k,
        tokens_evaluated: 1,
        ..CpuMoeDispatchStats::default()
    };
    for (slot, &(_, weight)) in experts.iter().enumerate() {
        let out_sl = &scratch.slot_out[slot * dl..(slot + 1) * dl];
        axpy_f32(y_lat_out, out_sl, weight);
        let st = scratch.slot_stats[slot];
        let tm = scratch.slot_tier[slot];
        agg.wdown_stats.total_cols += st.total_cols;
        agg.wdown_stats.active_cols += st.active_cols;
        agg.wdown_stats.skipped_cols += st.skipped_cols;
        agg.wdown_stats.bytes_read += st.bytes_read;
        agg.wdown_stats.dense_bytes += st.dense_bytes;
        agg.wup_bytes_read += tm.wup_bytes;
        if tm.is_optane {
            agg.optane_hits += 1;
            agg.optane_bytes_read += tm.wup_bytes + tm.raw_wdown_bytes;
        } else {
            agg.zone_a_experts += 1;
            agg.zone_a_bytes_read += tm.wup_bytes + st.bytes_read;
        }
    }
    if let Some(store) = dax {
        if agg.optane_hits > 0 {
            store.record_cold_read(agg.optane_hits, agg.optane_bytes_read);
        }
    }
    Ok(agg)
}

#[allow(clippy::too_many_arguments)]
fn run_batch_grouped_sorted(
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    layer: usize,
    z_batch: &[f32],
    m: usize,
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    y_lat_batch_out: &mut [f32],
    accumulate: bool,
    scratch: &mut CpuMoeBatchScratch,
    exec: ParExec<'_>,
) -> Result<CpuMoeDispatchStats, String> {
    let dl = scratch.latent_dim;
    let fe = scratch.inter_dim;
    if m == 0 {
        scratch.last_unique_experts = 0;
        return Ok(CpuMoeDispatchStats::default());
    }
    if z_batch.len() != m * dl || y_lat_batch_out.len() != m * dl {
        return Err(format!(
            "dispatch_batch_grouped dim mismatch: m={m} z={} out={} dl={dl}",
            z_batch.len(),
            y_lat_batch_out.len()
        ));
    }
    if !accumulate {
        y_lat_batch_out.fill(0.0);
    }
    let total_routes = scratch.sorted_routes.len();
    if total_routes == 0 {
        scratch.last_unique_experts = 0;
        return Ok(CpuMoeDispatchStats {
            tokens_evaluated: m,
            ..CpuMoeDispatchStats::default()
        });
    }
    for r in &scratch.sorted_routes {
        if r.token_idx >= m {
            return Err(format!(
                "dispatch_batch_grouped route token_idx {} >= m {m}",
                r.token_idx
            ));
        }
    }

    scratch.ensure_capacity(m, total_routes);
    let nb = dl / QK_MXFP4;
    if precision.uses_q8_1_input() {
        if exec.n_threads() > 1 && m >= 16 {
            for e in &mut scratch.q_errs[..m] {
                *e = None;
            }

            struct ParQ8Ctx<'a> {
                z_batch: &'a [f32],
                dl: usize,
                nb: usize,
                q8_ptr: SyncMutPtr<BlockQ8_1>,
                errs_ptr: SyncMutPtr<Option<String>>,
            }

            fn worker_q8(ctx: &ParQ8Ctx<'_>, t: usize) {
                // SAFETY: Unique token index t in 0..m owns disjoint [t*nb .. (t+1)*nb] output blocks.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(ctx.q8_ptr.0.add(t * ctx.nb), ctx.nb)
                };
                if let Err(e) =
                    quantize_row_q8_1(&ctx.z_batch[t * ctx.dl..(t + 1) * ctx.dl], dst)
                {
                    // SAFETY: Unique token index t in 0..m owns errs_ptr[t] exclusively.
                    unsafe {
                        *ctx.errs_ptr.0.add(t) = Some(e);
                    }
                }
            }

            let qctx = ParQ8Ctx {
                z_batch,
                dl,
                nb,
                q8_ptr: SyncMutPtr(scratch.all_q8.as_mut_ptr()),
                errs_ptr: SyncMutPtr(scratch.q_errs.as_mut_ptr()),
            };
            exec.parallel_for(m, &qctx, worker_q8);
            for e in &mut scratch.q_errs[..m] {
                if let Some(err) = e.take() {
                    return Err(err);
                }
            }
        } else {
            for t in 0..m {
                quantize_row_q8_1(
                    &z_batch[t * dl..(t + 1) * dl],
                    &mut scratch.all_q8[t * nb..(t + 1) * nb],
                )?;
            }
        }
    }

    scratch
        .sorted_routes
        .sort_unstable_by_key(|r| (r.expert_id, r.token_idx, r.slot_idx));
    scratch.groups.clear();
    let max_chunk = if exec.n_threads() > 1 {
        if total_routes < exec.n_threads().saturating_mul(96) {
            32usize
        } else {
            64usize
        }
    } else {
        usize::MAX
    };
    let mut unique_experts = 0usize;
    let mut start = 0usize;
    while start < total_routes {
        let eid = scratch.sorted_routes[start].expert_id;
        let mut end = start + 1;
        while end < total_routes && scratch.sorted_routes[end].expert_id == eid {
            end += 1;
        }
        unique_experts += 1;
        let is_optane = dax.is_some() && !arena.is_some_and(|a| a.contains_expert(layer, eid));
        let mut sub = start;
        while sub < end {
            let len = (end - sub).min(max_chunk);
            scratch.groups.push(ExpertGroupSpan {
                expert_id: eid,
                start: sub,
                len,
                is_optane,
            });
            sub += len;
        }
        start = end;
    }
    let n_groups = scratch.groups.len();
    scratch.last_unique_experts = unique_experts;
    scratch.groups.sort_unstable_by(|a, b| {
        b.is_optane
            .cmp(&a.is_optane)
            .then_with(|| b.len.cmp(&a.len))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
            .then_with(|| a.start.cmp(&b.start))
    });

    let n_threads = exec.n_threads();
    let has_dax = dax.is_some();
    let n_optane_groups = if has_dax {
        scratch.groups.iter().filter(|g| g.is_optane).count()
    } else {
        0
    };
    let target_tasks = n_threads.saturating_mul(2);
    let use_row_tiled = has_dax
        && n_threads > 1
        && n_threads <= 64
        && ((n_optane_groups > 0 && n_optane_groups < target_tasks)
            || (n_groups > 0 && n_groups < target_tasks));

    if use_row_tiled {
        if precision.uses_q8_1_input() {
            for g in &scratch.groups {
                let s = g.start;
                for (k, route) in scratch.sorted_routes[s..s + g.len].iter().enumerate() {
                    let tok = route.token_idx;
                    scratch.group_q8[(s + k) * nb..(s + k + 1) * nb]
                        .copy_from_slice(&scratch.all_q8[tok * nb..(tok + 1) * nb]);
                }
            }
        } else {
            for g in &scratch.groups {
                let s = g.start;
                for (k, route) in scratch.sorted_routes[s..s + g.len].iter().enumerate() {
                    let tok = route.token_idx;
                    scratch.group_z[(s + k) * dl..(s + k + 1) * dl]
                        .copy_from_slice(&z_batch[tok * dl..(tok + 1) * dl]);
                }
            }
        }

        let opt_tiles = if n_optane_groups <= 3 {
            6usize
        } else if n_optane_groups <= 8 {
            4usize
        } else {
            2usize
        };
        let n_za_groups = n_groups.saturating_sub(n_optane_groups);
        let opt_est = n_optane_groups.saturating_mul(opt_tiles);
        let za_tiles = if n_za_groups > 0 && opt_est + n_za_groups < target_tasks {
            target_tasks
                .saturating_sub(opt_est)
                .div_ceil(n_za_groups)
                .clamp(1, 4)
        } else {
            1usize
        };

        scratch.up_tasks.clear();
        scratch.down_tasks.clear();
        for (g_idx, g) in scratch.groups.iter().enumerate() {
            let n_tiles = if g.is_optane { opt_tiles } else { za_tiles };
            push_aligned_row_tiles(&mut scratch.up_tasks, g_idx, fe, n_tiles, QK_MXFP4);
            push_aligned_row_tiles(&mut scratch.down_tasks, g_idx, dl, n_tiles, QK_MXFP4);
        }

        let n_up = scratch.up_tasks.len();
        let n_dn = scratch.down_tasks.len();
        scratch.ensure_task_cap(n_up.max(n_dn));

        let mut max_split_elems = 0usize;
        for task in &scratch.up_tasks {
            let gm = scratch.groups[task.slot].len;
            if gm > 1 && !task.is_full_slice {
                max_split_elems = max_split_elems.max(gm.saturating_mul(task.row_end - task.row_start));
            }
        }
        for task in &scratch.down_tasks {
            let gm = scratch.groups[task.slot].len;
            if gm > 1 && !task.is_full_slice {
                max_split_elems = max_split_elems.max(gm.saturating_mul(task.row_end - task.row_start));
            }
        }
        let n_slots = n_threads.min(64);
        let tile_slot_stride = max_split_elems.next_multiple_of(16);
        if tile_slot_stride > 0 {
            scratch.ensure_tile_scratch(n_slots.saturating_mul(tile_slot_stride));
        }
        let init_mask = if n_slots == 64 {
            u64::MAX
        } else {
            (1u64 << n_slots) - 1
        };

        struct BatchTileLease<'a> {
            mask: &'a AtomicU64,
            bit: u64,
        }

        impl Drop for BatchTileLease<'_> {
            fn drop(&mut self) {
                self.mask.fetch_or(self.bit, Ordering::Release);
            }
        }

        for e in &mut scratch.task_errs[..n_up] {
            *e = None;
        }
        for tm in &mut scratch.group_tier[..n_groups] {
            *tm = TierMeta::default();
        }
        for st in &mut scratch.group_stats[..n_groups] {
            *st = SparseWDownStats::default();
        }

        struct ParBatchUpCtx<'a> {
            arena: Option<&'a NemochonkCpuArena>,
            dax: Option<&'a OptaneDaxDirectStore>,
            layer: usize,
            groups: &'a [ExpertGroupSpan],
            tasks: &'a [RowTileTask],
            group_z: &'a [f32],
            group_q8: &'a [BlockQ8_1],
            precision: CpuMoePrecision,
            relu2_clamp: f32,
            dl: usize,
            fe: usize,
            nb: usize,
            tile_slot_stride: usize,
            free_slots: AtomicU64,
            tile_scratch_ptr: SyncMutPtr<f32>,
            group_inter_ptr: SyncMutPtr<f32>,
            tier_ptr: SyncMutPtr<TierMeta>,
            errs_ptr: SyncMutPtr<Option<String>>,
        }

        fn worker_batch_up(ctx: &ParBatchUpCtx<'_>, t_idx: usize) {
            let task = ctx.tasks[t_idx];
            let span = ctx.groups[task.slot];
            let view = match lookup_tiered_expert(ctx.arena, ctx.dax, ctx.layer, span.expert_id) {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_up owns errs_ptr[t_idx] exclusively.
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                    return;
                }
            };
            let gm = span.len;
            let s = span.start;
            let r_len = task.row_end - task.row_start;
            let z_sub = if ctx.precision.uses_q8_1_input() {
                &[]
            } else {
                &ctx.group_z[s * ctx.dl..(s + gm) * ctx.dl]
            };
            let q8_sub = if ctx.precision.uses_q8_1_input() {
                &ctx.group_q8[s * ctx.nb..(s + gm) * ctx.nb]
            } else {
                &[]
            };

            let eval_res = if gm == 1 || task.is_full_slice {
                let off = if gm == 1 {
                    s * ctx.fe + task.row_start
                } else {
                    s * ctx.fe
                };
                // SAFETY: Tasks partition [s*fe..(s+gm)*fe] into strictly disjoint slices when gm==1 or is_full_slice.
                let inter_dst = unsafe {
                    core::slice::from_raw_parts_mut(ctx.group_inter_ptr.0.add(off), gm * r_len)
                };
                eval_expert_up_rows_into(
                    &view,
                    z_sub,
                    q8_sub,
                    gm,
                    task.row_start,
                    task.row_end,
                    ctx.precision,
                    ctx.relu2_clamp,
                    inter_dst,
                )
            } else {
                let mut cur = ctx.free_slots.load(Ordering::Relaxed);
                let (sl, _lease) = loop {
                    if cur == 0 {
                        core::hint::spin_loop();
                        cur = ctx.free_slots.load(Ordering::Relaxed);
                        continue;
                    }
                    let s_idx = cur.trailing_zeros() as usize;
                    let bit = 1u64 << s_idx;
                    match ctx.free_slots.compare_exchange_weak(
                        cur,
                        cur & !bit,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            break (
                                s_idx,
                                BatchTileLease {
                                    mask: &ctx.free_slots,
                                    bit,
                                },
                            );
                        }
                        Err(next) => cur = next,
                    }
                };
                // SAFETY: BatchTileLease grants exclusive access to [sl*tile_slot_stride .. + gm*r_len].
                let tmp = unsafe {
                    core::slice::from_raw_parts_mut(
                        ctx.tile_scratch_ptr.0.add(sl * ctx.tile_slot_stride),
                        gm * r_len,
                    )
                };
                let res = eval_expert_up_rows_into(
                    &view,
                    z_sub,
                    q8_sub,
                    gm,
                    task.row_start,
                    task.row_end,
                    ctx.precision,
                    ctx.relu2_clamp,
                    tmp,
                );
                if res.is_ok() {
                    for t in 0..gm {
                        // SAFETY: Each task owns strictly disjoint [(s+t)*fe + row_start .. + r_len] in group_inter.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                tmp.as_ptr().add(t * r_len),
                                ctx.group_inter_ptr.0.add((s + t) * ctx.fe + task.row_start),
                                r_len,
                            );
                        }
                    }
                }
                res
            };

            match eval_res {
                Ok((wup_bytes, is_optane)) => {
                    if task.is_first_tile {
                        // SAFETY: Exactly one task per group has is_first_tile == true, owning tier_ptr[task.slot].
                        unsafe {
                            *ctx.tier_ptr.0.add(task.slot) = TierMeta {
                                wup_bytes,
                                raw_wdown_bytes: 0,
                                is_optane,
                            };
                        }
                    }
                }
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_up owns errs_ptr[t_idx] exclusively.
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                }
            }
        }

        let up_ctx = ParBatchUpCtx {
            arena,
            dax,
            layer,
            groups: &scratch.groups,
            tasks: &scratch.up_tasks,
            group_z: &scratch.group_z,
            group_q8: &scratch.group_q8,
            precision,
            relu2_clamp,
            dl,
            fe,
            nb,
            tile_slot_stride,
            free_slots: AtomicU64::new(init_mask),
            tile_scratch_ptr: SyncMutPtr(scratch.tile_scratch.as_mut_ptr()),
            group_inter_ptr: SyncMutPtr(scratch.group_inter.as_mut_ptr()),
            tier_ptr: SyncMutPtr(scratch.group_tier.as_mut_ptr()),
            errs_ptr: SyncMutPtr(scratch.task_errs.as_mut_ptr()),
        };
        exec.parallel_for(n_up, &up_ctx, worker_batch_up);
        for e in &mut scratch.task_errs[..n_up] {
            if let Some(err) = e.take() {
                return Err(err);
            }
        }

        for e in &mut scratch.task_errs[..n_dn] {
            *e = None;
        }

        struct ParBatchDownCtx<'a> {
            arena: Option<&'a NemochonkCpuArena>,
            dax: Option<&'a OptaneDaxDirectStore>,
            layer: usize,
            groups: &'a [ExpertGroupSpan],
            tasks: &'a [RowTileTask],
            group_inter: &'a [f32],
            dl: usize,
            fe: usize,
            tile_slot_stride: usize,
            free_slots: AtomicU64,
            tile_scratch_ptr: SyncMutPtr<f32>,
            group_out_ptr: SyncMutPtr<f32>,
            tile_stats_ptr: SyncMutPtr<SparseWDownStats>,
            tile_raw_b_ptr: SyncMutPtr<usize>,
            errs_ptr: SyncMutPtr<Option<String>>,
        }

        fn worker_batch_down(ctx: &ParBatchDownCtx<'_>, t_idx: usize) {
            let task = ctx.tasks[t_idx];
            let span = ctx.groups[task.slot];
            let view = match lookup_tiered_expert(ctx.arena, ctx.dax, ctx.layer, span.expert_id) {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_dn owns errs_ptr[t_idx] exclusively.
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                    return;
                }
            };
            let gm = span.len;
            let s = span.start;
            let o_len = task.row_end - task.row_start;
            let inter_sub = &ctx.group_inter[s * ctx.fe..(s + gm) * ctx.fe];

            let eval_res = if gm == 1 || task.is_full_slice {
                let off = if gm == 1 {
                    s * ctx.dl + task.row_start
                } else {
                    s * ctx.dl
                };
                // SAFETY: Down tasks partition [s*dl..(s+gm)*dl] into strictly disjoint slices when gm==1 or is_full_slice.
                let out_dst = unsafe {
                    core::slice::from_raw_parts_mut(ctx.group_out_ptr.0.add(off), gm * o_len)
                };
                match view {
                    TieredExpertView::ZoneA(v) => v
                        .w_down_col
                        .sparse_matmul_rows_into_batch(
                            inter_sub,
                            gm,
                            task.row_start,
                            task.row_end,
                            out_dst,
                            o_len,
                        )
                        .map(|st| (st, 0usize)),
                    TieredExpertView::OptaneDax(cold) => cold.sparse_wdown_matmul_rows_into_batch(
                        inter_sub,
                        gm,
                        task.row_start,
                        task.row_end,
                        out_dst,
                        o_len,
                    ),
                }
            } else {
                let mut cur = ctx.free_slots.load(Ordering::Relaxed);
                let (sl, _lease) = loop {
                    if cur == 0 {
                        core::hint::spin_loop();
                        cur = ctx.free_slots.load(Ordering::Relaxed);
                        continue;
                    }
                    let s_idx = cur.trailing_zeros() as usize;
                    let bit = 1u64 << s_idx;
                    match ctx.free_slots.compare_exchange_weak(
                        cur,
                        cur & !bit,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            break (
                                s_idx,
                                BatchTileLease {
                                    mask: &ctx.free_slots,
                                    bit,
                                },
                            );
                        }
                        Err(next) => cur = next,
                    }
                };
                // SAFETY: BatchTileLease grants exclusive access to [sl*tile_slot_stride .. + gm*o_len].
                let tmp = unsafe {
                    core::slice::from_raw_parts_mut(
                        ctx.tile_scratch_ptr.0.add(sl * ctx.tile_slot_stride),
                        gm * o_len,
                    )
                };
                let res = match view {
                    TieredExpertView::ZoneA(v) => v
                        .w_down_col
                        .sparse_matmul_rows_into_batch(
                            inter_sub,
                            gm,
                            task.row_start,
                            task.row_end,
                            tmp,
                            o_len,
                        )
                        .map(|st| (st, 0usize)),
                    TieredExpertView::OptaneDax(cold) => cold.sparse_wdown_matmul_rows_into_batch(
                        inter_sub,
                        gm,
                        task.row_start,
                        task.row_end,
                        tmp,
                        o_len,
                    ),
                };
                if res.is_ok() {
                    for t in 0..gm {
                        // SAFETY: Each task owns strictly disjoint [(s+t)*dl + row_start .. + o_len] in group_out.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                tmp.as_ptr().add(t * o_len),
                                ctx.group_out_ptr.0.add((s + t) * ctx.dl + task.row_start),
                                o_len,
                            );
                        }
                    }
                }
                res
            };

            match eval_res {
                Ok((st, raw_b)) => {
                    // SAFETY: Unique t_idx in 0..n_dn owns tile_stats_ptr[t_idx] and tile_raw_b_ptr[t_idx].
                    unsafe {
                        *ctx.tile_stats_ptr.0.add(t_idx) = st;
                        *ctx.tile_raw_b_ptr.0.add(t_idx) = raw_b;
                    }
                }
                Err(e) => {
                    // SAFETY: Unique t_idx in 0..n_dn owns errs_ptr[t_idx] exclusively.
                    unsafe {
                        *ctx.errs_ptr.0.add(t_idx) = Some(e);
                    }
                }
            }
        }

        let dn_ctx = ParBatchDownCtx {
            arena,
            dax,
            layer,
            groups: &scratch.groups,
            tasks: &scratch.down_tasks,
            group_inter: &scratch.group_inter,
            dl,
            fe,
            tile_slot_stride,
            free_slots: AtomicU64::new(init_mask),
            tile_scratch_ptr: SyncMutPtr(scratch.tile_scratch.as_mut_ptr()),
            group_out_ptr: SyncMutPtr(scratch.group_out.as_mut_ptr()),
            tile_stats_ptr: SyncMutPtr(scratch.down_tile_stats.as_mut_ptr()),
            tile_raw_b_ptr: SyncMutPtr(scratch.down_tile_raw_bytes.as_mut_ptr()),
            errs_ptr: SyncMutPtr(scratch.task_errs.as_mut_ptr()),
        };
        exec.parallel_for(n_dn, &dn_ctx, worker_batch_down);
        for e in &mut scratch.task_errs[..n_dn] {
            if let Some(err) = e.take() {
                return Err(err);
            }
        }

        for (t_idx, task) in scratch.down_tasks.iter().enumerate() {
            let st = scratch.down_tile_stats[t_idx];
            let dst_st = &mut scratch.group_stats[task.slot];
            if task.is_first_tile {
                dst_st.total_cols = st.total_cols;
                dst_st.active_cols = st.active_cols;
                dst_st.skipped_cols = st.skipped_cols;
                dst_st.dense_bytes = st.dense_bytes;
            }
            dst_st.bytes_read = dst_st.bytes_read.saturating_add(st.bytes_read);
            scratch.group_tier[task.slot].raw_wdown_bytes = scratch.group_tier[task.slot]
                .raw_wdown_bytes
                .saturating_add(scratch.down_tile_raw_bytes[t_idx]);
        }
    } else if n_threads > 1 && n_groups > 1 {
        for e in &mut scratch.group_errs[..n_groups] {
            *e = None;
        }
        let n_slots = exec.n_threads();
        let max_gm = scratch.groups.iter().fold(0usize, |acc, g| acc.max(g.len));
        let q8_slot_stride = (max_gm * nb).next_multiple_of(8);
        let use_slot_pool = n_slots <= 64
            && n_slots.saturating_mul(max_gm) < total_routes
            && n_slots.saturating_mul(q8_slot_stride) <= scratch.group_q8.len();
        let init_mask = if !use_slot_pool {
            0u64
        } else if n_slots == 64 {
            u64::MAX
        } else {
            (1u64 << n_slots) - 1
        };

        struct SlotLease<'a> {
            mask: &'a AtomicU64,
            bit: u64,
        }

        impl Drop for SlotLease<'_> {
            fn drop(&mut self) {
                self.mask.fetch_or(self.bit, Ordering::Release);
            }
        }

        struct ParGroupedCtx<'a> {
            arena: Option<&'a NemochonkCpuArena>,
            dax: Option<&'a OptaneDaxDirectStore>,
            layer: usize,
            z_batch: &'a [f32],
            all_q8: &'a [BlockQ8_1],
            sorted_routes: &'a [BatchExpertRoute],
            groups: &'a [ExpertGroupSpan],
            precision: CpuMoePrecision,
            relu2_clamp: f32,
            dl: usize,
            fe: usize,
            nb: usize,
            use_slot_pool: bool,
            max_gm: usize,
            q8_slot_stride: usize,
            free_slots: AtomicU64,
            group_z_ptr: SyncMutPtr<f32>,
            group_q8_ptr: SyncMutPtr<BlockQ8_1>,
            group_inter_ptr: SyncMutPtr<f32>,
            group_out_ptr: SyncMutPtr<f32>,
            stats_ptr: SyncMutPtr<SparseWDownStats>,
            tier_ptr: SyncMutPtr<TierMeta>,
            errs_ptr: SyncMutPtr<Option<String>>,
        }

        fn worker_grouped(ctx: &ParGroupedCtx<'_>, g_idx: usize) {
            let span = ctx.groups[g_idx];
            let view = match lookup_tiered_expert(ctx.arena, ctx.dax, ctx.layer, span.expert_id) {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: Unique g_idx in 0..n_groups guarantees exclusive write to errs_ptr[g_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(g_idx) = Some(e);
                    }
                    return;
                }
            };
            let gm = span.len;
            let s = span.start;
            let mut lease: Option<SlotLease<'_>> = None;
            let (z_off, q8_off, inter_off) = if ctx.use_slot_pool {
                let mut cur = ctx.free_slots.load(Ordering::Relaxed);
                let slot = loop {
                    if cur == 0 {
                        core::hint::spin_loop();
                        cur = ctx.free_slots.load(Ordering::Relaxed);
                        continue;
                    }
                    let s_idx = cur.trailing_zeros() as usize;
                    let bit = 1u64 << s_idx;
                    match ctx.free_slots.compare_exchange_weak(
                        cur,
                        cur & !bit,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            lease = Some(SlotLease {
                                mask: &ctx.free_slots,
                                bit,
                            });
                            break s_idx;
                        }
                        Err(next) => cur = next,
                    }
                };
                (
                    slot * ctx.max_gm * ctx.dl,
                    slot * ctx.q8_slot_stride,
                    slot * ctx.max_gm * ctx.fe,
                )
            } else {
                (s * ctx.dl, s * ctx.nb, s * ctx.fe)
            };
            let eval_res = {
                // SAFETY: Slot lease (Acquire/Release) or disjoint group span [s..s+gm] grants exclusive mutable slices; out_sub always uses disjoint span s.
                let (z_sub, q8_sub, inter_sub, out_sub) = unsafe {
                    (
                        core::slice::from_raw_parts_mut(ctx.group_z_ptr.0.add(z_off), gm * ctx.dl),
                        core::slice::from_raw_parts_mut(
                            ctx.group_q8_ptr.0.add(q8_off),
                            gm * ctx.nb,
                        ),
                        core::slice::from_raw_parts_mut(
                            ctx.group_inter_ptr.0.add(inter_off),
                            gm * ctx.fe,
                        ),
                        core::slice::from_raw_parts_mut(
                            ctx.group_out_ptr.0.add(s * ctx.dl),
                            gm * ctx.dl,
                        ),
                    )
                };
                let items = &ctx.sorted_routes[s..s + gm];
                if ctx.precision.uses_q8_1_input() {
                    for (k, route) in items.iter().enumerate() {
                        let tok = route.token_idx;
                        q8_sub[k * ctx.nb..(k + 1) * ctx.nb]
                            .copy_from_slice(&ctx.all_q8[tok * ctx.nb..(tok + 1) * ctx.nb]);
                    }
                } else {
                    for (k, route) in items.iter().enumerate() {
                        let tok = route.token_idx;
                        z_sub[k * ctx.dl..(k + 1) * ctx.dl]
                            .copy_from_slice(&ctx.z_batch[tok * ctx.dl..(tok + 1) * ctx.dl]);
                    }
                }
                match view {
                    TieredExpertView::ZoneA(v) => {
                        let wup_b = v.w_up_r4.len() * core::mem::size_of::<BlockMxfp4R4>();
                        eval_routed_expert_batch(
                            v,
                            z_sub,
                            q8_sub,
                            gm,
                            ctx.precision,
                            ctx.relu2_clamp,
                            inter_sub,
                            out_sub,
                        )
                        .map(|st| {
                            (
                                st,
                                TierMeta {
                                    wup_bytes: wup_b,
                                    raw_wdown_bytes: 0,
                                    is_optane: false,
                                },
                            )
                        })
                    }
                    TieredExpertView::OptaneDax(cold) => {
                        let wup_b = cold.raw_w_up.len();
                        eval_cold_dax_expert_batch(
                            cold,
                            z_sub,
                            q8_sub,
                            gm,
                            ctx.precision,
                            ctx.relu2_clamp,
                            inter_sub,
                            out_sub,
                        )
                        .map(|(st, raw_dn_b)| {
                            (
                                st,
                                TierMeta {
                                    wup_bytes: wup_b,
                                    raw_wdown_bytes: raw_dn_b,
                                    is_optane: true,
                                },
                            )
                        })
                    }
                }
            };
            drop(lease);
            match eval_res {
                Ok((st, tm)) => {
                    // SAFETY: Unique g_idx in 0..n_groups guarantees exclusive writes to stats_ptr[g_idx] and tier_ptr[g_idx].
                    unsafe {
                        *ctx.stats_ptr.0.add(g_idx) = st;
                        *ctx.tier_ptr.0.add(g_idx) = tm;
                    }
                }
                Err(e) => {
                    // SAFETY: Unique g_idx in 0..n_groups guarantees exclusive write to errs_ptr[g_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(g_idx) = Some(e);
                    }
                }
            }
        }

        let ctx = ParGroupedCtx {
            arena,
            dax,
            layer,
            z_batch,
            all_q8: &scratch.all_q8,
            sorted_routes: &scratch.sorted_routes,
            groups: &scratch.groups,
            precision,
            relu2_clamp,
            dl,
            fe,
            nb,
            use_slot_pool,
            max_gm,
            q8_slot_stride,
            free_slots: AtomicU64::new(init_mask),
            group_z_ptr: SyncMutPtr(scratch.group_z.as_mut_ptr()),
            group_q8_ptr: SyncMutPtr(scratch.group_q8.as_mut_ptr()),
            group_inter_ptr: SyncMutPtr(scratch.group_inter.as_mut_ptr()),
            group_out_ptr: SyncMutPtr(scratch.group_out.as_mut_ptr()),
            stats_ptr: SyncMutPtr(scratch.group_stats.as_mut_ptr()),
            tier_ptr: SyncMutPtr(scratch.group_tier.as_mut_ptr()),
            errs_ptr: SyncMutPtr(scratch.group_errs.as_mut_ptr()),
        };
        exec.parallel_for(n_groups, &ctx, worker_grouped);
        for e in &mut scratch.group_errs[..n_groups] {
            if let Some(err) = e.take() {
                return Err(err);
            }
        }
    } else {
        for g_idx in 0..n_groups {
            let span = scratch.groups[g_idx];
            let view = lookup_tiered_expert(arena, dax, layer, span.expert_id)?;
            let gm = span.len;
            let s = span.start;
            let z_sub = &mut scratch.group_z[..gm * dl];
            let q8_sub = &mut scratch.group_q8[..gm * nb];
            let inter_sub = &mut scratch.group_inter[..gm * fe];
            let out_sub = &mut scratch.group_out[s * dl..(s + gm) * dl];
            if precision.uses_q8_1_input() {
                for (k, route) in scratch.sorted_routes[s..s + gm].iter().enumerate() {
                    let tok = route.token_idx;
                    q8_sub[k * nb..(k + 1) * nb]
                        .copy_from_slice(&scratch.all_q8[tok * nb..(tok + 1) * nb]);
                }
            } else {
                for (k, route) in scratch.sorted_routes[s..s + gm].iter().enumerate() {
                    let tok = route.token_idx;
                    z_sub[k * dl..(k + 1) * dl]
                        .copy_from_slice(&z_batch[tok * dl..(tok + 1) * dl]);
                }
            }
            match view {
                TieredExpertView::ZoneA(v) => {
                    let wup_b = v.w_up_r4.len() * core::mem::size_of::<BlockMxfp4R4>();
                    scratch.group_stats[g_idx] = eval_routed_expert_batch(
                        v,
                        z_sub,
                        q8_sub,
                        gm,
                        precision,
                        relu2_clamp,
                        inter_sub,
                        out_sub,
                    )?;
                    scratch.group_tier[g_idx] = TierMeta {
                        wup_bytes: wup_b,
                        raw_wdown_bytes: 0,
                        is_optane: false,
                    };
                }
                TieredExpertView::OptaneDax(cold) => {
                    let wup_b = cold.raw_w_up.len();
                    let (st, raw_dn_b) = eval_cold_dax_expert_batch(
                        cold,
                        z_sub,
                        q8_sub,
                        gm,
                        precision,
                        relu2_clamp,
                        inter_sub,
                        out_sub,
                    )?;
                    scratch.group_stats[g_idx] = st;
                    scratch.group_tier[g_idx] = TierMeta {
                        wup_bytes: wup_b,
                        raw_wdown_bytes: raw_dn_b,
                        is_optane: true,
                    };
                }
            }
        }
    }

    let tok_offsets = &mut scratch.tok_offsets[..=m];
    tok_offsets.fill(0);
    for route in &scratch.sorted_routes {
        tok_offsets[route.token_idx + 1] += 1;
    }
    for t in 0..m {
        tok_offsets[t + 1] += tok_offsets[t];
    }
    let tok_cursors = &mut scratch.tok_cursors[..m];
    tok_cursors.copy_from_slice(&tok_offsets[..m]);
    for (pos, route) in scratch.sorted_routes.iter().enumerate() {
        let c = tok_cursors[route.token_idx];
        scratch.scatter_order[c] = (route.slot_idx, pos, route.weight);
        tok_cursors[route.token_idx] = c + 1;
    }

    if exec.n_threads() > 1 && m >= 16 {
        struct ParScatterCtx<'a> {
            tok_offsets: &'a [usize],
            group_out: &'a [f32],
            dl: usize,
            scatter_ptr: SyncMutPtr<(usize, usize, f32)>,
            out_ptr: SyncMutPtr<f32>,
        }

        fn worker_scatter(ctx: &ParScatterCtx<'_>, tok: usize) {
            let start = ctx.tok_offsets[tok];
            let end = ctx.tok_offsets[tok + 1];
            if start == end {
                return;
            }
            // SAFETY: Unique tok in 0..m owns strictly disjoint scatter_order[start..end] and y_lat_batch_out[tok*dl..(tok+1)*dl].
            let (bucket, dst) = unsafe {
                (
                    core::slice::from_raw_parts_mut(ctx.scatter_ptr.0.add(start), end - start),
                    core::slice::from_raw_parts_mut(ctx.out_ptr.0.add(tok * ctx.dl), ctx.dl),
                )
            };
            bucket.sort_unstable_by_key(|&(slot, pos, _)| (slot, pos));
            for &(_, pos, weight) in bucket.iter() {
                let src = &ctx.group_out[pos * ctx.dl..(pos + 1) * ctx.dl];
                axpy_f32(dst, src, weight);
            }
        }

        let sctx = ParScatterCtx {
            tok_offsets: &scratch.tok_offsets[..=m],
            group_out: &scratch.group_out,
            dl,
            scatter_ptr: SyncMutPtr(scratch.scatter_order.as_mut_ptr()),
            out_ptr: SyncMutPtr(y_lat_batch_out.as_mut_ptr()),
        };
        exec.parallel_for(m, &sctx, worker_scatter);
    } else {
        for tok in 0..m {
            let start = scratch.tok_offsets[tok];
            let end = scratch.tok_offsets[tok + 1];
            if start == end {
                continue;
            }
            let bucket = &mut scratch.scatter_order[start..end];
            bucket.sort_unstable_by_key(|&(slot, pos, _)| (slot, pos));
            let dst = &mut y_lat_batch_out[tok * dl..(tok + 1) * dl];
            for &(_, pos, weight) in bucket.iter() {
                let src = &scratch.group_out[pos * dl..(pos + 1) * dl];
                axpy_f32(dst, src, weight);
            }
        }
    }

    let mut agg = CpuMoeDispatchStats {
        experts_evaluated: total_routes,
        tokens_evaluated: m,
        ..CpuMoeDispatchStats::default()
    };
    for g_idx in 0..n_groups {
        let st = scratch.group_stats[g_idx];
        let tm = scratch.group_tier[g_idx];
        let span_routes = scratch.groups[g_idx].len;
        agg.wdown_stats.total_cols += st.total_cols;
        agg.wdown_stats.active_cols += st.active_cols;
        agg.wdown_stats.skipped_cols += st.skipped_cols;
        agg.wdown_stats.bytes_read += st.bytes_read;
        agg.wdown_stats.dense_bytes += st.dense_bytes;
        agg.wup_bytes_read += tm.wup_bytes;
        if tm.is_optane {
            agg.optane_hits += span_routes;
            agg.optane_bytes_read += tm.wup_bytes + tm.raw_wdown_bytes;
        } else {
            agg.zone_a_experts += span_routes;
            agg.zone_a_bytes_read += tm.wup_bytes + st.bytes_read;
        }
    }
    if let Some(store) = dax {
        if agg.optane_hits > 0 {
            store.record_cold_read(agg.optane_hits, agg.optane_bytes_read);
        }
    }
    Ok(agg)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncJobKind {
    Idle,
    M1,
    BatchGrouped,
}

struct AsyncCpuMoePayload {
    kind: AsyncJobKind,
    arena_ptr: *const NemochonkCpuArena,
    dax_ptr: *const OptaneDaxDirectStore,
    layer: usize,
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    latent_dim: usize,
    m_tokens: usize,
    z_copy: Vec<f32>,
    experts_copy: Vec<(usize, f32)>,
    y_lat_out: Vec<f32>,
    m1_scratch: CpuMoeScratch,
    batch_scratch: CpuMoeBatchScratch,
    result_stats: CpuMoeDispatchStats,
    result_err: Option<String>,
}

fn execute_async_payload(payload: &mut AsyncCpuMoePayload, exec: ParExec<'_>) {
    let dl = payload.latent_dim;
    match payload.kind {
        AsyncJobKind::Idle => {
            payload.result_stats = CpuMoeDispatchStats::default();
            payload.result_err = None;
        }
        AsyncJobKind::M1 => {
            let arena = if payload.arena_ptr.is_null() {
                None
            } else {
                // SAFETY: AsyncCpuMoeGuard borrows Option<&'a NemochonkCpuArena> until after wait_bg() returns.
                Some(unsafe { &*payload.arena_ptr })
            };
            let dax = if payload.dax_ptr.is_null() {
                None
            } else {
                // SAFETY: AsyncCpuMoeGuard borrows Option<&'a OptaneDaxDirectStore> until after wait_bg() returns.
                Some(unsafe { &*payload.dax_ptr })
            };
            match run_m1_exec(
                arena,
                dax,
                payload.layer,
                &payload.z_copy[..dl],
                &payload.experts_copy,
                payload.precision,
                payload.relu2_clamp,
                &mut payload.y_lat_out[..dl],
                false,
                &mut payload.m1_scratch,
                exec,
            ) {
                Ok(st) => {
                    payload.result_stats = st;
                    payload.result_err = None;
                }
                Err(e) => {
                    payload.result_stats = CpuMoeDispatchStats::default();
                    payload.result_err = Some(e);
                }
            }
        }
        AsyncJobKind::BatchGrouped => {
            let arena = if payload.arena_ptr.is_null() {
                None
            } else {
                // SAFETY: AsyncCpuMoeGuard borrows Option<&'a NemochonkCpuArena> until after wait_bg() returns.
                Some(unsafe { &*payload.arena_ptr })
            };
            let dax = if payload.dax_ptr.is_null() {
                None
            } else {
                // SAFETY: AsyncCpuMoeGuard borrows Option<&'a OptaneDaxDirectStore> until after wait_bg() returns.
                Some(unsafe { &*payload.dax_ptr })
            };
            let m = payload.m_tokens;
            let total_out = m * dl;
            match run_batch_grouped_sorted(
                arena,
                dax,
                payload.layer,
                &payload.z_copy[..total_out],
                m,
                payload.precision,
                payload.relu2_clamp,
                &mut payload.y_lat_out[..total_out],
                false,
                &mut payload.batch_scratch,
                exec,
            ) {
                Ok(st) => {
                    payload.result_stats = st;
                    payload.result_err = None;
                }
                Err(e) => {
                    payload.result_stats = CpuMoeDispatchStats::default();
                    payload.result_err = Some(e);
                }
            }
        }
    }
}

fn async_cpu_moe_bg_entry(pool_ref: &WorkerPoolRef, ctx_addr: usize) {
    // SAFETY: spawn_async_* exclusively leases payload to the background pool until wait_bg() returns.
    let payload = unsafe { &mut *(ctx_addr as *mut AsyncCpuMoePayload) };
    execute_async_payload(payload, ParExec::BgPool(pool_ref));
}

pub struct AsyncCpuMoeRunner {
    payload: *mut AsyncCpuMoePayload,
    latent_dim: usize,
    in_flight: bool,
}

// SAFETY: AsyncCpuMoeRunner uniquely owns its heap payload and can only be moved when no AsyncCpuMoeGuard borrows it.
unsafe impl Send for AsyncCpuMoeRunner {}

impl Drop for AsyncCpuMoeRunner {
    fn drop(&mut self) {
        if !self.payload.is_null() {
            // SAFETY: AsyncCpuMoeGuard borrows &'a mut self and joins wait_bg() in Drop before self can be dropped.
            unsafe {
                drop(Box::from_raw(self.payload));
            }
            self.payload = core::ptr::null_mut();
        }
    }
}

pub struct AsyncCpuMoeGuard<'a> {
    runner: &'a mut AsyncCpuMoeRunner,
    pool: Option<&'a PinnedWorkerPool>,
    _arena: PhantomData<Option<&'a NemochonkCpuArena>>,
    _dax: PhantomData<Option<&'a OptaneDaxDirectStore>>,
    out_len: usize,
    dispatched_bg: bool,
    finished: bool,
}

impl<'a> AsyncCpuMoeGuard<'a> {
    fn wait_and_mark_finished(&mut self) {
        if !self.finished {
            if self.dispatched_bg {
                if let Some(p) = self.pool {
                    p.wait_bg();
                }
            }
            // SAFETY: Background job is joined (or never spawned) and guard holds exclusive &'a mut runner.
            unsafe {
                let payload = &mut *self.runner.payload;
                payload.arena_ptr = core::ptr::null();
                payload.dax_ptr = core::ptr::null();
                payload.kind = AsyncJobKind::Idle;
            }
            self.runner.in_flight = false;
            self.finished = true;
        }
    }

    pub fn join_into(
        mut self,
        y_lat_dst: &mut [f32],
        accumulate: bool,
    ) -> Result<CpuMoeDispatchStats, String> {
        self.wait_and_mark_finished();
        if y_lat_dst.len() != self.out_len {
            return Err(format!(
                "AsyncCpuMoeGuard::join_into dst len {} != expected {}",
                y_lat_dst.len(),
                self.out_len
            ));
        }
        // SAFETY: Background job is joined and guard holds exclusive &'a mut runner.
        let payload = unsafe { &mut *self.runner.payload };
        if let Some(err) = payload.result_err.take() {
            return Err(err);
        }
        if accumulate {
            for i in 0..self.out_len {
                y_lat_dst[i] += payload.y_lat_out[i];
            }
        } else {
            y_lat_dst.copy_from_slice(&payload.y_lat_out[..self.out_len]);
        }
        Ok(payload.result_stats)
    }

    pub fn join_slice(self) -> Result<(&'a [f32], CpuMoeDispatchStats), String> {
        let mut guard = ManuallyDrop::new(self);
        guard.wait_and_mark_finished();
        let out_len = guard.out_len;
        let payload_ptr = guard.runner.payload;
        // SAFETY: Background job is joined and guard consumes &'a mut runner so payload_ptr is uniquely accessible for 'a.
        let payload: &'a mut AsyncCpuMoePayload = unsafe { &mut *payload_ptr };
        if let Some(err) = payload.result_err.take() {
            return Err(err);
        }
        let stats = payload.result_stats;
        Ok((&payload.y_lat_out[..out_len], stats))
    }
}

impl Drop for AsyncCpuMoeGuard<'_> {
    fn drop(&mut self) {
        self.wait_and_mark_finished();
    }
}

impl AsyncCpuMoeRunner {
    pub fn new(
        latent_dim: usize,
        inter_dim: usize,
        max_slots: usize,
        max_batch_tokens: usize,
    ) -> Result<Self, String> {
        let batch_toks = max_batch_tokens.max(1);
        let max_routes = batch_toks
            .checked_mul(max_slots.max(1))
            .ok_or_else(|| "AsyncCpuMoeRunner max_routes overflow".to_string())?;
        let m1_scratch = CpuMoeScratch::new(latent_dim, inter_dim, max_slots.max(1))?;
        let batch_scratch = CpuMoeBatchScratch::new(latent_dim, inter_dim, batch_toks, max_routes)?;
        let z_cap = batch_toks
            .checked_mul(latent_dim)
            .ok_or_else(|| "AsyncCpuMoeRunner z buffer overflow".to_string())?;
        let payload = Box::into_raw(Box::new(AsyncCpuMoePayload {
            kind: AsyncJobKind::Idle,
            arena_ptr: core::ptr::null(),
            dax_ptr: core::ptr::null(),
            layer: 0,
            precision: CpuMoePrecision::FastQ8_1,
            relu2_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
            latent_dim,
            m_tokens: 0,
            z_copy: vec![0.0f32; z_cap],
            experts_copy: Vec::with_capacity(max_slots.max(1)),
            y_lat_out: vec![0.0f32; z_cap],
            m1_scratch,
            batch_scratch,
            result_stats: CpuMoeDispatchStats::default(),
            result_err: None,
        }));
        Ok(Self {
            payload,
            latent_dim,
            in_flight: false,
        })
    }

    #[inline]
    pub fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_m1<'a>(
        &'a mut self,
        arena: &'a NemochonkCpuArena,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z: &[f32],
        experts: &[(usize, f32)],
        precision: CpuMoePrecision,
        relu2_clamp: f32,
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        self.spawn_async_m1_tiered(
            Some(arena),
            None,
            pool,
            layer,
            z,
            experts,
            precision,
            relu2_clamp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_m1_tiered<'a>(
        &'a mut self,
        arena: Option<&'a NemochonkCpuArena>,
        dax: Option<&'a OptaneDaxDirectStore>,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z: &[f32],
        experts: &[(usize, f32)],
        precision: CpuMoePrecision,
        relu2_clamp: f32,
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        if self.in_flight {
            return Err("AsyncCpuMoeRunner already has an in-flight job".to_string());
        }
        let dl = self.latent_dim;
        if z.len() != dl {
            return Err(format!(
                "spawn_async_m1 z len {} != latent_dim {dl}",
                z.len()
            ));
        }

        let use_bg = pool.is_some_and(|p| p.n_threads() > 1) && !experts.is_empty();
        {
            // SAFETY: !self.in_flight guarantees exclusive access to self.payload.
            let p = unsafe { &mut *self.payload };
            if p.z_copy.len() < dl {
                p.z_copy.resize(dl, 0.0);
            }
            if p.y_lat_out.len() < dl {
                p.y_lat_out.resize(dl, 0.0);
            }
            p.z_copy[..dl].copy_from_slice(z);
            p.experts_copy.clear();
            p.experts_copy.extend_from_slice(experts);
            p.m1_scratch.ensure_slots(experts.len());
            p.layer = layer;
            p.precision = precision;
            p.relu2_clamp = relu2_clamp;
            p.m_tokens = 1;
            p.result_stats = CpuMoeDispatchStats::default();
            p.result_err = None;

            if experts.is_empty() {
                p.y_lat_out[..dl].fill(0.0);
                p.kind = AsyncJobKind::Idle;
                p.arena_ptr = core::ptr::null();
                p.dax_ptr = core::ptr::null();
            } else {
                p.kind = AsyncJobKind::M1;
                p.arena_ptr = arena.map_or(core::ptr::null(), |a| a as *const NemochonkCpuArena);
                p.dax_ptr = dax.map_or(core::ptr::null(), |d| d as *const OptaneDaxDirectStore);
                if !use_bg {
                    execute_async_payload(p, ParExec::Serial);
                    p.arena_ptr = core::ptr::null();
                    p.dax_ptr = core::ptr::null();
                    p.kind = AsyncJobKind::Idle;
                }
            }
        }

        if use_bg {
            if let Some(p) = pool {
                self.in_flight = true;
                // SAFETY: payload has a stable heap address and is exclusively leased until AsyncCpuMoeGuard calls wait_bg().
                unsafe {
                    p.spawn_bg(async_cpu_moe_bg_entry, self.payload as usize);
                }
                return Ok(AsyncCpuMoeGuard {
                    runner: self,
                    pool: Some(p),
                    _arena: PhantomData,
                    _dax: PhantomData,
                    out_len: dl,
                    dispatched_bg: true,
                    finished: false,
                });
            }
        }

        Ok(AsyncCpuMoeGuard {
            runner: self,
            pool: None,
            _arena: PhantomData,
            _dax: PhantomData,
            out_len: dl,
            dispatched_bg: false,
            finished: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_batch_grouped<'a>(
        &'a mut self,
        arena: &'a NemochonkCpuArena,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        routes: &[BatchExpertRoute],
        precision: CpuMoePrecision,
        relu2_clamp: f32,
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        self.spawn_async_batch_grouped_tiered(
            Some(arena),
            None,
            pool,
            layer,
            z_batch,
            m,
            routes,
            precision,
            relu2_clamp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_batch_grouped_tiered<'a>(
        &'a mut self,
        arena: Option<&'a NemochonkCpuArena>,
        dax: Option<&'a OptaneDaxDirectStore>,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        routes: &[BatchExpertRoute],
        precision: CpuMoePrecision,
        relu2_clamp: f32,
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        if self.in_flight {
            return Err("AsyncCpuMoeRunner already has an in-flight job".to_string());
        }
        let dl = self.latent_dim;
        let total_out = m
            .checked_mul(dl)
            .ok_or_else(|| "spawn_async_batch_grouped m*dl overflow".to_string())?;
        if z_batch.len() != total_out {
            return Err(format!(
                "spawn_async_batch_grouped z_batch len {} != m*dl {total_out}",
                z_batch.len()
            ));
        }
        for r in routes {
            if r.token_idx >= m {
                return Err(format!(
                    "spawn_async_batch_grouped route token_idx {} >= m {m}",
                    r.token_idx
                ));
            }
        }

        let use_bg = pool.is_some_and(|p| p.n_threads() > 1) && m > 0 && !routes.is_empty();
        {
            // SAFETY: !self.in_flight guarantees exclusive access to self.payload.
            let p = unsafe { &mut *self.payload };
            if p.z_copy.len() < total_out {
                p.z_copy.resize(total_out, 0.0);
            }
            if p.y_lat_out.len() < total_out {
                p.y_lat_out.resize(total_out, 0.0);
            }
            if total_out > 0 {
                p.z_copy[..total_out].copy_from_slice(z_batch);
            }
            p.batch_scratch.ensure_capacity(m, routes.len());
            p.batch_scratch.sorted_routes.clear();
            p.batch_scratch.sorted_routes.extend_from_slice(routes);
            p.layer = layer;
            p.precision = precision;
            p.relu2_clamp = relu2_clamp;
            p.m_tokens = m;
            p.result_stats = CpuMoeDispatchStats::default();
            p.result_err = None;

            if m == 0 || routes.is_empty() {
                p.y_lat_out[..total_out].fill(0.0);
                p.batch_scratch.last_unique_experts = 0;
                p.result_stats = CpuMoeDispatchStats {
                    tokens_evaluated: m,
                    ..CpuMoeDispatchStats::default()
                };
                p.kind = AsyncJobKind::Idle;
                p.arena_ptr = core::ptr::null();
                p.dax_ptr = core::ptr::null();
            } else {
                p.kind = AsyncJobKind::BatchGrouped;
                p.arena_ptr = arena.map_or(core::ptr::null(), |a| a as *const NemochonkCpuArena);
                p.dax_ptr = dax.map_or(core::ptr::null(), |d| d as *const OptaneDaxDirectStore);
                if !use_bg {
                    execute_async_payload(p, ParExec::Serial);
                    p.arena_ptr = core::ptr::null();
                    p.dax_ptr = core::ptr::null();
                    p.kind = AsyncJobKind::Idle;
                }
            }
        }

        if use_bg {
            if let Some(p) = pool {
                self.in_flight = true;
                // SAFETY: payload has a stable heap address and is exclusively leased until AsyncCpuMoeGuard calls wait_bg().
                unsafe {
                    p.spawn_bg(async_cpu_moe_bg_entry, self.payload as usize);
                }
                return Ok(AsyncCpuMoeGuard {
                    runner: self,
                    pool: Some(p),
                    _arena: PhantomData,
                    _dax: PhantomData,
                    out_len: total_out,
                    dispatched_bg: true,
                    finished: false,
                });
            }
        }

        Ok(AsyncCpuMoeGuard {
            runner: self,
            pool: None,
            _arena: PhantomData,
            _dax: PhantomData,
            out_len: total_out,
            dispatched_bg: false,
            finished: true,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NemochonkCpuMoeDispatcher {
    pub precision: CpuMoePrecision,
    pub relu2_clamp: f32,
}

impl Default for NemochonkCpuMoeDispatcher {
    fn default() -> Self {
        Self {
            precision: CpuMoePrecision::FastQ8_1,
            relu2_clamp: NEMOCHONK_RELU2_TANH_CLAMP,
        }
    }
}

impl NemochonkCpuMoeDispatcher {
    #[inline]
    pub const fn new(precision: CpuMoePrecision, relu2_clamp: f32) -> Self {
        Self {
            precision,
            relu2_clamp,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_m1(
        &self,
        arena: &NemochonkCpuArena,
        layer: usize,
        z: &[f32],
        experts: &[(usize, f32)],
        y_lat_out: &mut [f32],
        accumulate: bool,
        scratch: &mut CpuMoeScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        run_m1_exec(
            Some(arena),
            None,
            layer,
            z,
            experts,
            self.precision,
            self.relu2_clamp,
            y_lat_out,
            accumulate,
            scratch,
            ParExec::from_opt(pool),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_m1_tiered(
        &self,
        arena: Option<&NemochonkCpuArena>,
        dax: Option<&OptaneDaxDirectStore>,
        layer: usize,
        z: &[f32],
        experts: &[(usize, f32)],
        y_lat_out: &mut [f32],
        accumulate: bool,
        scratch: &mut CpuMoeScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        run_m1_exec(
            arena,
            dax,
            layer,
            z,
            experts,
            self.precision,
            self.relu2_clamp,
            y_lat_out,
            accumulate,
            scratch,
            ParExec::from_opt(pool),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_batch_grouped(
        &self,
        arena: &NemochonkCpuArena,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        routes: &[BatchExpertRoute],
        y_lat_batch_out: &mut [f32],
        accumulate: bool,
        batch_scratch: &mut CpuMoeBatchScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        self.dispatch_batch_grouped_tiered(
            Some(arena),
            None,
            layer,
            z_batch,
            m,
            routes,
            y_lat_batch_out,
            accumulate,
            batch_scratch,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_batch_grouped_tiered(
        &self,
        arena: Option<&NemochonkCpuArena>,
        dax: Option<&OptaneDaxDirectStore>,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        routes: &[BatchExpertRoute],
        y_lat_batch_out: &mut [f32],
        accumulate: bool,
        batch_scratch: &mut CpuMoeBatchScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        batch_scratch.ensure_capacity(m, routes.len());
        batch_scratch.sorted_routes.clear();
        batch_scratch.sorted_routes.extend_from_slice(routes);
        run_batch_grouped_sorted(
            arena,
            dax,
            layer,
            z_batch,
            m,
            self.precision,
            self.relu2_clamp,
            y_lat_batch_out,
            accumulate,
            batch_scratch,
            ParExec::from_opt(pool),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_batch_per_token_grouped(
        &self,
        arena: &NemochonkCpuArena,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        selected_per_tok: &[&[(usize, f32)]],
        y_lat_batch_out: &mut [f32],
        accumulate: bool,
        batch_scratch: &mut CpuMoeBatchScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        if selected_per_tok.len() != m {
            return Err(format!(
                "dispatch_batch_per_token_grouped selected len {} != m {m}",
                selected_per_tok.len()
            ));
        }
        let total_routes: usize = selected_per_tok.iter().map(|s| s.len()).sum();
        batch_scratch.ensure_capacity(m, total_routes);
        batch_scratch.sorted_routes.clear();
        for (tok_idx, sel) in selected_per_tok.iter().enumerate() {
            for (slot_idx, &(eid, weight)) in sel.iter().enumerate() {
                batch_scratch.sorted_routes.push(BatchExpertRoute {
                    token_idx: tok_idx,
                    slot_idx,
                    expert_id: eid,
                    weight,
                });
            }
        }
        run_batch_grouped_sorted(
            Some(arena),
            None,
            layer,
            z_batch,
            m,
            self.precision,
            self.relu2_clamp,
            y_lat_batch_out,
            accumulate,
            batch_scratch,
            ParExec::from_opt(pool),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_batch(
        &self,
        arena: &NemochonkCpuArena,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        selected_per_tok: &[&[(usize, f32)]],
        y_lat_batch_out: &mut [f32],
        accumulate: bool,
        scratch: &mut CpuMoeScratch,
        pool: Option<&PinnedWorkerPool>,
    ) -> Result<CpuMoeDispatchStats, String> {
        if m == 0 {
            return Ok(CpuMoeDispatchStats::default());
        }
        let dl = scratch.latent_dim;
        let fe = scratch.inter_dim;
        if selected_per_tok.len() != m
            || z_batch.len() != m * dl
            || y_lat_batch_out.len() != m * dl
        {
            return Err(format!(
                "dispatch_batch dim mismatch: m={m} sel={} z={} out={} dl={dl}",
                selected_per_tok.len(),
                z_batch.len(),
                y_lat_batch_out.len()
            ));
        }
        if m == 1 {
            return self.dispatch_m1(
                arena,
                layer,
                z_batch,
                selected_per_tok[0],
                y_lat_batch_out,
                accumulate,
                scratch,
                pool,
            );
        }
        let total_routes: usize = selected_per_tok.iter().map(|s| s.len()).sum();
        let mut batch_scratch = CpuMoeBatchScratch::new(dl, fe, m, total_routes.max(1))?;
        self.dispatch_batch_per_token_grouped(
            arena,
            layer,
            z_batch,
            m,
            selected_per_tok,
            y_lat_batch_out,
            accumulate,
            &mut batch_scratch,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_m1<'a>(
        &self,
        runner: &'a mut AsyncCpuMoeRunner,
        arena: &'a NemochonkCpuArena,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z: &[f32],
        experts: &[(usize, f32)],
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        runner.spawn_async_m1(
            arena,
            pool,
            layer,
            z,
            experts,
            self.precision,
            self.relu2_clamp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_m1_tiered<'a>(
        &self,
        runner: &'a mut AsyncCpuMoeRunner,
        arena: Option<&'a NemochonkCpuArena>,
        dax: Option<&'a OptaneDaxDirectStore>,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z: &[f32],
        experts: &[(usize, f32)],
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        runner.spawn_async_m1_tiered(
            arena,
            dax,
            pool,
            layer,
            z,
            experts,
            self.precision,
            self.relu2_clamp,
        )
    }

    pub fn join_async_m1(
        &self,
        guard: AsyncCpuMoeGuard<'_>,
        y_lat_dst: &mut [f32],
        accumulate: bool,
    ) -> Result<CpuMoeDispatchStats, String> {
        guard.join_into(y_lat_dst, accumulate)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_batch_grouped<'a>(
        &self,
        runner: &'a mut AsyncCpuMoeRunner,
        arena: &'a NemochonkCpuArena,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        routes: &[BatchExpertRoute],
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        runner.spawn_async_batch_grouped(
            arena,
            pool,
            layer,
            z_batch,
            m,
            routes,
            self.precision,
            self.relu2_clamp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_async_batch_grouped_tiered<'a>(
        &self,
        runner: &'a mut AsyncCpuMoeRunner,
        arena: Option<&'a NemochonkCpuArena>,
        dax: Option<&'a OptaneDaxDirectStore>,
        pool: Option<&'a PinnedWorkerPool>,
        layer: usize,
        z_batch: &[f32],
        m: usize,
        routes: &[BatchExpertRoute],
    ) -> Result<AsyncCpuMoeGuard<'a>, String> {
        runner.spawn_async_batch_grouped_tiered(
            arena,
            dax,
            pool,
            layer,
            z_batch,
            m,
            routes,
            self.precision,
            self.relu2_clamp,
        )
    }

    pub fn join_async_batch_grouped(
        &self,
        guard: AsyncCpuMoeGuard<'_>,
        y_lat_batch_dst: &mut [f32],
        accumulate: bool,
    ) -> Result<CpuMoeDispatchStats, String> {
        guard.join_into(y_lat_batch_dst, accumulate)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemochonkExpertProfiler {
    n_moe_layers: usize,
    n_expert: usize,
    block_to_moe: Vec<Option<usize>>,
    counts: Vec<u64>,
    total_evals: u64,
}

impl NemochonkExpertProfiler {
    pub fn new(cfg: &NemoChonkConfig) -> Result<Self, String> {
        let total_blocks = cfg.block_count();
        let mut block_to_moe = vec![None; total_blocks];
        let mut n_moe_layers = 0usize;
        for (il, slot) in block_to_moe.iter_mut().enumerate() {
            if cfg.is_moe_layer(il) {
                *slot = Some(n_moe_layers);
                n_moe_layers += 1;
            }
        }
        if n_moe_layers == 0 || cfg.n_expert == 0 {
            return Err(format!(
                "NemochonkExpertProfiler requires n_moe_layers > 0 and n_expert > 0 (got {n_moe_layers} x {})",
                cfg.n_expert
            ));
        }
        let len = n_moe_layers
            .checked_mul(cfg.n_expert)
            .ok_or_else(|| "NemochonkExpertProfiler counts length overflow".to_string())?;
        Ok(Self {
            n_moe_layers,
            n_expert: cfg.n_expert,
            block_to_moe,
            counts: vec![0u64; len],
            total_evals: 0,
        })
    }

    pub fn from_dims(n_moe_layers: usize, n_expert: usize) -> Result<Self, String> {
        if n_moe_layers == 0 || n_expert == 0 {
            return Err(format!(
                "NemochonkExpertProfiler requires n_moe_layers > 0 and n_expert > 0 (got {n_moe_layers} x {n_expert})"
            ));
        }
        let len = n_moe_layers
            .checked_mul(n_expert)
            .ok_or_else(|| "NemochonkExpertProfiler counts length overflow".to_string())?;
        Ok(Self {
            n_moe_layers,
            n_expert,
            block_to_moe: (0..n_moe_layers).map(Some).collect(),
            counts: vec![0u64; len],
            total_evals: 0,
        })
    }

    pub fn load(path: &Path, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let mut prof = Self::new(cfg)?;
        let counts = load_profile_counts_any(path, prof.n_moe_layers, prof.n_expert).ok_or_else(
            || {
                format!(
                    "failed to load TIEXPROF/STRP profile {} for {}x{}",
                    path.display(),
                    prof.n_moe_layers,
                    prof.n_expert
                )
            },
        )?;
        prof.total_evals = counts.iter().copied().fold(0u64, u64::saturating_add);
        prof.counts = counts;
        Ok(prof)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        save_expert_profile(path, self.n_moe_layers, self.n_expert, &self.counts)
    }

    #[inline]
    pub fn n_moe_layers(&self) -> usize {
        self.n_moe_layers
    }

    #[inline]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    #[inline]
    pub fn total_evals(&self) -> u64 {
        self.total_evals
    }

    #[inline]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    #[inline]
    pub fn moe_layer_of_block(&self, block_layer: usize) -> Option<usize> {
        self.block_to_moe.get(block_layer).copied().flatten()
    }

    pub fn reset(&mut self) {
        self.counts.fill(0);
        self.total_evals = 0;
    }

    pub fn record_moe_layer_eids(
        &mut self,
        moe_layer: usize,
        expert_ids: &[usize],
    ) -> Result<(), String> {
        if moe_layer >= self.n_moe_layers {
            return Err(format!(
                "NemochonkExpertProfiler moe_layer {moe_layer} >= n_moe_layers {}",
                self.n_moe_layers
            ));
        }
        let base = moe_layer * self.n_expert;
        for &eid in expert_ids {
            if eid >= self.n_expert {
                return Err(format!(
                    "NemochonkExpertProfiler eid {eid} >= n_expert {}",
                    self.n_expert
                ));
            }
            self.counts[base + eid] = self.counts[base + eid].saturating_add(1);
            self.total_evals = self.total_evals.saturating_add(1);
        }
        Ok(())
    }

    pub fn record_moe_layer_routing(
        &mut self,
        moe_layer: usize,
        selected: &[(usize, f32)],
    ) -> Result<(), String> {
        if moe_layer >= self.n_moe_layers {
            return Err(format!(
                "NemochonkExpertProfiler moe_layer {moe_layer} >= n_moe_layers {}",
                self.n_moe_layers
            ));
        }
        let base = moe_layer * self.n_expert;
        for &(eid, _) in selected {
            if eid >= self.n_expert {
                return Err(format!(
                    "NemochonkExpertProfiler eid {eid} >= n_expert {}",
                    self.n_expert
                ));
            }
            self.counts[base + eid] = self.counts[base + eid].saturating_add(1);
            self.total_evals = self.total_evals.saturating_add(1);
        }
        Ok(())
    }

    pub fn record_block_routing(
        &mut self,
        block_layer: usize,
        selected: &[(usize, f32)],
    ) -> Result<(), String> {
        let moe_layer = self.moe_layer_of_block(block_layer).ok_or_else(|| {
            format!("block_layer {block_layer} is not a LatentMoE layer in NemochonkExpertProfiler")
        })?;
        self.record_moe_layer_routing(moe_layer, selected)
    }

    pub fn record_block_batch_routes(
        &mut self,
        block_layer: usize,
        routes: &[BatchExpertRoute],
    ) -> Result<(), String> {
        let moe_layer = self.moe_layer_of_block(block_layer).ok_or_else(|| {
            format!("block_layer {block_layer} is not a LatentMoE layer in NemochonkExpertProfiler")
        })?;
        let base = moe_layer * self.n_expert;
        for r in routes {
            if r.expert_id >= self.n_expert {
                return Err(format!(
                    "NemochonkExpertProfiler eid {} >= n_expert {}",
                    r.expert_id, self.n_expert
                ));
            }
            self.counts[base + r.expert_id] = self.counts[base + r.expert_id].saturating_add(1);
            self.total_evals = self.total_evals.saturating_add(1);
        }
        Ok(())
    }

    pub fn merge_counts(&mut self, counts: &[u64]) -> Result<(), String> {
        if counts.len() != self.counts.len() {
            return Err(format!(
                "NemochonkExpertProfiler merge_counts len {} != expected {}",
                counts.len(),
                self.counts.len()
            ));
        }
        for (dst, &src) in self.counts.iter_mut().zip(counts.iter()) {
            *dst = dst.saturating_add(src);
            self.total_evals = self.total_evals.saturating_add(src);
        }
        Ok(())
    }

    pub fn merge_from(&mut self, other: &Self) -> Result<(), String> {
        if self.n_moe_layers != other.n_moe_layers || self.n_expert != other.n_expert {
            return Err(format!(
                "NemochonkExpertProfiler merge dims {}x{} != {}x{}",
                self.n_moe_layers, self.n_expert, other.n_moe_layers, other.n_expert
            ));
        }
        self.merge_counts(&other.counts)
    }

    pub fn estimated_vcache_hit_rate(&self, vram_slots_per_layer: usize) -> f64 {
        if self.total_evals == 0 || vram_slots_per_layer == 0 {
            return 0.0;
        }
        let top = vram_slots_per_layer.min(self.n_expert);
        let mut hits = 0u64;
        for ml in 0..self.n_moe_layers {
            let ranked = rank_layer_experts(&self.counts, ml, self.n_expert);
            let base = ml * self.n_expert;
            for &eid in ranked.iter().take(top) {
                hits = hits.saturating_add(self.counts[base + eid]);
            }
        }
        (hits as f64) / (self.total_evals as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MissCoexecConfig {
    pub min_misses_for_coexec: usize,
    pub max_gpu_fraction: f64,
    pub cpu_sparse_read_ratio: f64,
    pub pcie_launch_overhead_us: f64,
    pub mixer_overlap_us: f64,
}

impl Default for MissCoexecConfig {
    fn default() -> Self {
        Self {
            min_misses_for_coexec: 4,
            max_gpu_fraction: 0.50,
            cpu_sparse_read_ratio: 0.5625,
            pcie_launch_overhead_us: 15.0,
            mixer_overlap_us: 0.0,
        }
    }
}

impl MissCoexecConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.max_gpu_fraction.is_finite() || !(0.0..=1.0).contains(&self.max_gpu_fraction) {
            return Err(format!(
                "invalid MissCoexecConfig::max_gpu_fraction={}",
                self.max_gpu_fraction
            ));
        }
        if !self.cpu_sparse_read_ratio.is_finite()
            || self.cpu_sparse_read_ratio <= 0.0
            || self.cpu_sparse_read_ratio > 2.0
        {
            return Err(format!(
                "invalid MissCoexecConfig::cpu_sparse_read_ratio={}",
                self.cpu_sparse_read_ratio
            ));
        }
        if !self.pcie_launch_overhead_us.is_finite() || self.pcie_launch_overhead_us < 0.0 {
            return Err(format!(
                "invalid MissCoexecConfig::pcie_launch_overhead_us={}",
                self.pcie_launch_overhead_us
            ));
        }
        if !self.mixer_overlap_us.is_finite() || self.mixer_overlap_us < 0.0 {
            return Err(format!(
                "invalid MissCoexecConfig::mixer_overlap_us={}",
                self.mixer_overlap_us
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MissCoexecDecision {
    pub n_misses: usize,
    pub n_cpu: usize,
    pub n_gpu: usize,
    pub q_star: f64,
    pub est_cpu_us: f64,
    pub est_gpu_us: f64,
    pub est_makespan_us: f64,
}

impl MissCoexecDecision {
    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.n_cpu.saturating_add(self.n_gpu) != self.n_misses {
            return Err(format!(
                "MissCoexecDecision conservation violated: n_cpu={} + n_gpu={} != n_misses={}",
                self.n_cpu, self.n_gpu, self.n_misses
            ));
        }
        if !self.q_star.is_finite() || !(0.0..=1.0).contains(&self.q_star) {
            return Err(format!("MissCoexecDecision invalid q_star={}", self.q_star));
        }
        if !self.est_cpu_us.is_finite()
            || self.est_cpu_us < 0.0
            || !self.est_gpu_us.is_finite()
            || self.est_gpu_us < 0.0
            || !self.est_makespan_us.is_finite()
            || self.est_makespan_us < 0.0
        {
            return Err("MissCoexecDecision non-finite or negative timing estimate".to_string());
        }
        Ok(())
    }
}

pub fn plan_miss_coexec_with_config(
    n_misses: usize,
    pcie_eff_gb_s: f64,
    cpu_eff_gb_s: f64,
    expert_bytes: usize,
    cfg: &MissCoexecConfig,
) -> Result<MissCoexecDecision, String> {
    cfg.validate()?;
    let p_eff = if pcie_eff_gb_s.is_finite() && pcie_eff_gb_s > 0.0 {
        pcie_eff_gb_s
    } else {
        0.0
    };
    let c_eff = if cpu_eff_gb_s.is_finite() && cpu_eff_gb_s > 0.0 {
        cpu_eff_gb_s
    } else {
        0.0
    };
    let q_star = if p_eff + c_eff > 0.0 {
        (p_eff / (p_eff + c_eff)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if n_misses == 0 {
        return Ok(MissCoexecDecision {
            n_misses: 0,
            n_cpu: 0,
            n_gpu: 0,
            q_star,
            est_cpu_us: 0.0,
            est_gpu_us: 0.0,
            est_makespan_us: 0.0,
        });
    }

    let bytes_f = expert_bytes as f64;
    if p_eff == 0.0 || cfg.max_gpu_fraction == 0.0 {
        let est_cpu = if c_eff > 0.0 {
            (n_misses as f64) * bytes_f * cfg.cpu_sparse_read_ratio / (c_eff * 1_000.0)
        } else {
            0.0
        };
        return Ok(MissCoexecDecision {
            n_misses,
            n_cpu: n_misses,
            n_gpu: 0,
            q_star,
            est_cpu_us: est_cpu,
            est_gpu_us: 0.0,
            est_makespan_us: est_cpu.max(cfg.mixer_overlap_us),
        });
    }
    if c_eff == 0.0 {
        let est_gpu = cfg.pcie_launch_overhead_us + (n_misses as f64) * bytes_f / (p_eff * 1_000.0);
        return Ok(MissCoexecDecision {
            n_misses,
            n_cpu: 0,
            n_gpu: n_misses,
            q_star,
            est_cpu_us: 0.0,
            est_gpu_us: est_gpu,
            est_makespan_us: est_gpu + cfg.mixer_overlap_us,
        });
    }

    let cpu_per_expert_us = bytes_f * cfg.cpu_sparse_read_ratio / (c_eff * 1_000.0);
    let gpu_per_expert_us = bytes_f / (p_eff * 1_000.0);
    let cpu_only_us = (n_misses as f64) * cpu_per_expert_us;
    if n_misses < cfg.min_misses_for_coexec {
        return Ok(MissCoexecDecision {
            n_misses,
            n_cpu: n_misses,
            n_gpu: 0,
            q_star,
            est_cpu_us: cpu_only_us,
            est_gpu_us: 0.0,
            est_makespan_us: cpu_only_us.max(cfg.mixer_overlap_us),
        });
    }

    let max_k = (((n_misses as f64) * cfg.max_gpu_fraction).floor() as usize).min(n_misses);
    let mut best_k = 0usize;
    let mut best_cpu_us = cpu_only_us;
    let mut best_gpu_us = 0.0f64;
    let mut best_makespan = cpu_only_us.max(cfg.mixer_overlap_us);
    for k in 1..=max_k {
        let t_cpu = ((n_misses - k) as f64) * cpu_per_expert_us;
        let t_gpu = cfg.pcie_launch_overhead_us + (k as f64) * gpu_per_expert_us;
        let makespan = t_cpu.max(t_gpu + cfg.mixer_overlap_us);
        if makespan < best_makespan {
            best_k = k;
            best_cpu_us = t_cpu;
            best_gpu_us = t_gpu;
            best_makespan = makespan;
        }
    }

    Ok(MissCoexecDecision {
        n_misses,
        n_cpu: n_misses - best_k,
        n_gpu: best_k,
        q_star,
        est_cpu_us: best_cpu_us,
        est_gpu_us: best_gpu_us,
        est_makespan_us: best_makespan,
    })
}

pub fn plan_miss_coexec(
    n_misses: usize,
    pcie_eff_gb_s: f64,
    cpu_eff_gb_s: f64,
    expert_bytes: usize,
) -> MissCoexecDecision {
    let cfg = MissCoexecConfig::default();
    match plan_miss_coexec_with_config(n_misses, pcie_eff_gb_s, cpu_eff_gb_s, expert_bytes, &cfg) {
        Ok(d) => d,
        Err(_) => MissCoexecDecision {
            n_misses,
            n_cpu: n_misses,
            n_gpu: 0,
            q_star: 0.0,
            est_cpu_us: 0.0,
            est_gpu_us: 0.0,
            est_makespan_us: 0.0,
        },
    }
}

pub fn split_miss_experts_by_multiplicity(
    expert_counts: &[(usize, usize)],
    decision: &MissCoexecDecision,
) -> (Vec<usize>, Vec<usize>) {
    let mut sorted: Vec<(usize, usize)> = expert_counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = decision.n_gpu.min(sorted.len());
    let gpu_eids: Vec<usize> = sorted[..split].iter().map(|&(eid, _)| eid).collect();
    let cpu_eids: Vec<usize> = sorted[split..].iter().map(|&(eid, _)| eid).collect();
    (gpu_eids, cpu_eids)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_expert_group_batched_with_q8(
    expert: NemochonkArenaExpertView<'_>,
    z_all: &[f32],
    z_q8_all: &[BlockQ8_1],
    token_indices: &[usize],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    q8_scratch: &mut [BlockQ8_1],
    z_scratch: &mut [f32],
    inter_scratch: &mut [f32],
    out_rows: &mut [f32],
) -> Result<SparseWDownStats, String> {
    let gm = token_indices.len();
    if gm == 0 {
        return Ok(SparseWDownStats::default());
    }
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    let nb = dl / QK_MXFP4;
    if dl == 0 || dl % QK_MXFP4 != 0 {
        return Err(format!("eval_expert_group_batched invalid latent_dim={dl}"));
    }
    if out_rows.len() < gm * dl || inter_scratch.len() < gm * fe {
        return Err("eval_expert_group_batched scratch/out buffer too small".to_string());
    }
    if precision.uses_q8_1_input() {
        if q8_scratch.len() < gm * nb {
            return Err("eval_expert_group_batched q8_scratch too small".to_string());
        }
        for (k, &tok) in token_indices.iter().enumerate() {
            let off = tok
                .checked_mul(nb)
                .ok_or_else(|| "token_idx q8 offset overflow".to_string())?;
            if off + nb > z_q8_all.len() {
                return Err(format!(
                    "token_idx={tok} out of bounds for z_q8_all len={}",
                    z_q8_all.len()
                ));
            }
            q8_scratch[k * nb..(k + 1) * nb].copy_from_slice(&z_q8_all[off..off + nb]);
        }
        return eval_routed_expert_batch(
            expert,
            &[],
            &q8_scratch[..gm * nb],
            gm,
            precision,
            relu2_clamp,
            &mut inter_scratch[..gm * fe],
            &mut out_rows[..gm * dl],
        );
    }

    if z_scratch.len() < gm * dl {
        return Err("eval_expert_group_batched z_scratch too small".to_string());
    }
    for (k, &tok) in token_indices.iter().enumerate() {
        let off = tok
            .checked_mul(dl)
            .ok_or_else(|| "token_idx z offset overflow".to_string())?;
        if off + dl > z_all.len() {
            return Err(format!(
                "token_idx={tok} out of bounds for z_all len={}",
                z_all.len()
            ));
        }
        z_scratch[k * dl..(k + 1) * dl].copy_from_slice(&z_all[off..off + dl]);
    }
    eval_routed_expert_batch(
        expert,
        &z_scratch[..gm * dl],
        &[],
        gm,
        precision,
        relu2_clamp,
        &mut inter_scratch[..gm * fe],
        &mut out_rows[..gm * dl],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_expert_group_batched(
    expert: NemochonkArenaExpertView<'_>,
    z_all: &[f32],
    token_indices: &[usize],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    out_rows: &mut [f32],
) -> Result<SparseWDownStats, String> {
    let gm = token_indices.len();
    if gm == 0 {
        return Ok(SparseWDownStats::default());
    }
    let dl = expert.latent_dim;
    let fe = expert.inter_dim;
    if dl == 0 || dl % QK_MXFP4 != 0 {
        return Err(format!("eval_expert_group_batched invalid latent_dim={dl}"));
    }
    let nb = dl / QK_MXFP4;
    if out_rows.len() < gm * dl {
        return Err(format!(
            "eval_expert_group_batched out_rows len {} < {}",
            out_rows.len(),
            gm * dl
        ));
    }
    let mut z_sub = vec![0.0f32; gm * dl];
    for (k, &tok) in token_indices.iter().enumerate() {
        let off = tok
            .checked_mul(dl)
            .ok_or_else(|| "token_idx z offset overflow".to_string())?;
        if off + dl > z_all.len() {
            return Err(format!(
                "token_idx={tok} out of bounds for z_all len={}",
                z_all.len()
            ));
        }
        z_sub[k * dl..(k + 1) * dl].copy_from_slice(&z_all[off..off + dl]);
    }
    let mut q8_sub = if precision.uses_q8_1_input() {
        let mut q = vec![BlockQ8_1::default(); gm * nb];
        for k in 0..gm {
            quantize_row_q8_1(&z_sub[k * dl..(k + 1) * dl], &mut q[k * nb..(k + 1) * nb])?;
        }
        q
    } else {
        Vec::new()
    };
    let mut inter_sub = vec![0.0f32; gm * fe];
    let res = eval_routed_expert_batch(
        expert,
        &z_sub,
        &q8_sub,
        gm,
        precision,
        relu2_clamp,
        &mut inter_sub,
        &mut out_rows[..gm * dl],
    );
    q8_sub.clear();
    res
}

#[derive(Clone, Copy, Debug)]
pub struct SpanExpertGroup<'a> {
    pub expert_id: usize,
    pub token_indices: &'a [usize],
    pub token_weights: &'a [f32],
}

fn resolve_span_layer_dims(
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    layer: usize,
    groups: &[SpanExpertGroup<'_>],
) -> Result<Option<(usize, usize)>, String> {
    if arena.is_none() && dax.is_none() {
        return Err("span expert group evaluation requires arena or dax".to_string());
    }
    if let Some(first) = groups.first() {
        let view = lookup_tiered_expert(arena, dax, layer, first.expert_id)?;
        let dims = match view {
            TieredExpertView::ZoneA(v) => (v.latent_dim, v.inter_dim),
            TieredExpertView::OptaneDax(c) => (c.latent_dim, c.inter_dim),
        };
        return Ok(Some(dims));
    }
    Ok(arena
        .and_then(|a| a.layer_dims(layer))
        .or_else(|| dax.and_then(|d| d.layer_dims(layer))))
}

#[allow(clippy::too_many_arguments)]
pub fn eval_span_expert_groups_parallel(
    pool: Option<&PinnedWorkerPool>,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    layer: usize,
    z_span: &[f32],
    span_len: usize,
    groups: &[SpanExpertGroup<'_>],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    y_span_out: &mut [f32],
) -> Result<CpuMoeDispatchStats, String> {
    if span_len == 0 {
        return Ok(CpuMoeDispatchStats::default());
    }
    let Some((dl, _fe)) = resolve_span_layer_dims(arena, dax, layer, groups)? else {
        y_span_out.fill(0.0);
        return Ok(CpuMoeDispatchStats::default());
    };
    let need_y = span_len
        .checked_mul(dl)
        .ok_or_else(|| "eval_span_expert_groups_parallel output len overflow".to_string())?;
    if y_span_out.len() < need_y {
        return Err(format!(
            "eval_span_expert_groups_parallel y_span_out len {} < {need_y}",
            y_span_out.len()
        ));
    }
    y_span_out[..need_y].fill(0.0);
    accumulate_span_expert_groups_parallel(
        pool,
        arena,
        dax,
        layer,
        z_span,
        span_len,
        groups,
        precision,
        relu2_clamp,
        y_span_out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn accumulate_span_expert_groups_parallel(
    pool: Option<&PinnedWorkerPool>,
    arena: Option<&NemochonkCpuArena>,
    dax: Option<&OptaneDaxDirectStore>,
    layer: usize,
    z_span: &[f32],
    span_len: usize,
    groups: &[SpanExpertGroup<'_>],
    precision: CpuMoePrecision,
    relu2_clamp: f32,
    y_span_out: &mut [f32],
) -> Result<CpuMoeDispatchStats, String> {
    if span_len == 0 || groups.is_empty() {
        return Ok(CpuMoeDispatchStats::default());
    }
    let (dl, fe) = resolve_span_layer_dims(arena, dax, layer, groups)?
        .ok_or_else(|| "accumulate_span_expert_groups_parallel missing layer dims".to_string())?;
    if dl == 0 || dl % QK_MXFP4 != 0 {
        return Err(format!(
            "accumulate_span_expert_groups_parallel invalid latent_dim={dl}"
        ));
    }
    let nb = dl / QK_MXFP4;
    let need_z = span_len
        .checked_mul(dl)
        .ok_or_else(|| "span z len overflow".to_string())?;
    if z_span.len() < need_z || y_span_out.len() < need_z {
        return Err("accumulate_span_expert_groups_parallel z_span/y_span_out too small".to_string());
    }

    let mut group_offsets = Vec::with_capacity(groups.len() + 1);
    group_offsets.push(0usize);
    let mut total_evals = 0usize;
    let mut max_gm = 0usize;
    for g in groups {
        if g.token_indices.len() != g.token_weights.len() {
            return Err(format!(
                "SpanExpertGroup eid={} token_indices len {} != token_weights len {}",
                g.expert_id,
                g.token_indices.len(),
                g.token_weights.len()
            ));
        }
        for &tok in g.token_indices {
            if tok >= span_len {
                return Err(format!(
                    "SpanExpertGroup eid={} token_idx={tok} >= span_len={span_len}",
                    g.expert_id
                ));
            }
        }
        total_evals = total_evals
            .checked_add(g.token_indices.len())
            .ok_or_else(|| "span total_evals overflow".to_string())?;
        max_gm = max_gm.max(g.token_indices.len());
        group_offsets.push(total_evals);
    }
    if total_evals == 0 {
        return Ok(CpuMoeDispatchStats::default());
    }

    let exec = match pool {
        Some(p) => ParExec::Pool(p),
        None => ParExec::Serial,
    };

    let all_q8 = if precision.uses_q8_1_input() {
        let mut q = vec![BlockQ8_1::default(); span_len * nb];
        if exec.n_threads() > 1 && span_len >= 16 {
            struct ParQuantCtx<'a> {
                z_span: &'a [f32],
                dl: usize,
                nb: usize,
                q8_ptr: SyncMutPtr<BlockQ8_1>,
            }
            fn worker_quant(ctx: &ParQuantCtx<'_>, tok: usize) {
                let src = &ctx.z_span[tok * ctx.dl..(tok + 1) * ctx.dl];
                // SAFETY: Unique tok in 0..span_len owns disjoint [tok*nb .. (tok+1)*nb] in all_q8.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(ctx.q8_ptr.0.add(tok * ctx.nb), ctx.nb)
                };
                let _ = quantize_row_q8_1(src, dst);
            }
            let qctx = ParQuantCtx {
                z_span,
                dl,
                nb,
                q8_ptr: SyncMutPtr(q.as_mut_ptr()),
            };
            exec.parallel_for(span_len, &qctx, worker_quant);
        } else {
            for tok in 0..span_len {
                quantize_row_q8_1(
                    &z_span[tok * dl..(tok + 1) * dl],
                    &mut q[tok * nb..(tok + 1) * nb],
                )?;
            }
        }
        q
    } else {
        Vec::new()
    };

    let n_groups = groups.len();
    let mut group_out = vec![0.0f32; total_evals * dl];
    let mut group_stats = vec![SparseWDownStats::default(); n_groups];
    let mut group_tier = vec![TierMeta::default(); n_groups];
    let mut group_errs: Vec<Option<String>> = (0..n_groups).map(|_| None).collect();

    if exec.n_threads() > 1 && n_groups > 1 {
        let n_slots = exec.n_threads().min(64).min(n_groups);
        let init_mask = if n_slots == 64 {
            u64::MAX
        } else {
            (1u64 << n_slots) - 1
        };
        let mut slot_z = if precision.uses_q8_1_input() {
            Vec::new()
        } else {
            vec![0.0f32; n_slots * max_gm * dl]
        };
        let mut slot_q8 = if precision.uses_q8_1_input() {
            vec![BlockQ8_1::default(); n_slots * max_gm * nb]
        } else {
            Vec::new()
        };
        let mut slot_inter = vec![0.0f32; n_slots * max_gm * fe];

        struct SpanSlotLease<'a> {
            mask: &'a AtomicU64,
            bit: u64,
        }

        impl Drop for SpanSlotLease<'_> {
            fn drop(&mut self) {
                self.mask.fetch_or(self.bit, Ordering::Release);
            }
        }

        let has_dax = dax.is_some();
        let mut work_order: Vec<usize> = (0..n_groups).collect();
        work_order.sort_unstable_by(|&a, &b| {
            let opt_a =
                has_dax && !arena.is_some_and(|ar| ar.contains_expert(layer, groups[a].expert_id));
            let opt_b =
                has_dax && !arena.is_some_and(|ar| ar.contains_expert(layer, groups[b].expert_id));
            opt_b
                .cmp(&opt_a)
                .then_with(|| groups[b].token_indices.len().cmp(&groups[a].token_indices.len()))
                .then_with(|| groups[a].expert_id.cmp(&groups[b].expert_id))
                .then_with(|| a.cmp(&b))
        });

        struct ParSpanCtx<'a> {
            arena: Option<&'a NemochonkCpuArena>,
            dax: Option<&'a OptaneDaxDirectStore>,
            layer: usize,
            z_span: &'a [f32],
            all_q8: &'a [BlockQ8_1],
            groups: &'a [SpanExpertGroup<'a>],
            work_order: &'a [usize],
            group_offsets: &'a [usize],
            precision: CpuMoePrecision,
            relu2_clamp: f32,
            dl: usize,
            fe: usize,
            nb: usize,
            max_gm: usize,
            free_slots: AtomicU64,
            slot_z_ptr: SyncMutPtr<f32>,
            slot_q8_ptr: SyncMutPtr<BlockQ8_1>,
            slot_inter_ptr: SyncMutPtr<f32>,
            out_ptr: SyncMutPtr<f32>,
            stats_ptr: SyncMutPtr<SparseWDownStats>,
            tier_ptr: SyncMutPtr<TierMeta>,
            errs_ptr: SyncMutPtr<Option<String>>,
        }

        fn worker_span(ctx: &ParSpanCtx<'_>, work_idx: usize) {
            let g_idx = ctx.work_order[work_idx];
            let g = ctx.groups[g_idx];
            let gm = g.token_indices.len();
            if gm == 0 {
                return;
            }
            let off = ctx.group_offsets[g_idx];
            let mut cur = ctx.free_slots.load(Ordering::Relaxed);
            let (slot, lease) = loop {
                if cur == 0 {
                    core::hint::spin_loop();
                    cur = ctx.free_slots.load(Ordering::Relaxed);
                    continue;
                }
                let s_idx = cur.trailing_zeros() as usize;
                let bit = 1u64 << s_idx;
                match ctx.free_slots.compare_exchange_weak(
                    cur,
                    cur & !bit,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        break (
                            s_idx,
                            SpanSlotLease {
                                mask: &ctx.free_slots,
                                bit,
                            },
                        );
                    }
                    Err(next) => cur = next,
                }
            };

            let eval_res = {
                // SAFETY: Unique g_idx owns disjoint group_out[off*dl..(off+gm)*dl]; SpanSlotLease grants exclusive access to slot scratch.
                let (z_sub, q8_sub, inter_sub, out_sub) = unsafe {
                    let z_s: &mut [f32] = if ctx.precision.uses_q8_1_input() {
                        &mut []
                    } else {
                        core::slice::from_raw_parts_mut(
                            ctx.slot_z_ptr.0.add(slot * ctx.max_gm * ctx.dl),
                            gm * ctx.dl,
                        )
                    };
                    let q_s: &mut [BlockQ8_1] = if ctx.precision.uses_q8_1_input() {
                        core::slice::from_raw_parts_mut(
                            ctx.slot_q8_ptr.0.add(slot * ctx.max_gm * ctx.nb),
                            gm * ctx.nb,
                        )
                    } else {
                        &mut []
                    };
                    let i_s = core::slice::from_raw_parts_mut(
                        ctx.slot_inter_ptr.0.add(slot * ctx.max_gm * ctx.fe),
                        gm * ctx.fe,
                    );
                    let o_s = core::slice::from_raw_parts_mut(
                        ctx.out_ptr.0.add(off * ctx.dl),
                        gm * ctx.dl,
                    );
                    (z_s, q_s, i_s, o_s)
                };

                match lookup_tiered_expert(ctx.arena, ctx.dax, ctx.layer, g.expert_id) {
                    Ok(view) => {
                        if ctx.precision.uses_q8_1_input() {
                            for (k, &tok) in g.token_indices.iter().enumerate() {
                                q8_sub[k * ctx.nb..(k + 1) * ctx.nb]
                                    .copy_from_slice(&ctx.all_q8[tok * ctx.nb..(tok + 1) * ctx.nb]);
                            }
                        } else {
                            for (k, &tok) in g.token_indices.iter().enumerate() {
                                z_sub[k * ctx.dl..(k + 1) * ctx.dl]
                                    .copy_from_slice(&ctx.z_span[tok * ctx.dl..(tok + 1) * ctx.dl]);
                            }
                        }
                        match view {
                            TieredExpertView::ZoneA(v) => {
                                let wup_b = v.w_up_r4.len() * core::mem::size_of::<BlockMxfp4R4>();
                                eval_routed_expert_batch(
                                    v,
                                    z_sub,
                                    q8_sub,
                                    gm,
                                    ctx.precision,
                                    ctx.relu2_clamp,
                                    inter_sub,
                                    out_sub,
                                )
                                .map(|st| {
                                    (
                                        st,
                                        TierMeta {
                                            wup_bytes: wup_b,
                                            raw_wdown_bytes: 0,
                                            is_optane: false,
                                        },
                                    )
                                })
                            }
                            TieredExpertView::OptaneDax(cold) => {
                                let wup_b = cold.raw_w_up.len();
                                eval_cold_dax_expert_batch(
                                    cold,
                                    z_sub,
                                    q8_sub,
                                    gm,
                                    ctx.precision,
                                    ctx.relu2_clamp,
                                    inter_sub,
                                    out_sub,
                                )
                                .map(|(st, raw_dn_b)| {
                                    (
                                        st,
                                        TierMeta {
                                            wup_bytes: wup_b,
                                            raw_wdown_bytes: raw_dn_b,
                                            is_optane: true,
                                        },
                                    )
                                })
                            }
                        }
                    }
                    Err(e) => Err(e),
                }
            };
            drop(lease);
            match eval_res {
                Ok((st, tm)) => {
                    // SAFETY: Unique g_idx owns stats_ptr[g_idx] and tier_ptr[g_idx].
                    unsafe {
                        *ctx.stats_ptr.0.add(g_idx) = st;
                        *ctx.tier_ptr.0.add(g_idx) = tm;
                    }
                }
                Err(e) => {
                    // SAFETY: Unique g_idx owns errs_ptr[g_idx].
                    unsafe {
                        *ctx.errs_ptr.0.add(g_idx) = Some(e);
                    }
                }
            }
        }

        let sctx = ParSpanCtx {
            arena,
            dax,
            layer,
            z_span,
            all_q8: &all_q8,
            groups,
            work_order: &work_order,
            group_offsets: &group_offsets,
            precision,
            relu2_clamp,
            dl,
            fe,
            nb,
            max_gm,
            free_slots: AtomicU64::new(init_mask),
            slot_z_ptr: SyncMutPtr(slot_z.as_mut_ptr()),
            slot_q8_ptr: SyncMutPtr(slot_q8.as_mut_ptr()),
            slot_inter_ptr: SyncMutPtr(slot_inter.as_mut_ptr()),
            out_ptr: SyncMutPtr(group_out.as_mut_ptr()),
            stats_ptr: SyncMutPtr(group_stats.as_mut_ptr()),
            tier_ptr: SyncMutPtr(group_tier.as_mut_ptr()),
            errs_ptr: SyncMutPtr(group_errs.as_mut_ptr()),
        };
        exec.parallel_for(n_groups, &sctx, worker_span);
        for e in &mut group_errs {
            if let Some(err) = e.take() {
                return Err(err);
            }
        }
    } else {
        let mut z_sub = if precision.uses_q8_1_input() {
            Vec::new()
        } else {
            vec![0.0f32; max_gm * dl]
        };
        let mut q8_sub = if precision.uses_q8_1_input() {
            vec![BlockQ8_1::default(); max_gm * nb]
        } else {
            Vec::new()
        };
        let mut inter_sub = vec![0.0f32; max_gm * fe];
        for (g_idx, g) in groups.iter().enumerate() {
            let gm = g.token_indices.len();
            if gm == 0 {
                continue;
            }
            let off = group_offsets[g_idx];
            let view = lookup_tiered_expert(arena, dax, layer, g.expert_id)?;
            if precision.uses_q8_1_input() {
                for (k, &tok) in g.token_indices.iter().enumerate() {
                    q8_sub[k * nb..(k + 1) * nb]
                        .copy_from_slice(&all_q8[tok * nb..(tok + 1) * nb]);
                }
            } else {
                for (k, &tok) in g.token_indices.iter().enumerate() {
                    z_sub[k * dl..(k + 1) * dl]
                        .copy_from_slice(&z_span[tok * dl..(tok + 1) * dl]);
                }
            }
            let z_slice: &[f32] = if precision.uses_q8_1_input() {
                &[]
            } else {
                &z_sub[..gm * dl]
            };
            let q8_slice: &[BlockQ8_1] = if precision.uses_q8_1_input() {
                &q8_sub[..gm * nb]
            } else {
                &[]
            };
            let out_sub = &mut group_out[off * dl..(off + gm) * dl];
            match view {
                TieredExpertView::ZoneA(v) => {
                    let wup_b = v.w_up_r4.len() * core::mem::size_of::<BlockMxfp4R4>();
                    group_stats[g_idx] = eval_routed_expert_batch(
                        v,
                        z_slice,
                        q8_slice,
                        gm,
                        precision,
                        relu2_clamp,
                        &mut inter_sub[..gm * fe],
                        out_sub,
                    )?;
                    group_tier[g_idx] = TierMeta {
                        wup_bytes: wup_b,
                        raw_wdown_bytes: 0,
                        is_optane: false,
                    };
                }
                TieredExpertView::OptaneDax(cold) => {
                    let wup_b = cold.raw_w_up.len();
                    let (st, raw_dn_b) = eval_cold_dax_expert_batch(
                        cold,
                        z_slice,
                        q8_slice,
                        gm,
                        precision,
                        relu2_clamp,
                        &mut inter_sub[..gm * fe],
                        out_sub,
                    )?;
                    group_stats[g_idx] = st;
                    group_tier[g_idx] = TierMeta {
                        wup_bytes: wup_b,
                        raw_wdown_bytes: raw_dn_b,
                        is_optane: true,
                    };
                }
            }
        }
    }
    drop(all_q8);

    let mut tok_offsets = vec![0usize; span_len + 1];
    for g in groups {
        for &tok in g.token_indices {
            tok_offsets[tok + 1] += 1;
        }
    }
    for t in 0..span_len {
        tok_offsets[t + 1] += tok_offsets[t];
    }
    let mut tok_cursors = tok_offsets[..span_len].to_vec();
    let mut scatter_order = vec![(0usize, 0usize, 0.0f32); total_evals];
    for (g_idx, g) in groups.iter().enumerate() {
        let off = group_offsets[g_idx];
        for (k, (&tok, &w)) in g.token_indices.iter().zip(g.token_weights.iter()).enumerate() {
            let c = tok_cursors[tok];
            scatter_order[c] = (g.expert_id, off + k, w);
            tok_cursors[tok] = c + 1;
        }
    }

    if exec.n_threads() > 1 && span_len >= 16 {
        struct ParSpanScatterCtx<'a> {
            tok_offsets: &'a [usize],
            group_out: &'a [f32],
            dl: usize,
            scatter_ptr: SyncMutPtr<(usize, usize, f32)>,
            out_ptr: SyncMutPtr<f32>,
        }
        fn worker_span_scatter(ctx: &ParSpanScatterCtx<'_>, tok: usize) {
            let start = ctx.tok_offsets[tok];
            let end = ctx.tok_offsets[tok + 1];
            if start == end {
                return;
            }
            // SAFETY: Unique tok in 0..span_len owns disjoint scatter_order[start..end] and y_span_out[tok*dl..(tok+1)*dl].
            let (bucket, dst) = unsafe {
                (
                    core::slice::from_raw_parts_mut(ctx.scatter_ptr.0.add(start), end - start),
                    core::slice::from_raw_parts_mut(ctx.out_ptr.0.add(tok * ctx.dl), ctx.dl),
                )
            };
            bucket.sort_unstable_by_key(|&(eid, pos, _)| (eid, pos));
            for &(_, pos, weight) in bucket.iter() {
                let src = &ctx.group_out[pos * ctx.dl..(pos + 1) * ctx.dl];
                axpy_f32(dst, src, weight);
            }
        }
        let sc_ctx = ParSpanScatterCtx {
            tok_offsets: &tok_offsets,
            group_out: &group_out,
            dl,
            scatter_ptr: SyncMutPtr(scatter_order.as_mut_ptr()),
            out_ptr: SyncMutPtr(y_span_out.as_mut_ptr()),
        };
        exec.parallel_for(span_len, &sc_ctx, worker_span_scatter);
    } else {
        for tok in 0..span_len {
            let start = tok_offsets[tok];
            let end = tok_offsets[tok + 1];
            if start == end {
                continue;
            }
            let bucket = &mut scatter_order[start..end];
            bucket.sort_unstable_by_key(|&(eid, pos, _)| (eid, pos));
            let dst = &mut y_span_out[tok * dl..(tok + 1) * dl];
            for &(_, pos, weight) in bucket.iter() {
                let src = &group_out[pos * dl..(pos + 1) * dl];
                axpy_f32(dst, src, weight);
            }
        }
    }

    let mut agg = CpuMoeDispatchStats {
        experts_evaluated: total_evals,
        tokens_evaluated: span_len,
        ..CpuMoeDispatchStats::default()
    };
    for (g_idx, g) in groups.iter().enumerate() {
        let gm = g.token_indices.len();
        if gm == 0 {
            continue;
        }
        let st = group_stats[g_idx];
        let tm = group_tier[g_idx];
        agg.wdown_stats.total_cols += st.total_cols;
        agg.wdown_stats.active_cols += st.active_cols;
        agg.wdown_stats.skipped_cols += st.skipped_cols;
        agg.wdown_stats.bytes_read += st.bytes_read;
        agg.wdown_stats.dense_bytes += st.dense_bytes;
        agg.wup_bytes_read += tm.wup_bytes;
        if tm.is_optane {
            agg.optane_hits += gm;
            agg.optane_bytes_read += tm.wup_bytes.saturating_add(tm.raw_wdown_bytes);
        } else {
            agg.zone_a_experts += gm;
            agg.zone_a_bytes_read += tm.wup_bytes.saturating_add(st.bytes_read);
        }
    }
    if agg.optane_hits > 0 {
        if let Some(store) = dax {
            store.record_cold_read(agg.optane_hits, agg.optane_bytes_read);
        }
    }
    Ok(agg)
}
