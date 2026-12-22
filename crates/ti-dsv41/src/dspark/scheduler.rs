use std::collections::BTreeMap;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;
use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use crate::kv::DSV41_MAX_SPEC_M;
use crate::suffix::{SuffixDraftPlan, SuffixDrafter, VerifyCostModel};
use super::config::DSPARK_BLOCK_SIZE;

#[derive(Clone, Debug)]
pub struct LiveVerifyCostTracker {
    pub ema_ms: [f32; DSV41_MAX_SPEC_M + 1],
    pub samples: [u32; DSV41_MAX_SPEC_M + 1],
}

impl LiveVerifyCostTracker {
    pub fn new(t1_ms: f32) -> Self {
        let base = t1_ms.max(1.0);
        let mut ema_ms = [0.0f32; DSV41_MAX_SPEC_M + 1];
        let mut m = 1usize;
        while m <= DSV41_MAX_SPEC_M {
            ema_ms[m] = base * (1.0 + 0.50 * ((m - 1) as f32));
            m += 1;
        }
        Self {
            ema_ms,
            samples: [0; DSV41_MAX_SPEC_M + 1],
        }
    }

    pub fn observe_ms(&mut self, m: usize, elapsed_ms: f32) {
        if m == 0 || m > DSV41_MAX_SPEC_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.1 {
            return;
        }
        let n = self.samples[m];
        if n == 0 {
            self.ema_ms[m] = elapsed_ms;
            if m == 1 {
                let mut k = 2usize;
                while k <= DSV41_MAX_SPEC_M {
                    if self.samples[k] == 0 {
                        self.ema_ms[k] = elapsed_ms * (1.0 + 0.50 * ((k - 1) as f32));
                    }
                    k += 1;
                }
            }
        } else {
            let alpha = if n < 4 { 0.35 } else { 0.15 };
            self.ema_ms[m] = (1.0 - alpha) * self.ema_ms[m] + alpha * elapsed_ms;
        }
        self.samples[m] = n.saturating_add(1);
    }

    pub fn rescale_ratios_after_t1_update(&mut self, prev_t1: f32) {
        let new_t1 = self.ema_ms[1];
        if !prev_t1.is_finite() || prev_t1 <= 0.1 || !new_t1.is_finite() || new_t1 <= 0.1 {
            return;
        }
        let scale = (new_t1 / prev_t1).clamp(0.5, 2.0);
        let mut k = 2usize;
        while k <= DSV41_MAX_SPEC_M {
            if self.samples[k] > 0 {
                let scaled = self.ema_ms[k] * scale;
                if scaled.is_finite() {
                    self.ema_ms[k] = scaled.max(new_t1);
                }
            } else {
                self.ema_ms[k] = new_t1 * (1.0 + 0.50 * ((k - 1) as f32));
            }
            k += 1;
        }
    }

    #[inline]
    pub fn cost_ms(&self, m: usize) -> f32 {
        let idx = m.clamp(1, DSV41_MAX_SPEC_M);
        self.ema_ms[idx].max(1.0)
    }

    pub fn prior_ratios_from_model(model: &VerifyCostModel) -> [f32; DSV41_MAX_SPEC_M + 1] {
        let t1 = model.cost_ms(1).max(1.0);
        let mut ratios = [1.0f32; DSV41_MAX_SPEC_M + 1];
        let mut m = 2usize;
        while m <= DSV41_MAX_SPEC_M {
            ratios[m] = (model.cost_ms(m) / t1).max(1.02);
            m += 1;
        }
        ratios
    }

    pub fn new_with_regime_priors(model: &VerifyCostModel) -> Self {
        let mut ema_ms = [0.0f32; DSV41_MAX_SPEC_M + 1];
        let mut m = 1usize;
        while m <= DSV41_MAX_SPEC_M {
            ema_ms[m] = model.cost_ms(m).max(1.0);
            m += 1;
        }
        Self {
            ema_ms,
            samples: [0; DSV41_MAX_SPEC_M + 1],
        }
    }

    pub fn observe_m1_guarded(
        &mut self,
        elapsed_ms: f32,
        prior_ratios: &[f32; DSV41_MAX_SPEC_M + 1],
    ) {
        if !elapsed_ms.is_finite() || elapsed_ms <= 0.1 {
            return;
        }
        let n = self.samples[1];
        let prev_t1 = self.ema_ms[1].max(1.0);
        if n == 0 {
            let clamped = elapsed_ms.clamp(5.0, 250.0);
            self.ema_ms[1] = clamped;
            let mut k = 2usize;
            while k <= DSV41_MAX_SPEC_M {
                if self.samples[k] == 0 {
                    self.ema_ms[k] = clamped * prior_ratios[k].max(1.02);
                }
                k += 1;
            }
        } else {
            let clamped = elapsed_ms.clamp(prev_t1 * 0.50, prev_t1 * 1.80);
            let alpha = if n < 4 { 0.25 } else { 0.15 };
            let new_t1 = ((1.0 - alpha) * prev_t1 + alpha * clamped).max(1.0);
            self.ema_ms[1] = new_t1;
            let scale = (new_t1 / prev_t1).clamp(0.5, 2.0);
            let mut k = 2usize;
            while k <= DSV41_MAX_SPEC_M {
                if self.samples[k] > 0 {
                    let scaled = self.ema_ms[k] * scale;
                    if scaled.is_finite() {
                        self.ema_ms[k] = scaled.max(new_t1 * 1.02);
                    }
                } else {
                    self.ema_ms[k] = new_t1 * prior_ratios[k].max(1.02);
                }
                k += 1;
            }
        }
        self.samples[1] = n.saturating_add(1);
    }

    pub fn observe_verify_guarded(
        &mut self,
        m: usize,
        elapsed_ms: f32,
        prior_ratios: &[f32; DSV41_MAX_SPEC_M + 1],
    ) {
        if m < 2 || m > DSV41_MAX_SPEC_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.1 {
            return;
        }
        let t1 = self.cost_ms(1);
        let prior = t1 * prior_ratios[m].max(1.02);
        let obs = elapsed_ms.clamp(t1 * 1.02, prior * 1.35);
        let n = self.samples[m];
        if n == 0 {
            self.ema_ms[m] = 0.50 * prior + 0.50 * obs;
        } else {
            let alpha = if n < 4 { 0.30 } else { 0.15 };
            self.ema_ms[m] = (1.0 - alpha) * self.ema_ms[m] + alpha * obs;
        }
        self.samples[m] = n.saturating_add(1);
    }
}

#[derive(Clone, Debug)]
pub struct DsparkConfidenceScheduler {
    pub cost_model: VerifyCostModel,
    pub draft_ms: f32,
    pub min_speedup: f32,
    pub p_min_early_stop: f32,
    pub conf_calib: f32,
}

impl DsparkConfidenceScheduler {
    pub fn regime_a() -> Self {
        Self {
            cost_model: VerifyCostModel::tiberius_regime_a(),
            draft_ms: 12.5,
            min_speedup: 1.02,
            p_min_early_stop: 0.35,
            conf_calib: 1.0,
        }
    }

    pub fn regime_b() -> Self {
        Self {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            draft_ms: 5.0,
            min_speedup: 1.02,
            p_min_early_stop: 0.30,
            conf_calib: 1.0,
        }
    }

    pub fn should_continue_markov_step(
        &self,
        step_idx: usize,
        raw_conf: f32,
        prev_survival: f32,
    ) -> bool {
        if step_idx >= DSPARK_BLOCK_SIZE {
            return false;
        }
        let c = (raw_conf * self.conf_calib).clamp(0.0, 1.0);
        if c < self.p_min_early_stop {
            return false;
        }
        let new_surv = prev_survival * c;
        let rem_steps = DSPARK_BLOCK_SIZE - step_idx;
        let opt_expected_gain = new_surv * (rem_steps as f32);
        opt_expected_gain >= 0.15
    }

    pub fn select_optimal_k(&self, raw_confs: &[f32]) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        self.cost_model
            .optimal_k(&cal[..n], self.draft_ms, self.min_speedup)
    }

    pub fn select_post_draft_k(&self, raw_confs: &[f32]) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        let t1 = self.cost_model.cost_ms(1);
        let draft_ms = self.draft_ms.max(0.0);
        let mut best_k = 0usize;
        let mut best_amort_tps = 0.0f32;
        let mut best_sunk_sp = 1.0f32;
        let mut expected = 1.0f32;
        let mut survival = 1.0f32;
        for k in 1..=n {
            survival *= cal[k - 1];
            expected += survival;
            let v_ms = self.cost_model.cost_ms(k + 1);
            let sunk_sp = (expected / v_ms) * t1;
            if sunk_sp >= 1.0 {
                let amort_tps = expected / (draft_ms + v_ms);
                if amort_tps > best_amort_tps {
                    best_amort_tps = amort_tps;
                    best_k = k;
                    best_sunk_sp = sunk_sp;
                }
            }
        }
        if best_k > 0 {
            (best_k, best_sunk_sp)
        } else if n >= 2 && cal[0] >= 0.65 && cal[1] >= 0.55 {
            let exp = 1.0 + cal[0] + cal[0] * cal[1];
            (2, exp * t1 / self.cost_model.cost_ms(3))
        } else if cal[0] >= 0.55 {
            (1, (1.0 + cal[0]) * t1 / self.cost_model.cost_ms(2))
        } else {
            (0, 1.0)
        }
    }

    pub fn select_live_post_draft_k(
        &self,
        raw_confs: &[f32],
        live_costs: &LiveVerifyCostTracker,
    ) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        let t1 = live_costs.cost_ms(1);
        let draft_ms = self.draft_ms.max(0.0);
        let mut best_k = 0usize;
        let mut best_amort_tps = 0.0f32;
        let mut best_sunk_sp = 1.0f32;
        let mut expected = 1.0f32;
        let mut survival = 1.0f32;
        for k in 1..=n {
            survival *= cal[k - 1];
            expected += survival;
            let v_ms = live_costs.cost_ms(k + 1);
            let sunk_sp = (expected / v_ms) * t1;
            if sunk_sp >= 1.02 {
                let amort_tps = expected / (draft_ms + v_ms);
                if amort_tps > best_amort_tps {
                    best_amort_tps = amort_tps;
                    best_k = k;
                    best_sunk_sp = sunk_sp;
                }
            }
        }
        if best_k > 0 {
            (best_k, best_sunk_sp)
        } else {
            (0, 1.0)
        }
    }

    pub fn can_reach_live_roi_from_step0(
        &self,
        raw_conf0: f32,
        max_k: usize,
        live_costs: &LiveVerifyCostTracker,
    ) -> bool {
        let c0 = (raw_conf0 * self.conf_calib).clamp(0.0, 1.0);
        let t1 = live_costs.cost_ms(1);
        let lim = max_k.min(DSPARK_BLOCK_SIZE);
        for k in 1..=lim {
            let opt_expected = 1.0 + c0 * (k as f32);
            let v_ms = live_costs.cost_ms(k + 1);
            if (opt_expected / v_ms) * t1 >= 1.02 {
                return true;
            }
        }
        false
    }

    pub fn observe_draft_ms(&mut self, draft_elapsed_ms: f32) {
        if draft_elapsed_ms.is_finite() && draft_elapsed_ms > 0.0 {
            let clamped = draft_elapsed_ms.clamp(1.5, 25.0);
            self.draft_ms = (0.85 * self.draft_ms + 0.15 * clamped).clamp(1.5, 25.0);
        }
    }

    pub fn observe_step(
        &mut self,
        draft_elapsed_ms: f32,
        verify_m: usize,
        verify_elapsed_ms: f32,
        used_confs: &[f32],
        accepted_draft: usize,
    ) {
        if draft_elapsed_ms.is_finite() && draft_elapsed_ms > 0.0 {
            self.draft_ms = 0.90 * self.draft_ms + 0.10 * draft_elapsed_ms;
        }
        self.cost_model.observe_ms(verify_m, verify_elapsed_ms);
        if !used_confs.is_empty() {
            let pred = (VerifyCostModel::expected_tokens(used_confs, used_confs.len()) - 1.0)
                .max(0.05);
            let ratio = (accepted_draft as f32 / pred).clamp(0.45, 1.35);
            self.conf_calib = (0.90 * self.conf_calib + 0.10 * ratio).clamp(0.60, 1.15);
        }
    }
}

#[derive(Clone, Debug)]
pub struct TargetEntropyGate {
    pub high_entropy_nats: f32,
    pub wake_entropy_nats: f32,
    pub wake_streak_required: usize,
    pub base_cooldown_steps: usize,
    pub max_cooldown_steps: usize,
    pub ema_entropy: f32,
    pub cooldown_remaining: usize,
    pub consecutive_triggers: u32,
    pub low_entropy_streak: usize,
    pub steps_gated_off: u64,
    pub steps_allowed: u64,
}

impl Default for TargetEntropyGate {
    fn default() -> Self {
        Self {
            high_entropy_nats: 1.35,
            wake_entropy_nats: 0.45,
            wake_streak_required: 3,
            base_cooldown_steps: 8,
            max_cooldown_steps: 64,
            ema_entropy: 0.0,
            cooldown_remaining: 0,
            consecutive_triggers: 0,
            low_entropy_streak: 0,
            steps_gated_off: 0,
            steps_allowed: 0,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2_cached() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures AVX2 support before calling argmax_f32_avx2.
unsafe fn argmax_f32_avx2(slice: &[f32]) -> usize {
    use core::arch::x86_64::*;
    let n = slice.len();
    let ptr = slice.as_ptr();
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut best_vec = _mm256_set1_ps(best_v);
    let mut i = 0usize;
    // SAFETY: i + 32 <= n and i < n keep all pointer offsets within slice bounds; caller guarantees AVX2 support.
    unsafe {
        while i + 32 <= n {
            let v0 = _mm256_loadu_ps(ptr.add(i));
            let v1 = _mm256_loadu_ps(ptr.add(i + 8));
            let v2 = _mm256_loadu_ps(ptr.add(i + 16));
            let v3 = _mm256_loadu_ps(ptr.add(i + 24));
            let m01 = _mm256_max_ps(v0, v1);
            let m23 = _mm256_max_ps(v2, v3);
            let m = _mm256_max_ps(m01, m23);
            let cmp = _mm256_cmp_ps(m, best_vec, _CMP_GT_OQ);
            if _mm256_movemask_ps(cmp) != 0 {
                for k in 0..32 {
                    let v = *ptr.add(i + k);
                    if v > best_v {
                        best_v = v;
                        best_i = i + k;
                    }
                }
                best_vec = _mm256_set1_ps(best_v);
            }
            i += 32;
        }
        while i < n {
            let v = *ptr.add(i);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
            i += 1;
        }
    }
    best_i
}

#[inline]
pub fn argmax_f32_fast(slice: &[f32]) -> usize {
    if slice.is_empty() {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 64 && has_avx2_cached() {
        // SAFETY: has_avx2_cached() verified AVX2 CPU support.
        return unsafe { argmax_f32_avx2(slice) };
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures AVX2 support before calling logits_entropy_nats_avx2.
unsafe fn logits_entropy_nats_avx2(logits: &[f32], inv_t: f32) -> f32 {
    use core::arch::x86_64::*;
    let n = logits.len();
    let ptr = logits.as_ptr();
    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0usize;
    // SAFETY: i + 32 <= n, i < n, and tmp has 8 f32 elements; caller guarantees AVX2 support.
    let max_l = unsafe {
        while i + 32 <= n {
            m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
            m1 = _mm256_max_ps(m1, _mm256_loadu_ps(ptr.add(i + 8)));
            m2 = _mm256_max_ps(m2, _mm256_loadu_ps(ptr.add(i + 16)));
            m3 = _mm256_max_ps(m3, _mm256_loadu_ps(ptr.add(i + 24)));
            i += 32;
        }
        let m01 = _mm256_max_ps(m0, m1);
        let m23 = _mm256_max_ps(m2, m3);
        let m_all = _mm256_max_ps(m01, m23);
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), m_all);
        let mut max_l = tmp[0];
        for &v in &tmp[1..] {
            if v > max_l {
                max_l = v;
            }
        }
        while i < n {
            let v = *ptr.add(i);
            if v > max_l {
                max_l = v;
            }
            i += 1;
        }
        max_l
    };
    if !max_l.is_finite() {
        return 0.0;
    }

    let cutoff = max_l - 16.0 / inv_t;
    let cut_v = _mm256_set1_ps(cutoff);
    let mut z = 0.0f64;
    let mut weighted_x = 0.0f64;
    let mut j = 0usize;
    // SAFETY: j + 32 <= n, bit < 32, and j < n keep all pointer offsets within logits bounds.
    unsafe {
        while j + 32 <= n {
            let v0 = _mm256_loadu_ps(ptr.add(j));
            let v1 = _mm256_loadu_ps(ptr.add(j + 8));
            let v2 = _mm256_loadu_ps(ptr.add(j + 16));
            let v3 = _mm256_loadu_ps(ptr.add(j + 24));
            let b0 = _mm256_movemask_ps(_mm256_cmp_ps(v0, cut_v, _CMP_GE_OQ));
            let b1 = _mm256_movemask_ps(_mm256_cmp_ps(v1, cut_v, _CMP_GE_OQ));
            let b2 = _mm256_movemask_ps(_mm256_cmp_ps(v2, cut_v, _CMP_GE_OQ));
            let b3 = _mm256_movemask_ps(_mm256_cmp_ps(v3, cut_v, _CMP_GE_OQ));
            let any = b0 | b1 | b2 | b3;
            if any != 0 {
                let mut msk = (b0 as u32)
                    | ((b1 as u32) << 8)
                    | ((b2 as u32) << 16)
                    | ((b3 as u32) << 24);
                while msk != 0 {
                    let bit = msk.trailing_zeros() as usize;
                    msk &= msk - 1;
                    let v = *ptr.add(j + bit);
                    let x = ((v - max_l) * inv_t) as f64;
                    let e = x.exp();
                    z += e;
                    weighted_x += e * x;
                }
            }
            j += 32;
        }
        while j < n {
            let v = *ptr.add(j);
            if v >= cutoff {
                let x = ((v - max_l) * inv_t) as f64;
                let e = x.exp();
                z += e;
                weighted_x += e * x;
            }
            j += 1;
        }
    }
    if z <= 0.0 {
        return 0.0;
    }
    (z.ln() - weighted_x / z).max(0.0) as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: caller ensures AVX2 support before calling collect_above_cutoff_avx2.
unsafe fn collect_above_cutoff_avx2(logits: &[f32], inv_t: f32, out: &mut Vec<(usize, f32)>) -> bool {
    use core::arch::x86_64::*;
    let n = logits.len();
    let ptr = logits.as_ptr();
    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    let mut i = 0usize;
    // SAFETY: i + 32 <= n, i < n, and tmp has 8 f32 elements; caller guarantees AVX2 support.
    let max_l = unsafe {
        while i + 32 <= n {
            m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
            m1 = _mm256_max_ps(m1, _mm256_loadu_ps(ptr.add(i + 8)));
            m2 = _mm256_max_ps(m2, _mm256_loadu_ps(ptr.add(i + 16)));
            m3 = _mm256_max_ps(m3, _mm256_loadu_ps(ptr.add(i + 24)));
            i += 32;
        }
        let m_all = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), m_all);
        let mut max_l = tmp[0];
        for &v in &tmp[1..] {
            if v > max_l {
                max_l = v;
            }
        }
        while i < n {
            let v = *ptr.add(i);
            if v > max_l {
                max_l = v;
            }
            i += 1;
        }
        max_l
    };
    if !max_l.is_finite() {
        return false;
    }
    let cutoff = max_l - 20.0 / inv_t;
    let cut_v = _mm256_set1_ps(cutoff);
    let mut j = 0usize;
    // SAFETY: j + 32 <= n, bit < 32, and j < n keep all pointer offsets within logits bounds.
    unsafe {
        while j + 32 <= n {
            let v0 = _mm256_loadu_ps(ptr.add(j));
            let v1 = _mm256_loadu_ps(ptr.add(j + 8));
            let v2 = _mm256_loadu_ps(ptr.add(j + 16));
            let v3 = _mm256_loadu_ps(ptr.add(j + 24));
            let b0 = _mm256_movemask_ps(_mm256_cmp_ps(v0, cut_v, _CMP_GE_OQ));
            let b1 = _mm256_movemask_ps(_mm256_cmp_ps(v1, cut_v, _CMP_GE_OQ));
            let b2 = _mm256_movemask_ps(_mm256_cmp_ps(v2, cut_v, _CMP_GE_OQ));
            let b3 = _mm256_movemask_ps(_mm256_cmp_ps(v3, cut_v, _CMP_GE_OQ));
            let any = b0 | b1 | b2 | b3;
            if any != 0 {
                let mut msk = (b0 as u32)
                    | ((b1 as u32) << 8)
                    | ((b2 as u32) << 16)
                    | ((b3 as u32) << 24);
                while msk != 0 {
                    let bit = msk.trailing_zeros() as usize;
                    msk &= msk - 1;
                    let idx = j + bit;
                    out.push((idx, *ptr.add(idx)));
                }
            }
            j += 32;
        }
        while j < n {
            let v = *ptr.add(j);
            if v >= cutoff {
                out.push((j, v));
            }
            j += 1;
        }
    }
    true
}

pub(super) fn select_top_k_logits(
    logits: &[f32],
    k_keep: usize,
    inv_t: f32,
    strict_k: bool,
) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = if logits.len() >= 1024 && k_keep < logits.len() {
        let mut filtered = Vec::with_capacity(k_keep.saturating_mul(4).min(512));
        let ok = {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2_cached() {
                    // SAFETY: has_avx2_cached() verifies AVX2 support and logits bounds are checked.
                    unsafe { collect_above_cutoff_avx2(logits, inv_t, &mut filtered) }
                } else {
                    false
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut max_l = f32::NEG_INFINITY;
                for &v in logits {
                    if v > max_l {
                        max_l = v;
                    }
                }
                if max_l.is_finite() {
                    let cutoff = max_l - 20.0 / inv_t;
                    for (idx, &v) in logits.iter().enumerate() {
                        if v >= cutoff {
                            filtered.push((idx, v));
                        }
                    }
                    true
                } else {
                    false
                }
            }
        };
        if ok && !filtered.is_empty() && (!strict_k || filtered.len() >= k_keep) {
            filtered
        } else {
            logits.iter().copied().enumerate().collect()
        }
    } else {
        logits.iter().copied().enumerate().collect()
    };
    if k_keep < pairs.len() {
        pairs.select_nth_unstable_by(k_keep - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        pairs.truncate(k_keep);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
}

impl TargetEntropyGate {
    pub fn logits_entropy_nats(logits: &[f32], temperature: f32) -> f32 {
        if logits.len() <= 1 {
            return 0.0;
        }
        let inv_t = if temperature > 1e-4 {
            1.0f32 / temperature
        } else {
            1.0f32
        };
        #[cfg(target_arch = "x86_64")]
        if logits.len() >= 64 && has_avx2_cached() {
            // SAFETY: has_avx2_cached() verified AVX2 CPU support.
            return unsafe { logits_entropy_nats_avx2(logits, inv_t) };
        }
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        if !max_l.is_finite() {
            return 0.0;
        }
        let cutoff = max_l - 16.0 / inv_t;
        let mut z = 0.0f64;
        let mut weighted_x = 0.0f64;
        for &v in logits {
            if v >= cutoff {
                let x = ((v - max_l) * inv_t) as f64;
                let e = x.exp();
                z += e;
                weighted_x += e * x;
            }
        }
        if z <= 0.0 {
            return 0.0;
        }
        (z.ln() - weighted_x / z).max(0.0) as f32
    }

    pub fn observe_target_entropy(&mut self, h_nats: f32) {
        let h = h_nats.max(0.0);
        if self.ema_entropy == 0.0 {
            self.ema_entropy = h;
        } else {
            self.ema_entropy = 0.70 * self.ema_entropy + 0.30 * h;
        }

        if h <= self.wake_entropy_nats && self.ema_entropy <= self.high_entropy_nats * 0.50 {
            self.low_entropy_streak = self.low_entropy_streak.saturating_add(1);
        } else {
            self.low_entropy_streak = 0;
        }

        if self.cooldown_remaining > 0 {
            if self.low_entropy_streak >= self.wake_streak_required {
                self.cooldown_remaining = 0;
                self.consecutive_triggers = 0;
            } else {
                self.cooldown_remaining -= 1;
            }
        }

        if self.ema_entropy > self.high_entropy_nats && self.cooldown_remaining == 0 {
            let mult = 1usize << self.consecutive_triggers.min(3);
            self.cooldown_remaining = (self.base_cooldown_steps * mult).min(self.max_cooldown_steps);
            self.consecutive_triggers = self.consecutive_triggers.saturating_add(1);
            self.low_entropy_streak = 0;
        }
    }

    pub fn trigger_low_roi_cooldown(&mut self) {
        let mult = 1usize << self.consecutive_triggers.min(3);
        self.cooldown_remaining = (self.base_cooldown_steps * mult).min(self.max_cooldown_steps);
        self.consecutive_triggers = self.consecutive_triggers.saturating_add(1);
        self.low_entropy_streak = 0;
    }

    pub fn record_dspark_win(&mut self) {
        self.consecutive_triggers = 0;
    }

    #[inline]
    pub fn allow_dspark(&mut self) -> bool {
        if self.cooldown_remaining > 0 {
            self.steps_gated_off += 1;
            false
        } else {
            self.steps_allowed += 1;
            true
        }
    }

    pub fn reset(&mut self) {
        self.ema_entropy = 0.0;
        self.cooldown_remaining = 0;
        self.consecutive_triggers = 0;
        self.low_entropy_streak = 0;
    }
}

#[derive(Clone, Debug)]
pub struct PrunedDraftVocab {
    pub full_vocab_size: usize,
    pub active_to_full: Vec<u32>,
    pub full_to_active: Vec<i32>,
}

impl PrunedDraftVocab {
    pub fn from_shortlist(full_vocab_size: usize, shortlist_ids: &[u32]) -> Result<Self, String> {
        if full_vocab_size == 0 {
            return Err("PrunedDraftVocab: full_vocab_size must be > 0".to_string());
        }
        if shortlist_ids.is_empty() {
            return Err("PrunedDraftVocab: shortlist_ids must be non-empty".to_string());
        }
        if shortlist_ids.len() > full_vocab_size {
            return Err(format!(
                "PrunedDraftVocab: shortlist len {} exceeds full_vocab_size {full_vocab_size}",
                shortlist_ids.len()
            ));
        }
        let mut full_to_active = vec![-1i32; full_vocab_size];
        let mut active_to_full = Vec::with_capacity(shortlist_ids.len());
        for &tid in shortlist_ids {
            let idx = tid as usize;
            if idx >= full_vocab_size {
                return Err(format!(
                    "PrunedDraftVocab: shortlist token id {tid} out of range 0..{full_vocab_size}"
                ));
            }
            if full_to_active[idx] >= 0 {
                return Err(format!(
                    "PrunedDraftVocab: duplicate shortlist token id {tid}"
                ));
            }
            full_to_active[idx] = active_to_full.len() as i32;
            active_to_full.push(tid);
        }
        Ok(Self {
            full_vocab_size,
            active_to_full,
            full_to_active,
        })
    }

    pub fn parse_shortlist_text(text: &str, full_vocab_size: usize) -> Result<Self, String> {
        let mut ids = Vec::new();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            for tok in line.split(|c: char| c.is_ascii_whitespace() || c == ',') {
                let s = tok.trim();
                if s.is_empty() {
                    continue;
                }
                let id = s.parse::<u32>().map_err(|_| {
                    format!(
                        "PrunedDraftVocab: invalid token id '{s}' on shortlist line {}",
                        line_no + 1
                    )
                })?;
                ids.push(id);
            }
        }
        Self::from_shortlist(full_vocab_size, &ids)
    }

    pub fn build_ranked_from_vocab_and_merges(
        tokens: &[String],
        merges: &[String],
        token_types: Option<&[i32]>,
        token_scores: Option<&[f32]>,
        pinned_ids: &[u32],
        target_size: usize,
    ) -> Result<Self, String> {
        let full_vocab_size = tokens.len();
        if full_vocab_size == 0 {
            return Err("PrunedDraftVocab: vocab tokens must be non-empty".to_string());
        }
        if target_size == 0 {
            return Err("PrunedDraftVocab: target_size must be > 0".to_string());
        }
        let cap = target_size.min(full_vocab_size);
        let mut seen = vec![false; full_vocab_size];
        let mut shortlist = Vec::with_capacity(cap);

        let push_unique = |tid: u32, seen: &mut [bool], out: &mut Vec<u32>| {
            let idx = tid as usize;
            if out.len() < cap && idx < full_vocab_size && !seen[idx] {
                seen[idx] = true;
                out.push(tid);
            }
        };

        for &tid in pinned_ids {
            push_unique(tid, &mut seen, &mut shortlist);
        }

        if let Some(types) = token_types {
            for (idx, &ty) in types.iter().enumerate().take(full_vocab_size) {
                if shortlist.len() >= cap {
                    break;
                }
                if ty == 3 || ty == 6 {
                    push_unique(idx as u32, &mut seen, &mut shortlist);
                }
            }
        }

        for (idx, tok) in tokens.iter().enumerate() {
            if shortlist.len() >= cap {
                break;
            }
            let is_core = tok.len() == 1
                || (tok.len() <= 2 && tok.starts_with('\u{0120}'))
                || (tok.len() <= 2 && tok.starts_with('\u{2581}'))
                || (tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6);
            if is_core {
                push_unique(idx as u32, &mut seen, &mut shortlist);
            }
        }

        if shortlist.len() < cap && !merges.is_empty() {
            let mut text_to_id: BTreeMap<&str, u32> = BTreeMap::new();
            for (idx, tok) in tokens.iter().enumerate() {
                text_to_id.entry(tok.as_str()).or_insert(idx as u32);
            }
            let mut merged = String::with_capacity(64);
            for rule in merges {
                if shortlist.len() >= cap {
                    break;
                }
                let Some((lhs, rhs)) = rule.split_once(' ') else {
                    continue;
                };
                if lhs.is_empty() || rhs.is_empty() {
                    continue;
                }
                merged.clear();
                merged.push_str(lhs);
                merged.push_str(rhs);
                if let Some(&tid) = text_to_id.get(merged.as_str()) {
                    push_unique(tid, &mut seen, &mut shortlist);
                }
            }
        }

        if shortlist.len() < cap {
            if let Some(scores) = token_scores.filter(|s| s.len() == full_vocab_size) {
                let mut rem: Vec<u32> = (0..full_vocab_size as u32)
                    .filter(|&id| !seen[id as usize])
                    .collect();
                rem.sort_unstable_by(|&a, &b| {
                    let sa = scores[a as usize];
                    let sb = scores[b as usize];
                    let fa = if sa.is_finite() { sa } else { f32::NEG_INFINITY };
                    let fb = if sb.is_finite() { sb } else { f32::NEG_INFINITY };
                    fb.total_cmp(&fa).then_with(|| a.cmp(&b))
                });
                for tid in rem {
                    if shortlist.len() >= cap {
                        break;
                    }
                    push_unique(tid, &mut seen, &mut shortlist);
                }
            }
        }

        if shortlist.len() < cap {
            for tid in 0..full_vocab_size as u32 {
                if shortlist.len() >= cap {
                    break;
                }
                push_unique(tid, &mut seen, &mut shortlist);
            }
        }

        Self::from_shortlist(full_vocab_size, &shortlist)
    }

    pub fn build_from_corpus_counts(
        tokens: &[String],
        merges: &[String],
        token_types: Option<&[i32]>,
        pinned_ids: &[u32],
        corpus_counts: &[u64],
        target_size: usize,
    ) -> Result<Self, String> {
        let full_vocab_size = tokens.len();
        if full_vocab_size == 0 {
            return Err("PrunedDraftVocab: vocab tokens must be non-empty".to_string());
        }
        if target_size == 0 {
            return Err("PrunedDraftVocab: target_size must be > 0".to_string());
        }
        if corpus_counts.len() != full_vocab_size {
            return Err(format!(
                "PrunedDraftVocab: corpus_counts len {} != full_vocab_size {full_vocab_size}",
                corpus_counts.len()
            ));
        }
        let cap = target_size.min(full_vocab_size);
        let mut seen = vec![false; full_vocab_size];
        let mut shortlist = Vec::with_capacity(cap);

        let push_unique = |tid: u32, seen: &mut [bool], out: &mut Vec<u32>| {
            let idx = tid as usize;
            if out.len() < cap && idx < full_vocab_size && !seen[idx] {
                seen[idx] = true;
                out.push(tid);
            }
        };

        for &tid in pinned_ids {
            push_unique(tid, &mut seen, &mut shortlist);
        }

        if let Some(types) = token_types {
            for (idx, &ty) in types.iter().enumerate().take(full_vocab_size) {
                if shortlist.len() >= cap {
                    break;
                }
                if ty == 3 || ty == 6 {
                    push_unique(idx as u32, &mut seen, &mut shortlist);
                }
            }
        }

        for (idx, tok) in tokens.iter().enumerate() {
            if shortlist.len() >= cap {
                break;
            }
            let is_core = tok.chars().count() == 1
                || (tok.len() <= 2 && tok.starts_with('\u{0120}'))
                || (tok.len() <= 2 && tok.starts_with('\u{2581}'))
                || (tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6)
                || (tok.starts_with("<\u{FF5C}") && tok.ends_with("\u{FF5C}>"))
                || tok == "<think>"
                || tok == "</think>";
            if is_core {
                push_unique(idx as u32, &mut seen, &mut shortlist);
            }
        }

        if shortlist.len() < cap {
            let mut merge_rank = vec![usize::MAX; full_vocab_size];
            if !merges.is_empty() {
                let mut text_to_id: BTreeMap<&str, u32> = BTreeMap::new();
                for (idx, tok) in tokens.iter().enumerate() {
                    text_to_id.entry(tok.as_str()).or_insert(idx as u32);
                }
                let mut merged = String::with_capacity(64);
                for (rank, rule) in merges.iter().enumerate() {
                    let Some((lhs, rhs)) = rule.split_once(' ') else {
                        continue;
                    };
                    if lhs.is_empty() || rhs.is_empty() {
                        continue;
                    }
                    merged.clear();
                    merged.push_str(lhs);
                    merged.push_str(rhs);
                    if let Some(&tid) = text_to_id.get(merged.as_str()) {
                        let slot = tid as usize;
                        if merge_rank[slot] == usize::MAX {
                            merge_rank[slot] = rank;
                        }
                    }
                }
            }

            let mut rem: Vec<u32> = (0..full_vocab_size as u32)
                .filter(|&id| !seen[id as usize])
                .collect();
            rem.sort_unstable_by(|&a, &b| {
                let ia = a as usize;
                let ib = b as usize;
                corpus_counts[ib]
                    .cmp(&corpus_counts[ia])
                    .then_with(|| merge_rank[ia].cmp(&merge_rank[ib]))
                    .then_with(|| a.cmp(&b))
            });
            for tid in rem {
                if shortlist.len() >= cap {
                    break;
                }
                push_unique(tid, &mut seen, &mut shortlist);
            }
        }

        Self::from_shortlist(full_vocab_size, &shortlist)
    }

    pub fn coverage_stats(&self, token_ids: &[i32]) -> (usize, usize) {
        let mut covered = 0usize;
        let mut valid = 0usize;
        for &tid in token_ids {
            if tid >= 0 && (tid as usize) < self.full_vocab_size {
                valid = valid.saturating_add(1);
                if self.full_to_active[tid as usize] >= 0 {
                    covered = covered.saturating_add(1);
                }
            }
        }
        (covered, valid)
    }

    pub fn format_shortlist_text(&self, header_comment: Option<&str>) -> String {
        let mut body = String::with_capacity(self.active_to_full.len().saturating_mul(8).saturating_add(160));
        if let Some(hdr) = header_comment {
            let trimmed = hdr.trim();
            if !trimmed.is_empty() {
                if trimmed.starts_with('#') {
                    body.push_str(trimmed);
                } else {
                    body.push_str("# ");
                    body.push_str(trimmed);
                }
                body.push('\n');
            }
        }
        for &id in &self.active_to_full {
            let _ = std::fmt::Write::write_fmt(&mut body, format_args!("{id}\n"));
        }
        body
    }

    pub fn build_ranked_from_gguf(
        gguf: &GgufModel,
        full_vocab_size: usize,
        target_size: usize,
        pinned_ids: &[u32],
    ) -> Result<Self, String> {
        if full_vocab_size == 0 || target_size == 0 {
            return Err("PrunedDraftVocab: vocab and target_size must be > 0".to_string());
        }
        let tokens = match gguf.meta("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(GgufArray::String(v))) if v.len() == full_vocab_size => v.as_slice(),
            _ => {
                return Ok(Self::build(full_vocab_size, target_size, pinned_ids, None));
            }
        };
        let merges: &[String] = match gguf.meta("tokenizer.ggml.merges") {
            Some(GgufValue::Array(GgufArray::String(v))) => v.as_slice(),
            _ => &[],
        };
        let token_types: Option<&[i32]> = match gguf.meta("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) if v.len() == full_vocab_size => Some(v.as_slice()),
            _ => None,
        };
        let token_scores: Option<&[f32]> = match gguf.meta("tokenizer.ggml.scores") {
            Some(GgufValue::Array(GgufArray::F32(v))) if v.len() == full_vocab_size => Some(v.as_slice()),
            _ => None,
        };
        Self::build_ranked_from_vocab_and_merges(
            tokens,
            merges,
            token_types,
            token_scores,
            pinned_ids,
            target_size,
        )
    }

    #[inline]
    pub fn shortlist_ids(&self) -> &[u32] {
        &self.active_to_full
    }

    #[inline]
    pub fn verify_lossless_target_prob(
        &self,
        full_target_probs: &[f32],
        active_idx: usize,
    ) -> Option<(i32, f32)> {
        if full_target_probs.len() != self.full_vocab_size {
            return None;
        }
        let full_id = *self.active_to_full.get(active_idx)? as usize;
        let p = *full_target_probs.get(full_id)?;
        Some((full_id as i32, p))
    }

    pub fn build(
        full_vocab_size: usize,
        pruned_size: usize,
        pinned_ids: &[u32],
        token_scores: Option<&[f32]>,
    ) -> Self {
        let cap = pruned_size.min(full_vocab_size);
        let mut full_to_active = vec![-1i32; full_vocab_size];
        let mut active_to_full = Vec::with_capacity(cap);

        for &tid in pinned_ids {
            let idx = tid as usize;
            if active_to_full.len() >= cap {
                break;
            }
            if idx < full_vocab_size && full_to_active[idx] < 0 {
                full_to_active[idx] = active_to_full.len() as i32;
                active_to_full.push(tid);
            }
        }

        if let Some(scores) = token_scores.filter(|s| s.len() == full_vocab_size) {
            let mut order: Vec<u32> = (0..full_vocab_size as u32)
                .filter(|&id| full_to_active[id as usize] < 0)
                .collect();
            order.sort_unstable_by(|&a, &b| {
                scores[b as usize]
                    .total_cmp(&scores[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            for tid in order {
                if active_to_full.len() >= cap {
                    break;
                }
                full_to_active[tid as usize] = active_to_full.len() as i32;
                active_to_full.push(tid);
            }
        } else {
            for tid in 0..full_vocab_size as u32 {
                if active_to_full.len() >= cap {
                    break;
                }
                if full_to_active[tid as usize] < 0 {
                    full_to_active[tid as usize] = active_to_full.len() as i32;
                    active_to_full.push(tid);
                }
            }
        }

        Self {
            full_vocab_size,
            active_to_full,
            full_to_active,
        }
    }

    #[inline]
    pub fn pruned_len(&self) -> usize {
        self.active_to_full.len()
    }

    #[inline]
    pub fn to_full_id(&self, active_idx: usize) -> i32 {
        self.active_to_full[active_idx] as i32
    }

    #[inline]
    pub fn to_active_idx(&self, full_id: i32) -> Option<usize> {
        if full_id < 0 || (full_id as usize) >= self.full_vocab_size {
            return None;
        }
        let idx = self.full_to_active[full_id as usize];
        if idx >= 0 {
            Some(idx as usize)
        } else {
            None
        }
    }

    pub fn extract_pruned_rows(&self, full_matrix_bytes: &[u8], row_bytes: usize) -> Result<Vec<u8>, String> {
        let expected = self.full_vocab_size.saturating_mul(row_bytes);
        if full_matrix_bytes.len() < expected {
            return Err(format!(
                "extract_pruned_rows: buffer {} < expected {expected}",
                full_matrix_bytes.len()
            ));
        }
        let mut out = Vec::with_capacity(self.active_to_full.len() * row_bytes);
        for &full_id in &self.active_to_full {
            let off = (full_id as usize) * row_bytes;
            out.extend_from_slice(&full_matrix_bytes[off..off + row_bytes]);
        }
        Ok(out)
    }

    pub fn sample_pruned_draft(
        &self,
        pruned_logits: &[f32],
        temperature: f32,
        top_k: usize,
        top_n_qdist: usize,
        rng_u01: f64,
    ) -> (i32, Vec<(i32, f32)>) {
        debug_assert_eq!(pruned_logits.len(), self.active_to_full.len());
        let is_greedy = temperature <= 0.0 || top_k == 1;
        if is_greedy {
            return (self.to_full_id(argmax_f32_fast(pruned_logits)), Vec::new());
        }

        let inv_t = 1.0f32 / temperature.max(1e-5);
        let k_keep = if top_k > 0 {
            top_k.min(top_n_qdist.max(1)).min(pruned_logits.len())
        } else {
            top_n_qdist.max(1).min(pruned_logits.len())
        };
        let pairs = select_top_k_logits(pruned_logits, k_keep, inv_t, top_k > 0);

        let max_l = pairs[0].1;
        let mut probs = Vec::with_capacity(pairs.len());
        let mut psum = 0.0f64;
        for &(aidx, lg) in &pairs {
            let p = (((lg - max_l) * inv_t) as f64).exp();
            probs.push((self.to_full_id(aidx), p));
            psum += p;
        }
        if psum <= 0.0 {
            let tid = probs[0].0;
            return (tid, vec![(tid, 1.0)]);
        }

        let mut q_dist = Vec::with_capacity(probs.len());
        let target_u = rng_u01.clamp(0.0, 1.0 - 1e-12) * psum;
        let mut acc = 0.0f64;
        let mut chosen = probs[probs.len() - 1].0;
        let mut picked = false;
        for &(fid, p) in &probs {
            acc += p;
            if !picked && acc >= target_u {
                chosen = fid;
                picked = true;
            }
            q_dist.push((fid, (p / psum) as f32));
        }
        (chosen, q_dist)
    }
}

#[inline]
pub fn is_greedy_dsv41_sampling(temperature: f32, top_k: usize) -> bool {
    temperature <= 0.0 || top_k == 1
}

#[inline]
pub fn allow_dsv41_suffix_for_step(is_greedy: bool) -> bool {
    !is_greedy
}

#[inline]
pub fn greedy_radix_tail_split(pos0: usize, n_tokens: usize) -> Option<usize> {
    if n_tokens < 3 {
        return None;
    }
    let total_p = pos0.saturating_add(n_tokens);
    let split = total_p.saturating_sub(1) & !1;
    if split > pos0 {
        Some(split)
    } else {
        None
    }
}

#[derive(Clone, Debug)]
pub enum CascadeDecision {
    UseSuffix(SuffixDraftPlan),
    RunDspark,
    SkipToBaseline,
}

pub struct HybridDraftCascade {
    pub suffix: SuffixDrafter,
    pub dspark_sched: DsparkConfidenceScheduler,
    pub entropy_gate: TargetEntropyGate,
    pub suffix_bypass_min_k: usize,
    pub dspark_enabled: bool,
}

impl HybridDraftCascade {
    pub fn new(
        suffix: SuffixDrafter,
        dspark_sched: DsparkConfidenceScheduler,
        dspark_enabled: bool,
    ) -> Self {
        Self {
            suffix,
            dspark_sched,
            entropy_gate: TargetEntropyGate::default(),
            suffix_bypass_min_k: 2,
            dspark_enabled,
        }
    }

    pub fn plan_step(
        &mut self,
        context_tail: &[i32],
        anchor_tok: i32,
        max_draft: usize,
        temperature: f32,
        top_k: usize,
    ) -> CascadeDecision {
        let splan = self
            .suffix
            .draft(context_tail, anchor_tok, max_draft, temperature, top_k);
        if splan.tokens.len() >= self.suffix_bypass_min_k {
            return CascadeDecision::UseSuffix(splan);
        }
        if self.dspark_enabled && self.entropy_gate.allow_dspark() {
            return CascadeDecision::RunDspark;
        }
        if !splan.tokens.is_empty() {
            CascadeDecision::UseSuffix(splan)
        } else {
            CascadeDecision::SkipToBaseline
        }
    }

    pub fn plan_step_for_request(
        &mut self,
        context_tail: &[i32],
        anchor_tok: i32,
        max_draft: usize,
        temperature: f32,
        top_k: usize,
        allow_dspark_now: bool,
    ) -> CascadeDecision {
        let is_greedy = is_greedy_dsv41_sampling(temperature, top_k);
        if !allow_dsv41_suffix_for_step(is_greedy) {
            if allow_dspark_now && self.dspark_enabled && self.entropy_gate.allow_dspark() {
                return CascadeDecision::RunDspark;
            }
            return CascadeDecision::SkipToBaseline;
        }
        let splan = self
            .suffix
            .draft(context_tail, anchor_tok, max_draft, temperature, top_k);
        if splan.tokens.len() >= self.suffix_bypass_min_k {
            return CascadeDecision::UseSuffix(splan);
        }
        if allow_dspark_now && self.dspark_enabled && self.entropy_gate.allow_dspark() {
            return CascadeDecision::RunDspark;
        }
        if !splan.tokens.is_empty() {
            CascadeDecision::UseSuffix(splan)
        } else {
            CascadeDecision::SkipToBaseline
        }
    }
}
