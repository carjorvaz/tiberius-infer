use crate::config::Glm53Arch;
use crate::quants::{apply_rope_interleaved_heads_f32, layernorm_f32, rmsnorm_f32};
use crate::repack_r4::R4Matrix;

#[derive(Clone, Debug, PartialEq)]
pub struct KpoolIndexerCache {
    pub head_dim: usize,
    pub kpool: usize,
    pub keys: Vec<f32>,
    pub gates: Vec<f32>,
    pub pooled_k: Vec<f32>,
    pub seq_len: usize,
}

impl KpoolIndexerCache {
    pub fn new(head_dim: usize, kpool: usize) -> Result<Self, String> {
        if head_dim == 0 || kpool <= 1 {
            return Err(format!(
                "invalid KpoolIndexerCache dims: head_dim={head_dim} kpool={kpool}"
            ));
        }
        Ok(Self {
            head_dim,
            kpool,
            keys: Vec::new(),
            gates: Vec::new(),
            pooled_k: Vec::new(),
            seq_len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.keys.clear();
        self.gates.clear();
        self.pooled_k.clear();
        self.seq_len = 0;
    }

    #[inline]
    pub fn num_pools(&self) -> usize {
        self.seq_len / self.kpool
    }

    #[inline]
    pub fn tail_len(&self) -> usize {
        self.seq_len % self.kpool
    }

    pub fn push_token(&mut self, k_normed: &[f32], gate: &[f32], ape: &[f32]) -> Result<(), String> {
        if k_normed.len() != self.head_dim
            || gate.len() != self.head_dim
            || ape.len() != self.kpool * self.head_dim
        {
            return Err("KpoolIndexerCache::push_token dimension mismatch".to_string());
        }
        self.keys.extend_from_slice(k_normed);
        self.gates.extend_from_slice(gate);
        self.seq_len += 1;

        if self.seq_len % self.kpool == 0 {
            let start_tok = self.seq_len - self.kpool;
            let mut pooled = vec![0.0f32; self.head_dim];
            let mut logits = vec![0.0f64; self.kpool];
            for d in 0..self.head_dim {
                let mut max_l = f64::NEG_INFINITY;
                for p in 0..self.kpool {
                    let g = self.gates[(start_tok + p) * self.head_dim + d] as f64;
                    let a = ape[p * self.head_dim + d] as f64;
                    let v = g + a;
                    logits[p] = v;
                    if v > max_l {
                        max_l = v;
                    }
                }
                let mut sum_e = 0.0f64;
                for v in logits.iter_mut() {
                    *v = (*v - max_l).exp();
                    sum_e += *v;
                }
                let inv = 1.0f64 / sum_e;
                let mut acc = 0.0f64;
                for p in 0..self.kpool {
                    let kv = self.keys[(start_tok + p) * self.head_dim + d] as f64;
                    acc += (logits[p] * inv) * kv;
                }
                pooled[d] = acc as f32;
            }
            self.pooled_k.extend_from_slice(&pooled);
        }
        Ok(())
    }

    pub fn rollback(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
            self.keys.truncate(new_seq_len * self.head_dim);
            self.gates.truncate(new_seq_len * self.head_dim);
            self.pooled_k
                .truncate((new_seq_len / self.kpool) * self.head_dim);
        }
    }

    pub fn select_positions(
        &self,
        q_idx: &[f32],
        weights_proj: &[f32],
        n_heads: usize,
        topk: usize,
        select_tail: bool,
    ) -> Result<Vec<usize>, String> {
        if q_idx.len() != n_heads * self.head_dim || weights_proj.len() != n_heads {
            return Err("KpoolIndexerCache::select_positions dim mismatch".to_string());
        }
        if topk == 0 || topk % self.kpool != 0 {
            return Err(format!(
                "invalid kpool topk={topk} for kpool={}",
                self.kpool
            ));
        }

        let n_pools = self.num_pools();
        let n_top_pools = n_pools.min(topk / self.kpool);
        let scale = 1.0f64 / ((n_heads * self.head_dim) as f64).sqrt();

        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(n_pools);
        for p in 0..n_pools {
            let pk = &self.pooled_k[p * self.head_dim..(p + 1) * self.head_dim];
            let mut s = 0.0f64;
            for h in 0..n_heads {
                let qh = &q_idx[h * self.head_dim..(h + 1) * self.head_dim];
                let mut dot = 0.0f64;
                for d in 0..self.head_dim {
                    dot += (qh[d] as f64) * (pk[d] as f64);
                }
                if dot > 0.0 {
                    s += dot * (weights_proj[h] as f64) * scale;
                }
            }
            scored.push((p, s));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(n_top_pools);

        let mut selected = Vec::with_capacity(n_top_pools * self.kpool + self.kpool);
        for (p, _) in scored {
            let base = p * self.kpool;
            for off in 0..self.kpool {
                selected.push(base + off);
            }
        }
        if select_tail {
            let tail_start = n_pools * self.kpool;
            for pos in tail_start..self.seq_len {
                selected.push(pos);
            }
        }
        selected.sort_unstable();
        Ok(selected)
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.keys.len() != self.seq_len * self.head_dim {
            return Err("KpoolIndexerCache keys len mismatch".to_string());
        }
        if self.gates.len() != self.seq_len * self.head_dim {
            return Err("KpoolIndexerCache gates len mismatch".to_string());
        }
        if self.pooled_k.len() != (self.seq_len / self.kpool) * self.head_dim {
            return Err("KpoolIndexerCache pooled_k len mismatch".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FullIndexerCache {
    pub head_dim: usize,
    pub keys: Vec<f32>,
    pub seq_len: usize,
}

impl FullIndexerCache {
    pub fn new(head_dim: usize) -> Result<Self, String> {
        if head_dim == 0 {
            return Err("FullIndexerCache head_dim must be > 0".to_string());
        }
        Ok(Self {
            head_dim,
            keys: Vec::new(),
            seq_len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.keys.clear();
        self.seq_len = 0;
    }

    pub fn push_token(&mut self, k_rot: &[f32]) -> Result<(), String> {
        if k_rot.len() != self.head_dim {
            return Err("FullIndexerCache::push_token dim mismatch".to_string());
        }
        self.keys.extend_from_slice(k_rot);
        self.seq_len += 1;
        Ok(())
    }

    pub fn rollback(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
            self.keys.truncate(new_seq_len * self.head_dim);
        }
    }

    pub fn select_positions(
        &self,
        q_rot: &[f32],
        weights_proj: &[f32],
        n_heads: usize,
        topk: usize,
    ) -> Result<Vec<usize>, String> {
        if q_rot.len() != n_heads * self.head_dim || weights_proj.len() != n_heads {
            return Err("FullIndexerCache::select_positions dim mismatch".to_string());
        }
        if topk == 0 {
            return Err("FullIndexerCache topk must be > 0".to_string());
        }
        let scale = 1.0f64 / ((n_heads * self.head_dim) as f64).sqrt();
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(self.seq_len);
        for t in 0..self.seq_len {
            let kt = &self.keys[t * self.head_dim..(t + 1) * self.head_dim];
            let mut s = 0.0f64;
            for h in 0..n_heads {
                let qh = &q_rot[h * self.head_dim..(h + 1) * self.head_dim];
                let mut dot = 0.0f64;
                for d in 0..self.head_dim {
                    dot += (qh[d] as f64) * (kt[d] as f64);
                }
                if dot > 0.0 {
                    s += dot * (weights_proj[h] as f64) * scale;
                }
            }
            scored.push((t, s));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let take = self.seq_len.min(topk);
        let mut selected: Vec<usize> = scored[..take].iter().map(|&(pos, _)| pos).collect();
        selected.sort_unstable();
        Ok(selected)
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.keys.len() != self.seq_len * self.head_dim {
            return Err("FullIndexerCache keys len mismatch".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexerHandoff {
    Empty,
    Ready {
        source_layer: usize,
        selected: Vec<usize>,
    },
}

impl IndexerHandoff {
    pub fn new() -> Self {
        Self::Empty
    }

    pub fn reset(&mut self) {
        *self = Self::Empty;
    }

    pub fn record_full(&mut self, layer: usize, selected: Vec<usize>) {
        *self = Self::Ready {
            source_layer: layer,
            selected,
        };
    }

    pub fn reuse_shared(&self, layer: usize) -> Result<&[usize], String> {
        match self {
            Self::Ready { selected, .. } => Ok(selected.as_slice()),
            Self::Empty => Err(format!(
                "shared indexer layer {layer} precedes any full indexer layer"
            )),
        }
    }

    pub fn reuse_mtp_or_dense(&self, layer: usize, kv_seq_len: usize) -> Vec<usize> {
        match self.reuse_shared(layer) {
            Ok(shared) => {
                let mut filtered: Vec<usize> = shared
                    .iter()
                    .copied()
                    .filter(|&pos| pos < kv_seq_len)
                    .collect();
                if filtered.is_empty() && kv_seq_len > 0 {
                    filtered = (0..kv_seq_len).collect();
                }
                filtered
            }
            Err(_) => (0..kv_seq_len).collect(),
        }
    }

    pub fn source_layer(&self) -> Option<usize> {
        match self {
            Self::Ready { source_layer, .. } => Some(*source_layer),
            Self::Empty => None,
        }
    }
}

impl Default for IndexerHandoff {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MlaLatentKvCache {
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub entries: Vec<f32>,
    pub seq_len: usize,
}

impl MlaLatentKvCache {
    pub fn new(kv_lora_rank: usize, qk_rope_head_dim: usize) -> Self {
        Self {
            kv_lora_rank,
            qk_rope_head_dim,
            entries: Vec::new(),
            seq_len: 0,
        }
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    pub fn reset(&mut self) {
        self.entries.clear();
        self.seq_len = 0;
    }

    pub fn push(&mut self, kv_latent: &[f32], k_pe: &[f32]) -> Result<(), String> {
        if kv_latent.len() != self.kv_lora_rank || k_pe.len() != self.qk_rope_head_dim {
            return Err("MlaLatentKvCache::push dimension mismatch".to_string());
        }
        self.entries.extend_from_slice(kv_latent);
        self.entries.extend_from_slice(k_pe);
        self.seq_len += 1;
        Ok(())
    }

    pub fn rollback(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
            self.entries.truncate(new_seq_len * self.stride());
        }
    }

    #[inline]
    pub fn entry_at(&self, pos: usize) -> &[f32] {
        let s = self.stride();
        &self.entries[pos * s..(pos + 1) * s]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LayerIndexerCache {
    None,
    Kpool(KpoolIndexerCache),
    Full(FullIndexerCache),
}

impl LayerIndexerCache {
    pub fn reset(&mut self) {
        match self {
            Self::None => {}
            Self::Kpool(c) => c.reset(),
            Self::Full(c) => c.reset(),
        }
    }

    pub fn rollback(&mut self, new_seq_len: usize) {
        match self {
            Self::None => {}
            Self::Kpool(c) => c.rollback(new_seq_len),
            Self::Full(c) => c.rollback(new_seq_len),
        }
    }
}

#[derive(Clone, Debug)]
pub struct IndexerWeights {
    pub k_norm_weight: Vec<f32>,
    pub k_norm_bias: Vec<f32>,
    pub proj: R4Matrix,
    pub attn_k: R4Matrix,
    pub attn_q_b: R4Matrix,
    pub kpool_gate: Option<R4Matrix>,
    pub kpool_ape: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct DsaMlaLayerWeights {
    pub n_embd: usize,
    pub n_head: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub wq_a: R4Matrix,
    pub q_a_norm: Vec<f32>,
    pub wq_b: R4Matrix,
    pub wkv_a_mqa: R4Matrix,
    pub kv_a_norm: Vec<f32>,
    pub wk_b: Vec<R4Matrix>,
    pub wv_b: Vec<R4Matrix>,
    pub wo: R4Matrix,
    pub indexer: Option<IndexerWeights>,
}

#[derive(Clone, Copy, Debug)]
pub struct DsaMlaStepParams {
    pub arch: Glm53Arch,
    pub layer_idx: usize,
    pub pos: usize,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub rope_theta: f32,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool_select_tail: bool,
    pub is_mtp: bool,
}

pub fn dsa_mla_step_layer(
    w: &DsaMlaLayerWeights,
    kv_cache: &mut MlaLatentKvCache,
    idx_cache: &mut LayerIndexerCache,
    handoff: &mut IndexerHandoff,
    x: &[f32],
    params: DsaMlaStepParams,
    out: &mut [f32],
) -> Result<usize, String> {
    if x.len() != w.n_embd || out.len() != w.n_embd {
        return Err("dsa_mla_step_layer x/out dim mismatch".to_string());
    }

    let mut qr_raw = vec![0.0f32; w.q_lora_rank];
    let mut qr = vec![0.0f32; w.q_lora_rank];
    w.wq_a.matvec(x, &mut qr_raw);
    rmsnorm_f32(&qr_raw, &w.q_a_norm, params.rms_eps, &mut qr);

    let qk_head_dim = w.qk_nope_head_dim + w.qk_rope_head_dim;
    let mut q_all = vec![0.0f32; w.n_head * qk_head_dim];
    w.wq_b.matvec(&qr, &mut q_all);

    let mut kv_raw = vec![0.0f32; w.kv_lora_rank + w.qk_rope_head_dim];
    w.wkv_a_mqa.matvec(x, &mut kv_raw);

    let mut kv_cmpr = vec![0.0f32; w.kv_lora_rank];
    rmsnorm_f32(&kv_raw[..w.kv_lora_rank], &w.kv_a_norm, params.rms_eps, &mut kv_cmpr);
    let mut k_pe = kv_raw[w.kv_lora_rank..].to_vec();

    let q_pe = if w.qk_rope_head_dim > 0 {
        let mut buf = vec![0.0f32; w.n_head * w.qk_rope_head_dim];
        for h in 0..w.n_head {
            let src = &q_all[h * qk_head_dim + w.qk_nope_head_dim..(h + 1) * qk_head_dim];
            buf[h * w.qk_rope_head_dim..(h + 1) * w.qk_rope_head_dim].copy_from_slice(src);
        }
        apply_rope_interleaved_heads_f32(
            &mut buf,
            w.n_head,
            w.qk_rope_head_dim,
            w.qk_rope_head_dim,
            params.pos,
            params.rope_theta,
        );
        apply_rope_interleaved_heads_f32(
            &mut k_pe,
            1,
            w.qk_rope_head_dim,
            w.qk_rope_head_dim,
            params.pos,
            params.rope_theta,
        );
        buf
    } else {
        Vec::new()
    };

    kv_cache.push(&kv_cmpr, &k_pe)?;

    let selected: Vec<usize> = match (params.arch, &w.indexer, idx_cache) {
        (Glm53Arch::Glm5Next, Some(iw), LayerIndexerCache::Kpool(kc)) => {
            let mut iq = vec![0.0f32; params.indexer_n_head * params.indexer_head_dim];
            iw.attn_q_b.matvec(&qr, &mut iq);
            let mut ik_raw = vec![0.0f32; params.indexer_head_dim];
            let mut ik = vec![0.0f32; params.indexer_head_dim];
            iw.attn_k.matvec(x, &mut ik_raw);
            layernorm_f32(&ik_raw, &iw.k_norm_weight, &iw.k_norm_bias, params.ln_eps, &mut ik);
            let mut ig = vec![0.0f32; params.indexer_head_dim];
            let gate_w = iw
                .kpool_gate
                .as_ref()
                .ok_or_else(|| "missing kpool_gate on Glm5Next indexer".to_string())?;
            let ape = iw
                .kpool_ape
                .as_ref()
                .ok_or_else(|| "missing kpool_ape on Glm5Next indexer".to_string())?;
            gate_w.matvec(x, &mut ig);
            kc.push_token(&ik, &ig, ape)?;

            let mut weights_proj = vec![0.0f32; params.indexer_n_head];
            iw.proj.matvec(x, &mut weights_proj);
            let sel = kc.select_positions(
                &iq,
                &weights_proj,
                params.indexer_n_head,
                params.indexer_top_k,
                params.indexer_kpool_select_tail,
            )?;
            if !params.is_mtp {
                handoff.record_full(params.layer_idx, sel.clone());
            }
            sel
        }
        (Glm53Arch::GlmDsa, _, _) if params.is_mtp => {
            handoff.reuse_mtp_or_dense(params.layer_idx, kv_cache.seq_len)
        }
        (Glm53Arch::GlmDsa, Some(iw), LayerIndexerCache::Full(fc)) => {
            let mut iq = vec![0.0f32; params.indexer_n_head * params.indexer_head_dim];
            iw.attn_q_b.matvec(&qr, &mut iq);
            apply_rope_interleaved_heads_f32(
                &mut iq,
                params.indexer_n_head,
                params.indexer_head_dim,
                w.qk_rope_head_dim,
                params.pos,
                params.rope_theta,
            );
            let mut ik_raw = vec![0.0f32; params.indexer_head_dim];
            let mut ik = vec![0.0f32; params.indexer_head_dim];
            iw.attn_k.matvec(x, &mut ik_raw);
            layernorm_f32(&ik_raw, &iw.k_norm_weight, &iw.k_norm_bias, params.ln_eps, &mut ik);
            apply_rope_interleaved_heads_f32(
                &mut ik,
                1,
                params.indexer_head_dim,
                w.qk_rope_head_dim,
                params.pos,
                params.rope_theta,
            );
            fc.push_token(&ik)?;

            let mut weights_proj = vec![0.0f32; params.indexer_n_head];
            iw.proj.matvec(x, &mut weights_proj);
            let sel = fc.select_positions(
                &iq,
                &weights_proj,
                params.indexer_n_head,
                params.indexer_top_k,
            )?;
            handoff.record_full(params.layer_idx, sel.clone());
            sel
        }
        (Glm53Arch::GlmDsa, None, LayerIndexerCache::None) => {
            handoff.reuse_shared(params.layer_idx)?.to_vec()
        }
        _ => {
            return Err(format!(
                "inconsistent indexer weights/cache state at layer {}",
                params.layer_idx
            ));
        }
    };

    let kq_scale = 1.0f64 / (qk_head_dim as f64).sqrt();
    let mut q_abs = vec![0.0f32; w.kv_lora_rank];
    let mut ctx_latent_f64 = vec![0.0f64; w.kv_lora_rank];
    let mut ctx_latent = vec![0.0f32; w.kv_lora_rank];
    let mut head_v = vec![0.0f32; w.v_head_dim];
    let mut concat_out = vec![0.0f32; w.n_head * w.v_head_dim];
    let mut attn_scores = vec![0.0f64; selected.len()];

    for h in 0..w.n_head {
        let q_nope = &q_all[h * qk_head_dim..h * qk_head_dim + w.qk_nope_head_dim];
        w.wk_b[h].matvec(q_nope, &mut q_abs);
        let q_pe_h = if w.qk_rope_head_dim > 0 {
            &q_pe[h * w.qk_rope_head_dim..(h + 1) * w.qk_rope_head_dim]
        } else {
            &[]
        };

        let mut max_s = f64::NEG_INFINITY;
        for (si, &t) in selected.iter().enumerate() {
            let entry = kv_cache.entry_at(t);
            let mut dot = 0.0f64;
            for r in 0..w.kv_lora_rank {
                dot += (q_abs[r] as f64) * (entry[r] as f64);
            }
            for r in 0..w.qk_rope_head_dim {
                dot += (q_pe_h[r] as f64) * (entry[w.kv_lora_rank + r] as f64);
            }
            let sc = dot * kq_scale;
            attn_scores[si] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }

        let mut sum_e = 0.0f64;
        for sc in attn_scores.iter_mut() {
            *sc = (*sc - max_s).exp();
            sum_e += *sc;
        }
        let inv = if sum_e > 0.0 { 1.0f64 / sum_e } else { 0.0f64 };

        ctx_latent_f64.fill(0.0);
        for (si, &t) in selected.iter().enumerate() {
            let wt = attn_scores[si] * inv;
            let entry = kv_cache.entry_at(t);
            for r in 0..w.kv_lora_rank {
                ctx_latent_f64[r] += wt * (entry[r] as f64);
            }
        }
        for r in 0..w.kv_lora_rank {
            ctx_latent[r] = ctx_latent_f64[r] as f32;
        }

        w.wv_b[h].matvec(&ctx_latent, &mut head_v);
        concat_out[h * w.v_head_dim..(h + 1) * w.v_head_dim].copy_from_slice(&head_v);
    }

    w.wo.matvec(&concat_out, out);
    Ok(selected.len())
}
