use crate::config::NemoChonkConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointPhase {
    Armed,
    Committed,
    RolledBack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateSpecMode {
    Normal,
    Speculating {
        checkpoint_id: u64,
        base_seq_len: usize,
        base_mtp_seq_len: usize,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct GdpLayerSnapshot {
    pub conv_state: Vec<f32>,
    pub s_mat: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GdpLayerState {
    pub n_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub d_conv: usize,
    pub conv_channels: usize,
    pub conv_state: Vec<f32>,
    pub s_mat: Vec<f32>,
}

impl GdpLayerState {
    pub fn new(
        n_heads: usize,
        k_dim: usize,
        v_dim: usize,
        d_conv: usize,
        conv_channels: usize,
    ) -> Result<Self, String> {
        if n_heads == 0 || k_dim == 0 || v_dim == 0 || d_conv < 2 || conv_channels == 0 {
            return Err(format!(
                "invalid GdpLayerState dims: h={n_heads} dk={k_dim} dv={v_dim} d_conv={d_conv} ch={conv_channels}"
            ));
        }
        let conv_len = (d_conv - 1)
            .checked_mul(conv_channels)
            .ok_or_else(|| "GdpLayerState conv_state overflow".to_string())?;
        let s_len = n_heads
            .checked_mul(v_dim)
            .and_then(|x| x.checked_mul(k_dim))
            .ok_or_else(|| "GdpLayerState s_mat overflow".to_string())?;
        Ok(Self {
            n_heads,
            k_dim,
            v_dim,
            d_conv,
            conv_channels,
            conv_state: vec![0.0f32; conv_len],
            s_mat: vec![0.0f32; s_len],
        })
    }

    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.s_mat.fill(0.0);
    }

    #[inline]
    pub fn head_stride(&self) -> usize {
        self.v_dim * self.k_dim
    }

    #[inline]
    pub fn head_state(&self, h: usize) -> Option<&[f32]> {
        if h >= self.n_heads {
            return None;
        }
        let stride = self.head_stride();
        Some(&self.s_mat[h * stride..(h + 1) * stride])
    }

    #[inline]
    pub fn head_state_mut(&mut self, h: usize) -> Option<&mut [f32]> {
        if h >= self.n_heads {
            return None;
        }
        let stride = self.head_stride();
        Some(&mut self.s_mat[h * stride..(h + 1) * stride])
    }

    #[inline]
    pub fn state_bytes_f32(&self) -> usize {
        (self.conv_state.len() + self.s_mat.len()) * 4
    }

    pub fn snapshot(&self) -> GdpLayerSnapshot {
        GdpLayerSnapshot {
            conv_state: self.conv_state.clone(),
            s_mat: self.s_mat.clone(),
        }
    }

    pub fn snapshot_into(&self, dst: &mut GdpLayerSnapshot) -> Result<(), String> {
        if dst.conv_state.len() != self.conv_state.len() || dst.s_mat.len() != self.s_mat.len() {
            return Err("GdpLayerSnapshot size mismatch in snapshot_into".to_string());
        }
        dst.conv_state.copy_from_slice(&self.conv_state);
        dst.s_mat.copy_from_slice(&self.s_mat);
        Ok(())
    }

    pub fn restore(&mut self, snap: &GdpLayerSnapshot) -> Result<(), String> {
        if snap.conv_state.len() != self.conv_state.len() || snap.s_mat.len() != self.s_mat.len() {
            return Err("GdpLayerSnapshot size mismatch in restore".to_string());
        }
        self.conv_state.copy_from_slice(&snap.conv_state);
        self.s_mat.copy_from_slice(&snap.s_mat);
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MqaDsaLayerCache {
    pub max_context: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub value_head_dim: usize,
    pub indexer_head_dim: usize,
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub idx_k_cache: Vec<f32>,
    pub seq_len: usize,
}

impl MqaDsaLayerCache {
    pub fn new(
        max_context: usize,
        n_kv_heads: usize,
        head_dim: usize,
        value_head_dim: usize,
        indexer_head_dim: usize,
    ) -> Result<Self, String> {
        if max_context == 0
            || n_kv_heads == 0
            || head_dim == 0
            || value_head_dim == 0
            || indexer_head_dim == 0
        {
            return Err(format!(
                "invalid MqaDsaLayerCache dims: max_ctx={max_context} n_kv={n_kv_heads} hd={head_dim} vhd={value_head_dim} id={indexer_head_dim}"
            ));
        }
        let k_len = max_context
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| "MqaDsaLayerCache k_cache overflow".to_string())?;
        let v_len = max_context
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(value_head_dim))
            .ok_or_else(|| "MqaDsaLayerCache v_cache overflow".to_string())?;
        let idx_len = max_context
            .checked_mul(indexer_head_dim)
            .ok_or_else(|| "MqaDsaLayerCache idx_k_cache overflow".to_string())?;
        Ok(Self {
            max_context,
            n_kv_heads,
            head_dim,
            value_head_dim,
            indexer_head_dim,
            k_cache: vec![0.0f32; k_len],
            v_cache: vec![0.0f32; v_len],
            idx_k_cache: vec![0.0f32; idx_len],
            seq_len: 0,
        })
    }

    #[inline]
    pub fn k_stride(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    #[inline]
    pub fn v_stride(&self) -> usize {
        self.n_kv_heads * self.value_head_dim
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn append_token(
        &mut self,
        k: &[f32],
        v: &[f32],
        k_idx: &[f32],
    ) -> Result<usize, String> {
        let ks = self.k_stride();
        let vs = self.v_stride();
        if k.len() != ks || v.len() != vs || k_idx.len() != self.indexer_head_dim {
            return Err(format!(
                "MqaDsaLayerCache::append_token dim mismatch: k={} (exp {ks}) v={} (exp {vs}) k_idx={} (exp {})",
                k.len(),
                v.len(),
                k_idx.len(),
                self.indexer_head_dim
            ));
        }
        if self.seq_len >= self.max_context {
            return Err(format!(
                "MqaDsaLayerCache overflow: seq_len {} >= max_context {}",
                self.seq_len, self.max_context
            ));
        }
        let pos = self.seq_len;
        self.k_cache[pos * ks..(pos + 1) * ks].copy_from_slice(k);
        self.v_cache[pos * vs..(pos + 1) * vs].copy_from_slice(v);
        self.idx_k_cache[pos * self.indexer_head_dim..(pos + 1) * self.indexer_head_dim]
            .copy_from_slice(k_idx);
        self.seq_len = pos + 1;
        Ok(pos)
    }

    #[inline]
    pub fn k_at(&self, pos: usize) -> Option<&[f32]> {
        if pos >= self.seq_len {
            return None;
        }
        let ks = self.k_stride();
        Some(&self.k_cache[pos * ks..(pos + 1) * ks])
    }

    #[inline]
    pub fn v_at(&self, pos: usize) -> Option<&[f32]> {
        if pos >= self.seq_len {
            return None;
        }
        let vs = self.v_stride();
        Some(&self.v_cache[pos * vs..(pos + 1) * vs])
    }

    #[inline]
    pub fn idx_k_at(&self, pos: usize) -> Option<&[f32]> {
        if pos >= self.seq_len {
            return None;
        }
        let id = self.indexer_head_dim;
        Some(&self.idx_k_cache[pos * id..(pos + 1) * id])
    }

    pub fn rollback_to(&mut self, target_seq_len: usize) -> Result<(), String> {
        if target_seq_len > self.seq_len {
            return Err(format!(
                "MqaDsaLayerCache::rollback_to target {target_seq_len} > current seq_len {}",
                self.seq_len
            ));
        }
        self.seq_len = target_seq_len;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StateCheckpoint {
    pub id: u64,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub wide_streams: Vec<f32>,
    pub gdp_snapshots: Vec<GdpLayerSnapshot>,
    pub phase: CheckpointPhase,
}

impl StateCheckpoint {
    #[inline]
    pub const fn is_armed(&self) -> bool {
        matches!(self.phase, CheckpointPhase::Armed)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkState {
    pub n_embd: usize,
    pub wide_stream_count: usize,
    pub max_context: usize,
    pub wide_streams: Vec<f32>,
    pub wide_streams_scratch: Vec<f32>,
    pub gdp_states: Vec<GdpLayerState>,
    pub gdp_layer_slot: Vec<Option<usize>>,
    pub mqa_caches: Vec<MqaDsaLayerCache>,
    pub mqa_layer_slot: Vec<Option<usize>>,
    pub mtp_cache: Option<MqaDsaLayerCache>,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub spec_mode: StateSpecMode,
    next_checkpoint_id: u64,
}

impl NemoChonkState {
    pub fn new(cfg: &NemoChonkConfig, max_context: usize) -> Result<Self, String> {
        cfg.validate()?;
        if max_context == 0 || max_context > cfg.context_length {
            return Err(format!(
                "invalid NemoChonkState max_context={max_context} (model context_length={})",
                cfg.context_length
            ));
        }
        let ws_len = cfg
            .wide_stream_count
            .checked_mul(cfg.n_embd)
            .ok_or_else(|| "NemoChonkState wide_streams overflow".to_string())?;

        let block_count = cfg.block_count();
        let mut gdp_states = Vec::with_capacity(cfg.n_gdp_layers());
        let mut gdp_layer_slot = vec![None; block_count];
        let mut mqa_caches = Vec::with_capacity(cfg.n_mqa_dsa_layers());
        let mut mqa_layer_slot = vec![None; block_count];

        let gdp_dv = cfg.gdp_v_head_dim();
        let gdp_ch = cfg.gdp_conv_channels();

        for il in 0..cfg.n_layer {
            if cfg.is_gdp_layer(il) {
                let slot = gdp_states.len();
                gdp_states.push(GdpLayerState::new(
                    cfg.ssm_group_count,
                    cfg.ssm_state_size,
                    gdp_dv,
                    cfg.ssm_conv_kernel,
                    gdp_ch,
                )?);
                gdp_layer_slot[il] = Some(slot);
            } else {
                let slot = mqa_caches.len();
                let n_kv = cfg.n_head_kv_per_layer[il];
                mqa_caches.push(MqaDsaLayerCache::new(
                    max_context,
                    n_kv,
                    cfg.head_dim,
                    cfg.value_head_dim,
                    cfg.indexer_head_dim,
                )?);
                mqa_layer_slot[il] = Some(slot);
            }
        }

        let mtp_cache = if let Some(mtp_il) = cfg.mtp_layer_idx() {
            let n_kv = cfg.n_head_kv_per_layer[mtp_il];
            Some(MqaDsaLayerCache::new(
                max_context,
                n_kv,
                cfg.head_dim,
                cfg.value_head_dim,
                cfg.indexer_head_dim,
            )?)
        } else {
            None
        };

        Ok(Self {
            n_embd: cfg.n_embd,
            wide_stream_count: cfg.wide_stream_count,
            max_context,
            wide_streams: vec![0.0f32; ws_len],
            wide_streams_scratch: vec![0.0f32; ws_len],
            gdp_states,
            gdp_layer_slot,
            mqa_caches,
            mqa_layer_slot,
            mtp_cache,
            seq_len: 0,
            mtp_seq_len: 0,
            spec_mode: StateSpecMode::Normal,
            next_checkpoint_id: 1,
        })
    }

    pub fn reset(&mut self) {
        self.wide_streams.fill(0.0);
        self.wide_streams_scratch.fill(0.0);
        for g in &mut self.gdp_states {
            g.reset();
        }
        for c in &mut self.mqa_caches {
            c.reset();
        }
        if let Some(mc) = &mut self.mtp_cache {
            mc.reset();
        }
        self.seq_len = 0;
        self.mtp_seq_len = 0;
        self.spec_mode = StateSpecMode::Normal;
    }

    pub fn init_wide_streams_from_embed(&mut self, embed: &[f32]) -> Result<(), String> {
        if embed.len() != self.n_embd {
            return Err(format!(
                "init_wide_streams_from_embed len {} != n_embd {}",
                embed.len(),
                self.n_embd
            ));
        }
        for s in 0..self.wide_stream_count {
            let off = s * self.n_embd;
            self.wide_streams[off..off + self.n_embd].copy_from_slice(embed);
        }
        Ok(())
    }

    #[inline]
    pub fn stream_slice(&self, s: usize) -> Option<&[f32]> {
        if s >= self.wide_stream_count {
            return None;
        }
        let off = s * self.n_embd;
        Some(&self.wide_streams[off..off + self.n_embd])
    }

    #[inline]
    pub fn gdp_state_for_layer(&self, il: usize) -> Option<&GdpLayerState> {
        let slot = (*self.gdp_layer_slot.get(il)?)?;
        self.gdp_states.get(slot)
    }

    #[inline]
    pub fn gdp_state_for_layer_mut(&mut self, il: usize) -> Option<&mut GdpLayerState> {
        let slot = (*self.gdp_layer_slot.get(il)?)?;
        self.gdp_states.get_mut(slot)
    }

    #[inline]
    pub fn mqa_cache_for_layer(&self, il: usize) -> Option<&MqaDsaLayerCache> {
        let slot = (*self.mqa_layer_slot.get(il)?)?;
        self.mqa_caches.get(slot)
    }

    #[inline]
    pub fn mqa_cache_for_layer_mut(&mut self, il: usize) -> Option<&mut MqaDsaLayerCache> {
        let slot = (*self.mqa_layer_slot.get(il)?)?;
        self.mqa_caches.get_mut(slot)
    }

    #[inline]
    pub fn gdp_state_bytes_f32(&self) -> usize {
        self.gdp_states.iter().map(GdpLayerState::state_bytes_f32).sum()
    }

    pub fn alloc_checkpoint(&self) -> StateCheckpoint {
        StateCheckpoint {
            id: 0,
            seq_len: self.seq_len,
            mtp_seq_len: self.mtp_seq_len,
            wide_streams: vec![0.0f32; self.wide_streams.len()],
            gdp_snapshots: self
                .gdp_states
                .iter()
                .map(|g| GdpLayerSnapshot {
                    conv_state: vec![0.0f32; g.conv_state.len()],
                    s_mat: vec![0.0f32; g.s_mat.len()],
                })
                .collect(),
            phase: CheckpointPhase::Armed,
        }
    }

    pub fn snapshot(&self) -> StateCheckpoint {
        StateCheckpoint {
            id: self.next_checkpoint_id,
            seq_len: self.seq_len,
            mtp_seq_len: self.mtp_seq_len,
            wide_streams: self.wide_streams.clone(),
            gdp_snapshots: self.gdp_states.iter().map(GdpLayerState::snapshot).collect(),
            phase: CheckpointPhase::Armed,
        }
    }

    pub fn snapshot_into(&self, dst: &mut StateCheckpoint) -> Result<(), String> {
        if dst.wide_streams.len() != self.wide_streams.len()
            || dst.gdp_snapshots.len() != self.gdp_states.len()
        {
            return Err("StateCheckpoint layout mismatch in snapshot_into".to_string());
        }
        dst.id = self.next_checkpoint_id;
        dst.seq_len = self.seq_len;
        dst.mtp_seq_len = self.mtp_seq_len;
        dst.wide_streams.copy_from_slice(&self.wide_streams);
        for (src, snap) in self.gdp_states.iter().zip(dst.gdp_snapshots.iter_mut()) {
            src.snapshot_into(snap)?;
        }
        dst.phase = CheckpointPhase::Armed;
        Ok(())
    }

    pub fn begin_speculation(&mut self) -> Result<StateCheckpoint, String> {
        if !matches!(self.spec_mode, StateSpecMode::Normal) {
            return Err(format!(
                "cannot begin_speculation while already in {:?}",
                self.spec_mode
            ));
        }
        let id = self.next_checkpoint_id;
        self.next_checkpoint_id = self.next_checkpoint_id.wrapping_add(1).max(1);
        let cp = StateCheckpoint {
            id,
            seq_len: self.seq_len,
            mtp_seq_len: self.mtp_seq_len,
            wide_streams: self.wide_streams.clone(),
            gdp_snapshots: self.gdp_states.iter().map(GdpLayerState::snapshot).collect(),
            phase: CheckpointPhase::Armed,
        };
        self.spec_mode = StateSpecMode::Speculating {
            checkpoint_id: id,
            base_seq_len: self.seq_len,
            base_mtp_seq_len: self.mtp_seq_len,
        };
        Ok(cp)
    }

    pub fn begin_speculation_into(&mut self, dst: &mut StateCheckpoint) -> Result<(), String> {
        if !matches!(self.spec_mode, StateSpecMode::Normal) {
            return Err(format!(
                "cannot begin_speculation_into while already in {:?}",
                self.spec_mode
            ));
        }
        let id = self.next_checkpoint_id;
        self.next_checkpoint_id = self.next_checkpoint_id.wrapping_add(1).max(1);
        self.snapshot_into(dst)?;
        dst.id = id;
        self.spec_mode = StateSpecMode::Speculating {
            checkpoint_id: id,
            base_seq_len: self.seq_len,
            base_mtp_seq_len: self.mtp_seq_len,
        };
        Ok(())
    }

    pub fn commit_speculation(&mut self, cp: &mut StateCheckpoint) -> Result<(), String> {
        let StateSpecMode::Speculating {
            checkpoint_id,
            base_seq_len,
            ..
        } = self.spec_mode
        else {
            return Err("commit_speculation called when not speculating".to_string());
        };
        if !cp.is_armed() || cp.id != checkpoint_id {
            return Err(format!(
                "commit_speculation checkpoint mismatch: cp.id={} phase={:?} expected id={checkpoint_id}",
                cp.id, cp.phase
            ));
        }
        if self.seq_len < base_seq_len {
            return Err(format!(
                "commit_speculation seq_len {} < base_seq_len {base_seq_len}",
                self.seq_len
            ));
        }
        cp.phase = CheckpointPhase::Committed;
        self.spec_mode = StateSpecMode::Normal;
        Ok(())
    }

    pub fn rollback_to(&mut self, cp: &StateCheckpoint) -> Result<(), String> {
        if cp.wide_streams.len() != self.wide_streams.len()
            || cp.gdp_snapshots.len() != self.gdp_states.len()
        {
            return Err("StateCheckpoint layout mismatch in rollback_to".to_string());
        }
        if cp.seq_len > self.seq_len {
            return Err(format!(
                "cannot rollback trunk seq_len forward: target {} > current {}",
                cp.seq_len, self.seq_len
            ));
        }
        if cp.mtp_seq_len > self.mtp_seq_len {
            return Err(format!(
                "cannot rollback mtp_seq_len forward: target {} > current {}",
                cp.mtp_seq_len, self.mtp_seq_len
            ));
        }
        for cache in &self.mqa_caches {
            if cp.seq_len > cache.seq_len {
                return Err(format!(
                    "trunk MQA cache seq_len {} < checkpoint seq_len {}",
                    cache.seq_len, cp.seq_len
                ));
            }
        }
        if let Some(mc) = &self.mtp_cache {
            if cp.mtp_seq_len > mc.seq_len {
                return Err(format!(
                    "MTP MQA cache seq_len {} < checkpoint mtp_seq_len {}",
                    mc.seq_len, cp.mtp_seq_len
                ));
            }
        }

        self.wide_streams.copy_from_slice(&cp.wide_streams);
        for (dst, src) in self.gdp_states.iter_mut().zip(cp.gdp_snapshots.iter()) {
            dst.restore(src)?;
        }
        for cache in &mut self.mqa_caches {
            cache.rollback_to(cp.seq_len)?;
        }
        if let Some(mc) = &mut self.mtp_cache {
            mc.rollback_to(cp.mtp_seq_len)?;
        }
        self.seq_len = cp.seq_len;
        self.mtp_seq_len = cp.mtp_seq_len;
        if let StateSpecMode::Speculating { checkpoint_id, .. } = self.spec_mode {
            if checkpoint_id == cp.id {
                self.spec_mode = StateSpecMode::Normal;
            }
        }
        Ok(())
    }

    pub fn rollback_speculation(&mut self, cp: &mut StateCheckpoint) -> Result<(), String> {
        let StateSpecMode::Speculating { checkpoint_id, .. } = self.spec_mode else {
            return Err("rollback_speculation called when not speculating".to_string());
        };
        if !cp.is_armed() || cp.id != checkpoint_id {
            return Err(format!(
                "rollback_speculation checkpoint mismatch: cp.id={} phase={:?} expected id={checkpoint_id}",
                cp.id, cp.phase
            ));
        }
        self.rollback_to(cp)?;
        cp.phase = CheckpointPhase::RolledBack;
        self.spec_mode = StateSpecMode::Normal;
        Ok(())
    }

    pub fn rollback_mtp_only(&mut self, target_mtp_seq_len: usize) -> Result<(), String> {
        if target_mtp_seq_len > self.mtp_seq_len {
            return Err(format!(
                "rollback_mtp_only target {target_mtp_seq_len} > current mtp_seq_len {}",
                self.mtp_seq_len
            ));
        }
        if let Some(mc) = &mut self.mtp_cache {
            mc.rollback_to(target_mtp_seq_len)?;
        }
        self.mtp_seq_len = target_mtp_seq_len;
        Ok(())
    }
}
