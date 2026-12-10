use crate::attn_res::{rmsnorm_no_gamma_f32, rmsnorm_weighted_f32};
use crate::config::{Inkling2Config, INKLING2_LOOP_CTRL_COUNT};
use crate::sconv::{SConvLayerBank, SConvLayerBankSnapshot};

pub const LOOP_CTRL_Q: usize = 0;
pub const LOOP_CTRL_K: usize = 1;
pub const LOOP_CTRL_V: usize = 2;
pub const LOOP_CTRL_FFN: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopStage {
    Prelude,
    Core { pass: usize },
    Coda,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopVisit {
    pub visit_idx: usize,
    pub phys_layer: usize,
    pub cache_slot: usize,
    pub stage: LoopStage,
    pub has_cross_pass_msg: bool,
    pub is_pass_reset: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopSchedule {
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub n_logical_slots: usize,
    pub visits: Vec<LoopVisit>,
}

impl LoopSchedule {
    pub fn from_config(cfg: &Inkling2Config) -> Result<Self, String> {
        cfg.validate()?;
        let n_phys = cfg.n_layer_phys;
        let core_start = cfg.loop_cfg.core_start;
        let core_end = cfg.loop_cfg.core_end;
        let num_passes = cfg.loop_cfg.num_passes;
        let core_len = core_end - core_start;
        let n_logical_slots = cfg.n_logical_layers();

        let mut visits = Vec::with_capacity(n_logical_slots);
        let mut visit_idx = 0usize;

        for il in 0..core_start {
            visits.push(LoopVisit {
                visit_idx,
                phys_layer: il,
                cache_slot: il,
                stage: LoopStage::Prelude,
                has_cross_pass_msg: false,
                is_pass_reset: false,
            });
            visit_idx += 1;
        }

        for pass in 0..num_passes {
            for ip in core_start..core_end {
                let cache_slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * core_len + (ip - core_start)
                };
                visits.push(LoopVisit {
                    visit_idx,
                    phys_layer: ip,
                    cache_slot,
                    stage: LoopStage::Core { pass },
                    has_cross_pass_msg: pass > 0,
                    is_pass_reset: pass > 0 && ip == core_start,
                });
                visit_idx += 1;
            }
        }

        for il in core_end..n_phys {
            visits.push(LoopVisit {
                visit_idx,
                phys_layer: il,
                cache_slot: il,
                stage: LoopStage::Coda,
                has_cross_pass_msg: false,
                is_pass_reset: false,
            });
            visit_idx += 1;
        }

        if visits.len() != n_logical_slots {
            return Err(format!(
                "loop schedule visit count {} != n_logical_slots {}",
                visits.len(),
                n_logical_slots
            ));
        }
        Ok(Self {
            n_phys,
            core_start,
            core_end,
            num_passes,
            n_logical_slots,
            visits,
        })
    }

    pub fn verify_bijection(&self) -> Result<(), String> {
        let mut seen = vec![false; self.n_logical_slots];
        for v in &self.visits {
            if v.cache_slot >= self.n_logical_slots {
                return Err(format!(
                    "visit {} cache_slot {} >= {}",
                    v.visit_idx, v.cache_slot, self.n_logical_slots
                ));
            }
            if seen[v.cache_slot] {
                return Err(format!(
                    "duplicate cache_slot {} at visit {}",
                    v.cache_slot, v.visit_idx
                ));
            }
            seen[v.cache_slot] = true;
            if v.phys_layer >= self.n_phys {
                return Err(format!(
                    "visit {} phys_layer {} >= {}",
                    v.visit_idx, v.phys_layer, self.n_phys
                ));
            }
        }
        if seen.iter().any(|&s| !s) {
            return Err("loop schedule missed at least one logical cache slot".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct LoopControllerWeights {
    pub msg_query: Vec<f32>,
    pub ctrl_down: [Vec<f32>; INKLING2_LOOP_CTRL_COUNT],
    pub ctrl_gain: [Vec<f32>; INKLING2_LOOP_CTRL_COUNT],
    pub ctrl_forget: [Vec<f32>; INKLING2_LOOP_CTRL_COUNT],
    pub n_embd: usize,
    pub gate_rank: usize,
}

pub fn apply_loop_control_f32(
    cur: &[f32],
    message: &[f32],
    ctrl_down: &[f32],
    ctrl_gain: &[f32],
    ctrl_forget: &[f32],
    n_embd: usize,
    gate_rank: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert_eq!(cur.len(), n_embd);
    assert_eq!(message.len(), n_embd);
    assert_eq!(out.len(), n_embd);
    assert_eq!(ctrl_down.len(), gate_rank * 2 * n_embd);
    assert_eq!(ctrl_gain.len(), n_embd * gate_rank);
    assert_eq!(ctrl_forget.len(), n_embd * gate_rank);

    let mut gate_in = vec![0.0f32; 2 * n_embd];
    rmsnorm_no_gamma_f32(cur, eps, &mut gate_in[..n_embd]);
    rmsnorm_no_gamma_f32(message, eps, &mut gate_in[n_embd..]);

    let mut z = vec![0.0f32; gate_rank];
    for r in 0..gate_rank {
        let row = &ctrl_down[r * (2 * n_embd)..(r + 1) * (2 * n_embd)];
        let mut acc = 0.0f64;
        for j in 0..(2 * n_embd) {
            acc += (row[j] as f64) * (gate_in[j] as f64);
        }
        z[r] = acc as f32;
    }

    for i in 0..n_embd {
        let gr = &ctrl_gain[i * gate_rank..(i + 1) * gate_rank];
        let fr = &ctrl_forget[i * gate_rank..(i + 1) * gate_rank];
        let mut g_acc = 0.0f64;
        let mut f_acc = 0.0f64;
        for r in 0..gate_rank {
            let zr = z[r] as f64;
            g_acc += (gr[r] as f64) * zr;
            f_acc += (fr[r] as f64) * zr;
        }
        let gain = g_acc.tanh();
        let forget = f_acc.tanh();
        let c = cur[i] as f64;
        let m = message[i] as f64;
        out[i] = ((c - forget * c) + gain * m) as f32;
    }
}

pub fn normalize_loop_inputs_f32(
    inputs: &mut [Vec<f32>; 3],
    is_swa: bool,
    has_messages: bool,
    attn_norm: Option<&[f32]>,
    q_inp_norm: Option<&[f32]>,
    k_inp_norm: Option<&[f32]>,
    v_inp_norm: Option<&[f32]>,
    eps: f32,
) {
    let n_embd = inputs[0].len();
    let mut tmp = vec![0.0f32; n_embd];
    if is_swa && has_messages {
        let w = attn_norm.expect("SWA layer requires attn_norm");
        for inp in inputs.iter_mut() {
            rmsnorm_weighted_f32(inp, w, eps, &mut tmp);
            inp.copy_from_slice(&tmp);
        }
    } else if is_swa {
        let w = attn_norm.expect("SWA layer requires attn_norm");
        rmsnorm_weighted_f32(&inputs[0], w, eps, &mut tmp);
        inputs[0].copy_from_slice(&tmp);
        inputs[1].copy_from_slice(&tmp);
        inputs[2].copy_from_slice(&tmp);
    } else {
        let qw = q_inp_norm.expect("full-attn layer requires attn_q_inp_norm");
        let kw = k_inp_norm.expect("full-attn layer requires attn_k_inp_norm");
        let vw = v_inp_norm.expect("full-attn layer requires attn_v_inp_norm");
        rmsnorm_weighted_f32(&inputs[0], qw, eps, &mut tmp);
        inputs[0].copy_from_slice(&tmp);
        rmsnorm_weighted_f32(&inputs[1], kw, eps, &mut tmp);
        inputs[1].copy_from_slice(&tmp);
        rmsnorm_weighted_f32(&inputs[2], vw, eps, &mut tmp);
        inputs[2].copy_from_slice(&tmp);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecCheckpointPhase {
    Idle,
    Speculating {
        saved_seq_len: usize,
        draft_len: usize,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2KvSlot {
    pub is_swa: bool,
    pub window: usize,
    pub kv_dim: usize,
    pub max_len: usize,
    pub len: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl Inkling2KvSlot {
    pub fn new(is_swa: bool, window: usize, kv_dim: usize, max_len: usize) -> Self {
        Self {
            is_swa,
            window,
            kv_dim,
            max_len,
            len: 0,
            k: vec![0.0f32; max_len * kv_dim],
            v: vec![0.0f32; max_len * kv_dim],
        }
    }

    pub fn write(&mut self, pos: usize, k_vec: &[f32], v_vec: &[f32]) -> Result<(), String> {
        if pos >= self.max_len {
            return Err(format!("KV pos {pos} >= max_len {}", self.max_len));
        }
        if k_vec.len() != self.kv_dim || v_vec.len() != self.kv_dim {
            return Err("KV vector dimension mismatch".to_string());
        }
        let off = pos * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k_vec);
        self.v[off..off + self.kv_dim].copy_from_slice(v_vec);
        if pos + 1 > self.len {
            self.len = pos + 1;
        }
        Ok(())
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            let start = new_len * self.kv_dim;
            let end = self.len * self.kv_dim;
            self.k[start..end].fill(0.0);
            self.v[start..end].fill(0.0);
            self.len = new_len;
        }
    }

    pub fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
        self.len = 0;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2StateSnapshot {
    pub seq_len: usize,
    pub sconv: SConvLayerBankSnapshot,
    pub kv_lens: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoopState {
    pub schedule: LoopSchedule,
    pub kv_slots: Vec<Inkling2KvSlot>,
    pub sconv: SConvLayerBank,
    pub seq_len: usize,
    pub phase: SpecCheckpointPhase,
    checkpoint: Option<Inkling2StateSnapshot>,
}

impl Inkling2LoopState {
    pub fn new(cfg: &Inkling2Config, max_seq_len: usize) -> Result<Self, String> {
        let schedule = LoopSchedule::from_config(cfg)?;
        schedule.verify_bijection()?;
        let n_slots = schedule.n_logical_slots;
        let mut kv_slots = Vec::with_capacity(n_slots);
        for slot in 0..n_slots {
            let phys = cfg.slot_to_phys(slot);
            kv_slots.push(Inkling2KvSlot::new(
                cfg.is_swa[phys],
                cfg.sliding_window,
                cfg.kv_dim(),
                max_seq_len,
            ));
        }
        let sconv = SConvLayerBank::new(n_slots, cfg.sconv_kernel_size, cfg.sconv_channels())?;
        Ok(Self {
            schedule,
            kv_slots,
            sconv,
            seq_len: 0,
            phase: SpecCheckpointPhase::Idle,
            checkpoint: None,
        })
    }

    pub fn snapshot(&self) -> Inkling2StateSnapshot {
        Inkling2StateSnapshot {
            seq_len: self.seq_len,
            sconv: self.sconv.snapshot(),
            kv_lens: self.kv_slots.iter().map(|s| s.len).collect(),
        }
    }

    pub fn restore(&mut self, snap: &Inkling2StateSnapshot) -> Result<(), String> {
        if snap.kv_lens.len() != self.kv_slots.len() {
            return Err("snapshot kv_lens length mismatch".to_string());
        }
        self.sconv.restore(&snap.sconv)?;
        for (slot, &target_len) in self.kv_slots.iter_mut().zip(snap.kv_lens.iter()) {
            slot.truncate(target_len);
        }
        self.seq_len = snap.seq_len;
        Ok(())
    }

    pub fn begin_speculate(&mut self, draft_len: usize) -> Result<(), String> {
        if self.phase != SpecCheckpointPhase::Idle {
            return Err(format!(
                "begin_speculate requires Idle phase, got {:?}",
                self.phase
            ));
        }
        if draft_len == 0 {
            return Err("draft_len must be > 0".to_string());
        }
        self.checkpoint = Some(self.snapshot());
        self.phase = SpecCheckpointPhase::Speculating {
            saved_seq_len: self.seq_len,
            draft_len,
        };
        Ok(())
    }

    pub fn record_step_committed(&mut self, next_pos: usize) -> Result<(), String> {
        if next_pos + 1 > self.kv_slots[0].max_len {
            return Err(format!("pos {next_pos} exceeds max_seq_len"));
        }
        self.seq_len = next_pos + 1;
        Ok(())
    }

    pub fn commit_speculate(
        &mut self,
        accepted: usize,
        accepted_sconv_snap: Option<&SConvLayerBankSnapshot>,
    ) -> Result<usize, String> {
        let (saved_seq_len, draft_len) = match self.phase {
            SpecCheckpointPhase::Speculating {
                saved_seq_len,
                draft_len,
            } => (saved_seq_len, draft_len),
            SpecCheckpointPhase::Idle => {
                return Err("commit_speculate called while Idle".to_string());
            }
        };
        if accepted > draft_len {
            return Err(format!(
                "accepted {accepted} exceeds draft_len {draft_len}"
            ));
        }
        let target_len = saved_seq_len + accepted;
        if let Some(sconv_snap) = accepted_sconv_snap {
            self.sconv.restore(sconv_snap)?;
        } else if accepted == 0 {
            if let Some(ref ckpt) = self.checkpoint {
                self.sconv.restore(&ckpt.sconv)?;
            }
        }
        for slot in &mut self.kv_slots {
            slot.truncate(target_len);
        }
        self.seq_len = target_len;
        self.checkpoint = None;
        self.phase = SpecCheckpointPhase::Idle;
        Ok(target_len)
    }

    pub fn rollback_speculate(&mut self) -> Result<usize, String> {
        let ckpt = match self.phase {
            SpecCheckpointPhase::Speculating { .. } => self
                .checkpoint
                .take()
                .ok_or_else(|| "missing checkpoint during Speculating phase".to_string())?,
            SpecCheckpointPhase::Idle => {
                return Err("rollback_speculate called while Idle".to_string());
            }
        };
        self.restore(&ckpt)?;
        self.phase = SpecCheckpointPhase::Idle;
        Ok(self.seq_len)
    }

    pub fn reset(&mut self) {
        for slot in &mut self.kv_slots {
            slot.reset();
        }
        self.sconv.reset();
        self.seq_len = 0;
        self.phase = SpecCheckpointPhase::Idle;
        self.checkpoint = None;
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        self.schedule.verify_bijection()?;
        if self.kv_slots.len() != self.schedule.n_logical_slots {
            return Err("kv_slots len != n_logical_slots".to_string());
        }
        if self.sconv.n_slots() != self.schedule.n_logical_slots {
            return Err("sconv slots != n_logical_slots".to_string());
        }
        for (idx, slot) in self.kv_slots.iter().enumerate() {
            if slot.len != self.seq_len {
                return Err(format!(
                    "kv slot {idx} len {} != seq_len {}",
                    slot.len, self.seq_len
                ));
            }
        }
        match self.phase {
            SpecCheckpointPhase::Idle => {
                if self.checkpoint.is_some() {
                    return Err("Idle phase must not retain stale checkpoint".to_string());
                }
            }
            SpecCheckpointPhase::Speculating { saved_seq_len, .. } => {
                let Some(ref ckpt) = self.checkpoint else {
                    return Err("Speculating phase missing checkpoint".to_string());
                };
                if ckpt.seq_len != saved_seq_len || self.seq_len < saved_seq_len {
                    return Err(format!(
                        "Speculating seq_len {} < saved_seq_len {}",
                        self.seq_len, saved_seq_len
                    ));
                }
            }
        }
        Ok(())
    }
}
