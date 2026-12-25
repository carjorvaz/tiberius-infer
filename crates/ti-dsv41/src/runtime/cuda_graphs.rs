use ti_cuda::CudaGraphExec;

use super::{Dsv41Runtime, ATTN_SUBCHUNK};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecodeGraphTarget {
    SingleSlot(usize),
    BatchSlots,
}

pub(super) struct DecodeGraphs {
    pub(super) pre_attn: Vec<Option<CudaGraphExec>>,
    pub(super) post_attn: Vec<CudaGraphExec>,
    pub(super) shexp: Vec<CudaGraphExec>,
    pub(super) hc_ffn: Vec<CudaGraphExec>,
    pub(super) ffn_post: Vec<Option<CudaGraphExec>>,
    pub(super) ffn_post_next_pre: Vec<Option<CudaGraphExec>>,
    pub(super) head: Option<CudaGraphExec>,
    pub(super) head_all: Option<CudaGraphExec>,
}

pub(super) struct GraphCaptureState {
    pub(super) active: bool,
    cap_pre: Vec<Option<CudaGraphExec>>,
    cap_post: Vec<CudaGraphExec>,
    cap_sh: Vec<CudaGraphExec>,
    cap_hc_ffn: Vec<CudaGraphExec>,
    cap_ffn_post: Vec<Option<CudaGraphExec>>,
    cap_ffn_post_next_pre: Vec<Option<CudaGraphExec>>,
}

impl GraphCaptureState {
    pub(super) fn new(active: bool, n_layers: usize, defer_hc_ffn: bool) -> Self {
        Self {
            active,
            cap_pre: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_post: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_sh: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_hc_ffn: if active && defer_hc_ffn {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_ffn_post: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_ffn_post_next_pre: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
        }
    }

    pub(super) fn push_skipped_pre(&mut self) {
        if self.active {
            self.cap_pre.push(None);
        }
    }
}

impl Dsv41Runtime {
    pub(super) fn invalidate_decode_graphs(&mut self) {
        let any_slot = self
            .decode_graphs_slots
            .iter()
            .flat_map(|s| s.iter().flatten())
            .any(Option::is_some);
        let any_batch = self
            .decode_graphs_batch
            .iter()
            .flatten()
            .any(Option::is_some);
        if any_slot || any_batch {
            let _ = self.stream.synchronize();
        }
        for slot_graphs in &mut self.decode_graphs_slots {
            *slot_graphs = [
                [None, None, None, None, None, None, None, None, None],
                [None, None, None, None, None, None, None, None, None],
            ];
        }
        self.decode_graphs_batch = [
            [None, None, None, None, None, None, None, None, None],
            [None, None, None, None, None, None, None, None, None],
        ];
    }

    pub(super) fn can_use_decode_graphs(&self, nt: usize) -> bool {
        self.use_cuda_graphs && (nt == 1 || (self.opt_mt && nt <= 8))
    }

    #[inline]
    pub(super) fn decode_graph_bucket(&self) -> usize {
        usize::from(self.lora_active)
    }

    #[inline]
    pub(super) fn get_decode_graphs(
        &self,
        target: DecodeGraphTarget,
        nt: usize,
    ) -> Option<&DecodeGraphs> {
        let bucket = self.decode_graph_bucket();
        match target {
            DecodeGraphTarget::SingleSlot(slot) => self
                .decode_graphs_slots
                .get(slot)
                .and_then(|s| s[bucket].get(nt))
                .and_then(Option::as_ref),
            DecodeGraphTarget::BatchSlots => {
                self.decode_graphs_batch[bucket].get(nt).and_then(Option::as_ref)
            }
        }
    }

    #[inline]
    fn get_decode_graphs_slot_mut(
        &mut self,
        target: DecodeGraphTarget,
        nt: usize,
    ) -> Option<&mut Option<DecodeGraphs>> {
        let bucket = self.decode_graph_bucket();
        match target {
            DecodeGraphTarget::SingleSlot(slot) => self
                .decode_graphs_slots
                .get_mut(slot)
                .and_then(|s| s[bucket].get_mut(nt)),
            DecodeGraphTarget::BatchSlots => self.decode_graphs_batch[bucket].get_mut(nt),
        }
    }

    pub(super) fn is_head_graph_capture(
        &self,
        target: DecodeGraphTarget,
        nt: usize,
        use_dg: bool,
        all_logits: bool,
    ) -> bool {
        use_dg
            && self.get_decode_graphs(target, nt).is_some_and(|dg| {
                if all_logits {
                    dg.head_all.is_none()
                } else {
                    dg.head.is_none()
                }
            })
    }

    fn launch_pre_attn_for_target(
        &self,
        target: DecodeGraphTarget,
        il: usize,
        sub0: usize,
        sub_m: usize,
        async_engram: bool,
    ) -> Result<(), String> {
        match target {
            DecodeGraphTarget::SingleSlot(slot) => {
                self.launch_layer_pre_attn_slot(il, slot, sub0, sub_m, async_engram)
            }
            DecodeGraphTarget::BatchSlots => {
                self.launch_layer_pre_attn_proj(il, sub0, sub_m, async_engram)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_pre_attn(
        &self,
        target: DecodeGraphTarget,
        nt: usize,
        il: usize,
        sub0: usize,
        sub_m: usize,
        async_engram: bool,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(dg) = self.get_decode_graphs(target, nt) {
                dg.pre_attn[il]
                    .as_ref()
                    .ok_or_else(|| {
                        format!("missing pre_attn decode graph for target={target:?} nt={nt} layer={il}")
                    })?
                    .launch(&self.stream)
            } else if cap.active {
                let g = self.stream.capture_graph(|_| {
                    self.launch_pre_attn_for_target(target, il, 0, nt, async_engram)
                })?;
                g.launch(&self.stream)?;
                cap.cap_pre.push(Some(g));
                Ok(())
            } else {
                self.launch_pre_attn_for_target(target, il, 0, nt, async_engram)
            }
        } else {
            self.launch_pre_attn_for_target(target, il, sub0, sub_m, async_engram)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_post_attn(
        &self,
        target: DecodeGraphTarget,
        nt: usize,
        il: usize,
        sub0: usize,
        sub_m: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        write_ddio: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(dg) = self.get_decode_graphs(target, nt) {
                dg.post_attn[il].launch(&self.stream)
            } else if cap.active {
                let g = self.stream.capture_graph(|_| {
                    self.launch_layer_post_attn_ext(il, 0, nt, defer_hc_ffn, write_ddio)
                })?;
                g.launch(&self.stream)?;
                cap.cap_post.push(g);
                Ok(())
            } else {
                self.launch_layer_post_attn_ext(il, 0, nt, defer_hc_ffn, write_ddio)
            }
        } else {
            self.launch_layer_post_attn_ext(il, sub0, sub_m, defer_hc_ffn, write_ddio)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_shexp(
        &self,
        target: DecodeGraphTarget,
        nt: usize,
        il: usize,
        sub0: usize,
        sub_m: usize,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(dg) = self.get_decode_graphs(target, nt) {
                dg.shexp[il].launch(&self.stream)
            } else if cap.active {
                let g = self
                    .stream
                    .capture_graph(|_| self.launch_layer_shexp(il, 0, nt))?;
                g.launch(&self.stream)?;
                cap.cap_sh.push(g);
                Ok(())
            } else {
                self.launch_layer_shexp(il, 0, nt)
            }
        } else {
            self.launch_layer_shexp(il, sub0, sub_m)
        }
    }

    pub(super) fn run_or_capture_hc_ffn(
        &self,
        target: DecodeGraphTarget,
        nt: usize,
        il: usize,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(dg) = self.get_decode_graphs(target, nt) {
                dg.hc_ffn[il].launch(&self.stream)
            } else if cap.active {
                let g = self
                    .stream
                    .capture_graph(|_| self.launch_layer_hc_ffn(il, 0, nt))?;
                g.launch(&self.stream)?;
                cap.cap_hc_ffn.push(g);
                Ok(())
            } else {
                self.launch_layer_hc_ffn(il, 0, nt)
            }
        } else {
            self.launch_layer_hc_ffn(il, 0, nt)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_ffn_post(
        &self,
        target: DecodeGraphTarget,
        nt: usize,
        il: usize,
        can_merge_next: bool,
        async_engram: bool,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<bool, String> {
        if use_dg {
            if can_merge_next {
                if let Some(dg) = self.get_decode_graphs(target, nt) {
                    dg.ffn_post_next_pre[il]
                        .as_ref()
                        .ok_or_else(|| {
                            format!(
                                "missing ffn_post_next_pre decode graph for target={target:?} nt={nt} layer={il}"
                            )
                        })?
                        .launch(&self.stream)?;
                } else if cap.active {
                    let g = self.stream.capture_graph(|_| {
                        self.launch_layer_ffn_post(il, 0, nt)?;
                        self.launch_pre_attn_for_target(target, il + 1, 0, nt, async_engram)
                    })?;
                    g.launch(&self.stream)?;
                    cap.cap_ffn_post.push(None);
                    cap.cap_ffn_post_next_pre.push(Some(g));
                } else {
                    self.launch_layer_ffn_post(il, 0, nt)?;
                    self.launch_pre_attn_for_target(target, il + 1, 0, nt, async_engram)?;
                }
                Ok(true)
            } else {
                if let Some(dg) = self.get_decode_graphs(target, nt) {
                    dg.ffn_post[il]
                        .as_ref()
                        .ok_or_else(|| {
                            format!(
                                "missing ffn_post decode graph for target={target:?} nt={nt} layer={il}"
                            )
                        })?
                        .launch(&self.stream)?;
                } else if cap.active {
                    let g = self
                        .stream
                        .capture_graph(|_| self.launch_layer_ffn_post(il, 0, nt))?;
                    g.launch(&self.stream)?;
                    cap.cap_ffn_post.push(Some(g));
                    cap.cap_ffn_post_next_pre.push(None);
                } else {
                    self.launch_layer_ffn_post(il, 0, nt)?;
                }
                Ok(false)
            }
        } else if self.cfg.hc_mult == 4 && (self.cfg.n_embd & 3) == 0 {
            self.launch_layer_ffn_post(il, 0, nt)?;
            Ok(false)
        } else {
            let mut fsub = 0usize;
            while fsub < nt {
                let fsm = (nt - fsub).min(ATTN_SUBCHUNK);
                self.launch_layer_ffn_post(il, fsub, fsm)?;
                fsub += fsm;
            }
            Ok(false)
        }
    }

    pub(super) fn commit_captured_graphs(
        &mut self,
        target: DecodeGraphTarget,
        nt: usize,
        cap: GraphCaptureState,
    ) {
        if cap.active {
            if self.get_decode_graphs(target, nt).is_some() {
                let _ = self.stream.synchronize();
            }
            if let Some(slot) = self.get_decode_graphs_slot_mut(target, nt) {
                *slot = Some(DecodeGraphs {
                    pre_attn: cap.cap_pre,
                    post_attn: cap.cap_post,
                    shexp: cap.cap_sh,
                    hc_ffn: cap.cap_hc_ffn,
                    ffn_post: cap.cap_ffn_post,
                    ffn_post_next_pre: cap.cap_ffn_post_next_pre,
                    head: None,
                    head_all: None,
                });
            }
        }
    }

    pub(super) fn run_or_capture_head(
        &mut self,
        target: DecodeGraphTarget,
        nt: usize,
        all_logits: bool,
        use_dg: bool,
    ) -> Result<(), String> {
        if use_dg && self.get_decode_graphs(target, nt).is_some() {
            let launched = if let Some(dg) = self.get_decode_graphs(target, nt) {
                let slot = if all_logits { &dg.head_all } else { &dg.head };
                if let Some(ref hg) = slot {
                    hg.launch(&self.stream)?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !launched {
                let hg = self
                    .stream
                    .capture_graph(|_| self.launch_head(nt, all_logits))?;
                hg.launch(&self.stream)?;
                if let Some(Some(ref mut dg)) = self.get_decode_graphs_slot_mut(target, nt) {
                    if all_logits {
                        dg.head_all = Some(hg);
                    } else {
                        dg.head = Some(hg);
                    }
                }
            }
            Ok(())
        } else {
            self.launch_head(nt, all_logits)
        }
    }
}
