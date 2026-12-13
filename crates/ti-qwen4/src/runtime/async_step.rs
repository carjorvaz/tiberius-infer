pub const ASYNC_STEP_RING_SLOTS: usize = 2;
pub const ASYNC_STEP_OUT_OFFSETS_BYTES: [u64; ASYNC_STEP_RING_SLOTS] = [64, 80];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PureVramAsyncInput {
    Seed { tok: i32, pos: usize },
    Continue { expected_pos: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightStep {
    pub slot_id: usize,
    pub pos: usize,
    pub input_tok: Option<i32>,
    pub ring_slot: usize,
    pub step_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PureVramAsyncState {
    Idle,
    InFlight(InFlightStep),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PureVramAsyncPipeline {
    state: PureVramAsyncState,
    step_seq: u64,
    completed_steps: u64,
    chained_steps: u64,
    flushes: u64,
}

impl Default for PureVramAsyncPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl PureVramAsyncPipeline {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: PureVramAsyncState::Idle,
            step_seq: 0,
            completed_steps: 0,
            chained_steps: 0,
            flushes: 0,
        }
    }

    #[inline]
    pub const fn state(&self) -> PureVramAsyncState {
        self.state
    }

    #[inline]
    pub const fn is_in_flight(&self) -> bool {
        matches!(self.state, PureVramAsyncState::InFlight(_))
    }

    #[inline]
    pub const fn in_flight(&self) -> Option<InFlightStep> {
        match self.state {
            PureVramAsyncState::Idle => None,
            PureVramAsyncState::InFlight(step) => Some(step),
        }
    }

    #[inline]
    pub const fn completed_steps(&self) -> u64 {
        self.completed_steps
    }

    #[inline]
    pub const fn chained_steps(&self) -> u64 {
        self.chained_steps
    }

    #[inline]
    pub const fn flushes(&self) -> u64 {
        self.flushes
    }

    #[inline]
    pub const fn output_offset_bytes(ring_slot: usize) -> u64 {
        ASYNC_STEP_OUT_OFFSETS_BYTES[ring_slot % ASYNC_STEP_RING_SLOTS]
    }

    pub fn plan_begin_seed(
        &self,
        slot_id: usize,
        tok: i32,
        pos: usize,
        max_ctx: usize,
    ) -> Result<InFlightStep, String> {
        if self.is_in_flight() {
            return Err(
                "PureVramAsyncPipeline already in flight; continue or finish before begin"
                    .to_string(),
            );
        }
        if pos >= max_ctx {
            return Err(format!(
                "PureVramAsyncPipeline seed pos {pos} >= max_ctx {max_ctx}"
            ));
        }
        Ok(InFlightStep {
            slot_id,
            pos,
            input_tok: Some(tok),
            ring_slot: 0,
            step_seq: self.step_seq.saturating_add(1),
        })
    }

    pub fn commit_begin_seed(&mut self, step: InFlightStep) -> Result<(), String> {
        if self.is_in_flight() {
            return Err("PureVramAsyncPipeline cannot commit seed while in flight".to_string());
        }
        if step.ring_slot >= ASYNC_STEP_RING_SLOTS || step.input_tok.is_none() {
            return Err("PureVramAsyncPipeline invalid seed step descriptor".to_string());
        }
        self.step_seq = step.step_seq;
        self.state = PureVramAsyncState::InFlight(step);
        Ok(())
    }

    pub fn begin_seed(
        &mut self,
        slot_id: usize,
        tok: i32,
        pos: usize,
        max_ctx: usize,
    ) -> Result<InFlightStep, String> {
        let step = self.plan_begin_seed(slot_id, tok, pos, max_ctx)?;
        self.commit_begin_seed(step)?;
        Ok(step)
    }

    pub fn plan_continue(
        &self,
        slot_id: usize,
        max_ctx: usize,
    ) -> Result<(InFlightStep, InFlightStep), String> {
        let PureVramAsyncState::InFlight(prev) = self.state else {
            return Err(
                "PureVramAsyncPipeline continue requires an active in-flight step".to_string(),
            );
        };
        if prev.slot_id != slot_id {
            return Err(format!(
                "PureVramAsyncPipeline continue slot mismatch: in-flight {} != requested {slot_id}",
                prev.slot_id
            ));
        }
        let next_pos = prev.pos.saturating_add(1);
        if next_pos >= max_ctx {
            return Err(format!(
                "PureVramAsyncPipeline continue pos {next_pos} >= max_ctx {max_ctx}"
            ));
        }
        let next = InFlightStep {
            slot_id,
            pos: next_pos,
            input_tok: None,
            ring_slot: (prev.ring_slot + 1) % ASYNC_STEP_RING_SLOTS,
            step_seq: prev.step_seq.saturating_add(1),
        };
        Ok((prev, next))
    }

    pub fn commit_continue(
        &mut self,
        mut next: InFlightStep,
        resolved_input_tok: i32,
    ) -> Result<InFlightStep, String> {
        let PureVramAsyncState::InFlight(prev) = self.state else {
            return Err(
                "PureVramAsyncPipeline commit_continue requires an active in-flight step"
                    .to_string(),
            );
        };
        if next.slot_id != prev.slot_id
            || next.pos != prev.pos.saturating_add(1)
            || next.ring_slot != (prev.ring_slot + 1) % ASYNC_STEP_RING_SLOTS
        {
            return Err("PureVramAsyncPipeline commit_continue step mismatch".to_string());
        }
        next.input_tok = Some(resolved_input_tok);
        self.step_seq = next.step_seq;
        self.completed_steps = self.completed_steps.saturating_add(1);
        self.chained_steps = self.chained_steps.saturating_add(1);
        self.state = PureVramAsyncState::InFlight(next);
        Ok(prev)
    }

    pub fn step_continue_with_token(
        &mut self,
        slot_id: usize,
        max_ctx: usize,
        prev_out_tok: i32,
    ) -> Result<(InFlightStep, InFlightStep), String> {
        let (_, next) = self.plan_continue(slot_id, max_ctx)?;
        let prev = self.commit_continue(next, prev_out_tok)?;
        let Some(committed_next) = self.in_flight() else {
            return Err("PureVramAsyncPipeline missing committed next step".to_string());
        };
        Ok((prev, committed_next))
    }

    pub fn complete_finish(&mut self) -> Result<InFlightStep, String> {
        let PureVramAsyncState::InFlight(prev) = self.state else {
            return Err("PureVramAsyncPipeline finish called while idle".to_string());
        };
        self.state = PureVramAsyncState::Idle;
        self.completed_steps = self.completed_steps.saturating_add(1);
        self.flushes = self.flushes.saturating_add(1);
        Ok(prev)
    }

    pub fn abort_to_idle(&mut self) -> Option<InFlightStep> {
        let prev = self.in_flight();
        if prev.is_some() {
            self.state = PureVramAsyncState::Idle;
            self.flushes = self.flushes.saturating_add(1);
        }
        prev
    }
}
