#[derive(Clone, Debug, PartialEq)]
pub struct SConvSlotState {
    kernel_size: usize,
    channels: usize,
    history: Vec<f32>,
}

impl SConvSlotState {
    pub fn new(kernel_size: usize, channels: usize) -> Result<Self, String> {
        if kernel_size < 2 || kernel_size > 64 {
            return Err(format!("invalid SConv kernel_size={kernel_size}"));
        }
        if channels == 0 {
            return Err("SConv channels must be > 0".to_string());
        }
        let hist_len = (kernel_size - 1)
            .checked_mul(channels)
            .ok_or("SConv history overflow")?;
        Ok(Self {
            kernel_size,
            channels,
            history: vec![0.0f32; hist_len],
        })
    }

    #[inline]
    pub fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn history(&self) -> &[f32] {
        &self.history
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }

    pub fn step_channel_slice(
        &mut self,
        offset: usize,
        cur: &[f32],
        static_weight: &[f32],
        dynamic_taps: Option<(&[f32], usize)>,
        out: &mut [f32],
    ) -> Result<(), String> {
        let n_ch = cur.len();
        let k = self.kernel_size;
        let past_len = k - 1;
        if offset + n_ch > self.channels {
            return Err(format!(
                "SConv slice [{offset}..{}] exceeds channels {}",
                offset + n_ch,
                self.channels
            ));
        }
        if static_weight.len() != n_ch * k || out.len() != n_ch {
            return Err("SConv weight/output length mismatch".to_string());
        }

        let has_dynamic = dynamic_taps.is_some();
        let head_dim = if let Some((dyn_w, n_heads)) = dynamic_taps {
            if n_heads == 0 || n_ch % n_heads != 0 || dyn_w.len() != n_heads * k {
                return Err("invalid SConv dynamic taps shape".to_string());
            }
            n_ch / n_heads
        } else {
            0
        };

        let denom = (((if has_dynamic { 2 } else { 1 }) * k + 1) as f64).sqrt();
        let inv_scale = 1.0f64 / denom;

        for c in 0..n_ch {
            let hist_off = (offset + c) * past_len;
            let w_off = c * k;
            let mut static_acc = 0.0f64;
            for i in 0..past_len {
                static_acc +=
                    (self.history[hist_off + i] as f64) * (static_weight[w_off + i] as f64);
            }
            static_acc += (cur[c] as f64) * (static_weight[w_off + past_len] as f64);

            let dyn_acc = if let Some((dyn_w, _n_heads)) = dynamic_taps {
                let h = c / head_dim;
                let tap_base = h * k;
                let mut d_sum = (dyn_w[tap_base] as f64) * (cur[c] as f64);
                for lag in 1..k {
                    let past_idx = past_len - lag;
                    d_sum += (dyn_w[tap_base + lag] as f64)
                        * (self.history[hist_off + past_idx] as f64);
                }
                d_sum
            } else {
                0.0f64
            };

            out[c] = (((cur[c] as f64) + static_acc + dyn_acc) * inv_scale) as f32;

            for i in 0..(past_len - 1) {
                self.history[hist_off + i] = self.history[hist_off + i + 1];
            }
            self.history[hist_off + past_len - 1] = cur[c];
        }

        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SConvLayerBankSnapshot {
    pub slots: Vec<SConvSlotState>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SConvLayerBank {
    slots: Vec<SConvSlotState>,
}

impl SConvLayerBank {
    pub fn new(n_slots: usize, kernel_size: usize, channels: usize) -> Result<Self, String> {
        if n_slots == 0 {
            return Err("SConvLayerBank n_slots must be > 0".to_string());
        }
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            slots.push(SConvSlotState::new(kernel_size, channels)?);
        }
        Ok(Self { slots })
    }

    #[inline]
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn slot(&self, idx: usize) -> &SConvSlotState {
        &self.slots[idx]
    }

    #[inline]
    pub fn slot_mut(&mut self, idx: usize) -> &mut SConvSlotState {
        &mut self.slots[idx]
    }

    pub fn snapshot(&self) -> SConvLayerBankSnapshot {
        SConvLayerBankSnapshot {
            slots: self.slots.clone(),
        }
    }

    pub fn restore(&mut self, snap: &SConvLayerBankSnapshot) -> Result<(), String> {
        if snap.slots.len() != self.slots.len() {
            return Err(format!(
                "SConvLayerBank snapshot slot count {} != {}",
                snap.slots.len(),
                self.slots.len()
            ));
        }
        for (dst, src) in self.slots.iter_mut().zip(snap.slots.iter()) {
            if dst.kernel_size != src.kernel_size || dst.channels != src.channels {
                return Err("SConvLayerBank snapshot shape mismatch".to_string());
            }
            dst.history.copy_from_slice(&src.history);
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        for s in &mut self.slots {
            s.reset();
        }
    }
}
