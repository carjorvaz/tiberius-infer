use std::sync::OnceLock;
use ti_cpu::worker_pool::{IdlePollHooks, PinnedWorkerPool, WorkerPoolConfig};
use ti_format::gguf::GgmlType;
use crate::quants::{BlockQ8K, QK_K};
use super::{dot_row_mt, repack_r4, PoolRef};

pub struct Dsv41CpuPool {
    inner: PinnedWorkerPool,
}

impl Dsv41CpuPool {
    pub fn global(n_threads: usize) -> &'static Self {
        static POOL: OnceLock<Dsv41CpuPool> = OnceLock::new();
        POOL.get_or_init(|| Self::new(n_threads))
    }

    pub fn new(n_threads: usize) -> Self {
        let mut cfg = WorkerPoolConfig::from_env(n_threads);
        cfg.pin_main_core0 = matches!(
            std::env::var("TI_DSV41_PIN_MAIN_CORE0")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "YES")
        );
        cfg.idle_poll = Some(IdlePollHooks {
            has_work: repack_r4::has_idle_repack_work,
            run_one: repack_r4::run_one_idle_repack_chunk,
        });
        Self {
            inner: PinnedWorkerPool::with_config(cfg),
        }
    }

    #[inline]
    pub fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        self.inner.parallel_for(items, ctx, func);
    }

    #[inline]
    // SAFETY: caller ensures ctx_addr remains valid and unaliased until wait_bg() returns and no bg job overlaps.
    pub unsafe fn spawn_bg(&self, func: fn(&PoolRef, usize), ctx_addr: usize) {
        // SAFETY: caller upholds ctx_addr lifetime and exclusive access until wait_bg() returns.
        unsafe {
            self.inner.spawn_bg(func, ctx_addr);
        }
    }

    #[inline]
    pub fn wait_bg(&self) {
        self.inner.wait_bg();
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.inner.n_threads()
    }

    #[inline]
    pub fn wake_idle_workers(&self) {
        self.inner.wake_idle_workers();
    }

    pub fn run_bg_and_fg_iota_test(&self, len: usize) -> (Vec<usize>, Vec<usize>) {
        let mut out = vec![0usize; len];
        struct BgCtx {
            ptr: usize,
            len: usize,
        }
        fn bg_driver(pr: &PoolRef, ca: usize) {
            // SAFETY: BgCtx stays alive on caller's stack until wait_bg() completes.
            let c = unsafe { &*(ca as *const BgCtx) };
            pr.parallel_for_workers(c.len, c, |ctx, i| {
                // SAFETY: Each index i in 0..ctx.len is uniquely claimed by one worker thread.
                unsafe {
                    *(ctx.ptr as *mut usize).add(i) = i * 3 + 7;
                }
            });
        }
        let ctx = BgCtx {
            ptr: out.as_mut_ptr() as usize,
            len: out.len(),
        };
        // SAFETY: ctx and out remain alive and unaliased until self.wait_bg() returns below.
        unsafe {
            self.spawn_bg(bg_driver, (&ctx as *const BgCtx) as usize);
        }
        self.wait_bg();
        let after_bg = out.clone();
        self.parallel_for(out.len(), &ctx, |c, i| {
            // SAFETY: Each index i in 0..c.len is uniquely claimed by one worker thread.
            unsafe {
                *(c.ptr as *mut usize).add(i) += 1;
            }
        });
        (after_bg, out)
    }
}

pub fn eval_routed_expert_mt(
    pool: &Dsv41CpuPool,
    n_embd: usize,
    n_ff: usize,
    gate_ty: GgmlType,
    gate_exp_bytes: &[u8],
    up_ty: GgmlType,
    up_exp_bytes: &[u8],
    down_ty: GgmlType,
    down_exp_bytes: &[u8],
    clamp_limit: f32,
    y_in: &[Vec<BlockQ8K>],
    out_down: &mut [f32],
) {
    let m = y_in.len();
    assert!(m >= 1 && m <= 8);
    assert_eq!(out_down.len(), m * n_embd);

    let nb_in = n_embd / QK_K;
    let nb_ff = n_ff / QK_K;
    let gate_rb = gate_ty.nbytes(n_embd).expect("supported routed expert quant type");
    let up_rb = up_ty.nbytes(n_embd).expect("supported routed expert quant type");
    let down_rb = down_ty.nbytes(n_ff).expect("supported routed expert quant type");
    let y_refs: Vec<&[BlockQ8K]> = y_in.iter().map(|v| v.as_slice()).collect();

    let mut hidden = vec![0.0f32; m * n_ff];
    const RB: usize = 64;
    let n_gu_chunks = (n_ff + RB - 1) / RB;

    struct GuCtx<'a> {
        n_ff: usize,
        gate_ty: GgmlType,
        gate_bytes: &'a [u8],
        gate_rb: usize,
        up_ty: GgmlType,
        up_bytes: &'a [u8],
        up_rb: usize,
        y_refs: &'a [&'a [BlockQ8K]],
        clamp: f32,
        hidden_ptr: usize,
    }
    let gu_ctx = GuCtx {
        n_ff,
        gate_ty,
        gate_bytes: gate_exp_bytes,
        gate_rb,
        up_ty,
        up_bytes: up_exp_bytes,
        up_rb,
        y_refs: &y_refs,
        clamp: clamp_limit,
        hidden_ptr: hidden.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_gu_chunks, &gu_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_ff);
        let m = ctx.y_refs.len();
        let mut g_buf = [0.0f32; 8 * RB];
        let mut u_buf = [0.0f32; 8 * RB];
        for (i, r) in (r0..r1).enumerate() {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            dot_row_mt(
                ctx.gate_ty,
                &ctx.gate_bytes[r * ctx.gate_rb..(r + 1) * ctx.gate_rb],
                ctx.y_refs,
                &mut g_tmp[..m],
            );
            dot_row_mt(
                ctx.up_ty,
                &ctx.up_bytes[r * ctx.up_rb..(r + 1) * ctx.up_rb],
                ctx.y_refs,
                &mut u_tmp[..m],
            );
            for t in 0..m {
                g_buf[t * RB + i] = g_tmp[t];
                u_buf[t * RB + i] = u_tmp[t];
            }
        }
        let hid_base = ctx.hidden_ptr as *mut f32;
        for t in 0..m {
            for (i, r) in (r0..r1).enumerate() {
                let gv = g_buf[t * RB + i];
                let uv = u_buf[t * RB + i].clamp(-ctx.clamp, ctx.clamp);
                let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                let silu = (gv * sig).min(ctx.clamp);
                // SAFETY: each worker owns disjoint row chunk r0..r1 within hidden (m * n_ff).
                unsafe {
                    *hid_base.add(t * ctx.n_ff + r) = silu * uv;
                }
            }
        }
    });

    let mut q_hid = vec![vec![BlockQ8K::default(); nb_ff]; m];
    for t in 0..m {
        crate::quants::quantize_row_q8_k(&hidden[t * n_ff..(t + 1) * n_ff], &mut q_hid[t]);
    }
    let yh_refs: Vec<&[BlockQ8K]> = q_hid.iter().map(|v| v.as_slice()).collect();

    struct DownCtx<'a> {
        n_embd: usize,
        down_ty: GgmlType,
        down_bytes: &'a [u8],
        down_rb: usize,
        yh_refs: &'a [&'a [BlockQ8K]],
        out_ptr: usize,
    }
    let d_ctx = DownCtx {
        n_embd,
        down_ty,
        down_bytes: down_exp_bytes,
        down_rb,
        yh_refs: &yh_refs,
        out_ptr: out_down.as_mut_ptr() as usize,
    };
    let n_d_chunks = (n_embd + RB - 1) / RB;
    pool.parallel_for(n_d_chunks, &d_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_embd);
        let m = ctx.yh_refs.len();
        let out_base = ctx.out_ptr as *mut f32;
        let mut tmp = [0.0f32; 8];
        for r in r0..r1 {
            dot_row_mt(
                ctx.down_ty,
                &ctx.down_bytes[r * ctx.down_rb..(r + 1) * ctx.down_rb],
                ctx.yh_refs,
                &mut tmp[..m],
            );
            for t in 0..m {
                // SAFETY: each worker owns disjoint row chunk r0..r1 within out_down (m * n_embd).
                unsafe {
                    *out_base.add(t * ctx.n_embd + r) = tmp[t];
                }
            }
        }
    });
    let _ = (nb_in, QK_K);
}
