use std::io;
use std::path::Path;
use std::time::Instant;
use ti_format::gguf::{GgmlType, GgufModel};
use crate::cpu_iq::repack_r4::{madvise_willneed, r4_n_groups, R4IdlePauseGuard, ThpArena};
use crate::cpu_iq::Dsv41CpuPool;
use crate::moe::LayerMoERef;
use crate::quants::QK_K;
use crate::vcache::{fadvise_dontneed_file, fadvise_sequential_file, madvise_dontneed};
use super::config::{Dspark1017Config, DsparkGgufManifest};
use super::weights::DsparkDeviceLayer;
use super::q2k_kernels::{q2_k_r4_matrix_bytes, repack_q2_k_r4_range, BlockQ2KR4};

#[derive(Clone, Copy)]
pub(super) struct DsparkR4ExpertPtrs {
    pub(super) gate_ptr: *const BlockQ2KR4,
    pub(super) up_ptr: *const BlockQ2KR4,
    pub(super) down_ptr: *const BlockQ2KR4,
}

// SAFETY: DsparkR4ExpertPtrs holds immutable pointers into a ThpArena owned by DsparkQ2KR4Cache.
unsafe impl Send for DsparkR4ExpertPtrs {}

// SAFETY: DsparkR4ExpertPtrs points only to read-only repacked weights synchronized before publication.
unsafe impl Sync for DsparkR4ExpertPtrs {}

pub(crate) struct DsparkQ2KR4Cache {
    _arena: ThpArena,
    n_expert: usize,
    ptrs: Vec<DsparkR4ExpertPtrs>,
    pub(super) total_bytes: usize,
}

// SAFETY: DsparkQ2KR4Cache owns its ThpArena exclusively and exposes immutable weight views.
unsafe impl Send for DsparkQ2KR4Cache {}

// SAFETY: DsparkQ2KR4Cache is read-only after construction and safe to share across threads.
unsafe impl Sync for DsparkQ2KR4Cache {}

impl DsparkQ2KR4Cache {
    pub(super) fn build_all(
        layers: &[DsparkDeviceLayer],
        n_expert: usize,
        d: usize,
        ff: usize,
        pool: &Dsv41CpuPool,
        drop_raw_mmap: bool,
        drop_gguf: Option<(&GgufModel, &DsparkGgufManifest)>,
    ) -> Option<Self> {
        if layers.is_empty()
            || !layers.iter().all(|l| {
                l.routed_cpu.gate_ty == GgmlType::Q2_K
                    && l.routed_cpu.up_ty == GgmlType::Q2_K
                    && l.routed_cpu.down_ty == GgmlType::Q2_K
            })
        {
            return None;
        }
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let gate_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let up_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let down_r4_bytes = q2_k_r4_matrix_bytes(d, nb_ff);
        let ng_ff = r4_n_groups(ff);
        let ng_d = r4_n_groups(d);

        let arena = ThpArena::new();
        let total_exps = layers.len() * n_expert;
        let mut ptrs = Vec::with_capacity(total_exps);
        for _ in 0..total_exps {
            let g = arena.alloc_aligned64(gate_r4_bytes) as *const BlockQ2KR4;
            let u = arena.alloc_aligned64(up_r4_bytes) as *const BlockQ2KR4;
            let dn = arena.alloc_aligned64(down_r4_bytes) as *const BlockQ2KR4;
            ptrs.push(DsparkR4ExpertPtrs {
                gate_ptr: g,
                up_ptr: u,
                down_ptr: dn,
            });
        }
        arena.finalize_hugepages();

        #[cfg(target_os = "linux")]
        let done_via_pread = if let Some((gguf, man)) = drop_gguf {
            Self::try_repack_all_pread(
                layers,
                &ptrs,
                n_expert,
                d,
                ff,
                nb_d,
                nb_ff,
                ng_d,
                ng_ff,
                pool,
                drop_raw_mmap,
                gguf,
                man,
            )
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let done_via_pread = false;

        if !done_via_pread {
            struct LayerBuildCtx<'a> {
                routed: &'a LayerMoERef,
                layer_ptrs: &'a [DsparkR4ExpertPtrs],
                d: usize,
                ff: usize,
                nb_d: usize,
                nb_ff: usize,
                ng_d: usize,
                ng_ff: usize,
            }

            for (il, lyr) in layers.iter().enumerate() {
                let r = &lyr.routed_cpu;
                if il == 0 {
                    madvise_willneed(r.gate_ptr, r.gate_mat_bytes * n_expert);
                    madvise_willneed(r.up_ptr, r.up_mat_bytes * n_expert);
                    madvise_willneed(r.down_ptr, r.down_mat_bytes * n_expert);
                }
                if let Some(next_lyr) = layers.get(il + 1) {
                    let nr = &next_lyr.routed_cpu;
                    madvise_willneed(nr.gate_ptr, nr.gate_mat_bytes * n_expert);
                    madvise_willneed(nr.up_ptr, nr.up_mat_bytes * n_expert);
                    madvise_willneed(nr.down_ptr, nr.down_mat_bytes * n_expert);
                }

                let base = il * n_expert;
                let bctx = LayerBuildCtx {
                    routed: r,
                    layer_ptrs: &ptrs[base..base + n_expert],
                    d,
                    ff,
                    nb_d,
                    nb_ff,
                    ng_d,
                    ng_ff,
                };
                // SAFETY: each worker writes disjoint expert output slices allocated from arena and reads valid mmap slices.
                pool.parallel_for(n_expert, &bctx, |c, eid| unsafe {
                    let rr = c.routed;
                    let p = c.layer_ptrs[eid];
                    let g_raw = core::slice::from_raw_parts(
                        rr.gate_ptr.add(eid * rr.gate_mat_bytes),
                        rr.gate_mat_bytes,
                    );
                    let u_raw = core::slice::from_raw_parts(
                        rr.up_ptr.add(eid * rr.up_mat_bytes),
                        rr.up_mat_bytes,
                    );
                    let d_raw = core::slice::from_raw_parts(
                        rr.down_ptr.add(eid * rr.down_mat_bytes),
                        rr.down_mat_bytes,
                    );
                    repack_q2_k_r4_range(g_raw, c.ff, c.nb_d, p.gate_ptr as *mut BlockQ2KR4, 0, c.ng_ff);
                    repack_q2_k_r4_range(u_raw, c.ff, c.nb_d, p.up_ptr as *mut BlockQ2KR4, 0, c.ng_ff);
                    repack_q2_k_r4_range(d_raw, c.d, c.nb_ff, p.down_ptr as *mut BlockQ2KR4, 0, c.ng_d);
                });

                if drop_raw_mmap {
                    madvise_dontneed(r.gate_ptr, r.gate_mat_bytes * n_expert);
                    madvise_dontneed(r.up_ptr, r.up_mat_bytes * n_expert);
                    madvise_dontneed(r.down_ptr, r.down_mat_bytes * n_expert);
                    if let Some((gguf, man)) = drop_gguf {
                        if let Some(lm) = man.layers.get(il) {
                            for tname in [
                                &lm.ffn_gate_exps.name,
                                &lm.ffn_up_exps.name,
                                &lm.ffn_down_exps.name,
                            ] {
                                if let Some((f, off, nbytes)) = gguf.tensor_file_loc(tname) {
                                    fadvise_dontneed_file(f, off, nbytes);
                                }
                            }
                        }
                    }
                }
            }
        }

        arena.finalize_hugepages();

        let total_bytes = arena.allocated_bytes();
        Some(Self {
            _arena: arena,
            n_expert,
            ptrs,
            total_bytes,
        })
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn try_repack_all_pread(
        layers: &[DsparkDeviceLayer],
        ptrs: &[DsparkR4ExpertPtrs],
        n_expert: usize,
        d: usize,
        ff: usize,
        nb_d: usize,
        nb_ff: usize,
        ng_d: usize,
        ng_ff: usize,
        pool: &Dsv41CpuPool,
        drop_raw_mmap: bool,
        gguf: &GgufModel,
        man: &DsparkGgufManifest,
    ) -> bool {
        if n_expert == 0 || layers.len() != man.layers.len() {
            return false;
        }
        let mut tasks = Vec::with_capacity(layers.len() * 3);
        for (il, (lyr, lm)) in layers.iter().zip(man.layers.iter()).enumerate() {
            let r = &lyr.routed_cpu;
            let specs = [
                (0u8, &lm.ffn_gate_exps.name, r.gate_ptr as usize, r.gate_mat_bytes),
                (1u8, &lm.ffn_up_exps.name, r.up_ptr as usize, r.up_mat_bytes),
                (2u8, &lm.ffn_down_exps.name, r.down_ptr as usize, r.down_mat_bytes),
            ];
            for (kind, tname, raw_ptr, mat_bytes) in specs {
                let Some((file, file_off, nbytes)) = gguf.tensor_file_loc(tname) else {
                    return false;
                };
                if mat_bytes == 0 || nbytes < n_expert.saturating_mul(mat_bytes) {
                    return false;
                }
                tasks.push(DsparkPreadTask {
                    file,
                    file_off,
                    nbytes,
                    raw_ptr,
                    mat_bytes,
                    il,
                    kind,
                });
            }
        }
        Self::run_seq_pread_repack(
            &mut tasks,
            ptrs,
            n_expert,
            d,
            ff,
            nb_d,
            nb_ff,
            ng_d,
            ng_ff,
            Some(pool),
            drop_raw_mmap,
        )
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_seq_pread_repack(
        tasks: &mut [DsparkPreadTask<'_>],
        ptrs: &[DsparkR4ExpertPtrs],
        n_expert: usize,
        d: usize,
        ff: usize,
        nb_d: usize,
        nb_ff: usize,
        ng_d: usize,
        ng_ff: usize,
        pool: Option<&Dsv41CpuPool>,
        drop_raw_mmap: bool,
    ) -> bool {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        tasks.sort_unstable_by_key(|t| t.file_off);
        for t in tasks.iter() {
            fadvise_sequential_file(t.file, t.file_off, t.nbytes);
        }
        let max_mat = tasks.iter().map(|t| t.mat_bytes).max().unwrap_or(0);
        if tasks.is_empty() || max_mat == 0 {
            return false;
        }

        const BATCH: usize = 4;
        const RING_BUFS: usize = 3;
        let (work_tx, work_rx) = mpsc::sync_channel::<(usize, usize, usize, Vec<u8>)>(RING_BUFS);
        let (free_tx, free_rx) = mpsc::sync_channel::<Vec<u8>>(RING_BUFS);
        for _ in 0..RING_BUFS {
            let _ = free_tx.send(vec![0u8; BATCH * max_mat]);
        }

        let ok = AtomicBool::new(true);
        let tasks_ref: &[DsparkPreadTask<'_>] = tasks;
        std::thread::scope(|scope| {
            let ok_r = &ok;
            scope.spawn(move || {
                for (tidx, task) in tasks_ref.iter().enumerate() {
                    let mut eid0 = 0usize;
                    while eid0 < n_expert {
                        if !ok_r.load(Ordering::Relaxed) {
                            return;
                        }
                        let Ok(mut buf) = free_rx.recv() else {
                            return;
                        };
                        let cnt = (n_expert - eid0).min(BATCH);
                        let len = cnt * task.mat_bytes;
                        let off = task.file_off + (eid0 * task.mat_bytes) as u64;
                        if task.file.read_exact_at(&mut buf[..len], off).is_err() {
                            ok_r.store(false, Ordering::Relaxed);
                            return;
                        }
                        if work_tx.send((tidx, eid0, cnt, buf)).is_err() {
                            return;
                        }
                        eid0 += cnt;
                    }
                    if drop_raw_mmap {
                        fadvise_dontneed_file(task.file, task.file_off, task.nbytes);
                    }
                }
            });

            while let Ok((tidx, eid0, cnt, buf)) = work_rx.recv() {
                let task = &tasks_ref[tidx];
                let layer_ptrs = &ptrs[task.il * n_expert..(task.il + 1) * n_expert];
                if let Some(p) = pool {
                    struct BatchCtx<'a> {
                        buf: &'a [u8],
                        layer_ptrs: &'a [DsparkR4ExpertPtrs],
                        eid0: usize,
                        mat_bytes: usize,
                        kind: u8,
                        d: usize,
                        ff: usize,
                        nb_d: usize,
                        nb_ff: usize,
                        ng_d: usize,
                        ng_ff: usize,
                    }
                    let bctx = BatchCtx {
                        buf: &buf,
                        layer_ptrs,
                        eid0,
                        mat_bytes: task.mat_bytes,
                        kind: task.kind,
                        d,
                        ff,
                        nb_d,
                        nb_ff,
                        ng_d,
                        ng_ff,
                    };
                    // SAFETY: each li in 0..cnt writes a disjoint expert buffer in ThpArena.
                    p.parallel_for(cnt, &bctx, |c, li| unsafe {
                        let ptr = c.layer_ptrs[c.eid0 + li];
                        let src = &c.buf[li * c.mat_bytes..(li + 1) * c.mat_bytes];
                        match c.kind {
                            0 => repack_q2_k_r4_range(src, c.ff, c.nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, c.ng_ff),
                            1 => repack_q2_k_r4_range(src, c.ff, c.nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, c.ng_ff),
                            _ => repack_q2_k_r4_range(src, c.d, c.nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, c.ng_d),
                        }
                    });
                } else {
                    let mid = cnt / 2;
                    let buf_ref: &[u8] = &buf;
                    std::thread::scope(|rs| {
                        let run_range = |lo: usize, hi: usize| {
                            for li in lo..hi {
                                let ptr = layer_ptrs[eid0 + li];
                                let src = &buf_ref[li * task.mat_bytes..(li + 1) * task.mat_bytes];
                                // SAFETY: each li in [lo, hi) writes a disjoint expert buffer in ThpArena.
                                unsafe {
                                    match task.kind {
                                        0 => repack_q2_k_r4_range(src, ff, nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                        1 => repack_q2_k_r4_range(src, ff, nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                        _ => repack_q2_k_r4_range(src, d, nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, ng_d),
                                    }
                                }
                            }
                        };
                        if mid > 0 && mid < cnt {
                            rs.spawn(move || run_range(mid, cnt));
                            run_range(0, mid);
                        } else {
                            run_range(0, cnt);
                        }
                    });
                }
                let _ = free_tx.send(buf);
            }
        });

        if drop_raw_mmap {
            for t in tasks.iter() {
                if t.raw_ptr != 0 {
                    madvise_dontneed(t.raw_ptr as *const u8, t.nbytes);
                }
                fadvise_dontneed_file(t.file, t.file_off, t.nbytes);
            }
        }
        ok.load(Ordering::Relaxed)
    }

    #[cfg(target_os = "linux")]
    fn build_bundle_two_phase(
        gguf_path: &Path,
        non_moe_tx: std::sync::mpsc::SyncSender<Option<DsparkPreloadNonMoe>>,
        cancel: &std::sync::atomic::AtomicBool,
        r4_ready: &std::sync::atomic::AtomicBool,
        done_sig: &(std::sync::Mutex<bool>, std::sync::Condvar),
    ) -> Option<(Self, u64)> {
        use std::collections::BTreeMap;
        use std::os::unix::fs::{FileExt, OpenOptionsExt};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        struct ReadyOnDrop<'a> {
            flag: &'a AtomicBool,
            sig: &'a (std::sync::Mutex<bool>, std::sync::Condvar),
        }
        impl Drop for ReadyOnDrop<'_> {
            fn drop(&mut self) {
                self.flag.store(true, Ordering::Release);
                let mut done = self.sig.0.lock().unwrap_or_else(|e| e.into_inner());
                *done = true;
                self.sig.1.notify_all();
            }
        }
        let _ready_guard = ReadyOnDrop {
            flag: r4_ready,
            sig: done_sig,
        };
        let _pause_r4 = R4IdlePauseGuard::new();

        const DIRECT_ALIGN: usize = 4096;
        const CHUNK_BYTES: usize = 16 * 1024 * 1024;
        const GAP_SEEK_BYTES: u64 = 4 * 1024 * 1024;
        const RING_BUFS: usize = 4;
        const N_WORKERS: usize = 6;

        #[cfg(target_arch = "x86_64")]
        const LINUX_O_DIRECT: i32 = 0x4000;
        #[cfg(target_arch = "aarch64")]
        const LINUX_O_DIRECT: i32 = 0x10000;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        const LINUX_O_DIRECT: i32 = 0;

        struct AlignedDirectBuf {
            raw: Vec<u8>,
            off: usize,
        }
        impl AlignedDirectBuf {
            fn new(cap: usize) -> Self {
                let raw = vec![0u8; cap + DIRECT_ALIGN];
                let rem = (raw.as_ptr() as usize) & (DIRECT_ALIGN - 1);
                let off = if rem == 0 { 0 } else { DIRECT_ALIGN - rem };
                debug_assert!((((raw.as_ptr() as usize) + off) & (DIRECT_ALIGN - 1)) == 0);
                Self { raw, off }
            }
            #[inline]
            fn as_slice(&self, len: usize) -> &[u8] {
                &self.raw[self.off..self.off + len]
            }
            #[inline]
            fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
                &mut self.raw[self.off..self.off + len]
            }
        }

        #[derive(Clone, Copy)]
        struct NonMoeSlice {
            file_off: u64,
            nbytes: usize,
            idx: usize,
        }
        impl NonMoeSlice {
            #[inline]
            fn end(&self) -> u64 {
                self.file_off + self.nbytes as u64
            }
        }

        #[derive(Clone, Copy)]
        struct MoeSlice {
            file_off: u64,
            nbytes: usize,
            il: usize,
            kind: u8,
            eid: usize,
        }
        impl MoeSlice {
            #[inline]
            fn end(&self) -> u64 {
                self.file_off + self.nbytes as u64
            }
        }

        let t0 = Instant::now();
        let (
            n_layers,
            n_expert,
            d,
            ff,
            non_moe_names,
            mut non_moe_vecs,
            mut non_moe_slices,
            mut moe_slices,
            max_moe_bytes,
            total_moe_experts,
        ) = {
            let gguf = GgufModel::open(gguf_path).ok()?;
            let cfg = Dspark1017Config::from_gguf(&gguf).ok()?;
            let man = DsparkGgufManifest::from_gguf(&gguf, &cfg).ok()?;
            let n_expert = cfg.n_expert;
            let d = cfg.n_embd;
            let ff = cfg.n_ff;
            if n_expert == 0
                || man.layers.is_empty()
                || (d % QK_K) != 0
                || (ff % QK_K) != 0
                || !man.layers.iter().all(|lm| {
                    lm.ffn_gate_exps.ggml_type == GgmlType::Q2_K
                        && lm.ffn_up_exps.ggml_type == GgmlType::Q2_K
                        && lm.ffn_down_exps.ggml_type == GgmlType::Q2_K
                })
            {
                return None;
            }
            let (first_file, _, _) = gguf.tensor_file_loc(&man.fc.name)?;
            let file_len = first_file.metadata().ok()?.len();

            let mut non_moe_names: Vec<String> = Vec::with_capacity(man.layers.len() * 21 + 6);
            let mut non_moe_vecs: Vec<Vec<u8>> = Vec::with_capacity(man.layers.len() * 21 + 6);
            let mut non_moe_slices: Vec<NonMoeSlice> =
                Vec::with_capacity(man.layers.len() * 21 + 6);
            let mut moe_slices: Vec<MoeSlice> =
                Vec::with_capacity(man.layers.len() * 3 * n_expert);

            let mut push_non_moe = |tname: &str| -> Option<()> {
                let (file, file_off, nbytes) = gguf.tensor_file_loc(tname)?;
                if !core::ptr::eq(file, first_file)
                    || file_off.checked_add(nbytes as u64)? > file_len
                {
                    return None;
                }
                let idx = non_moe_names.len();
                non_moe_names.push(tname.to_string());
                non_moe_vecs.push(vec![0u8; nbytes]);
                if nbytes > 0 {
                    non_moe_slices.push(NonMoeSlice {
                        file_off,
                        nbytes,
                        idx,
                    });
                }
                Some(())
            };

            push_non_moe(&man.fc.name)?;
            push_non_moe(&man.enc_output_norm.name)?;
            push_non_moe(&man.output_norm.name)?;
            push_non_moe(&man.conf_proj.name)?;
            push_non_moe(&man.markov_w1.name)?;
            push_non_moe(&man.markov_w2.name)?;

            for lm in &man.layers {
                let non_moe_specs = [
                    &lm.attn_norm.name,
                    &lm.attn_sinks.name,
                    &lm.wq_a.name,
                    &lm.attn_q_a_norm.name,
                    &lm.wq_b.name,
                    &lm.wkv.name,
                    &lm.attn_kv_a_norm.name,
                    &lm.wo_a.name,
                    &lm.wo_b.name,
                    &lm.hc_attn_fn.name,
                    &lm.hc_attn_base.name,
                    &lm.hc_attn_scale.name,
                    &lm.hc_ffn_fn.name,
                    &lm.hc_ffn_base.name,
                    &lm.hc_ffn_scale.name,
                    &lm.ffn_norm.name,
                    &lm.ffn_gate_inp.name,
                    &lm.exp_probs_b.name,
                    &lm.ffn_gate_shexp.name,
                    &lm.ffn_up_shexp.name,
                    &lm.ffn_down_shexp.name,
                ];
                for tname in non_moe_specs {
                    push_non_moe(tname)?;
                }
            }
            drop(push_non_moe);

            let mut max_moe_bytes = 0usize;
            let mut total_moe_experts = 0usize;
            for (il, lm) in man.layers.iter().enumerate() {
                let moe_specs = [
                    (0u8, &lm.ffn_gate_exps.name),
                    (1u8, &lm.ffn_up_exps.name),
                    (2u8, &lm.ffn_down_exps.name),
                ];
                for (kind, tname) in moe_specs {
                    let (file, file_off, nbytes) = gguf.tensor_file_loc(tname)?;
                    if !core::ptr::eq(file, first_file)
                        || nbytes == 0
                        || (nbytes % n_expert) != 0
                        || file_off.checked_add(nbytes as u64)? > file_len
                    {
                        return None;
                    }
                    let mat_b = nbytes / n_expert;
                    if mat_b > max_moe_bytes {
                        max_moe_bytes = mat_b;
                    }
                    for eid in 0..n_expert {
                        moe_slices.push(MoeSlice {
                            file_off: file_off + (eid * mat_b) as u64,
                            nbytes: mat_b,
                            il,
                            kind,
                            eid,
                        });
                        total_moe_experts += 1;
                    }
                }
            }
            (
                man.layers.len(),
                n_expert,
                d,
                ff,
                non_moe_names,
                non_moe_vecs,
                non_moe_slices,
                moe_slices,
                max_moe_bytes,
                total_moe_experts,
            )
        };

        if non_moe_slices.is_empty() || moe_slices.is_empty() || max_moe_bytes == 0 {
            return None;
        }
        non_moe_slices.sort_unstable_by_key(|s| s.file_off);
        moe_slices.sort_unstable_by_key(|s| s.file_off);
        let non_moe_max_end = non_moe_slices.iter().map(|s| s.end()).max().unwrap_or(0);
        let moe_max_end = moe_slices.iter().map(|s| s.end()).max().unwrap_or(0);

        let (mut file, mut use_direct) = if LINUX_O_DIRECT != 0 {
            match std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(LINUX_O_DIRECT)
                .open(gguf_path)
            {
                Ok(f) => (f, true),
                Err(_) => {
                    let f = std::fs::File::open(gguf_path).ok()?;
                    fadvise_sequential_file(&f, 0, moe_max_end.max(non_moe_max_end) as usize);
                    (f, false)
                }
            }
        } else {
            let f = std::fs::File::open(gguf_path).ok()?;
            fadvise_sequential_file(&f, 0, moe_max_end.max(non_moe_max_end) as usize);
            (f, false)
        };

        let mut phase1_buf = AlignedDirectBuf::new(CHUNK_BYTES);
        let mut non_moe_filled = vec![0usize; non_moe_vecs.len()];
        {
            let mut cur_idx = 0usize;
            let mut first_active = 0usize;
            let mut pos = non_moe_slices[0].file_off & !(DIRECT_ALIGN as u64 - 1);
            while pos < non_moe_max_end {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                while cur_idx < non_moe_slices.len() && non_moe_slices[cur_idx].end() <= pos {
                    cur_idx += 1;
                }
                if cur_idx >= non_moe_slices.len() {
                    break;
                }
                if non_moe_slices[cur_idx].file_off > pos + GAP_SEEK_BYTES
                    || (use_direct && (pos & (DIRECT_ALIGN as u64 - 1)) != 0)
                {
                    pos = non_moe_slices[cur_idx].file_off & !(DIRECT_ALIGN as u64 - 1);
                }
                let mut run_k = cur_idx;
                let mut run_end = non_moe_slices[run_k].end();
                while run_k + 1 < non_moe_slices.len()
                    && non_moe_slices[run_k + 1].file_off <= run_end + GAP_SEEK_BYTES
                {
                    run_k += 1;
                    run_end = run_end.max(non_moe_slices[run_k].end());
                }
                let want = ((run_end - pos) as usize).min(CHUNK_BYTES);
                let req = if use_direct {
                    ((want + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1)).min(CHUNK_BYTES)
                } else {
                    want
                };
                let mut got = 0usize;
                while got < want {
                    let target = if use_direct { req } else { want };
                    let dst = &mut phase1_buf.as_mut_slice(target)[got..];
                    match file.read_at(dst, pos + got as u64) {
                        Ok(0) => break,
                        Ok(n) => got += n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) if use_direct && got == 0 => {
                            let fb = std::fs::File::open(gguf_path).ok()?;
                            fadvise_sequential_file(&fb, pos, (non_moe_max_end - pos) as usize);
                            file = fb;
                            use_direct = false;
                        }
                        Err(_) => return None,
                    }
                }
                if got < want {
                    return None;
                }
                if !use_direct {
                    fadvise_dontneed_file(&file, pos, got);
                }
                let chunk_pos = pos;
                let chunk_end = pos + got as u64;
                let data = phase1_buf.as_slice(got);
                while first_active < non_moe_slices.len()
                    && non_moe_slices[first_active].end() <= chunk_pos
                {
                    first_active += 1;
                }
                let mut sj = first_active;
                while sj < non_moe_slices.len() && non_moe_slices[sj].file_off < chunk_end {
                    let s = non_moe_slices[sj];
                    if s.end() > chunk_pos {
                        let ov_lo = s.file_off.max(chunk_pos);
                        let ov_hi = s.end().min(chunk_end);
                        let src_off = (ov_lo - chunk_pos) as usize;
                        let dst_off = (ov_lo - s.file_off) as usize;
                        let copy_len = (ov_hi - ov_lo) as usize;
                        non_moe_vecs[s.idx][dst_off..dst_off + copy_len]
                            .copy_from_slice(&data[src_off..src_off + copy_len]);
                        non_moe_filled[s.idx] += copy_len;
                    }
                    sj += 1;
                }
                pos = chunk_end;
            }
        }
        if non_moe_filled
            .iter()
            .zip(non_moe_vecs.iter())
            .any(|(&f, v)| f != v.len())
        {
            return None;
        }
        let mut non_moe: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (name, vec) in non_moe_names.into_iter().zip(non_moe_vecs.into_iter()) {
            non_moe.insert(name, vec);
        }
        if non_moe_tx
            .send(Some(DsparkPreloadNonMoe {
                non_moe,
                markov_w1_warm: true,
            }))
            .is_err()
        {
            return None;
        }

        if cancel.load(Ordering::Relaxed) {
            return None;
        }

        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let gate_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let up_r4_bytes = q2_k_r4_matrix_bytes(ff, nb_d);
        let down_r4_bytes = q2_k_r4_matrix_bytes(d, nb_ff);
        let ng_ff = r4_n_groups(ff);
        let ng_d = r4_n_groups(d);

        let arena = ThpArena::new();
        let total_exps = n_layers * n_expert;
        let mut ptrs = Vec::with_capacity(total_exps);
        for _ in 0..total_exps {
            let g = arena.alloc_aligned64(gate_r4_bytes) as *const BlockQ2KR4;
            let u = arena.alloc_aligned64(up_r4_bytes) as *const BlockQ2KR4;
            let dn = arena.alloc_aligned64(down_r4_bytes) as *const BlockQ2KR4;
            ptrs.push(DsparkR4ExpertPtrs {
                gate_ptr: g,
                up_ptr: u,
                down_ptr: dn,
            });
        }
        arena.finalize_hugepages();

        #[derive(Clone, Copy)]
        struct MoeTask {
            data_ptr: usize,
            nbytes: usize,
            il: usize,
            kind: u8,
            eid: usize,
        }

        let (work_tx, work_rx) = mpsc::sync_channel::<(u64, usize, AlignedDirectBuf)>(RING_BUFS);
        let (free_tx, free_rx) = mpsc::sync_channel::<AlignedDirectBuf>(RING_BUFS);
        let _ = free_tx.send(phase1_buf);
        for _ in 1..RING_BUFS {
            let _ = free_tx.send(AlignedDirectBuf::new(CHUNK_BYTES));
        }

        let ok = AtomicBool::new(true);
        let slices_ref: &[MoeSlice] = &moe_slices;
        let ptrs_ref: &[DsparkR4ExpertPtrs] = &ptrs;
        let mut repacked_experts = 0usize;

        std::thread::scope(|scope| {
            let ok_r = &ok;
            scope.spawn(move || {
                let mut cur_idx = 0usize;
                let mut pos = slices_ref[0].file_off & !(DIRECT_ALIGN as u64 - 1);
                while pos < moe_max_end {
                    if !ok_r.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    while cur_idx < slices_ref.len() && slices_ref[cur_idx].end() <= pos {
                        cur_idx += 1;
                    }
                    if cur_idx >= slices_ref.len() {
                        break;
                    }
                    if slices_ref[cur_idx].file_off > pos + GAP_SEEK_BYTES
                        || (use_direct && (pos & (DIRECT_ALIGN as u64 - 1)) != 0)
                    {
                        pos = slices_ref[cur_idx].file_off & !(DIRECT_ALIGN as u64 - 1);
                    }
                    let Ok(mut buf) = free_rx.recv() else {
                        return;
                    };
                    let mut run_k = cur_idx;
                    let mut run_end = slices_ref[run_k].end();
                    while run_k + 1 < slices_ref.len()
                        && slices_ref[run_k + 1].file_off <= run_end + GAP_SEEK_BYTES
                    {
                        run_k += 1;
                        run_end = run_end.max(slices_ref[run_k].end());
                    }
                    let want = ((run_end - pos) as usize).min(CHUNK_BYTES);
                    let req = if use_direct {
                        ((want + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1)).min(CHUNK_BYTES)
                    } else {
                        want
                    };
                    let mut got = 0usize;
                    while got < want {
                        let target = if use_direct { req } else { want };
                        let dst = &mut buf.as_mut_slice(target)[got..];
                        match file.read_at(dst, pos + got as u64) {
                            Ok(0) => break,
                            Ok(n) => got += n,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(_) if use_direct && got == 0 => {
                                let Ok(fb) = std::fs::File::open(gguf_path) else {
                                    ok_r.store(false, Ordering::Relaxed);
                                    return;
                                };
                                fadvise_sequential_file(&fb, pos, (moe_max_end - pos) as usize);
                                file = fb;
                                use_direct = false;
                            }
                            Err(_) => {
                                ok_r.store(false, Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                    if got < want {
                        ok_r.store(false, Ordering::Relaxed);
                        return;
                    }
                    if !use_direct {
                        fadvise_dontneed_file(&file, pos, got);
                    }
                    if work_tx.send((pos, got, buf)).is_err() {
                        return;
                    }
                    pos += got as u64;
                }
            });

            let (done_tx, done_rx) = mpsc::sync_channel::<()>(N_WORKERS);
            let mut worker_txs: Vec<mpsc::SyncSender<Vec<MoeTask>>> = Vec::with_capacity(N_WORKERS);
            for _ in 0..N_WORKERS {
                let (tx, rx) = mpsc::sync_channel::<Vec<MoeTask>>(1);
                let dtx = done_tx.clone();
                scope.spawn(move || {
                    while let Ok(jobs) = rx.recv() {
                        for job in jobs {
                            let ptr = ptrs_ref[job.il * n_expert + job.eid];
                            // SAFETY: job.data_ptr points into live chunk buffer while consumer waits on done_rx and ptr targets disjoint ThpArena slots.
                            unsafe {
                                let src = core::slice::from_raw_parts(
                                    job.data_ptr as *const u8,
                                    job.nbytes,
                                );
                                match job.kind {
                                    0 => repack_q2_k_r4_range(src, ff, nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    1 => repack_q2_k_r4_range(src, ff, nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    _ => repack_q2_k_r4_range(src, d, nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, ng_d),
                                }
                            }
                        }
                        let _ = dtx.send(());
                    }
                });
                worker_txs.push(tx);
            }
            drop(done_tx);

            let mut first_active = 0usize;
            let mut carry_buf = vec![0u8; max_moe_bytes];
            let mut carry_state: Option<(usize, usize)> = None;
            let mut complete_moe: Vec<MoeTask> = Vec::with_capacity(16);

            while let Ok((chunk_pos, chunk_len, buf)) = work_rx.recv() {
                if cancel.load(Ordering::Relaxed) {
                    let _ = free_tx.send(buf);
                    break;
                }
                let chunk_end = chunk_pos + chunk_len as u64;
                let data = buf.as_slice(chunk_len);
                while first_active < slices_ref.len() && slices_ref[first_active].end() <= chunk_pos {
                    first_active += 1;
                }
                complete_moe.clear();

                let mut si = first_active;
                while si < slices_ref.len() && slices_ref[si].file_off < chunk_end {
                    let s = slices_ref[si];
                    if s.end() > chunk_pos && s.file_off >= chunk_pos && s.end() <= chunk_end {
                        let off = (s.file_off - chunk_pos) as usize;
                        complete_moe.push(MoeTask {
                            data_ptr: data.as_ptr() as usize + off,
                            nbytes: s.nbytes,
                            il: s.il,
                            kind: s.kind,
                            eid: s.eid,
                        });
                    }
                    si += 1;
                }

                let mut dispatched = 0usize;
                if !complete_moe.is_empty() {
                    let per_w = (complete_moe.len() + N_WORKERS - 1) / N_WORKERS;
                    for (wi, tx) in worker_txs.iter().enumerate() {
                        let lo = wi * per_w;
                        let hi = (lo + per_w).min(complete_moe.len());
                        if lo < hi {
                            let _ = tx.send(complete_moe[lo..hi].to_vec());
                            dispatched += 1;
                        }
                    }
                }

                let mut sj = first_active;
                while sj < slices_ref.len() && slices_ref[sj].file_off < chunk_end {
                    let s = slices_ref[sj];
                    if s.end() > chunk_pos && (s.file_off < chunk_pos || s.end() > chunk_end) {
                        let ov_lo = s.file_off.max(chunk_pos);
                        let ov_hi = s.end().min(chunk_end);
                        let src_off = (ov_lo - chunk_pos) as usize;
                        let dst_off = (ov_lo - s.file_off) as usize;
                        let copy_len = (ov_hi - ov_lo) as usize;
                        let filled = match carry_state {
                            Some((prev_si, f)) if prev_si == sj => f + copy_len,
                            _ => copy_len,
                        };
                        carry_buf[dst_off..dst_off + copy_len]
                            .copy_from_slice(&data[src_off..src_off + copy_len]);
                        if filled == s.nbytes {
                            let ptr = ptrs_ref[s.il * n_expert + s.eid];
                            // SAFETY: carry_buf holds full s.nbytes expert slice and ptr targets disjoint ThpArena slot.
                            unsafe {
                                let src = &carry_buf[..s.nbytes];
                                match s.kind {
                                    0 => repack_q2_k_r4_range(src, ff, nb_d, ptr.gate_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    1 => repack_q2_k_r4_range(src, ff, nb_d, ptr.up_ptr as *mut BlockQ2KR4, 0, ng_ff),
                                    _ => repack_q2_k_r4_range(src, d, nb_ff, ptr.down_ptr as *mut BlockQ2KR4, 0, ng_d),
                                }
                            }
                            repacked_experts += 1;
                            carry_state = None;
                        } else {
                            carry_state = Some((sj, filled));
                        }
                    }
                    sj += 1;
                }

                for _ in 0..dispatched {
                    let _ = done_rx.recv();
                }
                repacked_experts += complete_moe.len();
                let _ = free_tx.send(buf);
            }
            drop(work_rx);
            drop(free_tx);
            drop(worker_txs);
        });

        if !ok.load(Ordering::Relaxed)
            || cancel.load(Ordering::Relaxed)
            || repacked_experts != total_moe_experts
        {
            return None;
        }

        arena.finalize_hugepages();
        let total_bytes = arena.allocated_bytes();
        let r4 = Self {
            _arena: arena,
            n_expert,
            ptrs,
            total_bytes,
        };
        Some((r4, t0.elapsed().as_millis() as u64))
    }

    #[inline]
    pub(super) fn get(&self, il: usize, eid: usize) -> DsparkR4ExpertPtrs {
        debug_assert!(eid < self.n_expert);
        // SAFETY: caller ensures il < n_layers and eid < self.n_expert so il * n_expert + eid is in-bounds.
        unsafe { *self.ptrs.get_unchecked(il * self.n_expert + eid) }
    }
}

pub(crate) struct DsparkPreloadNonMoe {
    pub(crate) non_moe: std::collections::BTreeMap<String, Vec<u8>>,
    pub(crate) markov_w1_warm: bool,
}

pub(crate) struct DsparkPreloadAsyncR4 {
    pub(super) started_at: Instant,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    done_sig: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    join: Option<std::thread::JoinHandle<Option<(DsparkQ2KR4Cache, u64)>>>,
}

impl DsparkPreloadAsyncR4 {
    #[inline]
    pub(super) fn is_ready(&self) -> bool {
        self.ready.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(super) fn wait_until(&self, deadline: Instant) -> bool {
        if self.is_ready() {
            return true;
        }
        let (mu, cv) = &*self.done_sig;
        let mut done = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (g, res) = cv
                .wait_timeout(done, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            done = g;
            if res.timed_out() {
                break;
            }
        }
        self.is_ready()
    }

    pub(super) fn join_cache(&mut self) -> Option<(DsparkQ2KR4Cache, u64)> {
        self.join.take().and_then(|j| j.join().ok().flatten())
    }
}

impl Drop for DsparkPreloadAsyncR4 {
    fn drop(&mut self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

pub(crate) struct DsparkPreloadBundle {
    pub(crate) non_moe: std::collections::BTreeMap<String, Vec<u8>>,
    pub(crate) markov_w1_warm: bool,
    pub(crate) async_r4: DsparkPreloadAsyncR4,
}

pub(crate) struct DsparkPreloadHandle {
    gguf_path: std::path::PathBuf,
    started_at: Instant,
    non_moe_rx: Option<std::sync::mpsc::Receiver<Option<DsparkPreloadNonMoe>>>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    r4_ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    done_sig: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    join: Option<std::thread::JoinHandle<Option<(DsparkQ2KR4Cache, u64)>>>,
}

impl DsparkPreloadHandle {
    pub(crate) fn take_for_path(mut self, gguf_path: &Path) -> Option<DsparkPreloadBundle> {
        if self.gguf_path != gguf_path {
            return None;
        }
        let nm = self.non_moe_rx.take()?.recv().ok()??;
        let async_r4 = DsparkPreloadAsyncR4 {
            started_at: self.started_at,
            cancel: std::sync::Arc::clone(&self.cancel),
            ready: std::sync::Arc::clone(&self.r4_ready),
            done_sig: std::sync::Arc::clone(&self.done_sig),
            join: self.join.take(),
        };
        Some(DsparkPreloadBundle {
            non_moe: nm.non_moe,
            markov_w1_warm: nm.markov_w1_warm,
            async_r4,
        })
    }
}

impl Drop for DsparkPreloadHandle {
    fn drop(&mut self) {
        if self.join.is_some() {
            self.cancel
                .store(true, std::sync::atomic::Ordering::Release);
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
        }
    }
}

#[cfg(target_os = "linux")]
struct DsparkPreadTask<'a> {
    file: &'a std::fs::File,
    file_off: u64,
    nbytes: usize,
    raw_ptr: usize,
    mat_bytes: usize,
    il: usize,
    kind: u8,
}

pub(crate) fn spawn_dspark_r4_preload(gguf_path: std::path::PathBuf) -> DsparkPreloadHandle {
    let started_at = Instant::now();
    let (non_moe_tx, non_moe_rx) = std::sync::mpsc::sync_channel::<Option<DsparkPreloadNonMoe>>(1);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let r4_ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done_sig = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let cancel_t = std::sync::Arc::clone(&cancel);
    let ready_t = std::sync::Arc::clone(&r4_ready);
    let sig_t = std::sync::Arc::clone(&done_sig);
    let path_t = gguf_path.clone();
    let join = std::thread::spawn(move || {
        #[cfg(target_os = "linux")]
        {
            DsparkQ2KR4Cache::build_bundle_two_phase(
                &path_t,
                non_moe_tx,
                &cancel_t,
                &ready_t,
                &sig_t,
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (path_t, cancel_t);
            let _ = non_moe_tx.send(None);
            ready_t.store(true, std::sync::atomic::Ordering::Release);
            let mut done = sig_t.0.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            sig_t.1.notify_all();
            None
        }
    });
    DsparkPreloadHandle {
        gguf_path,
        started_at,
        non_moe_rx: Some(non_moe_rx),
        cancel,
        r4_ready,
        done_sig,
        join: Some(join),
    }
}
