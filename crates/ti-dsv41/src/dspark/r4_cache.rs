use std::io;
use std::path::Path;
use std::time::Instant;
use ti_format::gguf::{GgmlType, GgufModel};
use crate::cpu_iq::repack_r4::{
    madvise_willneed, r4_matrix_bytes, r4_n_groups, repack_iq2_xxs_r4_range,
    repack_mxfp4_r4_range, BlockIq2XxsR4, BlockMxfp4R4, R4IdlePauseGuard, ThpArena,
};
use crate::cpu_iq::{fmadd_scaled_f32, matmul_r4_packed_ptr, swiglu_clamp_inplace, Dsv41CpuPool};
use crate::moe::LayerMoERef;
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};
use crate::vcache::{fadvise_dontneed_file, fadvise_sequential_file, madvise_dontneed};
use super::config::{Dspark1017Config, DsparkGgufManifest};
use super::cpu_moe::eval_routed_expert_dspark_mt;
use super::weights::{DsparkDevTensor, DsparkDeviceLayer};
use super::q2k_kernels::{q2_k_r4_matrix_bytes, repack_q2_k_r4_range, BlockQ2KR4};

const BLOCK_MXFP4_R4_BYTES: usize = core::mem::size_of::<BlockMxfp4R4>();
const BLOCK_IQ2_XXS_R4_BYTES: usize = core::mem::size_of::<BlockIq2XxsR4>();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DsparkR4Quant {
    Q2K,
    Mxfp4,
    Iq2Xxs,
}

impl DsparkR4Quant {
    #[inline]
    fn from_types(gate_ty: GgmlType, up_ty: GgmlType, down_ty: GgmlType) -> Option<Self> {
        match (gate_ty, up_ty, down_ty) {
            (GgmlType::Q2_K, GgmlType::Q2_K, GgmlType::Q2_K) => Some(Self::Q2K),
            (GgmlType::MXFP4, GgmlType::MXFP4, GgmlType::MXFP4) => Some(Self::Mxfp4),
            (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS, GgmlType::IQ2_XXS) => Some(Self::Iq2Xxs),
            _ => None,
        }
    }

    #[inline]
    fn ggml_type(self) -> GgmlType {
        match self {
            Self::Q2K => GgmlType::Q2_K,
            Self::Mxfp4 => GgmlType::MXFP4,
            Self::Iq2Xxs => GgmlType::IQ2_XXS,
        }
    }

    #[inline]
    fn generic_r4_spec(self) -> Option<(GgmlType, usize)> {
        match self {
            Self::Q2K => None,
            Self::Mxfp4 => Some((GgmlType::MXFP4, BLOCK_MXFP4_R4_BYTES)),
            Self::Iq2Xxs => Some((GgmlType::IQ2_XXS, BLOCK_IQ2_XXS_R4_BYTES)),
        }
    }

    #[inline]
    fn from_layers(layers: &[DsparkDeviceLayer]) -> Option<Self> {
        let first = layers.first()?;
        let q = Self::from_types(
            first.routed_cpu.gate_ty,
            first.routed_cpu.up_ty,
            first.routed_cpu.down_ty,
        )?;
        if layers.iter().all(|l| {
            Self::from_types(l.routed_cpu.gate_ty, l.routed_cpu.up_ty, l.routed_cpu.down_ty)
                == Some(q)
        }) {
            Some(q)
        } else {
            None
        }
    }

    #[cfg(target_os = "linux")]
    #[inline]
    fn from_manifest(man: &DsparkGgufManifest) -> Option<Self> {
        let first = man.layers.first()?;
        let q = Self::from_types(
            first.ffn_gate_exps.ggml_type,
            first.ffn_up_exps.ggml_type,
            first.ffn_down_exps.ggml_type,
        )?;
        if man.layers.iter().all(|lm| {
            Self::from_types(
                lm.ffn_gate_exps.ggml_type,
                lm.ffn_up_exps.ggml_type,
                lm.ffn_down_exps.ggml_type,
            ) == Some(q)
        }) {
            Some(q)
        } else {
            None
        }
    }

    #[inline]
    fn matrix_bytes(self, nrows: usize, nb: usize) -> Option<usize> {
        match self {
            Self::Q2K => Some(q2_k_r4_matrix_bytes(nrows, nb)),
            Self::Mxfp4 => r4_matrix_bytes(GgmlType::MXFP4, nrows, nb),
            Self::Iq2Xxs => r4_matrix_bytes(GgmlType::IQ2_XXS, nrows, nb),
        }
    }

    #[inline]
    // SAFETY: caller ensures src holds nrows quantized rows and dst holds ng R4 row-group blocks.
    unsafe fn repack_range(self, src: &[u8], nrows: usize, nb: usize, dst: *mut u8, ng: usize) {
        // SAFETY: caller upholds src and dst sizing for the selected quant format.
        unsafe {
            match self {
                Self::Q2K => repack_q2_k_r4_range(src, nrows, nb, dst as *mut BlockQ2KR4, 0, ng),
                Self::Mxfp4 => {
                    repack_mxfp4_r4_range(src, nrows, nb, dst as *mut BlockMxfp4R4, 0, ng)
                }
                Self::Iq2Xxs => {
                    repack_iq2_xxs_r4_range(src, nrows, nb, dst as *mut BlockIq2XxsR4, 0, ng)
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct DsparkBuildSlot {
    gate_ptr: *mut u8,
    up_ptr: *mut u8,
    down_ptr: *mut u8,
}

// SAFETY: DsparkBuildSlot points into disjoint pre-allocated ThpArena slices owned exclusively during build.
unsafe impl Send for DsparkBuildSlot {}

// SAFETY: DsparkBuildSlot workers write strictly disjoint expert slots synchronized before publication.
unsafe impl Sync for DsparkBuildSlot {}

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

#[derive(Clone, Copy)]
pub(super) struct DsparkMxfp4R4ExpertPtrs {
    pub(super) gate_ptr: *const u8,
    pub(super) up_ptr: *const u8,
    pub(super) down_ptr: *const u8,
}

// SAFETY: DsparkMxfp4R4ExpertPtrs holds immutable pointers into a ThpArena owned by DsparkQ2KR4Cache.
unsafe impl Send for DsparkMxfp4R4ExpertPtrs {}

// SAFETY: DsparkMxfp4R4ExpertPtrs points only to read-only repacked weights synchronized before publication.
unsafe impl Sync for DsparkMxfp4R4ExpertPtrs {}

#[derive(Clone, Copy)]
struct DsparkMxfp4Group {
    eid: usize,
    m: usize,
    pair_off: usize,
    pairs: [(usize, f32); 8],
}

struct DsparkMxfp4Scratch {
    q8_toks: Vec<BlockQ8K>,
    q8_packed_x: Vec<BlockQ8K>,
    q8_packed_mid: Vec<BlockQ8K>,
    mid_f32: Vec<f32>,
    gu_blk_done: Vec<std::sync::atomic::AtomicU8>,
    groups: Vec<DsparkMxfp4Group>,
}

impl DsparkMxfp4Scratch {
    fn empty() -> Self {
        Self {
            q8_toks: Vec::new(),
            q8_packed_x: Vec::new(),
            q8_packed_mid: Vec::new(),
            mid_f32: Vec::new(),
            gu_blk_done: Vec::new(),
            groups: Vec::new(),
        }
    }

    fn new(max_b: usize, top_k: usize, d: usize, ff: usize) -> Self {
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let max_pairs = max_b * top_k;
        let mut gu_blk_done = Vec::with_capacity(max_pairs * nb_ff);
        for _ in 0..max_pairs * nb_ff {
            gu_blk_done.push(std::sync::atomic::AtomicU8::new(0));
        }
        Self {
            q8_toks: vec![BlockQ8K::default(); max_b * nb_d],
            q8_packed_x: vec![BlockQ8K::default(); max_pairs * nb_d],
            q8_packed_mid: vec![BlockQ8K::default(); max_pairs * nb_ff],
            mid_f32: vec![0.0f32; max_pairs * ff],
            gu_blk_done,
            groups: Vec::with_capacity(max_pairs),
        }
    }
}

pub(crate) struct DsparkQ2KR4Cache {
    _arena: ThpArena,
    quant: DsparkR4Quant,
    n_expert: usize,
    ptrs: Vec<DsparkR4ExpertPtrs>,
    mxfp4_ptrs: Vec<DsparkMxfp4R4ExpertPtrs>,
    mxfp4_scratch: DsparkMxfp4Scratch,
    pub(super) total_bytes: usize,
}

// SAFETY: DsparkQ2KR4Cache owns its ThpArena exclusively and exposes immutable weight views.
unsafe impl Send for DsparkQ2KR4Cache {}

// SAFETY: DsparkQ2KR4Cache is read-only after construction except via exclusive &mut self scratch access.
unsafe impl Sync for DsparkQ2KR4Cache {}

impl DsparkQ2KR4Cache {
    fn from_slots(
        arena: ThpArena,
        quant: DsparkR4Quant,
        n_expert: usize,
        d: usize,
        ff: usize,
        slots: Vec<DsparkBuildSlot>,
    ) -> Self {
        let total_bytes = arena.allocated_bytes();
        match quant {
            DsparkR4Quant::Q2K => {
                let ptrs = slots
                    .into_iter()
                    .map(|s| DsparkR4ExpertPtrs {
                        gate_ptr: s.gate_ptr as *const BlockQ2KR4,
                        up_ptr: s.up_ptr as *const BlockQ2KR4,
                        down_ptr: s.down_ptr as *const BlockQ2KR4,
                    })
                    .collect();
                Self {
                    _arena: arena,
                    quant,
                    n_expert,
                    ptrs,
                    mxfp4_ptrs: Vec::new(),
                    mxfp4_scratch: DsparkMxfp4Scratch::empty(),
                    total_bytes,
                }
            }
            DsparkR4Quant::Mxfp4 | DsparkR4Quant::Iq2Xxs => {
                let mxfp4_ptrs = slots
                    .into_iter()
                    .map(|s| DsparkMxfp4R4ExpertPtrs {
                        gate_ptr: s.gate_ptr as *const u8,
                        up_ptr: s.up_ptr as *const u8,
                        down_ptr: s.down_ptr as *const u8,
                    })
                    .collect();
                Self {
                    _arena: arena,
                    quant,
                    n_expert,
                    ptrs: Vec::new(),
                    mxfp4_ptrs,
                    mxfp4_scratch: DsparkMxfp4Scratch::new(8, 8, d, ff),
                    total_bytes,
                }
            }
        }
    }

    pub(super) fn build_all(
        layers: &[DsparkDeviceLayer],
        n_expert: usize,
        d: usize,
        ff: usize,
        pool: &Dsv41CpuPool,
        drop_raw_mmap: bool,
        drop_gguf: Option<(&GgufModel, &DsparkGgufManifest)>,
    ) -> Option<Self> {
        if d == 0 || ff == 0 || (d % QK_K) != 0 || (ff % QK_K) != 0 || n_expert == 0 {
            return None;
        }
        let quant = DsparkR4Quant::from_layers(layers)?;
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let gate_r4_bytes = quant.matrix_bytes(ff, nb_d)?;
        let up_r4_bytes = quant.matrix_bytes(ff, nb_d)?;
        let down_r4_bytes = quant.matrix_bytes(d, nb_ff)?;
        let ng_ff = r4_n_groups(ff);
        let ng_d = r4_n_groups(d);

        let arena = ThpArena::new();
        let total_exps = layers.len() * n_expert;
        let mut slots = Vec::with_capacity(total_exps);
        for _ in 0..total_exps {
            let g = arena.alloc_aligned64(gate_r4_bytes);
            let u = arena.alloc_aligned64(up_r4_bytes);
            let dn = arena.alloc_aligned64(down_r4_bytes);
            slots.push(DsparkBuildSlot {
                gate_ptr: g,
                up_ptr: u,
                down_ptr: dn,
            });
        }
        arena.finalize_hugepages();

        #[cfg(target_os = "linux")]
        let done_via_pread = if let Some((gguf, man)) = drop_gguf {
            Self::try_repack_all_pread(
                quant,
                layers,
                &slots,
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
                quant: DsparkR4Quant,
                routed: &'a LayerMoERef,
                layer_slots: &'a [DsparkBuildSlot],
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
                    quant,
                    routed: r,
                    layer_slots: &slots[base..base + n_expert],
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
                    let p = c.layer_slots[eid];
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
                    c.quant.repack_range(g_raw, c.ff, c.nb_d, p.gate_ptr, c.ng_ff);
                    c.quant.repack_range(u_raw, c.ff, c.nb_d, p.up_ptr, c.ng_ff);
                    c.quant.repack_range(d_raw, c.d, c.nb_ff, p.down_ptr, c.ng_d);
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

        Some(Self::from_slots(arena, quant, n_expert, d, ff, slots))
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn try_repack_all_pread(
        quant: DsparkR4Quant,
        layers: &[DsparkDeviceLayer],
        slots: &[DsparkBuildSlot],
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
            quant,
            &mut tasks,
            slots,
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
        quant: DsparkR4Quant,
        tasks: &mut [DsparkPreadTask<'_>],
        slots: &[DsparkBuildSlot],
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
                let layer_slots = &slots[task.il * n_expert..(task.il + 1) * n_expert];
                if let Some(p) = pool {
                    struct BatchCtx<'a> {
                        quant: DsparkR4Quant,
                        buf: &'a [u8],
                        layer_slots: &'a [DsparkBuildSlot],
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
                        quant,
                        buf: &buf,
                        layer_slots,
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
                        let ptr = c.layer_slots[c.eid0 + li];
                        let src = &c.buf[li * c.mat_bytes..(li + 1) * c.mat_bytes];
                        match c.kind {
                            0 => c.quant.repack_range(src, c.ff, c.nb_d, ptr.gate_ptr, c.ng_ff),
                            1 => c.quant.repack_range(src, c.ff, c.nb_d, ptr.up_ptr, c.ng_ff),
                            _ => c.quant.repack_range(src, c.d, c.nb_ff, ptr.down_ptr, c.ng_d),
                        }
                    });
                } else {
                    let mid = cnt / 2;
                    let buf_ref: &[u8] = &buf;
                    std::thread::scope(|rs| {
                        let run_range = |lo: usize, hi: usize| {
                            for li in lo..hi {
                                let ptr = layer_slots[eid0 + li];
                                let src = &buf_ref[li * task.mat_bytes..(li + 1) * task.mat_bytes];
                                // SAFETY: each li in [lo, hi) writes a disjoint expert buffer in ThpArena.
                                unsafe {
                                    match task.kind {
                                        0 => quant.repack_range(src, ff, nb_d, ptr.gate_ptr, ng_ff),
                                        1 => quant.repack_range(src, ff, nb_d, ptr.up_ptr, ng_ff),
                                        _ => quant.repack_range(src, d, nb_ff, ptr.down_ptr, ng_d),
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
            quant,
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
            if n_expert == 0 || d == 0 || ff == 0 || (d % QK_K) != 0 || (ff % QK_K) != 0 {
                return None;
            }
            let quant = DsparkR4Quant::from_manifest(&man)?;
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
                quant,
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
        let gate_r4_bytes = quant.matrix_bytes(ff, nb_d)?;
        let up_r4_bytes = quant.matrix_bytes(ff, nb_d)?;
        let down_r4_bytes = quant.matrix_bytes(d, nb_ff)?;
        let ng_ff = r4_n_groups(ff);
        let ng_d = r4_n_groups(d);

        let arena = ThpArena::new();
        let total_exps = n_layers * n_expert;
        let mut slots = Vec::with_capacity(total_exps);
        for _ in 0..total_exps {
            let g = arena.alloc_aligned64(gate_r4_bytes);
            let u = arena.alloc_aligned64(up_r4_bytes);
            let dn = arena.alloc_aligned64(down_r4_bytes);
            slots.push(DsparkBuildSlot {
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
        let slots_ref: &[DsparkBuildSlot] = &slots;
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
                            let ptr = slots_ref[job.il * n_expert + job.eid];
                            // SAFETY: job.data_ptr points into live chunk buffer while consumer waits on done_rx and ptr targets disjoint ThpArena slots.
                            unsafe {
                                let src = core::slice::from_raw_parts(
                                    job.data_ptr as *const u8,
                                    job.nbytes,
                                );
                                match job.kind {
                                    0 => quant.repack_range(src, ff, nb_d, ptr.gate_ptr, ng_ff),
                                    1 => quant.repack_range(src, ff, nb_d, ptr.up_ptr, ng_ff),
                                    _ => quant.repack_range(src, d, nb_ff, ptr.down_ptr, ng_d),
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
                            let ptr = slots_ref[s.il * n_expert + s.eid];
                            // SAFETY: carry_buf holds full s.nbytes expert slice and ptr targets disjoint ThpArena slot.
                            unsafe {
                                let src = &carry_buf[..s.nbytes];
                                match s.kind {
                                    0 => quant.repack_range(src, ff, nb_d, ptr.gate_ptr, ng_ff),
                                    1 => quant.repack_range(src, ff, nb_d, ptr.up_ptr, ng_ff),
                                    _ => quant.repack_range(src, d, nb_ff, ptr.down_ptr, ng_d),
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
        let r4 = Self::from_slots(arena, quant, n_expert, d, ff, slots);
        Some((r4, t0.elapsed().as_millis() as u64))
    }

    #[inline]
    pub(super) fn ggml_type(&self) -> GgmlType {
        self.quant.ggml_type()
    }

    #[inline]
    pub(super) fn uses_generic_r4(&self) -> bool {
        self.quant.generic_r4_spec().is_some()
    }

    #[inline]
    pub(super) fn get(&self, il: usize, eid: usize) -> DsparkR4ExpertPtrs {
        debug_assert!(self.quant == DsparkR4Quant::Q2K && eid < self.n_expert);
        // SAFETY: caller ensures il < n_layers and eid < self.n_expert so il * n_expert + eid is in-bounds.
        unsafe { *self.ptrs.get_unchecked(il * self.n_expert + eid) }
    }

    #[inline]
    fn get_mxfp4_from(ptrs: &[DsparkMxfp4R4ExpertPtrs], n_expert: usize, il: usize, eid: usize) -> DsparkMxfp4R4ExpertPtrs {
        debug_assert!(eid < n_expert);
        // SAFETY: caller ensures il < n_layers and eid < n_expert so il * n_expert + eid is in-bounds.
        unsafe { *ptrs.get_unchecked(il * n_expert + eid) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_generic_r4_layer(
        &mut self,
        pool: &Dsv41CpuPool,
        il: usize,
        b: usize,
        d: usize,
        ff: usize,
        top_k_exp: usize,
        clamp_exp: f32,
        host_cur: &[f32],
        host_ids: &[u32],
        host_wts: &[f32],
        out_acc: &mut [f32],
    ) -> usize {
        let Some((ty, blk_bytes)) = self.quant.generic_r4_spec() else {
            return 0;
        };
        debug_assert!(b <= 8 && ff % QK_K == 0 && d % QK_K == 0);
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let n_expert = self.n_expert;
        let mxfp4_ptrs = &self.mxfp4_ptrs;
        let scratch = &mut self.mxfp4_scratch;

        if b * nb_d > scratch.q8_toks.len() {
            scratch.q8_toks.resize(b * nb_d, BlockQ8K::default());
        }
        for t in 0..b {
            quantize_row_q8_k(
                &host_cur[t * d..(t + 1) * d],
                &mut scratch.q8_toks[t * nb_d..(t + 1) * nb_d],
            );
        }

        scratch.groups.clear();
        for t in 0..b {
            for k in 0..top_k_exp {
                let e = host_ids[t * top_k_exp + k] as usize;
                let w = host_wts[t * top_k_exp + k];
                if let Some(g) = scratch.groups.iter_mut().find(|g| g.eid == e) {
                    if g.m < 8 {
                        g.pairs[g.m] = (t, w);
                        g.m += 1;
                    }
                } else {
                    let mut pairs = [(0usize, 0.0f32); 8];
                    pairs[0] = (t, w);
                    scratch.groups.push(DsparkMxfp4Group {
                        eid: e,
                        m: 1,
                        pair_off: 0,
                        pairs,
                    });
                }
            }
        }
        let n_groups = scratch.groups.len();
        if n_groups == 0 {
            out_acc[..b * d].fill(0.0);
            return 0;
        }

        scratch.groups.sort_unstable_by(|a, b| b.m.cmp(&a.m).then_with(|| a.eid.cmp(&b.eid)));

        let mut total_pairs = 0usize;
        for g in &mut scratch.groups {
            g.pair_off = total_pairs;
            total_pairs += g.m;
        }
        if total_pairs * nb_d > scratch.q8_packed_x.len() {
            scratch.q8_packed_x.resize(total_pairs * nb_d, BlockQ8K::default());
        }
        if total_pairs * nb_ff > scratch.q8_packed_mid.len() {
            scratch.q8_packed_mid.resize(total_pairs * nb_ff, BlockQ8K::default());
        }
        if total_pairs * ff > scratch.mid_f32.len() {
            scratch.mid_f32.resize(total_pairs * ff, 0.0);
        }
        let need_done = n_groups * nb_ff;
        if need_done > scratch.gu_blk_done.len() {
            scratch
                .gu_blk_done
                .resize_with(need_done, || std::sync::atomic::AtomicU8::new(0));
        }
        for a in &scratch.gu_blk_done[..need_done] {
            a.store(0, std::sync::atomic::Ordering::Relaxed);
        }

        let mut r4_ptrs = [DsparkMxfp4R4ExpertPtrs {
            gate_ptr: core::ptr::null(),
            up_ptr: core::ptr::null(),
            down_ptr: core::ptr::null(),
        }; 24];
        let mut r4_ptrs_dyn: Vec<DsparkMxfp4R4ExpertPtrs> = Vec::new();
        let r4_slice: &[DsparkMxfp4R4ExpertPtrs] = if n_groups <= 24 {
            for (gi, g) in scratch.groups.iter().enumerate() {
                r4_ptrs[gi] = Self::get_mxfp4_from(mxfp4_ptrs, n_expert, il, g.eid);
                if g.m > 1 {
                    let dst_off = g.pair_off * nb_d;
                    for mi in 0..g.m {
                        let tok = g.pairs[mi].0;
                        for i in 0..nb_d {
                            scratch.q8_packed_x[dst_off + i * g.m + mi] =
                                scratch.q8_toks[tok * nb_d + i];
                        }
                    }
                }
            }
            &r4_ptrs[..n_groups]
        } else {
            r4_ptrs_dyn.reserve(n_groups);
            for g in &scratch.groups {
                r4_ptrs_dyn.push(Self::get_mxfp4_from(mxfp4_ptrs, n_expert, il, g.eid));
                if g.m > 1 {
                    let dst_off = g.pair_off * nb_d;
                    for mi in 0..g.m {
                        let tok = g.pairs[mi].0;
                        for i in 0..nb_d {
                            scratch.q8_packed_x[dst_off + i * g.m + mi] =
                                scratch.q8_toks[tok * nb_d + i];
                        }
                    }
                }
            }
            &r4_ptrs_dyn
        };

        const CHUNK_GU: usize = 64;
        const SUBS_PER_BLK: usize = QK_K / CHUNK_GU;
        struct R4GuCtx<'a> {
            ty: GgmlType,
            blk_bytes: usize,
            groups: &'a [DsparkMxfp4Group],
            r4_ptrs: &'a [DsparkMxfp4R4ExpertPtrs],
            ff: usize,
            nb_d: usize,
            nb_ff: usize,
            clamp: f32,
            q8_toks_ptr: usize,
            q8_packed_x_ptr: usize,
            mid_f32_ptr: usize,
            q8_packed_mid_ptr: usize,
            gu_blk_done: &'a [std::sync::atomic::AtomicU8],
        }
        let gu_ctx = R4GuCtx {
            ty,
            blk_bytes,
            groups: &scratch.groups,
            r4_ptrs: r4_slice,
            ff,
            nb_d,
            nb_ff,
            clamp: clamp_exp,
            q8_toks_ptr: scratch.q8_toks.as_ptr() as usize,
            q8_packed_x_ptr: scratch.q8_packed_x.as_ptr() as usize,
            mid_f32_ptr: scratch.mid_f32.as_mut_ptr() as usize,
            q8_packed_mid_ptr: scratch.q8_packed_mid.as_mut_ptr() as usize,
            gu_blk_done: &scratch.gu_blk_done[..need_done],
        };
        pool.parallel_for(n_groups * nb_ff * SUBS_PER_BLK, &gu_ctx, |c, item| {
            let sub_per_grp = c.nb_ff * SUBS_PER_BLK;
            let gi = item / sub_per_grp;
            let rem = item - gi * sub_per_grp;
            let blk = rem / SUBS_PER_BLK;
            let sub = rem - blk * SUBS_PER_BLK;
            let g = &c.groups[gi];
            let rp = c.r4_ptrs[gi];
            let r0 = blk * QK_K + sub * CHUNK_GU;
            let rg0 = r0 / 4;
            let byte_off = rg0 * c.nb_d * c.blk_bytes;
            // SAFETY: each (gi, blk, sub) owns disjoint [r0..r0+CHUNK_GU) mid_f32 slices and shifts into valid R4 blocks for c.ty.
            unsafe {
                let x_packed = if g.m == 1 {
                    (c.q8_toks_ptr as *const BlockQ8K).add(g.pairs[0].0 * c.nb_d)
                } else {
                    (c.q8_packed_x_ptr as *const BlockQ8K).add(g.pair_off * c.nb_d)
                };
                let mut g_tmp_u = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
                let mut u_tmp_u = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
                let g_ptr = g_tmp_u.as_mut_ptr() as *mut f32;
                let u_ptr = u_tmp_u.as_mut_ptr() as *mut f32;
                matmul_r4_packed_ptr(
                    c.ty,
                    rp.gate_ptr.add(byte_off),
                    c.nb_d,
                    0,
                    CHUNK_GU,
                    x_packed,
                    g.m,
                    g_ptr,
                    CHUNK_GU,
                );
                matmul_r4_packed_ptr(
                    c.ty,
                    rp.up_ptr.add(byte_off),
                    c.nb_d,
                    0,
                    CHUNK_GU,
                    x_packed,
                    g.m,
                    u_ptr,
                    CHUNK_GU,
                );

                let g_tmp = core::slice::from_raw_parts_mut(g_ptr, g.m * CHUNK_GU);
                let u_tmp = core::slice::from_raw_parts(u_ptr, g.m * CHUNK_GU);
                let mid_f32 = c.mid_f32_ptr as *mut f32;
                for mi in 0..g.m {
                    let g_sl = &mut g_tmp[mi * CHUNK_GU..(mi + 1) * CHUNK_GU];
                    let u_sl = &u_tmp[mi * CHUNK_GU..(mi + 1) * CHUNK_GU];
                    swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                    core::ptr::copy_nonoverlapping(
                        g_sl.as_ptr(),
                        mid_f32.add((g.pair_off + mi) * c.ff + r0),
                        CHUNK_GU,
                    );
                }
                if c.gu_blk_done[gi * c.nb_ff + blk]
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                    == (SUBS_PER_BLK as u8 - 1)
                {
                    let mid_base = (c.q8_packed_mid_ptr as *mut BlockQ8K)
                        .add(g.pair_off * c.nb_ff + blk * g.m);
                    let blk_r0 = blk * QK_K;
                    for mi in 0..g.m {
                        let row_sl = core::slice::from_raw_parts(
                            mid_f32.add((g.pair_off + mi) * c.ff + blk_r0),
                            QK_K,
                        );
                        let q_dst = &mut *mid_base.add(mi);
                        quantize_row_q8_k(row_sl, core::slice::from_mut(q_dst));
                    }
                }
            }
        });

        const MAX_DN_CHUNK: usize = 128;
        const TARGET_DN_CHUNKS: usize = 48;
        let ng_d = r4_n_groups(d).max(1);
        let max_rg_per_chunk = MAX_DN_CHUNK / 4;
        let min_chunks = (ng_d + max_rg_per_chunk - 1) / max_rg_per_chunk;
        let n_dn_chunks = min_chunks.max(TARGET_DN_CHUNKS).min(ng_d);
        let base_rg = ng_d / n_dn_chunks;
        let extra_rg = ng_d % n_dn_chunks;
        struct R4DnCtx<'a> {
            ty: GgmlType,
            blk_bytes: usize,
            groups: &'a [DsparkMxfp4Group],
            r4_ptrs: &'a [DsparkMxfp4R4ExpertPtrs],
            b: usize,
            d: usize,
            nb_ff: usize,
            base_rg: usize,
            extra_rg: usize,
            q8_packed_mid_ptr: usize,
            out_ptr: usize,
        }
        let dn_ctx = R4DnCtx {
            ty,
            blk_bytes,
            groups: &scratch.groups,
            r4_ptrs: r4_slice,
            b,
            d,
            nb_ff,
            base_rg,
            extra_rg,
            q8_packed_mid_ptr: scratch.q8_packed_mid.as_ptr() as usize,
            out_ptr: out_acc.as_mut_ptr() as usize,
        };
        pool.parallel_for(n_dn_chunks, &dn_ctx, |c, ci| {
            let rg0 = ci * c.base_rg + ci.min(c.extra_rg);
            let rg1 = rg0 + c.base_rg + usize::from(ci < c.extra_rg);
            let r0 = rg0 * 4;
            let r1 = (rg1 * 4).min(c.d);
            let len = r1 - r0;
            let byte_off = rg0 * c.nb_ff * c.blk_bytes;
            let mut acc_u = core::mem::MaybeUninit::<[[f32; MAX_DN_CHUNK]; 8]>::uninit();
            let mut tmp_u = core::mem::MaybeUninit::<[f32; 8 * MAX_DN_CHUNK]>::uninit();
            let acc_base = acc_u.as_mut_ptr() as *mut f32;
            let tmp_ptr = tmp_u.as_mut_ptr() as *mut f32;
            // SAFETY: each chunk owns disjoint [r0..r1) rows across out_acc, zeros acc rows 0..c.b, and reads immutable R4/mid_packed slices.
            unsafe {
                for t in 0..c.b {
                    core::ptr::write_bytes(acc_base.add(t * MAX_DN_CHUNK), 0, len);
                }
                for (gi, g) in c.groups.iter().enumerate() {
                    if gi + 1 < c.groups.len() {
                        #[cfg(target_arch = "x86_64")]
                        {
                            let nxt = c.r4_ptrs[gi + 1].down_ptr.add(byte_off) as *const i8;
                            core::arch::x86_64::_mm_prefetch(nxt, core::arch::x86_64::_MM_HINT_T0);
                            core::arch::x86_64::_mm_prefetch(nxt.add(64), core::arch::x86_64::_MM_HINT_T0);
                            core::arch::x86_64::_mm_prefetch(nxt.add(128), core::arch::x86_64::_MM_HINT_T0);
                            core::arch::x86_64::_mm_prefetch(nxt.add(192), core::arch::x86_64::_MM_HINT_T0);
                            core::arch::x86_64::_mm_prefetch(nxt.add(256), core::arch::x86_64::_MM_HINT_T0);
                            if c.blk_bytes >= 512 {
                                core::arch::x86_64::_mm_prefetch(nxt.add(320), core::arch::x86_64::_MM_HINT_T0);
                                core::arch::x86_64::_mm_prefetch(nxt.add(384), core::arch::x86_64::_MM_HINT_T0);
                                core::arch::x86_64::_mm_prefetch(nxt.add(448), core::arch::x86_64::_MM_HINT_T0);
                                core::arch::x86_64::_mm_prefetch(nxt.add(512), core::arch::x86_64::_MM_HINT_T0);
                            }
                        }
                    }
                    let rp = c.r4_ptrs[gi];
                    let mid_packed =
                        (c.q8_packed_mid_ptr as *const BlockQ8K).add(g.pair_off * c.nb_ff);
                    matmul_r4_packed_ptr(
                        c.ty,
                        rp.down_ptr.add(byte_off),
                        c.nb_ff,
                        0,
                        len,
                        mid_packed,
                        g.m,
                        tmp_ptr,
                        MAX_DN_CHUNK,
                    );
                    for mi in 0..g.m {
                        let (tok, w) = g.pairs[mi];
                        fmadd_scaled_f32(
                            acc_base.add(tok * MAX_DN_CHUNK),
                            tmp_ptr.add(mi * MAX_DN_CHUNK),
                            w,
                            len,
                        );
                    }
                }
                let out_p = c.out_ptr as *mut f32;
                for t in 0..c.b {
                    core::ptr::copy_nonoverlapping(
                        acc_base.add(t * MAX_DN_CHUNK),
                        out_p.add(t * c.d + r0),
                        len,
                    );
                }
            }
        });

        n_groups
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dspark_generic_r4_layer_raw_and_r4(
    ty: GgmlType,
    d: usize,
    ff: usize,
    n_exp: usize,
    b: usize,
    top_k: usize,
    clamp: f32,
    gate_all: &[u8],
    up_all: &[u8],
    down_all: &[u8],
    host_cur: &[f32],
    host_ids: &[u32],
    host_wts: &[f32],
    pool: &Dsv41CpuPool,
) -> Result<(usize, Vec<f32>, Vec<f32>), String> {
    if d == 0
        || ff == 0
        || d % QK_K != 0
        || ff % QK_K != 0
        || n_exp == 0
        || b == 0
        || b > 8
        || top_k == 0
    {
        return Err(format!(
            "invalid DSpark {ty:?} layer dims d={d} ff={ff} n_exp={n_exp} b={b} top_k={top_k}"
        ));
    }
    let g_rb = ty.nbytes(d).map_err(|e| e.to_string())?;
    let d_rb = ty.nbytes(ff).map_err(|e| e.to_string())?;
    let g_mat_bytes = ff * g_rb;
    let d_mat_bytes = d * d_rb;
    if gate_all.len() < n_exp * g_mat_bytes
        || up_all.len() < n_exp * g_mat_bytes
        || down_all.len() < n_exp * d_mat_bytes
    {
        return Err(format!(
            "DSpark {ty:?} weight buffer too small: gate={}/{} up={}/{} down={}/{}",
            gate_all.len(),
            n_exp * g_mat_bytes,
            up_all.len(),
            n_exp * g_mat_bytes,
            down_all.len(),
            n_exp * d_mat_bytes
        ));
    }
    if host_cur.len() != b * d || host_ids.len() != b * top_k || host_wts.len() != b * top_k {
        return Err(format!(
            "DSpark {ty:?} input mismatch: cur={} (exp {}), ids={} wts={} (exp {})",
            host_cur.len(),
            b * d,
            host_ids.len(),
            host_wts.len(),
            b * top_k
        ));
    }
    for &eid in host_ids {
        if (eid as usize) >= n_exp {
            return Err(format!("DSpark {ty:?} expert id {eid} >= {n_exp}"));
        }
    }

    let dummy_dev = DsparkDevTensor {
        buf_idx: 0,
        ty: GgmlType::F32,
        nbytes: 0,
        is_q8_0_soa: false,
    };
    let layer = DsparkDeviceLayer {
        attn_norm: dummy_dev,
        attn_sinks: dummy_dev,
        wq_a: dummy_dev,
        attn_q_a_norm: dummy_dev,
        wq_b: dummy_dev,
        wkv: dummy_dev,
        attn_kv_a_norm: dummy_dev,
        wo_a: dummy_dev,
        wo_b: dummy_dev,
        hc_attn_fn: dummy_dev,
        hc_attn_base: dummy_dev,
        hc_attn_scale: dummy_dev,
        hc_ffn_fn: dummy_dev,
        hc_ffn_base: dummy_dev,
        hc_ffn_scale: dummy_dev,
        ffn_norm: dummy_dev,
        ffn_gate_inp: dummy_dev,
        exp_probs_b: dummy_dev,
        ffn_gate_shexp: dummy_dev,
        ffn_up_shexp: dummy_dev,
        ffn_down_shexp: dummy_dev,
        routed_cpu: LayerMoERef {
            gate_ptr: gate_all.as_ptr(),
            gate_ty: ty,
            gate_mat_bytes: g_mat_bytes,
            gate_fd: -1,
            gate_file_off: 0,
            up_ptr: up_all.as_ptr(),
            up_ty: ty,
            up_mat_bytes: g_mat_bytes,
            up_fd: -1,
            up_file_off: 0,
            down_ptr: down_all.as_ptr(),
            down_ty: ty,
            down_mat_bytes: d_mat_bytes,
            down_fd: -1,
            down_file_off: 0,
        },
    };
    let mut r4_cache = DsparkQ2KR4Cache::build_all(&[layer], n_exp, d, ff, pool, false, None)
        .ok_or_else(|| format!("failed building {ty:?} DsparkQ2KR4Cache"))?;
    if !r4_cache.uses_generic_r4() || r4_cache.ggml_type() != ty {
        return Err(format!("expected {ty:?} DsparkQ2KR4Cache"));
    }

    let nb_d = d / QK_K;
    let mut q8_toks = vec![vec![BlockQ8K::default(); nb_d]; b];
    for t in 0..b {
        quantize_row_q8_k(&host_cur[t * d..(t + 1) * d], &mut q8_toks[t]);
    }
    let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    for t in 0..b {
        for k in 0..top_k {
            let e = host_ids[t * top_k + k] as usize;
            let w = host_wts[t * top_k + k];
            if let Some((_, list)) = groups.iter_mut().find(|(id, _)| *id == e) {
                list.push((t, w));
            } else {
                groups.push((e, vec![(t, w)]));
            }
        }
    }
    groups.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    let mut out_raw = vec![0.0f32; b * d];
    for (eid, pairs) in &groups {
        let m_e = pairs.len();
        let mut y_sub = Vec::with_capacity(m_e);
        for &(t, _) in pairs {
            y_sub.push(q8_toks[t].clone());
        }
        let mut exp_out = vec![0.0f32; m_e * d];
        eval_routed_expert_dspark_mt(
            pool,
            d,
            ff,
            ty,
            &gate_all[*eid * g_mat_bytes..(*eid + 1) * g_mat_bytes],
            ty,
            &up_all[*eid * g_mat_bytes..(*eid + 1) * g_mat_bytes],
            ty,
            &down_all[*eid * d_mat_bytes..(*eid + 1) * d_mat_bytes],
            clamp,
            &y_sub,
            &mut exp_out,
        )?;
        for (mi, &(t, w)) in pairs.iter().enumerate() {
            let dst = &mut out_raw[t * d..(t + 1) * d];
            let src = &exp_out[mi * d..(mi + 1) * d];
            // SAFETY: dst and src are disjoint d-element f32 slices.
            unsafe {
                fmadd_scaled_f32(dst.as_mut_ptr(), src.as_ptr(), w, d);
            }
        }
    }

    let mut out_r4 = vec![0.0f32; b * d];
    let uniq = r4_cache.eval_generic_r4_layer(
        pool,
        0,
        b,
        d,
        ff,
        top_k,
        clamp,
        host_cur,
        host_ids,
        host_wts,
        &mut out_r4,
    );
    Ok((uniq, out_raw, out_r4))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_dspark_mxfp4_layer_raw_and_r4(
    d: usize,
    ff: usize,
    n_exp: usize,
    b: usize,
    top_k: usize,
    clamp: f32,
    gate_all: &[u8],
    up_all: &[u8],
    down_all: &[u8],
    host_cur: &[f32],
    host_ids: &[u32],
    host_wts: &[f32],
    pool: &Dsv41CpuPool,
) -> Result<(usize, Vec<f32>, Vec<f32>), String> {
    eval_dspark_generic_r4_layer_raw_and_r4(
        GgmlType::MXFP4,
        d,
        ff,
        n_exp,
        b,
        top_k,
        clamp,
        gate_all,
        up_all,
        down_all,
        host_cur,
        host_ids,
        host_wts,
        pool,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_dspark_iq2_xxs_layer_raw_and_r4(
    d: usize,
    ff: usize,
    n_exp: usize,
    b: usize,
    top_k: usize,
    clamp: f32,
    gate_all: &[u8],
    up_all: &[u8],
    down_all: &[u8],
    host_cur: &[f32],
    host_ids: &[u32],
    host_wts: &[f32],
    pool: &Dsv41CpuPool,
) -> Result<(usize, Vec<f32>, Vec<f32>), String> {
    eval_dspark_generic_r4_layer_raw_and_r4(
        GgmlType::IQ2_XXS,
        d,
        ff,
        n_exp,
        b,
        top_k,
        clamp,
        gate_all,
        up_all,
        down_all,
        host_cur,
        host_ids,
        host_wts,
        pool,
    )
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
