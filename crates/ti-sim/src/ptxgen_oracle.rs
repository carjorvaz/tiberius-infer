use ti_cuda::ptxgen_bridge::{
    audit_ptxgen_source, fnv1a_64_ptx, parse_ptxgen_env_with, PtxGenCacheKey,
};
use ti_format::gguf::GgmlType;
use ti_format::lora::LoraAdapter;
use ti_muse::config::{
    parse_muse_lora_target, MuseLoraTarget, MuseRuntimeConfig, MUSE_LORA_MAX_RANK,
};
use ti_muse::forward_cpu::MuseCpuLoraPair;
use ti_ptxgen::{
    all_builtin_modules, default_recipe_for, dump_all_builtin_ptx, emit_gemv_kernel,
    emit_lora_low_rank_add_kernel, emit_module_ptx, emit_module_ptx_nul,
    emit_persistent_megakernel, emit_recipe_module, emit_soa16_expert_select_gate_up_kernel,
    enumerate_recipes, iq2_xxs_apply_signs_lop3, iq2_xxs_apply_signs_scalar, lookup_tuned_recipe,
    lop3_b32, mxfp4_nibbles4_to_i8x4_lop3, mxfp4_nibbles4_to_i8x4_scalar, prmt_b32,
    q4_k_nibbles_to_u8x4_lop3, q4_k_nibbles_to_u8x4_scalar, q4_k_scale_min_lop3,
    q4_k_scale_min_scalar, q5_k_combine_bit4_lop3, q5_k_combine_bit4_scalar,
    q6_k_combine_6bit_lop3, q6_k_combine_6bit_scalar, select_pareto_shortlist, validate_epilogue,
    validate_kernel, validate_megakernel_ordering, validate_recipe, AvalonTailMode, EpilogueOp,
    GemvSpec, KernelOpKind, KernelRecipe, LaunchBounds, LdCachePolicy, MegakernelKind,
    MegakernelSpec, PredGuard, PtrKind, PtxGenError, PtxKernelBuilder, PtxModule, PtxOp,
    QuantFormat, Regime, SassMetrics, ShapeBucket, SmemArena, Soa16MoeSpec, BLOCK_Q8_1_BYTES,
    LOP3_IMM_A_AND_B_OR_C, LOP3_IMM_A_AND_B_XOR_C, LOP3_IMM_A_OR_B_AND_C, LOP3_IMM_A_XOR_C_AND_B,
    LOP3_IMM_MUX_A_OR_B_BY_C, PTX_ADDRESS_SIZE, PTX_TARGET_STR, PTX_VERSION_STR,
    SM75_MAX_LORA_RANK, SM75_SMEM_CAP_BYTES, SM75_SM_COUNT, TUNED_RECIPES,
};
use ti_sched::{
    apply_contrastive_draft_candidate, apply_contrastive_logits, sample_token_contrastive,
    DraftCandidate, SamplingParams,
};

use crate::bmc_dst::BmcStats;
use crate::diff_lora::{rel_l2_f64, OracleLoraPairF64, SynthLoraGgufBuilder};
use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, SimConfig, SimFailure, SimReport, SimRng,
};
use crate::nemochonk_oracle::oracle_get_scale_min_k4;

pub const SUITE: &str = "ptxgen_oracle";

pub const FORBIDDEN_SM80_TOKENS: [&str; 9] = [
    "m16n8k16",
    "m16n8k32",
    "cp.async",
    "cp.async.bulk",
    ".bf16",
    ".tf32",
    "nv_bfloat16",
    "cuda_bf16.h",
    "wgmma",
];

pub const ORACLE_MXFP4_I8_X2: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

#[inline]
fn fold_digest(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[inline]
pub fn oracle_lop3_b32(a: u32, b: u32, c: u32, imm8: u8) -> u32 {
    let mut out = 0u32;
    let mut bit = 0u32;
    while bit < 32 {
        let idx = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
        if ((u32::from(imm8) >> idx) & 1) != 0 {
            out |= 1u32 << bit;
        }
        bit += 1;
    }
    out
}

#[inline]
pub fn oracle_prmt_b32(a: u32, b: u32, sel: u32) -> u32 {
    let ab = a.to_le_bytes();
    let bb = b.to_le_bytes();
    let table = [ab[0], ab[1], ab[2], ab[3], bb[0], bb[1], bb[2], bb[3]];
    let mut out = [0u8; 4];
    for i in 0..4usize {
        let nib = ((sel >> (i * 4)) & 0x0f) as usize;
        let raw = table[nib & 0x07];
        out[i] = if (nib & 0x08) != 0 {
            if (raw & 0x80) != 0 {
                0xff
            } else {
                0x00
            }
        } else {
            raw
        };
    }
    u32::from_le_bytes(out)
}

#[inline]
pub fn oracle_mxfp4_nibbles4_to_i8x4(u4: u32) -> u32 {
    let bytes = u4.to_le_bytes();
    let mut out = [0u8; 4];
    for i in 0..4usize {
        let nib = (bytes[i] & 0x0f) as usize;
        out[i] = ORACLE_MXFP4_I8_X2[nib] as u8;
    }
    u32::from_le_bytes(out)
}

#[inline]
pub fn oracle_q4_k_nibbles(packed: u32, high_nibble: bool) -> u32 {
    let bytes = packed.to_le_bytes();
    let mut out = [0u8; 4];
    for i in 0..4usize {
        out[i] = if high_nibble {
            bytes[i] >> 4
        } else {
            bytes[i] & 0x0f
        };
    }
    u32::from_le_bytes(out)
}

#[inline]
pub fn oracle_q5_k_combine(low_nib4: u32, hbit4: u32) -> u32 {
    let lo = low_nib4.to_le_bytes();
    let hi = hbit4.to_le_bytes();
    let mut out = [0u8; 4];
    for i in 0..4usize {
        out[i] = (lo[i] & 0x0f) | (hi[i] & 0x10);
    }
    u32::from_le_bytes(out)
}

#[inline]
pub fn oracle_q6_k_combine(low_nib4: u32, hi2_shifted: u32) -> u32 {
    let lo = low_nib4.to_le_bytes();
    let hi = hi2_shifted.to_le_bytes();
    let mut out = [0u8; 4];
    for i in 0..4usize {
        out[i] = (lo[i] & 0x0f) | (hi[i] & 0x30);
    }
    u32::from_le_bytes(out)
}

#[inline]
pub fn oracle_q4_k_scale_min(ib: u32, sc0: u32, sc1: u32, sc2: u32) -> (u8, u8) {
    let mut q = [0u8; 12];
    q[0..4].copy_from_slice(&sc0.to_le_bytes());
    q[4..8].copy_from_slice(&sc1.to_le_bytes());
    q[8..12].copy_from_slice(&sc2.to_le_bytes());
    oracle_get_scale_min_k4((ib & 7) as usize, &q)
}

#[inline]
pub fn oracle_iq2_xxs_apply_signs(mag4: u32, sign_mask_bytes: u32) -> u32 {
    let m = mag4.to_le_bytes();
    let s = sign_mask_bytes.to_le_bytes();
    let mut out = [0u8; 4];
    for i in 0..4usize {
        out[i] = if (s[i] & 0x01) != 0 {
            m[i].wrapping_neg()
        } else {
            m[i]
        };
    }
    u32::from_le_bytes(out)
}

pub fn check_ptx_sm75_clean(stem: &str, ptx: &str) -> Result<(), String> {
    if !ptx.contains(&format!(".version {PTX_VERSION_STR}")) {
        return Err(format!("{stem}: missing .version {PTX_VERSION_STR}"));
    }
    if !ptx.contains(&format!(".target {PTX_TARGET_STR}")) {
        return Err(format!("{stem}: missing .target {PTX_TARGET_STR}"));
    }
    if !ptx.contains(&format!(".address_size {PTX_ADDRESS_SIZE}")) {
        return Err(format!("{stem}: missing .address_size {PTX_ADDRESS_SIZE}"));
    }
    if ptx.contains(".extern .shared") {
        return Err(format!("{stem}: forbidden .extern .shared in ptxgen output"));
    }
    if ptx.contains("atom.global.add.u32") {
        return Err(format!("{stem}: relaxed atom.global.add.u32 forbidden"));
    }
    for &tok in &FORBIDDEN_SM80_TOKENS {
        if ptx.contains(tok) {
            return Err(format!("{stem}: forbidden sm_80+ token '{tok}' emitted"));
        }
    }
    audit_ptxgen_source(stem, ptx)?;
    Ok(())
}

pub fn build_synth_muse_hermes_lora_r32(
    rng: &mut SimRng,
    layers: &[usize],
    in_dim: usize,
    out_dim: usize,
) -> (Vec<u8>, Vec<OracleLoraPairF64>) {
    let mut b = SynthLoraGgufBuilder::new(false);
    b.add_str("general.architecture", "muse-glimmer");
    b.add_str("general.type", "adapter");
    b.add_str("adapter.type", "lora");
    b.add_f32("adapter.lora.alpha", 64.0);
    let mut pairs = Vec::new();
    let targets = [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
    ];
    for &layer in layers {
        for &t in &targets {
            let base_name = format!("blk.{layer}.{t}");
            let p = b.add_pair_2d(
                rng,
                &base_name,
                in_dim,
                out_dim,
                MUSE_LORA_MAX_RANK,
                64.0,
                GgmlType::F16,
                GgmlType::F16,
                0.08,
                0.08,
            );
            pairs.push(p);
        }
    }
    (b.finish(), pairs)
}

pub fn run_bmc_ptxgen() -> Result<BmcStats, SimFailure> {
    let scenario = "bmc_ptxgen";
    let mut stats = BmcStats::default();

    let const_ok = PTX_VERSION_STR == "8.8"
        && PTX_TARGET_STR == "sm_75"
        && PTX_ADDRESS_SIZE == 64
        && SM75_SM_COUNT == 68
        && SM75_SMEM_CAP_BYTES == 17_920
        && SM75_MAX_LORA_RANK == 32
        && MUSE_LORA_MAX_RANK == 32
        && BLOCK_Q8_1_BYTES == 40
        && QuantFormat::Q4K.block_elems() == 256
        && QuantFormat::Q4K.block_bytes() == 144
        && QuantFormat::Q5K.block_bytes() == 176
        && QuantFormat::Q6K.block_bytes() == 210
        && QuantFormat::Q8_0.block_bytes() == 34
        && QuantFormat::Mxfp4.block_bytes() == 17
        && QuantFormat::Iq2Xxs.block_bytes() == 66
        && QuantFormat::Bf16.block_bytes() == 2
        && !QuantFormat::Bf16.uses_q8_1_act()
        && QuantFormat::Q4K.uses_q8_1_act();
    check_invariant(
        SUITE,
        scenario,
        0,
        1,
        const_ok,
        "ti-ptxgen target/ISA/quant constants match TU102 sm_75 contract",
        || format!("const_ok={const_ok}"),
    )?;
    stats.states_explored += 18;
    stats.transitions_checked += 18;
    stats.checks_passed += 1;

    let bounds_ok = LaunchBounds::new(128, 4)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 2, "bounds", format!("{e:?}")))?;
    let mut smem_ok = true;
    let arena_zero = SmemArena::default_sm75();
    smem_ok &= arena_zero.total_bytes() == 0 && arena_zero.prefers_max_l1();
    let mut arena_exact = SmemArena::default_sm75();
    smem_ok &= arena_exact.alloc("exact_cap", 16, SM75_SMEM_CAP_BYTES).is_ok()
        && arena_exact.total_bytes() == SM75_SMEM_CAP_BYTES
        && !arena_exact.prefers_max_l1();
    let mut arena_over = SmemArena::default_sm75();
    smem_ok &= matches!(
        arena_over.alloc("over_cap", 16, SM75_SMEM_CAP_BYTES + 1),
        Err(PtxGenError::SmemLimitExceeded {
            requested,
            cap: SM75_SMEM_CAP_BYTES
        }) if requested == SM75_SMEM_CAP_BYTES + 1
    );
    let mut b_over = PtxKernelBuilder::new("k_smem_over", bounds_ok)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 2, "builder init", format!("{e:?}")))?;
    smem_ok &= b_over.alloc_smem("s_a", 16, 16_384).is_ok()
        && matches!(
            b_over.alloc_smem("s_b", 16, 1_537),
            Err(PtxGenError::SmemLimitExceeded {
                cap: SM75_SMEM_CAP_BYTES,
                ..
            })
        );
    check_invariant(
        SUITE,
        scenario,
        0,
        2,
        smem_ok,
        "SmemArena statically enforces <= 17,920 B cap and prefers_max_l1 for 0 B SMEM kernels",
        || format!("smem_ok={smem_ok}"),
    )?;
    stats.states_explored += 5;
    stats.transitions_checked += 5;
    stats.checks_passed += 1;

    let mut war_ok = true;
    let mut b_war = PtxKernelBuilder::new("k_war_reject", bounds_ok)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "b_war", format!("{e:?}")))?;
    let sym_a = b_war
        .alloc_smem("s_a", 16, 256)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "alloc s_a", format!("{e:?}")))?;
    let sym_b = b_war
        .alloc_smem("s_b", 16, 256)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 3, "alloc s_b", format!("{e:?}")))?;
    let addr_a = b_war.alloc_b64();
    let addr_b = b_war.alloc_b64();
    let val_f = b_war.alloc_f32();
    let pred_w = b_war.alloc_pred();
    war_ok &= b_war
        .emit(PtxOp::MovSmemAddr {
            dst: addr_a,
            sym: sym_a,
        })
        .is_ok();
    war_ok &= b_war
        .emit(PtxOp::MovSmemAddr {
            dst: addr_b,
            sym: sym_b,
        })
        .is_ok();
    war_ok &= b_war
        .emit(PtxOp::LdSharedF32 {
            dst: val_f,
            sym: sym_a,
            addr: addr_a,
            offset: 0,
        })
        .is_ok();
    war_ok &= b_war
        .emit_pred(
            PredGuard::if_true(pred_w),
            PtxOp::StSharedF32 {
                sym: sym_b,
                addr: addr_b,
                offset: 0,
                val: val_f,
            },
        )
        .is_ok();
    war_ok &= matches!(
        b_war.emit_pred(
            PredGuard::if_true(pred_w),
            PtxOp::StSharedF32 {
                sym: sym_a,
                addr: addr_a,
                offset: 0,
                val: val_f,
            },
        ),
        Err(PtxGenError::BroadcastWarHazard { .. })
    );
    war_ok &= b_war.emit_bar_sync(0).is_ok();
    war_ok &= b_war
        .emit_pred(
            PredGuard::if_true(pred_w),
            PtxOp::StSharedF32 {
                sym: sym_a,
                addr: addr_a,
                offset: 0,
                val: val_f,
            },
        )
        .is_ok();
    war_ok &= b_war.emit(PtxOp::Ret).is_ok();
    war_ok &= b_war.build().is_ok();
    check_invariant(
        SUITE,
        scenario,
        0,
        3,
        war_ok,
        "SmemArena statically rejects same-epoch broadcast-WAR hazard and accepts after bar.sync or on disjoint symbol",
        || format!("war_ok={war_ok}"),
    )?;
    stats.states_explored += 4;
    stats.transitions_checked += 4;
    stats.checks_passed += 1;

    let mut policy_ok = true;
    let mut b_pol = PtxKernelBuilder::new("k_policy_check", bounds_ok)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 4, "b_pol", format!("{e:?}")))?;
    let p_ptr = b_pol.alloc_b64();
    let f_dst = b_pol.alloc_f32();
    let f_a = b_pol.alloc_f32();
    let f_b = b_pol.alloc_f32();
    policy_ok &= matches!(
        b_pol.emit(PtxOp::LdGlobalF32 {
            dst: f_dst,
            addr: p_ptr,
            offset: 0,
            ptr_kind: PtrKind::MappedHost,
            policy: LdCachePolicy::Nc,
        }),
        Err(PtxGenError::MappedHostNcForbidden { .. })
    );
    policy_ok &= b_pol
        .emit(PtxOp::LdGlobalF32 {
            dst: f_dst,
            addr: p_ptr,
            offset: 0,
            ptr_kind: PtrKind::MappedHost,
            policy: LdCachePolicy::Ca,
        })
        .is_ok();
    policy_ok &= b_pol
        .emit(PtxOp::LdGlobalF32 {
            dst: f_dst,
            addr: p_ptr,
            offset: 0,
            ptr_kind: PtrKind::DeviceVram,
            policy: LdCachePolicy::Nc,
        })
        .is_ok();
    policy_ok &= b_pol
        .emit(PtxOp::DivRnF32 {
            dst: f_dst,
            a: f_a,
            b: f_b,
        })
        .is_ok();
    b_pol.enter_inner_loop();
    policy_ok &= matches!(
        b_pol.emit(PtxOp::DivRnF32 {
            dst: f_dst,
            a: f_a,
            b: f_b,
        }),
        Err(PtxGenError::HotLoopDivForbidden { .. })
    );
    policy_ok &= b_pol.exit_inner_loop().is_ok();
    policy_ok &= b_pol
        .emit(PtxOp::DivRnF32 {
            dst: f_dst,
            a: f_a,
            b: f_b,
        })
        .is_ok();
    policy_ok &= b_pol.emit(PtxOp::Ret).is_ok() && b_pol.build().is_ok();

    let mut mapped_recipe =
        default_recipe_for(KernelOpKind::Gemv, QuantFormat::Q4K, ShapeBucket::MediumD);
    mapped_recipe.ld_policy = LdCachePolicy::Nc;
    let mapped_gemv = emit_gemv_kernel(&GemvSpec {
        name: "k_gemv_from_mapped_bad".to_string(),
        quant: QuantFormat::Q4K,
        recipe: mapped_recipe,
        epilogue: EpilogueOp::StoreF32,
        ptr_kind: PtrKind::MappedHost,
        fixed_k_tile_reduce: true,
        avalon_tail: AvalonTailMode::None,
    });
    policy_ok &= matches!(mapped_gemv, Err(PtxGenError::MappedHostNcForbidden { .. }));
    check_invariant(
        SUITE,
        scenario,
        0,
        4,
        policy_ok,
        "ti-ptxgen statically rejects MappedHost+.nc loads and hot-loop div.rn.f32 while permitting legal forms",
        || format!("policy_ok={policy_ok}"),
    )?;
    stats.states_explored += 8;
    stats.transitions_checked += 8;
    stats.checks_passed += 1;

    let mut mk_ok = true;
    let mk_recipe = default_recipe_for(
        KernelOpKind::PersistentMegakernel,
        QuantFormat::Q4K,
        ShapeBucket::SmallN,
    );
    for (idx, kind) in [
        MegakernelKind::DFlash2,
        MegakernelKind::Mtp3,
        MegakernelKind::DFly21,
    ]
    .iter()
    .enumerate()
    {
        let k = emit_persistent_megakernel(&MegakernelSpec {
            name: format!("k_bmc_mk_{}_{idx}", kind.name()),
            kind: *kind,
            n_layers: 3,
            n_persistent_ctas: SM75_SM_COUNT,
            quant: QuantFormat::Q4K,
            recipe: mk_recipe,
            use_tile_handshakes: true,
            has_ring_credits: true,
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "emit_megakernel", format!("{e:?}")))?;
        mk_ok &= validate_megakernel_ordering(&k).is_ok();
        let mut m = PtxModule::new(&format!("m_bmc_mk_{idx}"))
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "mod init", format!("{e:?}")))?;
        m.add_kernel(k)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "add_kernel", format!("{e:?}")))?;
        let ptx = emit_module_ptx(&m)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 5, "emit_ptx", format!("{e:?}")))?;
        mk_ok &= check_ptx_sm75_clean(&m.name, &ptx).is_ok()
            && ptx.contains("atom.acq_rel.gpu.global.add.u32")
            && ptx.contains("st.release.gpu.global.u32")
            && ptx.contains("ld.acquire.gpu.global.u32")
            && ptx.contains("bar.warp.sync 0xffffffff")
            && !ptx.contains("atom.global.add.u32");
        stats.states_explored += 1;
        stats.transitions_checked += 1;
    }

    let mut b_no_atom = PtxKernelBuilder::new("k_mk_missing_atom", bounds_ok)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "b_no_atom", format!("{e:?}")))?;
    let r_addr = b_no_atom.alloc_b64();
    let r_v = b_no_atom.alloc_b32();
    mk_ok &= b_no_atom
        .emit(PtxOp::LdAcquireGpuU32 {
            dst: r_v,
            addr: r_addr,
            offset: 0,
        })
        .is_ok();
    mk_ok &= b_no_atom.emit(PtxOp::Ret).is_ok();
    let k_no_atom = b_no_atom
        .build()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "build no_atom", format!("{e:?}")))?;
    mk_ok &= matches!(
        validate_megakernel_ordering(&k_no_atom),
        Err(PtxGenError::MegakernelOrderingViolation { .. })
    );

    let mut b_bad_cred = PtxKernelBuilder::new("k_mk_bad_credit", bounds_ok)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 6, "b_bad_cred", format!("{e:?}")))?;
    let c_addr = b_bad_cred.alloc_b64();
    let c_val = b_bad_cred.alloc_b32();
    mk_ok &= b_bad_cred.emit(PtxOp::RingCreditReturnBegin).is_ok();
    mk_ok &= matches!(
        b_bad_cred.emit(PtxOp::StReleaseGpuU32 {
            addr: c_addr,
            offset: 0,
            val: c_val,
        }),
        Err(PtxGenError::MegakernelOrderingViolation { .. })
    );
    mk_ok &= b_bad_cred
        .emit(PtxOp::BarWarpSync { mask: 0x0000_ffff })
        .is_ok();
    mk_ok &= matches!(
        b_bad_cred.emit(PtxOp::StReleaseGpuU32 {
            addr: c_addr,
            offset: 0,
            val: c_val,
        }),
        Err(PtxGenError::MegakernelOrderingViolation { .. })
    );
    check_invariant(
        SUITE,
        scenario,
        0,
        5,
        mk_ok,
        "Persistent megakernels enforce atom.acq_rel.gpu.global.add.u32, st.release/ld.acquire.gpu, and bar.warp.sync 0xffffffff before ring credit return",
        || format!("mk_ok={mk_ok}"),
    )?;
    stats.states_explored += 3;
    stats.transitions_checked += 3;
    stats.checks_passed += 1;

    let mut lop3_ok = true;
    let pat_a = 0xF0F0_F0F0u32;
    let pat_b = 0xCCCC_CCCCu32;
    let pat_c = 0xAAAA_AAAAu32;
    for imm8 in 0..=255u8 {
        if lop3_b32(pat_a, pat_b, pat_c, imm8) != oracle_lop3_b32(pat_a, pat_b, pat_c, imm8) {
            lop3_ok = false;
            break;
        }
        stats.states_explored += 1;
        stats.transitions_checked += 1;
    }
    lop3_ok &= lop3_b32(pat_a, pat_b, pat_c, LOP3_IMM_MUX_A_OR_B_BY_C)
        == ((pat_a & !pat_c) | (pat_b & pat_c))
        && lop3_b32(pat_a, pat_b, pat_c, LOP3_IMM_A_OR_B_AND_C) == (pat_a | (pat_b & pat_c))
        && lop3_b32(pat_a, pat_b, pat_c, LOP3_IMM_A_AND_B_OR_C) == ((pat_a & pat_b) | pat_c)
        && lop3_b32(pat_a, pat_b, pat_c, LOP3_IMM_A_AND_B_XOR_C) == ((pat_a & pat_b) ^ pat_c)
        && lop3_b32(pat_a, pat_b, pat_c, LOP3_IMM_A_XOR_C_AND_B) == ((pat_a ^ pat_c) & pat_b);

    let prmt_a = 0x7654_3210u32;
    let prmt_b = 0xFEDC_BA98u32;
    for &sel in &[0x0020u32, 0x3210, 0x7654, 0xBA98, 0xFEDC, 0x0415, 0x8C37] {
        lop3_ok &= prmt_b32(prmt_a, prmt_b, sel) == oracle_prmt_b32(prmt_a, prmt_b, sel);
    }

    if cfg!(miri) {
        for n in 0..16u32 {
            for lane in 0..4u32 {
                let u4 = n << (lane * 8);
                let s = mxfp4_nibbles4_to_i8x4_scalar(u4);
                let l = mxfp4_nibbles4_to_i8x4_lop3(u4);
                let o = oracle_mxfp4_nibbles4_to_i8x4(u4);
                if s != l || l != o {
                    lop3_ok = false;
                }
            }
        }
        let mut mrng = SimRng::new(0x10B3_A120);
        for _ in 0..256u32 {
            let u4 = mrng.next_u32() & 0x0f0f_0f0f;
            let s = mxfp4_nibbles4_to_i8x4_scalar(u4);
            let l = mxfp4_nibbles4_to_i8x4_lop3(u4);
            let o = oracle_mxfp4_nibbles4_to_i8x4(u4);
            if s != l || l != o {
                lop3_ok = false;
            }
            stats.states_explored += 1;
            stats.transitions_checked += 1;
        }
    } else {
        for packed16 in 0..65_536u32 {
            let n0 = packed16 & 0x0f;
            let n1 = (packed16 >> 4) & 0x0f;
            let n2 = (packed16 >> 8) & 0x0f;
            let n3 = (packed16 >> 12) & 0x0f;
            let u4 = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
            let s = mxfp4_nibbles4_to_i8x4_scalar(u4);
            let l = mxfp4_nibbles4_to_i8x4_lop3(u4);
            let o = oracle_mxfp4_nibbles4_to_i8x4(u4);
            if s != l || l != o {
                lop3_ok = false;
                break;
            }
        }
        stats.states_explored += 65_536;
        stats.transitions_checked += 65_536;
    }

    for byte_v in 0..=255u32 {
        let packed = byte_v
            | (byte_v.wrapping_mul(3) & 0xff) << 8
            | (byte_v.wrapping_mul(7) & 0xff) << 16
            | (byte_v.wrapping_mul(13) & 0xff) << 24;
        for &hi in &[false, true] {
            let s = q4_k_nibbles_to_u8x4_scalar(packed, hi);
            let l = q4_k_nibbles_to_u8x4_lop3(packed, hi);
            let o = oracle_q4_k_nibbles(packed, hi);
            if s != l || l != o {
                lop3_ok = false;
            }
        }
        let hbits = (byte_v ^ 0xA5)
            | ((byte_v ^ 0x5A) << 8)
            | ((byte_v.wrapping_add(17) & 0xff) << 16)
            | ((byte_v.wrapping_add(99) & 0xff) << 24);
        if q5_k_combine_bit4_scalar(packed, hbits) != q5_k_combine_bit4_lop3(packed, hbits)
            || q5_k_combine_bit4_lop3(packed, hbits) != oracle_q5_k_combine(packed, hbits)
        {
            lop3_ok = false;
        }
        if q6_k_combine_6bit_scalar(packed, hbits) != q6_k_combine_6bit_lop3(packed, hbits)
            || q6_k_combine_6bit_lop3(packed, hbits) != oracle_q6_k_combine(packed, hbits)
        {
            lop3_ok = false;
        }
        let mag4 = packed;
        let sgn = (byte_v & 1)
            | (((byte_v >> 1) & 1) << 8)
            | (((byte_v >> 2) & 1) << 16)
            | (((byte_v >> 3) & 1) << 24)
            | 0xFE00_00FE;
        if iq2_xxs_apply_signs_scalar(mag4, sgn) != iq2_xxs_apply_signs_lop3(mag4, sgn)
            || iq2_xxs_apply_signs_lop3(mag4, sgn) != oracle_iq2_xxs_apply_signs(mag4, sgn)
        {
            lop3_ok = false;
        }
        let sc0 = packed;
        let sc1 = hbits;
        let sc2 = packed ^ hbits.rotate_left(5);
        for ib in 0..8u32 {
            let s = q4_k_scale_min_scalar(ib, sc0, sc1, sc2);
            let l = q4_k_scale_min_lop3(ib, sc0, sc1, sc2);
            let o = oracle_q4_k_scale_min(ib, sc0, sc1, sc2);
            if s != l || l != o {
                lop3_ok = false;
            }
        }
        stats.states_explored += 12;
        stats.transitions_checked += 12;
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        6,
        lop3_ok,
        "Exhaustive bit-vector equivalence holds across all 256 LOP3.B32 truth tables, PRMT.B32, and all 6 scalar-vs-LOP3 quant unpack identities",
        || format!("lop3_ok={lop3_ok}"),
    )?;
    stats.checks_passed += 1;

    let mut pareto_ok = true;
    for &bad_cta in &[0u8, 5, 7, 9] {
        let mut r = default_recipe_for(KernelOpKind::Gemv, QuantFormat::Q4K, ShapeBucket::MediumD);
        r.min_ctas_per_sm = bad_cta;
        pareto_ok &= validate_recipe(r).is_err();
    }
    let mut too_many =
        default_recipe_for(KernelOpKind::Gemv, QuantFormat::Q4K, ShapeBucket::MediumD);
    too_many.warps_per_cta = 8;
    too_many.min_ctas_per_sm = 6;
    pareto_ok &= validate_recipe(too_many).is_err();

    let mut cands: Vec<(KernelRecipe, SassMetrics)> = Vec::new();
    for i in 0..10u8 {
        let r_ho = KernelRecipe {
            warps_per_cta: if i % 2 == 0 { 4 } else { 2 },
            rows_per_warp: if i < 5 { 1 } else { 2 },
            m_tile: if i % 3 == 0 { 1 } else { 4 },
            unroll_k: if i % 2 == 0 { 1 } else { 2 },
            prefetch_stages: 2,
            vec_width: 16,
            ld_policy: LdCachePolicy::Nc,
            min_ctas_per_sm: if i % 2 == 0 { 4 } else { 6 },
            split_k: 1,
            ur_hoist: true,
            compact_icache: true,
        };
        let m_ho = SassMetrics {
            r_used: 48 + u16::from(i),
            ur_used: 12,
            uni_pct_x100: 2500 + u16::from(i) * 50,
            occupancy_pct_x100: 5000 + u16::from(i) * 100,
            spill_stores: 0,
            spill_loads: 0,
            stack_frame_bytes: 0,
            smem_bytes: 0,
        };
        cands.push((r_ho, m_ho));

        let r_rr = KernelRecipe {
            warps_per_cta: 8,
            rows_per_warp: if i % 2 == 0 { 4 } else { 2 },
            m_tile: if i < 5 { 4 } else { 8 },
            unroll_k: if i % 2 == 0 { 2 } else { 1 },
            prefetch_stages: 2,
            vec_width: 16,
            ld_policy: LdCachePolicy::Nc,
            min_ctas_per_sm: if i % 2 == 0 { 1 } else { 2 },
            split_k: 1,
            ur_hoist: true,
            compact_icache: false,
        };
        let m_rr = SassMetrics {
            r_used: 96 + u16::from(i) * 2,
            ur_used: 16,
            uni_pct_x100: 2800 + u16::from(i) * 40,
            occupancy_pct_x100: 2500,
            spill_stores: 0,
            spill_loads: 0,
            stack_frame_bytes: 0,
            smem_bytes: 512,
        };
        cands.push((r_rr, m_rr));
    }
    let spill_rec = KernelRecipe {
        warps_per_cta: 4,
        rows_per_warp: 4,
        m_tile: 16,
        unroll_k: 4,
        prefetch_stages: 2,
        vec_width: 16,
        ld_policy: LdCachePolicy::Nc,
        min_ctas_per_sm: 8,
        split_k: 1,
        ur_hoist: true,
        compact_icache: true,
    };
    let spill_m = SassMetrics {
        r_used: 40,
        ur_used: 18,
        uni_pct_x100: 9999,
        occupancy_pct_x100: 10000,
        spill_stores: 1,
        spill_loads: 0,
        stack_frame_bytes: 0,
        smem_bytes: 0,
    };
    cands.push((spill_rec, spill_m));
    let over_smem_m = SassMetrics {
        r_used: 40,
        ur_used: 18,
        uni_pct_x100: 9999,
        occupancy_pct_x100: 10000,
        spill_stores: 0,
        spill_loads: 0,
        stack_frame_bytes: 0,
        smem_bytes: SM75_SMEM_CAP_BYTES + 16,
    };
    cands.push((spill_rec, over_smem_m));

    let shortlist = select_pareto_shortlist(&cands);
    let n_ho = shortlist.iter().filter(|(_, rg)| *rg == Regime::HighOccupancy).count();
    let n_rr = shortlist.iter().filter(|(_, rg)| *rg == Regime::RegisterResident).count();
    let has_forbidden = shortlist.iter().any(|(r, _)| *r == spill_rec);
    pareto_ok &= shortlist.len() == 16 && n_ho == 8 && n_rr == 8 && !has_forbidden;
    for tr in TUNED_RECIPES {
        pareto_ok &= validate_recipe(tr.recipe).is_ok()
            && lookup_tuned_recipe(tr.op, tr.quant, tr.shape).is_some();
    }
    check_invariant(
        SUITE,
        scenario,
        0,
        7,
        pareto_ok,
        "2-regime Pareto shortlist retains 8 HighOccupancy + 8 RegisterResident 0-spill <= 17,920 B SMEM candidates and TUNED_RECIPES validate",
        || format!("pareto_ok={pareto_ok} len={} ho={n_ho} rr={n_rr}", shortlist.len()),
    )?;
    stats.states_explored += cands.len() as u64 + TUNED_RECIPES.len() as u64;
    stats.transitions_checked += cands.len() as u64 + TUNED_RECIPES.len() as u64;
    stats.checks_passed += 1;

    let mut lora_ep_ok = matches!(
        validate_epilogue(EpilogueOp::LoraLowRankAdd { rank: 0 }),
        Err(PtxGenError::InvalidLoraRank {
            rank: 0,
            max_rank: SM75_MAX_LORA_RANK
        })
    ) && matches!(
        validate_epilogue(EpilogueOp::LoraLowRankAdd { rank: 33 }),
        Err(PtxGenError::InvalidLoraRank {
            rank: 33,
            max_rank: SM75_MAX_LORA_RANK
        })
    );
    for r in 1..=SM75_MAX_LORA_RANK {
        lora_ep_ok &= validate_epilogue(EpilogueOp::LoraLowRankAdd { rank: r }).is_ok();
    }
    let r_q8 = default_recipe_for(KernelOpKind::Gemv, QuantFormat::Q8_0, ShapeBucket::SmallN);
    lora_ep_ok &= emit_lora_low_rank_add_kernel("k_lora_bad0", 0, r_q8).is_err()
        && emit_lora_low_rank_add_kernel("k_lora_bad33", 33, r_q8).is_err();
    for &r in &[1u32, 8, 16, 32] {
        let lk = emit_lora_low_rank_add_kernel(&format!("k_lora_r{r}"), r, r_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "emit_lora", format!("{e:?}")))?;
        let mut lm = PtxModule::new(&format!("m_lora_r{r}"))
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "m_lora", format!("{e:?}")))?;
        lm.add_kernel(lk)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "add_lora", format!("{e:?}")))?;
        let lptx = emit_module_ptx(&lm)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "emit_lora_ptx", format!("{e:?}")))?;
        lora_ep_ok &= check_ptx_sm75_clean(&lm.name, &lptx).is_ok();
    }
    let soa_r =
        default_recipe_for(KernelOpKind::Soa16MoeUp, QuantFormat::Mxfp4, ShapeBucket::VerifyBatch);
    let k_av_none = emit_soa16_expert_select_gate_up_kernel(&Soa16MoeSpec {
        name: "k_av_none".to_string(),
        quant: QuantFormat::Mxfp4,
        recipe: soa_r,
        epilogue: EpilogueOp::Relu2TanhQ8 { clamp: 16.0 },
        avalon_tail: AvalonTailMode::None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "k_av_none", format!("{e:?}")))?;
    let k_av_dual = emit_soa16_expert_select_gate_up_kernel(&Soa16MoeSpec {
        name: "k_av_dual".to_string(),
        quant: QuantFormat::Mxfp4,
        recipe: soa_r,
        epilogue: EpilogueOp::Relu2TanhQ8 { clamp: 16.0 },
        avalon_tail: AvalonTailMode::DualLoopPredicatedContinue,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "k_av_dual", format!("{e:?}")))?;
    let mut m_av = PtxModule::new("m_avalon_check")
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "m_av", format!("{e:?}")))?;
    m_av.add_kernel(k_av_none)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "add av_none", format!("{e:?}")))?;
    m_av.add_kernel(k_av_dual)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "add av_dual", format!("{e:?}")))?;
    let ptx_av = emit_module_ptx(&m_av)
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 8, "emit_av", format!("{e:?}")))?;
    lora_ep_ok &= check_ptx_sm75_clean("m_avalon_check", &ptx_av).is_ok();
    check_invariant(
        SUITE,
        scenario,
        0,
        8,
        lora_ep_ok,
        "EpilogueOp::LoraLowRankAdd (rank 1..=32) and AvalonTailMode::DualLoopPredicatedContinue validate and emit clean sm_75 PTX",
        || format!("lora_ep_ok={lora_ep_ok}"),
    )?;
    stats.states_explored += 38;
    stats.transitions_checked += 38;
    stats.checks_passed += 1;

    let builtins = dump_all_builtin_ptx()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "dump_all_builtin_ptx", format!("{e:?}")))?;
    let builtin_mods = all_builtin_modules()
        .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "all_builtin_modules", format!("{e:?}")))?;
    let mut builtin_ok = builtins.len() == 4 && builtin_mods.len() == 4;
    for (m, (name, ptx)) in builtin_mods.iter().zip(builtins.iter()) {
        builtin_ok &= m.name == *name && check_ptx_sm75_clean(name, ptx).is_ok();
        let nul = emit_module_ptx_nul(m)
            .map_err(|e| SimFailure::new(SUITE, scenario, 0, 9, "emit_nul", format!("{e:?}")))?;
        builtin_ok &= nul.last() == Some(&0u8) && nul.len() == ptx.len() + 1;
        for k in &m.kernels {
            builtin_ok &= validate_kernel(k).is_ok() && k.smem_bytes <= SM75_SMEM_CAP_BYTES;
            if k.has_cross_cta_barrier {
                builtin_ok &= validate_megakernel_ordering(k).is_ok();
            }
        }
        stats.states_explored += m.kernels.len() as u64;
        stats.transitions_checked += m.kernels.len() as u64;
    }
    let muse_ptx = builtins
        .iter()
        .find(|(n, _)| n == "ti_ptxgen_muse")
        .map(|(_, p)| p.as_str())
        .unwrap_or("");
    builtin_ok &= muse_ptx.contains("k_ptxgen_gemv_q4_k_q8_1_m1")
        && muse_ptx.contains("k_ptxgen_muse_hfused_qkvg_q4_k")
        && muse_ptx.contains("k_ptxgen_muse_gate_up_swiglu_q8_q4_k")
        && muse_ptx.contains("k_ptxgen_muse_down_res_norm_q8_q4_k")
        && muse_ptx.contains("k_ptxgen_lora_low_rank_add_f16_r32")
        && muse_ptx.contains("k_ptxgen_dflash2_persistent");
    check_invariant(
        SUITE,
        scenario,
        0,
        9,
        builtin_ok,
        "All 4 builtin ti-ptxgen modules emit clean PTX 8.8 sm_75, pass audit_ptxgen_source, respect <= 17,920 B SMEM, and validate megakernel ordering",
        || format!("builtin_ok={builtin_ok} n={}", builtins.len()),
    )?;
    stats.checks_passed += 1;

    let env_ok = parse_ptxgen_env_with(|_| None) == Ok(false)
        && parse_ptxgen_env_with(|k| {
            if k == "TI_PTXGEN" {
                Some("0".to_string())
            } else {
                None
            }
        }) == Ok(false)
        && parse_ptxgen_env_with(|k| {
            if k == "TI_PTXGEN" {
                Some("1".to_string())
            } else {
                None
            }
        }) == Ok(true)
        && parse_ptxgen_env_with(|k| {
            if k == "TI_PTXGEN" {
                Some("bogus".to_string())
            } else {
                None
            }
        })
        .is_err()
        && MuseRuntimeConfig::from_env_with(|_| None)
            .is_ok_and(|c| !c.enable_ptxgen && c.lora_path.is_none())
        && MuseRuntimeConfig::from_env_with(|k| match k {
            "TI_PTXGEN" => Some("0".to_string()),
            "TI_MUSE_LORA" => Some("/tmp/hermes.gguf".to_string()),
            _ => None,
        })
        .is_ok_and(|c| {
            !c.enable_ptxgen
                && c.lora_path
                    .as_deref()
                    .is_some_and(|p| p.to_str() == Some("/tmp/hermes.gguf"))
        })
        && parse_muse_lora_target("blk.3.attn_q.weight") == Some((3, MuseLoraTarget::AttnQ))
        && parse_muse_lora_target("blk.15.attn_output.weight")
            == Some((15, MuseLoraTarget::AttnOutput))
        && parse_muse_lora_target("blk.7.ffn_down.weight") == Some((7, MuseLoraTarget::FfnDown))
        && parse_muse_lora_target("output.weight").is_none();
    check_invariant(
        SUITE,
        scenario,
        0,
        10,
        env_ok,
        "TI_PTXGEN / TI_MUSE_LORA config parsing and Muse global-attention LoRA target parser behave deterministically",
        || format!("env_ok={env_ok}"),
    )?;
    stats.states_explored += 10;
    stats.transitions_checked += 10;
    stats.checks_passed += 1;

    Ok(stats)
}

pub fn verify_ptxgen_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "diff_ptxgen_seed";
    let mut rng = SimRng::new(seed ^ 0xA120_7575);
    let mut checks = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    let ptx_a = dump_all_builtin_ptx()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "dump_a", format!("{e:?}")))?;
    let ptx_b = dump_all_builtin_ptx()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "dump_b", format!("{e:?}")))?;
    let mut det_ok = ptx_a == ptx_b && ptx_a.len() == 4;
    for (name, src) in &ptx_a {
        det_ok &= check_ptx_sm75_clean(name, src).is_ok();
        let key_a = PtxGenCacheKey::from_source(name, src);
        let key_b = PtxGenCacheKey::from_source(name, src);
        det_ok &= key_a == key_b && key_a.content_hash == fnv1a_64_ptx(name, src);
        fold_digest(&mut digest, key_a.content_hash);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        det_ok,
        "ti-ptxgen builtin emission is byte-identical deterministic and passes sm_75 audit",
        || format!("det_ok={det_ok}"),
    )?;
    checks += 1;

    let tr = &TUNED_RECIPES[(seed as usize) % TUNED_RECIPES.len()];
    let mod1 = emit_recipe_module(tr.op, tr.quant, tr.recipe, EpilogueOp::StoreF32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "emit_recipe 1", format!("{e:?}")))?;
    let mod2 = emit_recipe_module(tr.op, tr.quant, tr.recipe, EpilogueOp::StoreF32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "emit_recipe 2", format!("{e:?}")))?;
    let s1 = emit_module_ptx(&mod1)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "ptx 1", format!("{e:?}")))?;
    let s2 = emit_module_ptx(&mod2)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "ptx 2", format!("{e:?}")))?;
    let enumerated = enumerate_recipes(tr.op, tr.quant, tr.shape);
    let rec_pick = enumerated[(seed as usize) % enumerated.len()];
    let mod3 = emit_recipe_module(tr.op, tr.quant, rec_pick, EpilogueOp::StoreF32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "emit_recipe 3", format!("{e:?}")))?;
    let s3 = emit_module_ptx(&mod3)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "ptx 3", format!("{e:?}")))?;
    let rec_ok = s1 == s2
        && check_ptx_sm75_clean(&mod1.name, &s1).is_ok()
        && check_ptx_sm75_clean(&mod3.name, &s3).is_ok();
    fold_digest(&mut digest, fnv1a_64_ptx(&mod3.name, &s3));
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        rec_ok,
        "Seeded TUNED_RECIPES and enumerate_recipes emit byte-identical sm_75-clean PTX",
        || format!("rec_ok={rec_ok} op={:?} quant={:?}", tr.op, tr.quant),
    )?;
    checks += 1;

    let mut lop3_seed_ok = true;
    let n_lop3_iters = if cfg!(miri) { 16usize } else { 128usize };
    for _ in 0..n_lop3_iters {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let c = rng.next_u32();
        let imm8 = (rng.next_u32() & 0xff) as u8;
        lop3_seed_ok &= lop3_b32(a, b, c, imm8) == oracle_lop3_b32(a, b, c, imm8);
        let u4 = a & 0x0f0f_0f0f;
        lop3_seed_ok &= mxfp4_nibbles4_to_i8x4_scalar(u4) == mxfp4_nibbles4_to_i8x4_lop3(u4)
            && mxfp4_nibbles4_to_i8x4_lop3(u4) == oracle_mxfp4_nibbles4_to_i8x4(u4);
        lop3_seed_ok &= q4_k_nibbles_to_u8x4_scalar(a, false) == q4_k_nibbles_to_u8x4_lop3(a, false)
            && q4_k_nibbles_to_u8x4_lop3(a, false) == oracle_q4_k_nibbles(a, false)
            && q4_k_nibbles_to_u8x4_scalar(a, true) == q4_k_nibbles_to_u8x4_lop3(a, true)
            && q4_k_nibbles_to_u8x4_lop3(a, true) == oracle_q4_k_nibbles(a, true);
        lop3_seed_ok &= q5_k_combine_bit4_scalar(a, b) == q5_k_combine_bit4_lop3(a, b)
            && q5_k_combine_bit4_lop3(a, b) == oracle_q5_k_combine(a, b);
        lop3_seed_ok &= q6_k_combine_6bit_scalar(a, b) == q6_k_combine_6bit_lop3(a, b)
            && q6_k_combine_6bit_lop3(a, b) == oracle_q6_k_combine(a, b);
        let ib = c & 7;
        lop3_seed_ok &= q4_k_scale_min_scalar(ib, a, b, c) == q4_k_scale_min_lop3(ib, a, b, c)
            && q4_k_scale_min_lop3(ib, a, b, c) == oracle_q4_k_scale_min(ib, a, b, c);
        lop3_seed_ok &= iq2_xxs_apply_signs_scalar(a, b) == iq2_xxs_apply_signs_lop3(a, b)
            && iq2_xxs_apply_signs_lop3(a, b) == oracle_iq2_xxs_apply_signs(a, b);
    }
    fold_digest(&mut digest, u64::from(lop3_seed_ok));
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        lop3_seed_ok,
        "Seeded LOP3.B32 and quant unpack identities match independent bit-vector oracles",
        || format!("lop3_seed_ok={lop3_seed_ok}"),
    )?;
    checks += 1;

    let layers: &[usize] = if cfg!(miri) { &[3] } else { &[3, 7, 11, 15] };
    let in_dim = if cfg!(miri) { 16usize } else { 48usize };
    let out_dim = if cfg!(miri) { 16usize } else { 32usize };
    let (gguf_bytes, oracle_pairs) =
        build_synth_muse_hermes_lora_r32(&mut rng, layers, in_dim, out_dim);
    let adapter = LoraAdapter::from_bytes(&gguf_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "LoraAdapter::from_bytes", e))?;
    let mut lora_ok = adapter.pairs().len() == oracle_pairs.len()
        && adapter.alpha() == Some(64.0)
        && adapter.max_rank_2d() == MUSE_LORA_MAX_RANK;

    let x_f32: Vec<f32> = (0..in_dim).map(|_| rng.signed_f32(1.0)).collect();
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
    let w_base_f64: Vec<f64> = (0..(out_dim * in_dim))
        .map(|_| rng.signed_f32(0.25) as f64)
        .collect();
    let mut y_base_f32 = vec![0.0f32; out_dim];
    let mut y_base_f64 = vec![0.0f64; out_dim];
    for o in 0..out_dim {
        let mut acc = 0.0f64;
        for i in 0..in_dim {
            acc += w_base_f64[o * in_dim + i] * x_f64[i];
        }
        y_base_f64[o] = acc;
        y_base_f32[o] = acc as f32;
    }

    for (pi, opair) in oracle_pairs.iter().enumerate() {
        let Some(spec) = adapter.pair(&opair.base_name) else {
            lora_ok = false;
            continue;
        };
        let target_parsed = parse_muse_lora_target(&spec.base_name);
        lora_ok &= target_parsed.is_some()
            && spec.in_dim == in_dim
            && spec.out_dim == out_dim
            && spec.rank == MUSE_LORA_MAX_RANK
            && (adapter.effective_base_scale(spec.rank) - 2.0f32).abs() < 1e-6;
        let max_eval = if cfg!(miri) { 1usize } else { 4usize };
        if pi >= max_eval {
            continue;
        }
        let (a_f32, b_t_scaled_f32) = adapter
            .load_pair_f32(&opair.base_name)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "load_pair_f32", e))?;
        let bt_ref = opair.b_transposed_scaled_f64();
        let bt_got_f64: Vec<f64> = b_t_scaled_f32.iter().map(|&v| v as f64).collect();
        lora_ok &= rel_l2_f64(&bt_got_f64, &bt_ref) <= 1e-6;

        let prod_pair = MuseCpuLoraPair {
            rank: spec.rank,
            in_dim,
            out_dim,
            a_row_major: a_f32,
            b_t_scaled: b_t_scaled_f32,
        };
        let mut y_zero = y_base_f32.clone();
        prod_pair
            .apply_add(&x_f32, &mut y_zero, 0.0)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "apply_add zero", e))?;
        let zero_bit_exact = y_zero
            .iter()
            .zip(y_base_f32.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        lora_ok &= zero_bit_exact;

        for &scale in &[0.625f32, 1.0f32] {
            let mut y_got = y_base_f32.clone();
            prod_pair
                .apply_add(&x_f32, &mut y_got, scale)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "apply_add scale", e))?;
            let mut w_merged = w_base_f64.clone();
            opair.merge_into_base_matrix_f64(&mut w_merged, scale as f64);
            let mut y_ref_merged = vec![0.0f64; out_dim];
            for o in 0..out_dim {
                let mut acc = 0.0f64;
                for i in 0..in_dim {
                    acc += w_merged[o * in_dim + i] * x_f64[i];
                }
                y_ref_merged[o] = acc;
            }
            let delta = opair.apply_delta_f64(&x_f64, scale as f64);
            let y_ref_split: Vec<f64> = y_base_f64
                .iter()
                .zip(delta.iter())
                .map(|(yb, d)| yb + d)
                .collect();
            let got_f64: Vec<f64> = y_got.iter().map(|&v| v as f64).collect();
            let err_merged = rel_l2_f64(&got_f64, &y_ref_merged);
            let err_split = rel_l2_f64(&y_ref_split, &y_ref_merged);
            lora_ok &= err_merged <= 1e-5 && err_split <= 1e-11;
            fold_digest(&mut digest, y_got[0].to_bits() as u64);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        13,
        lora_ok,
        "Synthetic r=32 alpha=64 Muse Hermes-Agent-LoRA GGUF parses all global-attn targets, scale=0.0 is bit-exact no-op, and scale=0.625/1.0 matches pure-f64 merged oracle <= 1e-5",
        || format!("lora_ok={lora_ok} pairs={}", adapter.pairs().len()),
    )?;
    checks += 1;

    Ok((checks, digest))
}

pub fn run_miri_wave_a12_ptxgen(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "miri_wave_a12_ptxgen";
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let bmc = run_bmc_ptxgen()?;
    fold_digest(&mut digest, bmc.checks_passed);

    let (c_seed, d_seed) = verify_ptxgen_seed(seed)?;
    fold_digest(&mut digest, d_seed);

    let target_logits = [1.2f32, 3.0, 2.5, -0.4, 0.7, 2.9];
    let draft_logits = [0.2f32, 2.8, 0.1, -0.4, 0.3, 2.4];
    let out_noop = apply_contrastive_logits(&target_logits, &draft_logits, 0.0);
    let noop_exact = out_noop
        .iter()
        .zip(target_logits.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());

    let out_adj = apply_contrastive_logits(&target_logits, &draft_logits, 0.5);
    let mut adj_exact = out_adj.len() == target_logits.len();
    for i in 0..6usize {
        let want = (target_logits[i] as f64) - 0.5f64 * (draft_logits[i] as f64);
        if ((out_adj[i] as f64) - want).abs() > 1e-6 {
            adj_exact = false;
        }
    }
    let greedy_p0 = SamplingParams {
        temperature: 0.0,
        contrastive_beta: 0.0,
        ..Default::default()
    };
    let greedy_p5 = SamplingParams {
        temperature: 0.0,
        contrastive_beta: 0.5,
        ..Default::default()
    };
    let mut rng_a = 0x1234_5678_9ABC_DEF0u64 ^ seed;
    let mut rng_b = rng_a;
    let t0 = sample_token_contrastive(&target_logits, &draft_logits, &greedy_p0, &mut rng_a);
    let t5 = sample_token_contrastive(&target_logits, &draft_logits, &greedy_p5, &mut rng_b);

    let cand = DraftCandidate {
        token_id: 1,
        q_dist: vec![(1, 0.8), (2, 0.05), (5, 0.15)],
    };
    let cand_noop = apply_contrastive_draft_candidate(&target_logits, &cand, 0.0);
    let cand_noop_exact = cand_noop
        .iter()
        .zip(target_logits.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let cand_adj = apply_contrastive_draft_candidate(&target_logits, &cand, 0.5);
    let cand_ok = cand_noop_exact
        && cand_adj.len() == target_logits.len()
        && cand_adj.iter().all(|v| v.is_finite());

    fold_digest(&mut digest, (t0 as u32 as u64) ^ ((t5 as u32 as u64) << 16));
    check_invariant(
        SUITE,
        scenario,
        seed,
        99,
        noop_exact && adj_exact && t0 == 1 && t5 == 2 && cand_ok,
        "Miri Free Drafter Contrastive Decoding beta=0.0 is bit-exact no-op and beta=0.5 deterministically flips top-1 UB-free",
        || format!("noop={noop_exact} adj={adj_exact} t0={t0} t5={t5} cand={cand_ok}"),
    )?;

    Ok((bmc.checks_passed + c_seed + 1, digest))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let max_seeds = if cfg!(miri) { 1usize } else { cfg.seeds.len().max(1) };
    let seeds = &cfg.seeds[..max_seeds];
    let first_seed = seeds[0];
    let (c0, d0) = verify_ptxgen_seed(first_seed)?;
    report.seeds_run += 1;
    report.ticks_total += 32;
    report.checks_passed += c0;

    if seeds.len() > 1 {
        let rest: Vec<u64> = seeds[1..].to_vec();
        let res = run_seeds_parallel(&rest, sim_threads(), |_idx, seed| verify_ptxgen_seed(seed))?;
        for (c, _) in res {
            report.seeds_run += 1;
            report.ticks_total += 32;
            report.checks_passed += c;
        }
    }

    let (_, d0_replay) = verify_ptxgen_seed(first_seed)?;
    check_invariant(
        SUITE,
        "deterministic_replay",
        first_seed,
        0,
        d0_replay == d0,
        "ptxgen_oracle deterministic replay matches bit-exact",
        || format!("replay=0x{d0_replay:016x} exp=0x{d0:016x}"),
    )?;
    report.checks_passed += 1;
    Ok(report)
}
