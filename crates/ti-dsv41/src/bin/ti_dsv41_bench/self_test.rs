use std::ffi::c_void;
use std::time::Duration;

use ti_cuda::{CudaContext, CudaModule, CudaStream, DeviceOrthoProjLayer, OrthoProjPtx};
use ti_dsv41::cpu_iq::repack_r4::{r4_n_groups, repack_q3_k_r4_range, BlockQ3KR4};
use ti_dsv41::dspark::PrunedDraftVocab;
use ti_dsv41::forward_cpu::Dsv41CpuLoraPair;
use ti_dsv41::kv::{DSV41_COMP_STRIDE, DSV41_HEAD_DIM};
use ti_dsv41::ptx::{
    load_or_compile_dsv41_ptx, Dsv41ArgmaxProbScratchLayout, Dsv41ArgmaxProbWire,
    Dsv41CompactLogitsScratchLayout, Dsv41CompactLogitsWire, Dsv41CompactShortlistPtx,
    Dsv41Hist1024ScratchLayout, Dsv41Hist1024Wire, Dsv41LoraPtx, DSV41_COMPACT_LOGITS_TOP_K,
    DSV41_HIST1024_MAX_CANDS,
};
use ti_dsv41::quants::{
    bf16_to_f32, dequantize_row_iq1_m, dequantize_row_iq2_s, dequantize_row_iq2_xs,
    dequantize_row_iq2_xxs, dequantize_row_iq3_s, dequantize_row_iq3_xxs, dequantize_row_mxfp4,
    dequantize_row_q3_k, dequantize_row_q5_k, dequantize_row_q6_k, dequantize_row_q8_0,
    dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar,
    dot_iq2_xxs_q8_k_scalar, dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k_scalar,
    dot_mxfp4_q8_k_scalar, dot_q3_k_q8_k_scalar, f16_to_f32, quantize_row_q8_k, BlockQ8K,
    BLOCK_Q3_K_BYTES, QK_K,
};
use ti_dsv41::runtime::{
    cpu_combine_and_hc_post_inplace, cpu_hc_post_inplace, div_ceil, parse_mem_available_mib,
    plan_gpu_row_slabs, plan_layer_major_prefill_spans, split_cpu_moe_waves, DevWeight,
    Dsv41HostMailbox, Dsv41Runtime, Kernels, MoeGroupDesc, TrunkLayer, BLOCK_Q8_1_BYTES,
    DSV41_MAILBOX_OFF_CUR_F32, DSV41_MAILBOX_OFF_SEQ, DSV41_MAILBOX_OFF_TOPK_IDS,
    DSV41_MAILBOX_OFF_TOPK_WEIGHTS, DSV41_MAILBOX_TIMEOUT_MS,
};
use ti_format::gguf::GgmlType;
use ti_moe::isa::align256;

struct RuntimeSelfTest<'a>(&'a Dsv41Runtime);

impl core::ops::Deref for RuntimeSelfTest<'_> {
    type Target = Dsv41Runtime;

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

pub(super) fn run_standalone_kernel_self_tests() -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    ctx.set_current()?;
    let stream = ctx.new_stream()?;
    let ptx = load_or_compile_dsv41_ptx()?;
    let module = ctx.load_ptx(&ptx)?;
    let kernels = Kernels::load(&module)?;
    verify_q6k_and_grouped_woa_kernels_on(&ctx, &stream, &kernels)?;
    verify_q3k_moe_kernels_on(&ctx, &stream, &kernels)?;
    verify_wave_d3_kernels_on(&ctx, &stream, &kernels)?;
    verify_lora_r8_kernels_on(&ctx, &stream, &kernels, &module)?;
    verify_compact_shortlist_kernels_on(&ctx, &stream, &kernels, &module)?;
    verify_layer_major_prefill_and_shortlist_on(&ctx, &stream, &kernels)?;
    verify_ortho_proj_kernels_on(&ctx, &stream)?;
    test_wave_a10_ddio_mailbox(&ctx, &stream, &kernels)?;
    test_wave_a10_hist1024(&ctx, &stream, &module)?;
    stream.synchronize()?;
    println!("[ti-dsv41-bench] standalone --kernel-self-test PASS");
    Ok(())
}

fn launch_quantize_q8_1(
    kernels: &Kernels,
    stream: &CudaStream,
    x_dev: u64,
    q8_1_dev: u64,
    rows: usize,
    k_in: usize,
) -> Result<(), String> {
    let mut x = x_dev;
    let mut out = q8_1_dev;
    let mut r_i = rows as i32;
    let mut k_i = k_in as i32;
    let nb = rows * (k_in >> 5);
    // SAFETY: x_dev holds rows * k_in f32s and q8_1_dev holds nb Q8_1 blocks.
    unsafe {
        kernels.quantize_q8_1.launch(
            (div_ceil(nb, 4), 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut [
                &mut x as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
            ],
        )
    }
}

pub(super) fn verify_dp4a_kernels(rt: &Dsv41Runtime) -> Result<(), String> {
    RuntimeSelfTest(rt).verify_dp4a_kernels()
}

pub(super) fn verify_indexer_topk(rt: &Dsv41Runtime) -> Result<(), String> {
    RuntimeSelfTest(rt).verify_indexer_topk()
}

pub(super) fn profile_decode_kernels(rt: &Dsv41Runtime) -> Result<(), String> {
    RuntimeSelfTest(rt).profile_decode_kernels()
}

impl RuntimeSelfTest<'_> {
    fn launch_head_m1(&self) -> Result<(), String> {
        self.launch_head(1, false)
    }

    fn launch_wo_a_q8_1_m1_selftest(&self, wo_a: DevWeight, xq_ptr: u64, y_ptr: u64) -> Result<(), String> {
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
        let mut wp = self.weight_bufs[wo_a.buf_idx].as_device_ptr();
        let mut xq = xq_ptr;
        let mut yp = y_ptr;
        let mut m1 = 1i32;
        let mut ng_i = ng as i32;
        let mut og_i = out_g as i32;
        let mut ig_i = in_g as i32;
        match wo_a.ty {
            GgmlType::Q5_K => {
                // SAFETY: wo_a Q5_K weight, Q8_1 input, and output buffer satisfy k_grouped_gemv_q5_k_q8_1_m1 ABI.
                unsafe {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                        (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::Q6_K => {
                // SAFETY: wo_a Q6_K weight, Q8_1 input, and output buffer satisfy k_grouped_gemv_q6_k_q8_1 ABI.
                unsafe {
                    self.kernels.grouped_gemv_q6_k_q8_1.launch(
                        (div_ceil(ng * out_g, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut m1 as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::Q8_0 => {
                let func = if wo_a.is_q8_0_soa {
                    &self.kernels.grouped_gemv_q8_0_soa_q8_1_mt
                } else {
                    &self.kernels.grouped_gemv_q8_0_q8_1
                };
                // SAFETY: wo_a Q8_0 weight, Q8_1 input, and output buffer satisfy grouped Q8_0 GEMV ABI.
                unsafe {
                    func.launch(
                        (div_ceil(ng * out_g, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut m1 as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            other => Err(format!("unsupported wo_a self-test dtype {other:?}")),
        }
    }

    fn verify_dp4a_kernels(&self) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let x: Vec<f32> = (0..d).map(|i| (((i * 17 + 3) as f32) * 0.029).sin() * 1.1).collect();
        let nb_k = d / QK_K;
        let mut x_q8k = vec![BlockQ8K::default(); nb_k];
        quantize_row_q8_k(&x, &mut x_q8k);

        let dev_x = self.ctx.alloc_bytes(d * 4)?;
        dev_x.upload_async(&x, &self.stream)?;
        self.quantize_q8_1(dev_x.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 1, d)?;
        self.quantize_q8_1(dev_x.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, d)?;

        let l0 = &self.layers[0];
        let y_f32 = self.ctx.alloc_bytes(d * 4)?;
        let y_dp4a = self.ctx.alloc_bytes(d * 4)?;
        let mut m_i = 1i32;
        let mut n_i = ff_exp as i32;
        let mut k_i = d as i32;
        {
            let mut wp = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = y_f32.as_device_ptr();
            let sh_f32_fn = match l0.ffn_gate_shexp.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q6_K => &self.kernels.gemv_q6_k_f32,
                GgmlType::Q8_0 => {
                    if l0.ffn_gate_shexp.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                other => return Err(format!("unexpected ffn_gate_shexp type {other:?}")),
            };
            // SAFETY: weight, input, and output device buffers match selected f32 GEMV kernel ABI.
            unsafe {
                sh_f32_fn.launch(
                    (div_ceil(ff_exp, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.matmul_q8_1(l0.ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), y_dp4a.as_device_ptr(), 1)?;
        let mut h_f32 = vec![0.0f32; ff_exp];
        let mut h_dp = vec![0.0f32; ff_exp];
        y_f32.download_at_async(0, &mut h_f32, &self.stream)?;
        y_dp4a.download_at_async(0, &mut h_dp, &self.stream)?;
        self.stream.synchronize()?;
        let rel_shexp = Self::rel_diff(&h_f32, &h_dp);
        eprintln!("[dp4a-check] shexp {:?} vs f32 rel_l2={rel_shexp:.5}", l0.ffn_gate_shexp.ty);
        assert!(rel_shexp < 0.015, "shexp {:?} dp4a rel_l2={rel_shexp}", l0.ffn_gate_shexp.ty);

        {
            let mut wp = self.weight_bufs[l0.wq_a.buf_idx].as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = y_f32.as_device_ptr();
            let mut nq = self.cfg.n_lora_q as i32;
            let q80_f32_fn = match l0.wq_a.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q6_K => &self.kernels.gemv_q6_k_f32,
                GgmlType::Q8_0 => {
                    if l0.wq_a.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                other => return Err(format!("unexpected wq_a type {other:?}")),
            };
            // SAFETY: weight, input, and output device buffers match selected f32 GEMV kernel ABI.
            unsafe {
                q80_f32_fn.launch(
                    (div_ceil(self.cfg.n_lora_q, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nq as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.matmul_q8_1(l0.wq_a, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), y_dp4a.as_device_ptr(), 1)?;
        let mut hq_f32 = vec![0.0f32; self.cfg.n_lora_q];
        let mut hq_dp = vec![0.0f32; self.cfg.n_lora_q];
        y_f32.download_at_async(0, &mut hq_f32, &self.stream)?;
        y_dp4a.download_at_async(0, &mut hq_dp, &self.stream)?;
        self.stream.synchronize()?;
        let rel_q80 = Self::rel_diff(&hq_f32, &hq_dp);
        eprintln!("[dp4a-check] Q8_0 splitk vs f32 rel_l2={rel_q80:.5}");
        assert!(rel_q80 < 0.015, "Q8_0 dp4a rel_l2={rel_q80}");

        {
            let w_big = if l0.wo_b.n_out > 2048 { l0.wo_b } else { l0.wq_b };
            let xb: Vec<f32> = (0..w_big.k_in).map(|i| (((i * 13 + 7) as f32) * 0.031).cos() * 0.9).collect();
            let dev_xb = self.ctx.alloc_bytes(w_big.k_in * 4)?;
            let yb_f32 = self.ctx.alloc_bytes(w_big.n_out * 4)?;
            let yb_dp = self.ctx.alloc_bytes(w_big.n_out * 4)?;
            dev_xb.upload_async(&xb, &self.stream)?;
            self.quantize_q8_1(dev_xb.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, w_big.k_in)?;
            let f32_fn = match w_big.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q6_K => &self.kernels.gemv_q6_k_f32,
                GgmlType::Q8_0 => {
                    if w_big.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                other => return Err(format!("unexpected w_big type {other:?}")),
            };
            let mut wp = self.weight_bufs[w_big.buf_idx].as_device_ptr();
            let mut xp = dev_xb.as_device_ptr();
            let mut yp = yb_f32.as_device_ptr();
            let mut m1 = 1i32;
            let mut nb_i = w_big.n_out as i32;
            let mut kb_i = w_big.k_in as i32;
            // SAFETY: device pointers and shapes match selected f32 GEMV kernel ABI.
            unsafe {
                f32_fn.launch(
                    (div_ceil(w_big.n_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut nb_i as *mut _ as *mut c_void,
                        &mut kb_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.matmul_q8_1(w_big, self.x_q8_1.as_device_ptr(), dev_xb.as_device_ptr(), yb_dp.as_device_ptr(), 1)?;
            let mut hb_f32 = vec![0.0f32; w_big.n_out];
            let mut hb_dp = vec![0.0f32; w_big.n_out];
            yb_f32.download_at_async(0, &mut hb_f32, &self.stream)?;
            yb_dp.download_at_async(0, &mut hb_dp, &self.stream)?;
            self.stream.synchronize()?;
            let rel_big = Self::rel_diff(&hb_f32, &hb_dp);
            eprintln!("[dp4a-check] {:?} N={} vs f32 rel_l2={rel_big:.5}", w_big.ty, w_big.n_out);
            assert!(rel_big < 0.015, "non-splitk Q5_K/Q8_0 rel_l2={rel_big}");
        }

        if matches!(
            self.output_weight.ty,
            GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::Q6_K
        ) {
            let wo = self.output_weight;
            let yo_f32 = self.ctx.alloc_bytes(wo.n_out * 4)?;
            let yo_dp = self.ctx.alloc_bytes(wo.n_out * 4)?;
            let f32_fn = match wo.ty {
                GgmlType::Q8_0 => {
                    if wo.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::Q6_K => &self.kernels.gemv_q6_k_f32,
                _ => &self.kernels.gemv_q5_k_f32,
            };
            let mut wp = self.weight_bufs[wo.buf_idx].as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = yo_f32.as_device_ptr();
            let mut m1 = 1i32;
            let mut no_i = wo.n_out as i32;
            let mut ko_i = wo.k_in as i32;
            // SAFETY: output weight, input, and output device buffers match selected f32 GEMV ABI.
            unsafe {
                f32_fn.launch(
                    (div_ceil(wo.n_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut no_i as *mut _ as *mut c_void,
                        &mut ko_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.matmul_q8_1(wo, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), yo_dp.as_device_ptr(), 1)?;
            let mut ho_f32 = vec![0.0f32; wo.n_out];
            let mut ho_dp = vec![0.0f32; wo.n_out];
            yo_f32.download_at_async(0, &mut ho_f32, &self.stream)?;
            yo_dp.download_at_async(0, &mut ho_dp, &self.stream)?;
            self.stream.synchronize()?;
            let rel_out = Self::rel_diff(&ho_f32, &ho_dp);
            eprintln!("[dp4a-check] output {:?} N={} vs f32 rel_l2={rel_out:.5}", wo.ty, wo.n_out);
            assert!(rel_out < 0.015, "output {:?} dp4a rel_l2={rel_out}", wo.ty);
        } else {
            eprintln!("[dp4a-check] output_weight ty={:?} N={}", self.output_weight.ty, self.output_weight.n_out);
        }

        if matches!(l0.wo_a.ty, GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0) {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let tot_in = ng * in_g;
            let tot_out = ng * out_g;
            let xg: Vec<f32> = (0..tot_in).map(|i| (((i * 23 + 5) as f32) * 0.019).sin() * 0.85).collect();
            let dev_xg = self.ctx.alloc_bytes(tot_in * 4)?;
            let yg_f32 = self.ctx.alloc_bytes(tot_out * 4)?;
            let yg_dp = self.ctx.alloc_bytes(tot_out * 4)?;
            dev_xg.upload_async(&xg, &self.stream)?;
            self.quantize_q8_1(dev_xg.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, tot_in)?;
            let mut wp = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
            let mut xp = dev_xg.as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut yp_f = yg_f32.as_device_ptr();
            let mut yp_d = yg_dp.as_device_ptr();
            let mut m1 = 1i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            let grp_f32_fn = match l0.wo_a.ty {
                GgmlType::Q5_K => &self.kernels.grouped_gemv_q5_k_f32,
                GgmlType::Q6_K => &self.kernels.grouped_gemv_q6_k_f32,
                GgmlType::Q8_0 => {
                    if l0.wo_a.is_q8_0_soa {
                        &self.kernels.grouped_gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.grouped_gemv_q8_0_f32
                    }
                }
                _ => unreachable!(),
            };
            let grp_q8_fn = match l0.wo_a.ty {
                GgmlType::Q5_K => &self.kernels.grouped_gemv_q5_k_q8_1,
                GgmlType::Q6_K => &self.kernels.grouped_gemv_q6_k_q8_1,
                GgmlType::Q8_0 => {
                    if l0.wo_a.is_q8_0_soa {
                        &self.kernels.grouped_gemv_q8_0_soa_q8_1_mt
                    } else {
                        &self.kernels.grouped_gemv_q8_0_q8_1
                    }
                }
                _ => unreachable!(),
            };
            // SAFETY: grouped wo_a weight and I/O device buffers satisfy selected grouped GEMV kernel ABIs.
            unsafe {
                grp_f32_fn.launch(
                    (div_ceil(tot_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp_f as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
                grp_q8_fn.launch(
                    (div_ceil(tot_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp_d as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hg_f = vec![0.0f32; tot_out];
            let mut hg_d = vec![0.0f32; tot_out];
            yg_f32.download_at_async(0, &mut hg_f, &self.stream)?;
            yg_dp.download_at_async(0, &mut hg_d, &self.stream)?;
            self.stream.synchronize()?;
            let rel_grp = Self::rel_diff(&hg_f, &hg_d);
            eprintln!("[dp4a-check] wo_a grouped {:?} vs f32 rel_l2={rel_grp:.5}", l0.wo_a.ty);
            assert!(rel_grp < 0.015, "grouped {:?} dp4a rel_l2={rel_grp}", l0.wo_a.ty);

            if l0.wo_a.ty == GgmlType::Q5_K {
                // SAFETY: grouped wo_a weight and Q8_1/f32 device buffers satisfy k_grouped_gemv_q5_k_q8_1_m1 ABI.
                unsafe {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                        (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp_d as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                let mut hg_m1 = vec![0.0f32; tot_out];
                yg_dp.download_at_async(0, &mut hg_m1, &self.stream)?;
                self.stream.synchronize()?;
                let rel_grp_m1 = Self::rel_diff(&hg_f, &hg_m1);
                eprintln!("[dp4a-check] wo_a grouped Q5_K m1 vs f32 rel_l2={rel_grp_m1:.5}");
                assert!(rel_grp_m1 < 0.015, "grouped Q5_K m1 dp4a rel_l2={rel_grp_m1}");
            }
        }

        {
            let gf = l0.hc_attn_fn;
            assert_eq!(gf.ty, GgmlType::F32);
            let xhc: Vec<f32> = (0..gf.k_in).map(|i| (((i * 29 + 11) as f32) * 0.017).cos() * 0.75).collect();
            let dev_xhc = self.ctx.alloc_bytes(gf.k_in * 4)?;
            let yg_s = self.ctx.alloc_bytes(gf.n_out * 4)?;
            let yg_b = self.ctx.alloc_bytes(gf.n_out * 4)?;
            dev_xhc.upload_async(&xhc, &self.stream)?;
            let mut wp = self.weight_bufs[gf.buf_idx].as_device_ptr();
            let mut xp = dev_xhc.as_device_ptr();
            let mut ys = yg_s.as_device_ptr();
            let mut yb = yg_b.as_device_ptr();
            let mut m1 = 1i32;
            let mut nf_i = gf.n_out as i32;
            let mut kf_i = gf.k_in as i32;
            // SAFETY: hc_attn_fn F32 weight and I/O device buffers match F32 GEMV kernel ABIs.
            unsafe {
                self.kernels.gemv_f32_f32.launch(
                    (gf.n_out as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut ys as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut nf_i as *mut _ as *mut c_void,
                        &mut kf_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.gemv_f32_f32_batched.launch(
                    (div_ceil(gf.n_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yb as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut nf_i as *mut _ as *mut c_void,
                        &mut kf_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hf_s = vec![0.0f32; gf.n_out];
            let mut hf_b = vec![0.0f32; gf.n_out];
            yg_s.download_at_async(0, &mut hf_s, &self.stream)?;
            yg_b.download_at_async(0, &mut hf_b, &self.stream)?;
            self.stream.synchronize()?;
            let rel_f32 = Self::rel_diff(&hf_b, &hf_s);
            eprintln!("[dp4a-check] F32 splitk vs batched rel_l2={rel_f32:.7}");
            assert!(rel_f32 < 1e-5, "F32 splitk rel_l2={rel_f32}");

            let dev_xhc_norm = self.ctx.alloc_bytes(gf.k_in * 4)?;
            let yg_norm_ref = self.ctx.alloc_bytes(gf.n_out * 4)?;
            let yg_sk8 = self.ctx.alloc_bytes(gf.n_out * 4)?;
            let yg_part = self.ctx.alloc_bytes((gf.n_out * 8 + 8) * 4)?;
            self.rms_norm(dev_xhc.as_device_ptr(), 0, dev_xhc_norm.as_device_ptr(), 1, gf.k_in)?;
            {
                let mut xn = dev_xhc_norm.as_device_ptr();
                let mut yr = yg_norm_ref.as_device_ptr();
                // SAFETY: hc_attn_fn weight, normalized input, and output buffers match k_gemv_f32_f32_batched ABI.
                unsafe {
                    self.kernels.gemv_f32_f32_batched.launch(
                        (div_ceil(gf.n_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xn as *mut _ as *mut c_void,
                            &mut yr as *mut _ as *mut c_void,
                            &mut m1 as *mut _ as *mut c_void,
                            &mut nf_i as *mut _ as *mut c_void,
                            &mut kf_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.launch_f32_gemv_splitk_rmsnorm(gf, dev_xhc.as_device_ptr(), yg_sk8.as_device_ptr(), yg_part.as_device_ptr(), 8)?;
            let mut hf_nr = vec![0.0f32; gf.n_out];
            let mut hf_sk8 = vec![0.0f32; gf.n_out];
            yg_norm_ref.download_at_async(0, &mut hf_nr, &self.stream)?;
            yg_sk8.download_at_async(0, &mut hf_sk8, &self.stream)?;
            self.stream.synchronize()?;
            let rel_sk8 = Self::rel_diff(&hf_nr, &hf_sk8);
            eprintln!("[dp4a-check] F32 fused rmsnorm+splitk8 vs separate rel_l2={rel_sk8:.7}");
            assert!(rel_sk8 < 1e-5, "F32 fused rmsnorm+splitk8 rel_l2={rel_sk8}");
        }

        let dev_iq_out = self.ctx.alloc_bytes(ff_exp * 4)?;
        let dev_iq_f16_out = self.ctx.alloc_bytes(ff_exp * 4)?;
        let mut iq_probe_layers: Vec<(usize, GgmlType)> = Vec::new();
        let mut seen_gate: Vec<GgmlType> = Vec::new();
        let mut seen_down: Vec<GgmlType> = Vec::new();
        for (il, lr) in self.moe.layers.iter().enumerate() {
            if lr.gate_ty != lr.up_ty {
                continue;
            }
            let new_gate = !seen_gate.contains(&lr.gate_ty);
            let new_down = !seen_down.contains(&lr.down_ty);
            if new_gate || new_down {
                if new_gate {
                    seen_gate.push(lr.gate_ty);
                }
                if new_down {
                    seen_down.push(lr.down_ty);
                }
                iq_probe_layers.push((il, lr.gate_ty));
            }
        }
        let mut x_q8_1_raw = vec![0u8; (d / 32) * BLOCK_Q8_1_BYTES];
        self.gpu_moe_q8_x.download_at_async(0, &mut x_q8_1_raw, &self.stream)?;
        self.stream.synchronize()?;
        let x_q8_1_hat = Self::verify_and_dequant_q8_1_blocks(&x, &x_q8_1_raw)?;
        for (il, expected_ty) in iq_probe_layers {
            let lr = &self.moe.layers[il];
            assert_eq!(lr.gate_ty, expected_ty);
            // SAFETY: expert 0 gate matrix resides within live GGUF backing slice of length >= gate_mat_bytes.
            let mat_g = unsafe { core::slice::from_raw_parts(lr.gate_ptr, lr.gate_mat_bytes) };
            // SAFETY: expert 0 up matrix resides within live GGUF backing slice of length >= up_mat_bytes.
            let mat_u = unsafe { core::slice::from_raw_parts(lr.up_ptr, lr.up_mat_bytes) };
            // SAFETY: expert 0 down matrix resides within live GGUF backing slice of length >= down_mat_bytes.
            let mat_d = unsafe { core::slice::from_raw_parts(lr.down_ptr, lr.down_mat_bytes) };
            let dev_g = self.ctx.alloc_bytes(mat_g.len())?;
            let dev_u = self.ctx.alloc_bytes(mat_u.len())?;
            let dev_d = self.ctx.alloc_bytes(mat_d.len())?;
            dev_g.upload_async(mat_g, &self.stream)?;
            dev_u.upload_async(mat_u, &self.stream)?;
            dev_d.upload_async(mat_d, &self.stream)?;

            self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), true, false, dev_iq_out.as_device_ptr(), 1, ff_exp, d, false)?;
            let mut gpu_y = vec![0.0f32; ff_exp];
            dev_iq_out.download_at_async(0, &mut gpu_y, &self.stream)?;
            self.stream.synchronize()?;

            let rb = expected_ty.nbytes(d).map_err(|e| e.to_string())?;
            let mut cpu_y = vec![0.0f32; ff_exp];
            for r in 0..ff_exp {
                let row = &mat_g[r * rb..(r + 1) * rb];
                cpu_y[r] = match expected_ty {
                    GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(row, &x_q8k),
                    GgmlType::Q3_K => dot_q3_k_q8_k_scalar(row, &x_q8k),
                    GgmlType::MXFP4 => dot_mxfp4_q8_k_scalar(row, &x_q8k),
                    other => return Err(format!("unsupported IQ gate self-test type {other:?}")),
                };
            }
            let (cpu_g_f64, cpu_g_q8_1) = Self::ref_iq_matvec_f64_and_q8_1(
                expected_ty,
                mat_g,
                ff_exp,
                d,
                &x,
                &x_q8_1_hat,
            )?;
            let rel = Self::rel_diff(&cpu_y, &gpu_y);
            let rel_g_f64 = Self::rel_diff(&cpu_g_f64, &gpu_y);
            let rel_g_q8_1 = Self::rel_diff(&cpu_g_q8_1, &gpu_y);
            eprintln!("[dp4a-check] {expected_ty:?} vs Q8_K rel_l2={rel:.5} vs f64 rel_l2={rel_g_f64:.5} vs cpu_q8_1 rel_l2={rel_g_q8_1:.6}");
            assert!(rel < 0.015, "{expected_ty:?} dp4a vs Q8_K rel_l2={rel}");
            assert!(rel_g_f64 < 0.015, "{expected_ty:?} dp4a vs f64 rel_l2={rel_g_f64}");
            assert!(rel_g_q8_1 < 1e-4, "{expected_ty:?} dp4a vs cpu_q8_1 rel_l2={rel_g_q8_1}");

            self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), dev_x.as_device_ptr(), false, false, dev_iq_f16_out.as_device_ptr(), 1, ff_exp, d, false)?;
            let mut f16_y = vec![0.0f32; ff_exp];
            dev_iq_f16_out.download_at_async(0, &mut f16_y, &self.stream)?;
            self.stream.synchronize()?;
            let rel_f16 = Self::rel_diff(&cpu_y, &f16_y);
            let rel_f16_f64 = Self::rel_diff(&cpu_g_f64, &f16_y);
            eprintln!("[dp4a-check] {expected_ty:?} dequant_f16+cublas vs Q8_K rel_l2={rel_f16:.5} vs f64 rel_l2={rel_f16_f64:.5}");
            assert!(rel_f16 < 0.015, "{expected_ty:?} dequant_f16 vs Q8_K rel_l2={rel_f16}");
            assert!(rel_f16_f64 < 0.005, "{expected_ty:?} dequant_f16 vs f64 rel_l2={rel_f16_f64}");

            let ref_up = self.ctx.alloc_bytes(ff_exp * 4)?;
            let ref_down = self.ctx.alloc_bytes(d * 4)?;
            let f_down = self.ctx.alloc_bytes(d * 4)?;
            ref_down.memset_zero_async(0, d * 4, &self.stream)?;
            f_down.memset_zero_async(0, d * 4, &self.stream)?;

            let clamp = self.cfg.swiglu_clamp_exp[il];
            self.matmul_iq_vram(lr.up_ty, dev_u.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), true, false, ref_up.as_device_ptr(), 1, ff_exp, d, false)?;
            {
                let mut gp = dev_iq_out.as_device_ptr();
                let mut up = ref_up.as_device_ptr();
                let mut ni = ff_exp as i32;
                let mut cl = clamp;
                // SAFETY: dev_iq_out and ref_up each hold >= ff_exp f32 elements.
                unsafe {
                    self.kernels.swiglu_clamp.launch(
                        (div_ceil(ff_exp, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut gp as *mut _ as *mut c_void,
                            &mut up as *mut _ as *mut c_void,
                            &mut gp as *mut _ as *mut c_void,
                            &mut ni as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.quantize_q8_1(dev_iq_out.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, ff_exp)?;
            self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), self.x_q8_1.as_device_ptr(), true, false, ref_down.as_device_ptr(), 1, d, ff_exp, false)?;

            let g_ptrs = [dev_g.as_device_ptr(); 6];
            let u_ptrs = [dev_u.as_device_ptr(); 6];
            let d_ptrs = [dev_d.as_device_ptr(); 6];
            let wts = [1.0f32; 6];
            self.launch_moe6_gate_up_swiglu(lr.gate_ty, &g_ptrs, &u_ptrs, 1, ff_exp, d, clamp)?;
            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
            self.launch_moe6_down_add(lr.down_ty, &d_ptrs, &wts, 1, d, ff_exp, f_down.as_device_ptr())?;

            let mut ref_h = vec![0.0f32; d];
            let mut fu_h = vec![0.0f32; d];
            ref_down.download_at_async(0, &mut ref_h, &self.stream)?;
            f_down.download_at_async(0, &mut fu_h, &self.stream)?;
            self.stream.synchronize()?;
            let rel_fused = Self::rel_diff(&ref_h, &fu_h);
            eprintln!("[moe6-check] {expected_ty:?} fused(h=1) vs single rel_l2={rel_fused:.6}");
            assert!(rel_fused < 1e-4, "{expected_ty:?} moe6(h=1) mismatch rel_l2={rel_fused}");

            let mut down_f16_h = Vec::new();
            let mut down_mid_cpu = Vec::new();
            if lr.down_ty != lr.gate_ty {
                down_mid_cpu.resize(ff_exp, 0.0f32);
                let mut mid_q8_1_raw = vec![0u8; (ff_exp / 32) * BLOCK_Q8_1_BYTES];
                dev_iq_out.download_at_async(0, &mut down_mid_cpu, &self.stream)?;
                self.x_q8_1.download_at_async(0, &mut mid_q8_1_raw, &self.stream)?;
                self.stream.synchronize()?;
                let mid_q8_1_hat = Self::verify_and_dequant_q8_1_blocks(&down_mid_cpu, &mid_q8_1_raw)?;
                let (cpu_d_f64, cpu_d_q8_1) = Self::ref_iq_matvec_f64_and_q8_1(
                    lr.down_ty,
                    mat_d,
                    d,
                    ff_exp,
                    &down_mid_cpu,
                    &mid_q8_1_hat,
                )?;
                let rel_d_f64 = Self::rel_diff(&cpu_d_f64, &ref_h);
                let rel_d_q8_1 = Self::rel_diff(&cpu_d_q8_1, &ref_h);
                eprintln!(
                    "[dp4a-check] down {:?} vs f64 rel_l2={rel_d_f64:.5} vs cpu_q8_1 rel_l2={rel_d_q8_1:.6}",
                    lr.down_ty
                );
                assert!(rel_d_f64 < 0.015, "down {:?} dp4a vs f64 rel_l2={rel_d_f64}", lr.down_ty);
                assert!(rel_d_q8_1 < 1e-4, "down {:?} dp4a vs cpu_q8_1 rel_l2={rel_d_q8_1}", lr.down_ty);

                self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), dev_iq_out.as_device_ptr(), false, false, f_down.as_device_ptr(), 1, d, ff_exp, false)?;
                down_f16_h.resize(d, 0.0f32);
                f_down.download_at_async(0, &mut down_f16_h, &self.stream)?;
                self.stream.synchronize()?;
                let rel_df16 = Self::rel_diff(&cpu_d_f64, &down_f16_h);
                eprintln!("[dp4a-check] down {:?} dequant_f16+cublas vs f64 rel_l2={rel_df16:.5}", lr.down_ty);
                assert!(rel_df16 < 0.005, "down {:?} dequant_f16 vs f64 rel_l2={rel_df16}", lr.down_ty);
            }

            f_down.memset_zero_async(0, d * 4, &self.stream)?;
            let wts6 = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
            self.launch_moe6_gate_up_swiglu(lr.gate_ty, &g_ptrs, &u_ptrs, 6, ff_exp, d, clamp)?;
            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 6, ff_exp)?;
            self.launch_moe6_down_add(lr.down_ty, &d_ptrs, &wts6, 6, d, ff_exp, f_down.as_device_ptr())?;
            let mut fu6_h = vec![0.0f32; d];
            f_down.download_at_async(0, &mut fu6_h, &self.stream)?;
            self.stream.synchronize()?;
            let ref6_h: Vec<f32> = ref_h.iter().map(|&v| v * 2.1).collect();
            let rel_fused6 = Self::rel_diff(&ref6_h, &fu6_h);
            eprintln!("[moe6-check] {expected_ty:?} fused(h=6) vs 2.1*single rel_l2={rel_fused6:.6}");
            assert!(rel_fused6 < 1e-4, "{expected_ty:?} moe6(h=6) mismatch rel_l2={rel_fused6}");

            f_down.memset_zero_async(0, d * 4, &self.stream)?;
            self.launch_moe6_gate_up_swiglu_q8(lr.gate_ty, &g_ptrs, &u_ptrs, 6, ff_exp, d, clamp, false)?;
            self.launch_moe6_down_add_opt(lr.down_ty, &d_ptrs, &wts6, 6, d, ff_exp, f_down.as_device_ptr(), false)?;
            let mut fup_h = vec![0.0f32; d];
            f_down.download_at_async(0, &mut fup_h, &self.stream)?;
            self.stream.synchronize()?;
            let rel_p = Self::rel_diff(&ref6_h, &fup_h);
            eprintln!("[moe6-p4-check] {expected_ty:?} persistent_q8+down_p4(h=6) rel_l2={rel_p:.6}");
            assert!(rel_p < 1e-4, "{expected_ty:?} moe6_p4(h=6) mismatch rel_l2={rel_p}");

            {
                let mut x4 = Vec::with_capacity(4 * d);
                for t in 0..4 {
                    let s = 1.0f32 + 0.15 * (t as f32);
                    for &v in &x {
                        x4.push(v * s);
                    }
                }
                let dev_x4 = self.ctx.alloc_bytes(4 * d * 4)?;
                let dev_y4 = self.ctx.alloc_bytes(4 * d * 4)?;
                dev_x4.upload_async(&x4, &self.stream)?;
                dev_y4.memset_zero_async(0, 4 * d * 4, &self.stream)?;
                self.quantize_q8_1(dev_x4.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 4, d)?;

                let descs = [
                    MoeGroupDesc {
                        gate_ptr: dev_g.as_device_ptr(),
                        up_ptr: dev_u.as_device_ptr(),
                        down_ptr: dev_d.as_device_ptr(),
                        m_cnt: 4,
                        mid_base: 0,
                        tok_ids: [0, 1, 2, 3],
                        weights: [0.4, 0.5, 0.6, 0.7],
                    },
                    MoeGroupDesc {
                        gate_ptr: dev_g.as_device_ptr(),
                        up_ptr: dev_u.as_device_ptr(),
                        down_ptr: dev_d.as_device_ptr(),
                        m_cnt: 2,
                        mid_base: 4,
                        tok_ids: [0, 2, 0, 0],
                        weights: [0.3, 0.2, 0.0, 0.0],
                    },
                ];
                let d_bytes = core::mem::size_of::<MoeGroupDesc>() * descs.len();
                // SAFETY: descs is a repr(C) stack array live past the stream.synchronize() below and fits in dev_moe_descs.
                unsafe {
                    self.dev_moe_descs.upload_at_async_raw(0, descs.as_ptr() as *const u8, d_bytes, &self.stream)?;
                }
                self.launch_moe_grouped_full(
                    lr.gate_ty,
                    lr.down_ty,
                    self.dev_moe_descs.as_device_ptr(),
                    descs.len(),
                    ff_exp,
                    d,
                    clamp,
                    dev_y4.as_device_ptr(),
                    false,
                )?;
                let mut grp_y0 = vec![0.0f32; d];
                dev_y4.download_at_async(0, &mut grp_y0, &self.stream)?;
                self.stream.synchronize()?;
                let ref_g0: Vec<f32> = ref_h.iter().map(|&v| v * 0.7).collect();
                let rel_gm = Self::rel_diff(&ref_g0, &grp_y0);
                eprintln!("[moe-grp-check] {expected_ty:?} grouped(M=4, 2 descs) tok0 rel_l2={rel_gm:.6}");
                assert!(rel_gm < 1e-4, "{expected_ty:?} grouped MoE mismatch rel_l2={rel_gm}");

                Dsv41Runtime::launch_repack_iq_soa(&self.kernels, lr.gate_ty, dev_g.as_device_ptr(), ff_exp, d, self.d_soa_repack_scratch.as_ref(), &self.stream)?;
                Dsv41Runtime::launch_repack_iq_soa(&self.kernels, lr.up_ty, dev_u.as_device_ptr(), ff_exp, d, self.d_soa_repack_scratch.as_ref(), &self.stream)?;
                Dsv41Runtime::launch_repack_iq_soa(&self.kernels, lr.down_ty, dev_d.as_device_ptr(), d, ff_exp, self.d_soa_repack_scratch.as_ref(), &self.stream)?;

                dev_y4.memset_zero_async(0, 4 * d * 4, &self.stream)?;
                self.launch_moe_grouped_full(
                    lr.gate_ty,
                    lr.down_ty,
                    self.dev_moe_descs.as_device_ptr(),
                    descs.len(),
                    ff_exp,
                    d,
                    clamp,
                    dev_y4.as_device_ptr(),
                    true,
                )?;
                let mut soa_grp_y0 = vec![0.0f32; d];
                dev_y4.download_at_async(0, &mut soa_grp_y0, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_grp = Self::rel_diff(&grp_y0, &soa_grp_y0);
                eprintln!("[soa16-check] {expected_ty:?} grouped(M=4) vs raw rel_l2={rel_soa_grp:.7}");
                assert!(rel_soa_grp < 1e-4, "{expected_ty:?} SoA16 grouped mismatch rel_l2={rel_soa_grp}");

                self.quantize_q8_1(dev_x.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 1, d)?;

                self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), true, false, dev_iq_out.as_device_ptr(), 1, ff_exp, d, true)?;
                let mut soa_y = vec![0.0f32; ff_exp];
                dev_iq_out.download_at_async(0, &mut soa_y, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_g = Self::rel_diff(&gpu_y, &soa_y);
                eprintln!("[soa16-check] {expected_ty:?} gemv_q8_1 vs raw rel_l2={rel_soa_g:.7}");
                assert!(rel_soa_g < 1e-5, "{expected_ty:?} SoA16 gemv mismatch rel_l2={rel_soa_g}");

                self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), dev_x.as_device_ptr(), false, false, dev_iq_f16_out.as_device_ptr(), 1, ff_exp, d, true)?;
                let mut soa_f16_y = vec![0.0f32; ff_exp];
                dev_iq_f16_out.download_at_async(0, &mut soa_f16_y, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_f16 = Self::rel_diff(&f16_y, &soa_f16_y);
                eprintln!("[soa16-check] {expected_ty:?} dequant_f16+cublas vs raw rel_l2={rel_soa_f16:.7}");
                assert!(rel_soa_f16 < 1e-5, "{expected_ty:?} SoA16 dequant_f16 mismatch rel_l2={rel_soa_f16}");

                f_down.memset_zero_async(0, d * 4, &self.stream)?;
                self.launch_moe6_gate_up_swiglu_q8(lr.gate_ty, &g_ptrs, &u_ptrs, 1, ff_exp, d, clamp, true)?;
                self.launch_moe6_down_add_opt(lr.down_ty, &d_ptrs, &wts, 1, d, ff_exp, f_down.as_device_ptr(), true)?;
                let mut soa_m1 = vec![0.0f32; d];
                f_down.download_at_async(0, &mut soa_m1, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_h1 = Self::rel_diff(&ref_h, &soa_m1);
                eprintln!("[soa16-check] {expected_ty:?} moe6(h=1) vs raw rel_l2={rel_soa_h1:.7}");
                assert!(rel_soa_h1 < 1e-4, "{expected_ty:?} SoA16 moe6(h=1) mismatch rel_l2={rel_soa_h1}");

                f_down.memset_zero_async(0, d * 4, &self.stream)?;
                self.launch_moe6_gate_up_swiglu_q8(lr.gate_ty, &g_ptrs, &u_ptrs, 6, ff_exp, d, clamp, true)?;
                self.launch_moe6_down_add_opt(lr.down_ty, &d_ptrs, &wts6, 6, d, ff_exp, f_down.as_device_ptr(), true)?;
                let mut soa_m6 = vec![0.0f32; d];
                f_down.download_at_async(0, &mut soa_m6, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_h6 = Self::rel_diff(&ref6_h, &soa_m6);
                eprintln!("[soa16-check] {expected_ty:?} moe6(h=6) vs raw rel_l2={rel_soa_h6:.7}");
                assert!(rel_soa_h6 < 1e-4, "{expected_ty:?} SoA16 moe6(h=6) mismatch rel_l2={rel_soa_h6}");

                if lr.down_ty != lr.gate_ty {
                    self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), self.x_q8_1.as_device_ptr(), true, false, f_down.as_device_ptr(), 1, d, ff_exp, true)?;
                    let mut soa_dg = vec![0.0f32; d];
                    f_down.download_at_async(0, &mut soa_dg, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_soa_dg = Self::rel_diff(&ref_h, &soa_dg);
                    eprintln!("[soa16-check] down {:?} gemv_q8_1 vs raw rel_l2={rel_soa_dg:.7}", lr.down_ty);
                    assert!(rel_soa_dg < 1e-5, "down {:?} SoA16 gemv mismatch rel_l2={rel_soa_dg}", lr.down_ty);

                    dev_iq_out.upload_async(&down_mid_cpu, &self.stream)?;
                    self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), dev_iq_out.as_device_ptr(), false, false, f_down.as_device_ptr(), 1, d, ff_exp, true)?;
                    let mut soa_df16 = vec![0.0f32; d];
                    f_down.download_at_async(0, &mut soa_df16, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_soa_df16 = Self::rel_diff(&down_f16_h, &soa_df16);
                    eprintln!("[soa16-check] down {:?} dequant_f16+cublas vs raw rel_l2={rel_soa_df16:.7}", lr.down_ty);
                    assert!(rel_soa_df16 < 1e-5, "down {:?} SoA16 dequant_f16 mismatch rel_l2={rel_soa_df16}", lr.down_ty);
                }
            }
        }

        {
            let l0 = &self.layers[0];
            let hc = self.cfg.hc_mult;
            let hc_dim = hc * d;

            let xhc4: Vec<f32> = (0..4 * hc_dim).map(|i| (((i * 19 + 5) as f32) * 0.013).sin() * 0.8).collect();
            let dev_xhc4 = self.ctx.alloc_bytes(4 * hc_dim * 4)?;
            dev_xhc4.upload_async(&xhc4, &self.stream)?;
            let pre_r = self.ctx.alloc_bytes(4 * hc * 4)?;
            let post_r = self.ctx.alloc_bytes(4 * hc * 4)?;
            let comb_r = self.ctx.alloc_bytes(4 * hc * hc * 4)?;
            let pre_f = self.ctx.alloc_bytes(4 * hc * 4)?;
            let post_f = self.ctx.alloc_bytes(4 * hc * 4)?;
            let comb_f = self.ctx.alloc_bytes(4 * hc * hc * 4)?;

            self.rms_norm(dev_xhc4.as_device_ptr(), 0, self.hc_flat.as_device_ptr(), 4, hc_dim)?;
            self.matmul(l0.hc_attn_fn, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), 4, false)?;
            {
                let mut mixes = self.hc_mixes.as_device_ptr();
                let mut scale = self.weight_bufs[l0.hc_attn_scale.buf_idx].as_device_ptr();
                let mut base = self.weight_bufs[l0.hc_attn_base.buf_idx].as_device_ptr();
                let mut pre = pre_r.as_device_ptr();
                let mut post = post_r.as_device_ptr();
                let mut comb = comb_r.as_device_ptr();
                let mut nt_i = 4i32;
                let mut iters = self.cfg.hc_sinkhorn_iters as i32;
                let mut eps = self.cfg.hc_eps;
                // SAFETY: mixes, scale, base, and output device buffers match k_hc_mix_sinkhorn ABI.
                unsafe {
                    self.kernels.hc_mix_sinkhorn.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                        &mut mixes as *mut _ as *mut c_void, &mut scale as *mut _ as *mut c_void, &mut base as *mut _ as *mut c_void,
                        &mut pre as *mut _ as *mut c_void, &mut post as *mut _ as *mut c_void, &mut comb as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void, &mut iters as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.launch_f32_gemv_splitk_hc_mix(
                l0.hc_attn_fn, dev_xhc4.as_device_ptr(), l0.hc_attn_scale, l0.hc_attn_base,
                pre_f.as_device_ptr(), post_f.as_device_ptr(), comb_f.as_device_ptr(), 1, 8,
            )?;
            let mut hr_c1 = vec![0.0f32; hc * hc];
            let mut hf_c1 = vec![0.0f32; hc * hc];
            comb_r.download_at_async(0, &mut hr_c1, &self.stream)?;
            comb_f.download_at_async(0, &mut hf_c1, &self.stream)?;
            self.stream.synchronize()?;
            let rel_hc1 = Self::rel_diff(&hr_c1, &hf_c1);
            eprintln!("[trunk-check] hc_mix_m1 fused vs separate rel_l2={rel_hc1:.7}");
            assert!(rel_hc1 < 1e-4, "hc_mix_m1 mismatch rel_l2={rel_hc1}");

            self.launch_f32_gemv_splitk_hc_mix(
                l0.hc_attn_fn, dev_xhc4.as_device_ptr(), l0.hc_attn_scale, l0.hc_attn_base,
                pre_f.as_device_ptr(), post_f.as_device_ptr(), comb_f.as_device_ptr(), 4, 8,
            )?;
            let mut hr_c4 = vec![0.0f32; 4 * hc * hc];
            let mut hf_c4 = vec![0.0f32; 4 * hc * hc];
            comb_r.download_at_async(0, &mut hr_c4, &self.stream)?;
            comb_f.download_at_async(0, &mut hf_c4, &self.stream)?;
            self.stream.synchronize()?;
            let rel_hc4 = Self::rel_diff(&hr_c4, &hf_c4);
            eprintln!("[trunk-check] hc_mix_mt(M=4) fused vs separate rel_l2={rel_hc4:.7}");
            assert!(rel_hc4 < 1e-4, "hc_mix_mt(M=4) mismatch rel_l2={rel_hc4}");

            let y_pre_r = self.ctx.alloc_bytes(4 * d * 4)?;
            let y_pre_f = self.ctx.alloc_bytes(4 * d * 4)?;
            self.hc_pre(dev_xhc4.as_device_ptr(), pre_r.as_device_ptr(), y_pre_r.as_device_ptr(), 4)?;
            self.rms_norm(y_pre_r.as_device_ptr(), self.weight_bufs[l0.attn_norm.buf_idx].as_device_ptr(), y_pre_r.as_device_ptr(), 4, d)?;
            self.quantize_q8_1(y_pre_r.as_device_ptr(), self.x_q8_1.as_device_ptr(), 4, d)?;
            self.launch_hc_pre_rms_norm_q8_1(
                dev_xhc4.as_device_ptr(), pre_r.as_device_ptr(),
                self.weight_bufs[l0.attn_norm.buf_idx].as_device_ptr(),
                y_pre_f.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 4, d, false,
            )?;
            let mut hpr_r = vec![0.0f32; 4 * d];
            let mut hpr_f = vec![0.0f32; 4 * d];
            y_pre_r.download_at_async(0, &mut hpr_r, &self.stream)?;
            y_pre_f.download_at_async(0, &mut hpr_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_hpr = Self::rel_diff(&hpr_r, &hpr_f);
            eprintln!("[trunk-check] hc_pre_rms_norm_q8_1(M=4) f32 rel_l2={rel_hpr:.7}");
            assert!(rel_hpr < 1e-5, "hc_pre_rms_norm_q8_1 mismatch rel_l2={rel_hpr}");

            let dev_ml_r = self.ctx.alloc_bytes(4 * self.cfg.n_expert * 4)?;
            let dev_ml_f = self.ctx.alloc_bytes(4 * self.cfg.n_expert * 4)?;
            {
                let mut wp = self.weight_bufs[l0.ffn_gate_inp.buf_idx].as_device_ptr();
                let mut xp = y_pre_r.as_device_ptr();
                let mut yr = dev_ml_r.as_device_ptr();
                let mut yf = dev_ml_f.as_device_ptr();
                let mut m4 = 4i32;
                let mut ne_i = self.cfg.n_expert as i32;
                let mut d_i = d as i32;
                // SAFETY: BF16 router weight and I/O device buffers satisfy gemv_bf16 kernel ABIs.
                unsafe {
                    self.kernels.gemv_bf16_f32.launch((div_ceil(self.cfg.n_expert, 4), 4, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut wp as *mut _ as *mut c_void, &mut xp as *mut _ as *mut c_void, &mut yr as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void,
                    ])?;
                    self.kernels.gemv_bf16_f32_vec.launch((div_ceil(self.cfg.n_expert, 2), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wp as *mut _ as *mut c_void, &mut xp as *mut _ as *mut c_void, &mut yf as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void,
                    ])?;
                }
            }
            let mut hbf_r = vec![0.0f32; 4 * self.cfg.n_expert];
            let mut hbf_f = vec![0.0f32; 4 * self.cfg.n_expert];
            dev_ml_r.download_at_async(0, &mut hbf_r, &self.stream)?;
            dev_ml_f.download_at_async(0, &mut hbf_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_bf = Self::rel_diff(&hbf_r, &hbf_f);
            eprintln!("[trunk-check] gemv_bf16_vec(M=4) rel_l2={rel_bf:.7}");
            assert!(rel_bf < 1e-5, "gemv_bf16_vec mismatch rel_l2={rel_bf}");

            let ids_r = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            let wts_r = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            let ids_f = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            let wts_f = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            {
                let mut lp = dev_ml_r.as_device_ptr();
                let mut bp = self.weight_bufs[l0.exp_probs_b.buf_idx].as_device_ptr();
                let mut ir = ids_r.as_device_ptr();
                let mut wr = wts_r.as_device_ptr();
                let mut ifp = ids_f.as_device_ptr();
                let mut wfp = wts_f.as_device_ptr();
                let mut m4 = 4i32;
                let mut ne_i = self.cfg.n_expert as i32;
                let mut tk_i = self.cfg.n_expert_used as i32;
                let mut ws = self.cfg.expert_weights_scale;
                // SAFETY: router logits, bias, and topk output buffers match moe_route kernel ABIs.
                unsafe {
                    self.kernels.moe_route.launch((4, 1, 1), (32, 1, 1), 0, &self.stream, &mut [
                        &mut lp as *mut _ as *mut c_void, &mut bp as *mut _ as *mut c_void,
                        &mut ir as *mut _ as *mut c_void, &mut wr as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                    ])?;
                    self.kernels.moe_route_fast.launch((4, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut lp as *mut _ as *mut c_void, &mut bp as *mut _ as *mut c_void,
                        &mut ifp as *mut _ as *mut c_void, &mut wfp as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                    ])?;
                }
            }
            let mut hir = vec![0u32; 4 * self.cfg.n_expert_used];
            let mut hif = vec![0u32; 4 * self.cfg.n_expert_used];
            let mut hwr = vec![0.0f32; 4 * self.cfg.n_expert_used];
            let mut hwf = vec![0.0f32; 4 * self.cfg.n_expert_used];
            ids_r.download_at_async(0, &mut hir, &self.stream)?;
            ids_f.download_at_async(0, &mut hif, &self.stream)?;
            wts_r.download_at_async(0, &mut hwr, &self.stream)?;
            wts_f.download_at_async(0, &mut hwf, &self.stream)?;
            self.stream.synchronize()?;
            assert_eq!(hir, hif, "moe_route_fast topk ids mismatch");
            let rel_rt = Self::rel_diff(&hwr, &hwf);
            eprintln!("[trunk-check] moe_route_fast(M=4) exact ids, wt rel_l2={rel_rt:.7}");
            assert!(rel_rt < 1e-6, "moe_route_fast weights mismatch rel_l2={rel_rt}");

            let ids_w = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            let wts_w = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            {
                let mut lp = dev_ml_r.as_device_ptr();
                let mut bp = self.weight_bufs[l0.exp_probs_b.buf_idx].as_device_ptr();
                let mut iwp = ids_w.as_device_ptr();
                let mut wwp = wts_w.as_device_ptr();
                let mut m4 = 4i32;
                let mut ne_i = self.cfg.n_expert as i32;
                let mut tk_i = self.cfg.n_expert_used as i32;
                let mut ws = self.cfg.expert_weights_scale;
                // SAFETY: router logits, bias, and warp output buffers match k_moe_route_warp ABI.
                unsafe {
                    self.kernels.moe_route_warp.launch((1, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut lp as *mut _ as *mut c_void, &mut bp as *mut _ as *mut c_void,
                        &mut iwp as *mut _ as *mut c_void, &mut wwp as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                    ])?;
                }
            }
            let mut hiw = vec![0u32; 4 * self.cfg.n_expert_used];
            let mut hww = vec![0.0f32; 4 * self.cfg.n_expert_used];
            ids_w.download_at_async(0, &mut hiw, &self.stream)?;
            wts_w.download_at_async(0, &mut hww, &self.stream)?;
            self.stream.synchronize()?;
            assert_eq!(hir, hiw, "moe_route_warp topk ids mismatch");
            let rel_rw = Self::rel_diff(&hwr, &hww);
            eprintln!("[trunk-check] moe_route_warp(M=4) exact ids, wt rel_l2={rel_rw:.7}");
            assert!(rel_rw < 1e-6, "moe_route_warp weights mismatch rel_l2={rel_rw}");

            let ids_w1 = self.ctx.alloc_bytes(self.cfg.n_expert_used * 4)?;
            let wts_w1 = self.ctx.alloc_bytes(self.cfg.n_expert_used * 4)?;
            {
                let mut lp = dev_ml_r.as_device_ptr();
                let mut bp = self.weight_bufs[l0.exp_probs_b.buf_idx].as_device_ptr();
                let mut iwp = ids_w1.as_device_ptr();
                let mut wwp = wts_w1.as_device_ptr();
                let mut m1 = 1i32;
                let mut ne_i = self.cfg.n_expert as i32;
                let mut tk_i = self.cfg.n_expert_used as i32;
                let mut ws = self.cfg.expert_weights_scale;
                // SAFETY: router logits, bias, and M=1 warp output buffers match k_moe_route_warp ABI.
                unsafe {
                    self.kernels.moe_route_warp.launch((1, 1, 1), (32, 1, 1), 0, &self.stream, &mut [
                        &mut lp as *mut _ as *mut c_void, &mut bp as *mut _ as *mut c_void,
                        &mut iwp as *mut _ as *mut c_void, &mut wwp as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                    ])?;
                }
            }
            let mut hiw1 = vec![0u32; self.cfg.n_expert_used];
            let mut hww1 = vec![0.0f32; self.cfg.n_expert_used];
            ids_w1.download_at_async(0, &mut hiw1, &self.stream)?;
            wts_w1.download_at_async(0, &mut hww1, &self.stream)?;
            self.stream.synchronize()?;
            assert_eq!(&hir[..self.cfg.n_expert_used], hiw1.as_slice(), "moe_route_warp(M=1) topk ids mismatch");
            let rel_rw1 = Self::rel_diff(&hwr[..self.cfg.n_expert_used], &hww1);
            assert!(rel_rw1 < 1e-6, "moe_route_warp(M=1) weights mismatch rel_l2={rel_rw1}");

            let qr_in_h: Vec<f32> = (0..4 * self.cfg.n_lora_q)
                .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.03)
                .collect();
            let kv_in_h: Vec<f32> = (0..4 * DSV41_HEAD_DIM)
                .map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) * 0.04)
                .collect();
            let pos_h = [3i32, 7, 517, 4097];
            let d_qr_ref = self.ctx.alloc_bytes(4 * self.cfg.n_lora_q * 4)?;
            let d_qr_fus = self.ctx.alloc_bytes(4 * self.cfg.n_lora_q * 4)?;
            let d_q8_ref = self.ctx.alloc_bytes(4 * (self.cfg.n_lora_q >> 5) * BLOCK_Q8_1_BYTES)?;
            let d_q8_fus = self.ctx.alloc_bytes(4 * (self.cfg.n_lora_q >> 5) * BLOCK_Q8_1_BYTES)?;
            let d_kv_ref = self.ctx.alloc_bytes(4 * DSV41_HEAD_DIM * 4)?;
            let d_kv_fus = self.ctx.alloc_bytes(4 * DSV41_HEAD_DIM * 4)?;
            let d_ring_ref = self.ctx.alloc_bytes(32 * DSV41_HEAD_DIM * 2)?;
            let d_ring_fus = self.ctx.alloc_bytes(32 * DSV41_HEAD_DIM * 2)?;
            let d_pos_t = self.ctx.alloc_bytes(4 * 4)?;
            d_pos_t.upload_at_async(0, &pos_h, &self.stream)?;
            let zero_ring = vec![0u16; 32 * DSV41_HEAD_DIM];
            let qnw = self.weight_bufs[l0.attn_q_a_norm.buf_idx].as_device_ptr();
            let kvnw = self.weight_bufs[l0.attn_kv_a_norm.buf_idx].as_device_ptr();
            let n_nope0 = DSV41_HEAD_DIM - self.cfg.n_rot;
            for comp_rope_t in [false, true] {
                d_qr_ref.upload_at_async(0, &qr_in_h, &self.stream)?;
                d_qr_fus.upload_at_async(0, &qr_in_h, &self.stream)?;
                d_kv_ref.upload_at_async(0, &kv_in_h, &self.stream)?;
                d_kv_fus.upload_at_async(0, &kv_in_h, &self.stream)?;
                d_ring_ref.upload_at_async(0, &zero_ring, &self.stream)?;
                d_ring_fus.upload_at_async(0, &zero_ring, &self.stream)?;
                self.launch_rms_norm_q8_1(d_qr_ref.as_device_ptr(), qnw, d_qr_ref.as_device_ptr(), d_q8_ref.as_device_ptr(), 4, self.cfg.n_lora_q)?;
                self.rms_norm(d_kv_ref.as_device_ptr(), kvnw, d_kv_ref.as_device_ptr(), 4, DSV41_HEAD_DIM)?;
                self.apply_rope(d_kv_ref.as_device_ptr(), d_pos_t.as_device_ptr(), 4, 1, DSV41_HEAD_DIM, n_nope0, comp_rope_t, 1.0)?;
                {
                    let mut kv_p = d_kv_ref.as_device_ptr();
                    let mut rp = d_ring_ref.as_device_ptr();
                    let mut pp = d_pos_t.as_device_ptr();
                    let mut nt_i = 4i32;
                    let mut hd_i = DSV41_HEAD_DIM as i32;
                    let mut rs_i = 32i32;
                    // SAFETY: reference KV, ring, and pos buffers match k_kv_write_raw_f16 ABI.
                    unsafe {
                        self.kernels.kv_write_raw_f16.launch(
                            (div_ceil(4 * DSV41_HEAD_DIM, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut kv_p as *mut _ as *mut c_void,
                                &mut rp as *mut _ as *mut c_void,
                                &mut pp as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void,
                                &mut rs_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                self.launch_mla_latent_frontend(
                    d_qr_fus.as_device_ptr(),
                    qnw,
                    d_q8_fus.as_device_ptr(),
                    d_kv_fus.as_device_ptr(),
                    kvnw,
                    d_ring_fus.as_device_ptr(),
                    d_pos_t.as_device_ptr(),
                    4,
                    self.cfg.n_lora_q,
                    DSV41_HEAD_DIM,
                    n_nope0,
                    32,
                    comp_rope_t,
                )?;
                let mut h_qr_r = vec![0.0f32; 4 * self.cfg.n_lora_q];
                let mut h_qr_f = vec![0.0f32; 4 * self.cfg.n_lora_q];
                let mut h_kv_r = vec![0.0f32; 4 * DSV41_HEAD_DIM];
                let mut h_kv_f = vec![0.0f32; 4 * DSV41_HEAD_DIM];
                let mut h_q8_r = vec![0u8; 4 * (self.cfg.n_lora_q >> 5) * BLOCK_Q8_1_BYTES];
                let mut h_q8_f = vec![0u8; 4 * (self.cfg.n_lora_q >> 5) * BLOCK_Q8_1_BYTES];
                let mut h_rg_r = vec![0u16; 32 * DSV41_HEAD_DIM];
                let mut h_rg_f = vec![0u16; 32 * DSV41_HEAD_DIM];
                d_qr_ref.download_at_async(0, &mut h_qr_r, &self.stream)?;
                d_qr_fus.download_at_async(0, &mut h_qr_f, &self.stream)?;
                d_kv_ref.download_at_async(0, &mut h_kv_r, &self.stream)?;
                d_kv_fus.download_at_async(0, &mut h_kv_f, &self.stream)?;
                d_q8_ref.download_at_async(0, &mut h_q8_r, &self.stream)?;
                d_q8_fus.download_at_async(0, &mut h_q8_f, &self.stream)?;
                d_ring_ref.download_at_async(0, &mut h_rg_r, &self.stream)?;
                d_ring_fus.download_at_async(0, &mut h_rg_f, &self.stream)?;
                self.stream.synchronize()?;
                let rel_qr = Self::rel_diff(&h_qr_r, &h_qr_f);
                let rel_kv = Self::rel_diff(&h_kv_r, &h_kv_f);
                eprintln!("[trunk-check] mla_latent_frontend(M=4, comp_rope={comp_rope_t}) qr_rel={rel_qr:.7} kv_rel={rel_kv:.7}");
                assert!(rel_qr < 1e-6, "mla_latent_frontend qr mismatch comp_rope={comp_rope_t} rel_l2={rel_qr}");
                assert!(rel_kv < 1e-5, "mla_latent_frontend kv mismatch comp_rope={comp_rope_t} rel_l2={rel_kv}");
                assert_eq!(h_q8_r, h_q8_f, "mla_latent_frontend Q8_1 mismatch comp_rope={comp_rope_t}");
                assert_eq!(h_rg_r, h_rg_f, "mla_latent_frontend raw_ring FP16 mismatch comp_rope={comp_rope_t}");
            }

            if l0.ffn_gate_shexp.ty == GgmlType::Q5_K && l0.ffn_up_shexp.ty == GgmlType::Q5_K {
                let sh_ref = self.ctx.alloc_bytes(4 * d * 4)?;
                let sh_fus = self.ctx.alloc_bytes(4 * d * 4)?;
                let clamp_sh = self.cfg.swiglu_clamp_shexp[0];
                self.matmul_q8_1(l0.ffn_gate_shexp, self.cur_q8_1.as_device_ptr(), y_pre_r.as_device_ptr(), self.shexp_gate.as_device_ptr(), 4)?;
                self.matmul_q8_1(l0.ffn_up_shexp, self.cur_q8_1.as_device_ptr(), y_pre_r.as_device_ptr(), self.shexp_up.as_device_ptr(), 4)?;
                {
                    let mut gp = self.shexp_gate.as_device_ptr();
                    let mut up = self.shexp_up.as_device_ptr();
                    let mut ni = (4 * ff_exp) as i32;
                    let mut cl = clamp_sh;
                    // SAFETY: shexp_gate and shexp_up hold >= 4 * ff_exp f32 elements.
                    unsafe {
                        self.kernels.swiglu_clamp.launch((div_ceil(4 * ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void,
                            &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 4, ff_exp)?;
                self.matmul_q8_1(l0.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), sh_ref.as_device_ptr(), 4)?;
                {
                    let mut wg = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
                    let mut wu = self.weight_bufs[l0.ffn_up_shexp.buf_idx].as_device_ptr();
                    let mut xq = self.cur_q8_1.as_device_ptr();
                    let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
                    let mut m4 = 4i32;
                    let mut ni = ff_exp as i32;
                    let mut ki = d as i32;
                    let mut cl = clamp_sh;
                    // SAFETY: shared expert weights and Q8_1 buffers match k_q5_k_gate_up_swiglu_q8_mt ABI.
                    unsafe {
                        self.kernels.q5_k_gate_up_swiglu_q8_mt.launch((div_ceil(ff_exp, 32), 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                            &mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                            &mut m4 as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
                            &mut ki as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                self.matmul_q8_1(l0.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), sh_fus.as_device_ptr(), 4)?;
                let mut hsr = vec![0.0f32; 4 * d];
                let mut hsf = vec![0.0f32; 4 * d];
                sh_ref.download_at_async(0, &mut hsr, &self.stream)?;
                sh_fus.download_at_async(0, &mut hsf, &self.stream)?;
                self.stream.synchronize()?;
                let rel_sh4 = Self::rel_diff(&hsr, &hsf);
                eprintln!("[trunk-check] q5_k_gate_up_swiglu_q8_mt(M=4)+down rel_l2={rel_sh4:.6}");
                assert!(rel_sh4 < 1e-4, "q5_k_gate_up_swiglu_q8_mt mismatch rel_l2={rel_sh4}");
            }

            {
                let nh = self.cfg.n_head;
                let hd = DSV41_HEAD_DIM;
                let n_nope = hd - self.cfg.n_rot;
                let q_host: Vec<f32> = (0..nh * hd).map(|i| (((i * 11 + 7) as f32) * 0.023).sin() * 0.5).collect();
                let kv_host: Vec<f32> = (0..64 * hd).map(|i| (((i * 7 + 3) as f32) * 0.017).cos() * 0.4).collect();
                let dev_kv_tmp = self.ctx.alloc_bytes(64 * hd * 4)?;
                let dev_pos_tmp = self.ctx.alloc_bytes(64 * 4)?;
                let pos_64: Vec<i32> = (0..64).collect();
                self.q.upload_at_async(0, &q_host, &self.stream)?;
                dev_kv_tmp.upload_async(&kv_host, &self.stream)?;
                dev_pos_tmp.upload_async(&pos_64, &self.stream)?;
                self.dev_pos.upload_at_async(0, &[63i32], &self.stream)?;
                {
                    let mut kvp = dev_kv_tmp.as_device_ptr();
                    let mut rp = self.kv.raw_rings[0].as_device_ptr();
                    let mut pp = dev_pos_tmp.as_device_ptr();
                    let mut nt_i = 64i32;
                    let mut hd_i = hd as i32;
                    let mut rs_i = self.kv.raw_ring_size as i32;
                    // SAFETY: dev_kv_tmp, raw_rings[0], and dev_pos_tmp satisfy k_kv_write_raw_f16 ABI.
                    unsafe {
                        self.kernels.kv_write_raw_f16.launch((div_ceil(64 * hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                let out_ref = self.ctx.alloc_bytes(nh * hd * 4)?;
                {
                    let mut q_p = self.q.as_device_ptr();
                    let mut ring_p = self.kv.raw_rings[0].as_device_ptr();
                    let mut z0 = 0u64;
                    let mut pos_p = self.dev_pos.as_device_ptr();
                    let mut sinks_p = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                    let mut out_p = out_ref.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut nh_i = nh as i32;
                    let mut hd_i = hd as i32;
                    let mut swa_i = self.cfg.sliding_window as i32;
                    let mut rrs_i = self.kv.raw_ring_size as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut ks_i = 0i32;
                    let mut kqs = 1.0f32 / (hd as f32).sqrt();
                    let mut rvs_i = 0i32;
                    // SAFETY: q, raw_rings[0], sinks, and out_ref match k_dsv41_attn_f16 ABI.
                    unsafe {
                        self.kernels.dsv41_attn_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut q_p as *mut _ as *mut c_void, &mut ring_p as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut pos_p as *mut _ as *mut c_void,
                            &mut sinks_p as *mut _ as *mut c_void, &mut out_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                            &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                            &mut rvs_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                self.launch_attn_mqa(0, 0, 0, 0, 1, 63, 0, 0, 0, 0, false)?;
                let mut ha_r = vec![0.0f32; nh * hd];
                let mut ha_m = vec![0.0f32; nh * hd];
                out_ref.download_at_async(0, &mut ha_r, &self.stream)?;
                self.attn_out.download_at_async(0, &mut ha_m, &self.stream)?;
                self.stream.synchronize()?;
                let rel_mqa = Self::rel_diff(&ha_r, &ha_m);
                eprintln!("[attn-check] MQA split-KV F32 vs dsv41_attn_f16 rel_l2={rel_mqa:.7}");
                let mqa_tol = if self.opt_r2_attn > 0 { 2e-3 } else { 1e-4 };
                assert!(rel_mqa < mqa_tol, "MQA F32 mismatch rel_l2={rel_mqa}");

                self.apply_rope(out_ref.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, false, -1.0)?;
                self.quantize_q8_1(out_ref.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, nh * hd)?;
                let ng = self.cfg.o_group_count;
                let out_g = self.cfg.o_lora_rank;
                let oa_ref = self.ctx.alloc_bytes(ng * out_g * 4)?;
                let oa_fus = self.ctx.alloc_bytes(ng * out_g * 4)?;
                self.launch_wo_a_q8_1_m1_selftest(l0.wo_a, self.x_q8_1.as_device_ptr(), oa_ref.as_device_ptr())?;
                self.launch_attn_mqa(0, 0, 0, 0, 1, 63, 0, 0, 0, 0, true)?;
                self.launch_wo_a_q8_1_m1_selftest(l0.wo_a, self.x_q8_1.as_device_ptr(), oa_fus.as_device_ptr())?;
                let mut hoa_r = vec![0.0f32; ng * out_g];
                let mut hoa_f = vec![0.0f32; ng * out_g];
                oa_ref.download_at_async(0, &mut hoa_r, &self.stream)?;
                oa_fus.download_at_async(0, &mut hoa_f, &self.stream)?;
                self.stream.synchronize()?;
                let rel_mqa_q8 = Self::rel_diff(&hoa_r, &hoa_f);
                eprintln!("[attn-check] MQA fused invRoPE+Q8_1 -> wo_a rel_l2={rel_mqa_q8:.6}");
                let mqa_q8_tol = if self.opt_r2_attn > 0 { 5e-3 } else { 1e-3 };
                assert!(rel_mqa_q8 < mqa_q8_tol, "MQA fused invRoPE+Q8_1 mismatch rel_l2={rel_mqa_q8}");
                self.kv.raw_rings[0].memset_zero_async(0, self.kv.raw_rings[0].bytes(), &self.stream)?;
            }
        }

        if self.layers[0].ffn_gate_shexp.ty == GgmlType::Q5_K
            && self.layers[0].ffn_up_shexp.ty == GgmlType::Q5_K
        {
            let l0 = &self.layers[0];
            let ref_g = self.ctx.alloc_bytes(ff_exp * 4)?;
            let ref_u = self.ctx.alloc_bytes(ff_exp * 4)?;
            let fus_o = self.ctx.alloc_bytes(ff_exp * 4)?;
            let clamp = self.cfg.swiglu_clamp_shexp[0];
            self.matmul_q8_1(l0.ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), ref_g.as_device_ptr(), 1)?;
            self.matmul_q8_1(l0.ffn_up_shexp, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), ref_u.as_device_ptr(), 1)?;
            let mut gp = ref_g.as_device_ptr();
            let mut up = ref_u.as_device_ptr();
            let mut ni = ff_exp as i32;
            let mut cl = clamp;
            // SAFETY: ref_g and ref_u each hold ff_exp f32 elements.
            unsafe {
                self.kernels.swiglu_clamp.launch(
                    (div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream,
                    &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void],
                )?;
            }
            let mut wg = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[l0.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut fo = fus_o.as_device_ptr();
            let mut ki = d as i32;
            // SAFETY: shexp weights, gpu_moe_q8_x, and fus_o match k_q5_k_gate_up_swiglu_m1 ABI.
            unsafe {
                self.kernels.q5_k_gate_up_swiglu_m1.launch(
                    (div_ceil(ff_exp, 2), 1, 1), (128, 1, 1), 0, &self.stream,
                    &mut [&mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut fo as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void],
                )?;
            }
            let mut hr = vec![0.0f32; ff_exp];
            let mut hf = vec![0.0f32; ff_exp];
            ref_g.download_at_async(0, &mut hr, &self.stream)?;
            fus_o.download_at_async(0, &mut hf, &self.stream)?;
            self.stream.synchronize()?;
            let rel_sh = Self::rel_diff(&hr, &hf);
            eprintln!("[shexp-fused-check] Q5_K gate_up_swiglu vs separate rel_l2={rel_sh:.7}");
            assert!(rel_sh < 1e-5, "shexp fused Q5_K mismatch rel_l2={rel_sh}");
        }

        {
            let l0 = &self.layers[0];
            let nq = self.cfg.n_lora_q;
            let nh = self.cfg.n_head;
            let hd = DSV41_HEAD_DIM;
            let n_nope = hd - self.cfg.n_rot;

            let qr_in: Vec<f32> = (0..4 * nq).map(|i| (((i * 13 + 7) as f32) * 0.037).sin() * 1.3).collect();
            let dev_qr_r = self.ctx.alloc_bytes(4 * nq * 4)?;
            let dev_qr_f = self.ctx.alloc_bytes(4 * nq * 4)?;
            let q8_bytes = 4 * (nq >> 5) * 40;
            let dev_q8_r = self.ctx.alloc_bytes(q8_bytes)?;
            let dev_q8_f = self.ctx.alloc_bytes(q8_bytes)?;
            dev_qr_r.upload_async(&qr_in, &self.stream)?;
            dev_qr_f.upload_async(&qr_in, &self.stream)?;
            let w_qn = self.weight_bufs[l0.attn_q_a_norm.buf_idx].as_device_ptr();
            self.rms_norm(dev_qr_r.as_device_ptr(), w_qn, dev_qr_r.as_device_ptr(), 4, nq)?;
            self.quantize_q8_1(dev_qr_r.as_device_ptr(), dev_q8_r.as_device_ptr(), 4, nq)?;
            self.launch_rms_norm_q8_1(dev_qr_f.as_device_ptr(), w_qn, dev_qr_f.as_device_ptr(), dev_q8_f.as_device_ptr(), 4, nq)?;
            let mut hqr_r = vec![0.0f32; 4 * nq];
            let mut hqr_f = vec![0.0f32; 4 * nq];
            dev_qr_r.download_at_async(0, &mut hqr_r, &self.stream)?;
            dev_qr_f.download_at_async(0, &mut hqr_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_rnq = Self::rel_diff(&hqr_r, &hqr_f);
            eprintln!("[trunk-check] rms_norm_q8_1(M=4) f32 rel_l2={rel_rnq:.7}");
            assert!(rel_rnq < 1e-5, "rms_norm_q8_1 mismatch rel_l2={rel_rnq}");

            let q_in: Vec<f32> = (0..nh * hd).map(|i| (((i * 23 + 11) as f32) * 0.019).sin() * 0.7).collect();
            let kv_in: Vec<f32> = (0..hd).map(|i| (((i * 31 + 5) as f32) * 0.021).cos() * 0.6).collect();
            let dev_q_r = self.ctx.alloc_bytes(nh * hd * 4)?;
            let dev_q_f = self.ctx.alloc_bytes(nh * hd * 4)?;
            let dev_kv_r = self.ctx.alloc_bytes(hd * 4)?;
            let dev_kv_f = self.ctx.alloc_bytes(hd * 4)?;
            let ring_r = self.ctx.alloc_bytes(self.kv.raw_ring_size * hd * 2)?;
            let ring_f = self.ctx.alloc_bytes(self.kv.raw_ring_size * hd * 2)?;
            ring_r.memset_zero_async(0, ring_r.bytes(), &self.stream)?;
            ring_f.memset_zero_async(0, ring_f.bytes(), &self.stream)?;
            dev_q_r.upload_async(&q_in, &self.stream)?;
            dev_q_f.upload_async(&q_in, &self.stream)?;
            dev_kv_r.upload_async(&kv_in, &self.stream)?;
            dev_kv_f.upload_async(&kv_in, &self.stream)?;
            self.dev_pos.upload_at_async(0, &[137i32], &self.stream)?;
            self.apply_rope(dev_q_r.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, true, 1.0)?;
            self.apply_rope(dev_kv_r.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, 1, hd, n_nope, true, 1.0)?;
            {
                let mut kvp = dev_kv_r.as_device_ptr();
                let mut rp = ring_r.as_device_ptr();
                let mut pp = self.dev_pos.as_device_ptr();
                let mut nt_i = 1i32;
                let mut hd_i = hd as i32;
                let mut rs_i = self.kv.raw_ring_size as i32;
                // SAFETY: dev_kv_r, ring_r, and dev_pos satisfy k_kv_write_raw_f16 ABI.
                unsafe {
                    self.kernels.kv_write_raw_f16.launch((div_ceil(hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.launch_rope_q_kv_write_raw_f16(
                dev_q_f.as_device_ptr(), dev_kv_f.as_device_ptr(), ring_f.as_device_ptr(),
                self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, true,
            )?;
            let mut hq_r = vec![0.0f32; nh * hd];
            let mut hq_f = vec![0.0f32; nh * hd];
            let mut hr_ring = vec![0u16; hd];
            let mut hf_ring = vec![0u16; hd];
            let slot_off = (137usize % self.kv.raw_ring_size) * hd * 2;
            dev_q_r.download_at_async(0, &mut hq_r, &self.stream)?;
            dev_q_f.download_at_async(0, &mut hq_f, &self.stream)?;
            ring_r.download_at_async(slot_off, &mut hr_ring, &self.stream)?;
            ring_f.download_at_async(slot_off, &mut hf_ring, &self.stream)?;
            self.stream.synchronize()?;
            let rel_rq = Self::rel_diff(&hq_r, &hq_f);
            eprintln!("[trunk-check] rope_q_kv_write_raw_f16 q rel_l2={rel_rq:.7}, ring_exact={}", hr_ring == hf_ring);
            assert!(rel_rq < 1e-6 && hr_ring == hf_ring, "rope_q_kv_write_raw_f16 mismatch");

            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let oa_r = self.ctx.alloc_bytes(ng * out_g * 4)?;
            let oa_f = self.ctx.alloc_bytes(ng * out_g * 4)?;
            self.launch_rope_to_q8_1(dev_q_f.as_device_ptr(), self.dev_pos.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, nh, hd, n_nope, true, -1.0)?;
            self.launch_wo_a_q8_1_m1_selftest(l0.wo_a, self.x_q8_1.as_device_ptr(), oa_f.as_device_ptr())?;
            self.apply_rope(dev_q_r.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, true, -1.0)?;
            self.quantize_q8_1(dev_q_r.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, nh * hd)?;
            self.launch_wo_a_q8_1_m1_selftest(l0.wo_a, self.x_q8_1.as_device_ptr(), oa_r.as_device_ptr())?;
            let mut ho_r = vec![0.0f32; ng * out_g];
            let mut ho_f = vec![0.0f32; ng * out_g];
            oa_r.download_at_async(0, &mut ho_r, &self.stream)?;
            oa_f.download_at_async(0, &mut ho_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_rq8 = Self::rel_diff(&ho_r, &ho_f);
            eprintln!("[trunk-check] rope_dsv41_to_q8_1 -> wo_a rel_l2={rel_rq8:.7}");
            assert!(rel_rq8 < 1e-4, "rope_dsv41_to_q8_1 mismatch rel_l2={rel_rq8}");

            {
                let n_comp_rows = 96usize;
                let k_sel = 48usize;
                let n_ih = self.cfg.indexer_head_count;
                let idx_dim = self.cfg.indexer_key_length;
                let comp_f32: Vec<f32> = (0..n_comp_rows * DSV41_COMP_STRIDE)
                    .map(|i| (((i * 11 + 3) as f32) * 0.017).sin() * 0.5)
                    .collect();
                let dev_cf32 = self.ctx.alloc_bytes(comp_f32.len() * 4)?;
                let dev_cc = self.ctx.alloc_bytes(comp_f32.len() * 2)?;
                dev_cf32.upload_async(&comp_f32, &self.stream)?;
                self.f32_to_f16(dev_cf32.as_device_ptr(), dev_cc.as_device_ptr(), comp_f32.len())?;

                let mut tk_host = vec![-1i32; k_sel];
                for i in 0..40 {
                    tk_host[i] = ((i * 2) % n_comp_rows) as i32;
                }
                let dev_tk = self.ctx.alloc_bytes(k_sel * 4)?;
                let dev_nv = self.ctx.alloc_bytes(4)?;
                dev_tk.upload_async(&tk_host, &self.stream)?;
                dev_nv.upload_async(&[n_comp_rows as i32], &self.stream)?;

                let raw_kv: Vec<f32> = (0..32 * hd).map(|i| (((i * 7 + 5) as f32) * 0.013).cos() * 0.45).collect();
                let dev_rkv = self.ctx.alloc_bytes(raw_kv.len() * 4)?;
                let dev_rp = self.ctx.alloc_bytes(32 * 4)?;
                let p32: Vec<i32> = (0..32).collect();
                dev_rkv.upload_async(&raw_kv, &self.stream)?;
                dev_rp.upload_async(&p32, &self.stream)?;
                self.dev_pos.upload_at_async(0, &[31i32], &self.stream)?;
                self.q.upload_at_async(0, &q_in, &self.stream)?;
                {
                    let mut kvp = dev_rkv.as_device_ptr();
                    let mut rp = self.kv.raw_rings[0].as_device_ptr();
                    let mut pp = dev_rp.as_device_ptr();
                    let mut nt_i = 32i32;
                    let mut hd_i = hd as i32;
                    let mut rs_i = self.kv.raw_ring_size as i32;
                    // SAFETY: dev_rkv, raw_rings[0], and dev_rp match k_kv_write_raw_f16 ABI.
                    unsafe {
                        self.kernels.kv_write_raw_f16.launch((div_ceil(32 * hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                let out_ref = self.ctx.alloc_bytes(nh * hd * 4)?;
                {
                    let mut qp = self.q.as_device_ptr();
                    let mut rp = self.kv.raw_rings[0].as_device_ptr();
                    let mut cc = dev_cc.as_device_ptr();
                    let mut tk = dev_tk.as_device_ptr();
                    let mut nv = dev_nv.as_device_ptr();
                    let mut pp = self.dev_pos.as_device_ptr();
                    let mut sp = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                    let mut op = out_ref.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut nh_i = nh as i32;
                    let mut hd_i = hd as i32;
                    let mut swa_i = self.cfg.sliding_window as i32;
                    let mut rrs_i = self.kv.raw_ring_size as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut ks_i = k_sel as i32;
                    let mut kqs = 1.0f32 / (hd as f32).sqrt();
                    let mut rvs_i = 0i32;
                    // SAFETY: q, raw_rings[0], dev_cc, dev_tk, sinks, and out_ref match k_dsv41_attn_f16 ABI.
                    unsafe {
                        self.kernels.dsv41_attn_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                            &mut cc as *mut _ as *mut c_void, &mut tk as *mut _ as *mut c_void,
                            &mut nv as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                            &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                            &mut rvs_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                self.launch_attn_mqa(
                    0, 0, 0, 0, 1, 31, dev_cc.as_device_ptr(), dev_tk.as_device_ptr(), dev_nv.as_device_ptr(), k_sel, false,
                )?;
                let mut hc_r = vec![0.0f32; nh * hd];
                let mut hc_m = vec![0.0f32; nh * hd];
                out_ref.download_at_async(0, &mut hc_r, &self.stream)?;
                self.attn_out.download_at_async(0, &mut hc_m, &self.stream)?;
                self.stream.synchronize()?;
                let rel_mqa_c = Self::rel_diff(&hc_r, &hc_m);
                eprintln!("[attn-check] MQA split-KV(raw+comp+pad) rel_l2={rel_mqa_c:.7}");
                let mqa_c_tol = if self.opt_r2_attn > 0 { 2e-3 } else { 1e-4 };
                assert!(rel_mqa_c < mqa_c_tol, "MQA comp mismatch rel_l2={rel_mqa_c}");
                self.kv.raw_rings[0].memset_zero_async(0, self.kv.raw_rings[0].bytes(), &self.stream)?;

                let iq_h: Vec<f32> = (0..n_ih * idx_dim).map(|i| (((i * 19 + 1) as f32) * 0.031).sin() * 0.8).collect();
                let iw_h: Vec<f32> = (0..n_ih).map(|i| 0.25 + 0.05 * ((i % 7) as f32)).collect();
                let dev_iq = self.ctx.alloc_bytes(iq_h.len() * 4)?;
                let dev_iw = self.ctx.alloc_bytes(iw_h.len() * 4)?;
                let dev_sr = self.ctx.alloc_bytes(n_comp_rows * 4)?;
                let dev_sf = self.ctx.alloc_bytes(n_comp_rows * 4)?;
                dev_iq.upload_async(&iq_h, &self.stream)?;
                dev_iw.upload_async(&iw_h, &self.stream)?;
                {
                    let mut iqp = dev_iq.as_device_ptr();
                    let mut ccp = dev_cc.as_device_ptr();
                    let mut iwp = dev_iw.as_device_ptr();
                    let mut nvp = dev_nv.as_device_ptr();
                    let mut z0 = 0u64;
                    let mut ncb = 0i32;
                    let mut cbs = 16i32;
                    let mut srp = dev_sr.as_device_ptr();
                    let mut sfp = dev_sf.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut mc_i = n_comp_rows as i32;
                    let mut nih_i = n_ih as i32;
                    let mut id_i = idx_dim as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut hd_i = hd as i32;
                    // SAFETY: indexer query, compressed cache, weights, and score buffers match indexer kernel ABIs.
                    unsafe {
                        self.kernels.lightning_indexer_score.launch((div_ceil(n_comp_rows, 64), 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut srp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut id_i as *mut _ as *mut c_void,
                            &mut cs_i as *mut _ as *mut c_void, &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.lightning_indexer_score_fast.launch((div_ceil(n_comp_rows, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut sfp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                let mut hsr = vec![0.0f32; n_comp_rows];
                let mut hsf = vec![0.0f32; n_comp_rows];
                dev_sr.download_at_async(0, &mut hsr, &self.stream)?;
                dev_sf.download_at_async(0, &mut hsf, &self.stream)?;
                self.stream.synchronize()?;
                let rel_idx = Self::rel_diff(&hsr, &hsf);
                eprintln!("[idx-check] lightning_indexer_score_fast rel_l2={rel_idx:.7}");
                assert!(rel_idx < 1e-5, "lightning_indexer_score_fast mismatch rel_l2={rel_idx}");

                let dev_cb = self.ctx.alloc_bytes(3 * 4)?;
                dev_cb.upload_async(&[0i32, 2, 4], &self.stream)?;
                {
                    let mut n_tot = n_comp_rows as i32;
                    let mut srp = dev_sr.as_device_ptr();
                    let mut sfp = dev_sf.as_device_ptr();
                    // SAFETY: dev_sr and dev_sf each hold n_comp_rows f32 elements.
                    unsafe {
                        self.kernels.fill_neg_inf.launch((div_ceil(n_comp_rows, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut srp as *mut _ as *mut c_void, &mut n_tot as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.fill_neg_inf.launch((div_ceil(n_comp_rows, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut sfp as *mut _ as *mut c_void, &mut n_tot as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut iqp = dev_iq.as_device_ptr();
                    let mut ccp = dev_cc.as_device_ptr();
                    let mut iwp = dev_iw.as_device_ptr();
                    let mut nvp = dev_nv.as_device_ptr();
                    let mut cbp = dev_cb.as_device_ptr();
                    let mut ncb = 3i32;
                    let mut cbs = 16i32;
                    let mut nt_i = 1i32;
                    let mut mc_i = n_comp_rows as i32;
                    let mut nih_i = n_ih as i32;
                    let mut id_i = idx_dim as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut hd_i = hd as i32;
                    // SAFETY: candidate block list, compressed cache, and score buffers match candidate indexer kernel ABIs.
                    unsafe {
                        self.kernels.lightning_indexer_score_cand.launch((div_ceil(48, 64), 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut cbp as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut srp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut id_i as *mut _ as *mut c_void,
                            &mut cs_i as *mut _ as *mut c_void, &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.lightning_indexer_score_cand_fast.launch((div_ceil(48, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut cbp as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut sfp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                dev_sr.download_at_async(0, &mut hsr, &self.stream)?;
                dev_sf.download_at_async(0, &mut hsf, &self.stream)?;
                self.stream.synchronize()?;
                let mut finite_r = Vec::new();
                let mut finite_f = Vec::new();
                for (&a, &b) in hsr.iter().zip(hsf.iter()) {
                    assert_eq!(a.is_finite(), b.is_finite(), "cand indexer mask mismatch");
                    if a.is_finite() {
                        finite_r.push(a);
                        finite_f.push(b);
                    }
                }
                let rel_cand = Self::rel_diff(&finite_r, &finite_f);
                eprintln!("[idx-check] lightning_indexer_score_cand_fast rel_l2={rel_cand:.7}");
                assert!(rel_cand < 1e-5, "lightning_indexer_score_cand_fast mismatch rel_l2={rel_cand}");
            }

            {
                let hc = self.cfg.hc_mult;
                let mut x_cpu: Vec<f32> = (0..hc * d).map(|i| (((i * 11 + 3) as f32) * 0.019).sin() * 0.9).collect();
                let kvp_h: Vec<f32> = (0..(hc + 1) * d).map(|i| (((i * 7 + 13) as f32) * 0.023).cos() * 0.6).collect();
                let eg_h: Vec<f32> = (0..hc * d).map(|i| 0.5 + 0.3 * (((i * 5 + 1) as f32) * 0.017).sin()).collect();
                let dev_xe = self.ctx.alloc_bytes(x_cpu.len() * 4)?;
                let dev_kvp = self.ctx.alloc_bytes(kvp_h.len() * 4)?;
                let dev_eg = self.ctx.alloc_bytes(eg_h.len() * 4)?;
                dev_xe.upload_async(&x_cpu, &self.stream)?;
                dev_kvp.upload_async(&kvp_h, &self.stream)?;
                dev_eg.upload_async(&eg_h, &self.stream)?;
                {
                    let mut xp = dev_xe.as_device_ptr();
                    let mut kp = dev_kvp.as_device_ptr();
                    let mut ep = dev_eg.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut hc_i = hc as i32;
                    let mut d_i = d as i32;
                    let mut eps = self.cfg.rms_eps;
                    // SAFETY: dev_xe, dev_kvp, and dev_eg satisfy k_engram_apply ABI.
                    unsafe {
                        self.kernels.engram_apply.launch((hc as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut xp as *mut _ as *mut c_void, &mut kp as *mut _ as *mut c_void,
                            &mut ep as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                            &mut hc_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                for h in 0..hc {
                    let xh = &mut x_cpu[h * d..(h + 1) * d];
                    let kh = &kvp_h[h * d..(h + 1) * d];
                    let val = &kvp_h[hc * d..(hc + 1) * d];
                    let eg = &eg_h[h * d..(h + 1) * d];
                    let sx: f64 = xh.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let sk: f64 = kh.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let sdot: f64 = (0..d).map(|i| (xh[i] as f64) * (kh[i] as f64) * (eg[i] as f64)).sum();
                    let inv_x = 1.0 / (sx / d as f64 + self.cfg.rms_eps as f64).sqrt();
                    let inv_k = 1.0 / (sk / d as f64 + self.cfg.rms_eps as f64).sqrt();
                    let dot = sdot * inv_x * inv_k / (d as f64).sqrt();
                    let mag = dot.abs().max(1e-6).sqrt();
                    let signed_mag = if dot < 0.0 { -mag } else { mag };
                    let gate = (1.0 / (1.0 + (-signed_mag).exp())) as f32;
                    for i in 0..d {
                        xh[i] += val[i] * gate;
                    }
                }
                let mut x_gpu = vec![0.0f32; hc * d];
                dev_xe.download_at_async(0, &mut x_gpu, &self.stream)?;
                self.stream.synchronize()?;
                let rel_eng = Self::rel_diff(&x_cpu, &x_gpu);
                eprintln!("[engram-check] vectorized float4 k_engram_apply rel_l2={rel_eng:.7}");
                assert!(rel_eng < 1e-5, "engram_apply mismatch rel_l2={rel_eng}");
            }

            {
                let l0 = &self.layers[0];
                let hc = self.cfg.hc_mult;

                if l0.wq_a.is_q8_0_soa && l0.wkv.is_q8_0_soa {
                    let yq_r = self.ctx.alloc_bytes(l0.wq_a.n_out * 4)?;
                    let yk_r = self.ctx.alloc_bytes(l0.wkv.n_out * 4)?;
                    let yq_p = self.ctx.alloc_bytes(l0.wq_a.n_out * 4)?;
                    let yk_p = self.ctx.alloc_bytes(l0.wkv.n_out * 4)?;
                    self.matmul_q8_1(l0.wq_a, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), yq_r.as_device_ptr(), 1)?;
                    self.matmul_q8_1(l0.wkv, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), yk_r.as_device_ptr(), 1)?;
                    let mut w1 = self.weight_bufs[l0.wq_a.buf_idx].as_device_ptr();
                    let mut w2 = self.weight_bufs[l0.wkv.buf_idx].as_device_ptr();
                    let mut xq = self.gpu_moe_q8_x.as_device_ptr();
                    let mut o1 = yq_p.as_device_ptr();
                    let mut o2 = yk_p.as_device_ptr();
                    let mut n1_i = l0.wq_a.n_out as i32;
                    let mut n2_i = l0.wkv.n_out as i32;
                    let mut k_i = d as i32;
                    // SAFETY: SoA Q8_0 weights, gpu_moe_q8_x, and paired output buffers match k_gemv_q8_0_soa_pair_m1 ABI.
                    unsafe {
                        self.kernels.gemv_q8_0_soa_pair_m1.launch(
                            (div_ceil(l0.wq_a.n_out + l0.wkv.n_out, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void, &mut o1 as *mut _ as *mut c_void,
                                &mut o2 as *mut _ as *mut c_void, &mut n1_i as *mut _ as *mut c_void,
                                &mut n2_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    let mut h1r = vec![0.0f32; l0.wq_a.n_out];
                    let mut h1p = vec![0.0f32; l0.wq_a.n_out];
                    let mut h2r = vec![0.0f32; l0.wkv.n_out];
                    let mut h2p = vec![0.0f32; l0.wkv.n_out];
                    yq_r.download_at_async(0, &mut h1r, &self.stream)?;
                    yq_p.download_at_async(0, &mut h1p, &self.stream)?;
                    yk_r.download_at_async(0, &mut h2r, &self.stream)?;
                    yk_p.download_at_async(0, &mut h2p, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel1 = Self::rel_diff(&h1r, &h1p);
                    let rel2 = Self::rel_diff(&h2r, &h2p);
                    eprintln!("[r2-check] Q8_0 SoA pair_m1 rel_l2: wq_a={rel1:.7} wkv={rel2:.7}");
                    assert!(rel1 < 1e-5 && rel2 < 1e-5, "Q8_0 SoA pair_m1 mismatch {rel1}/{rel2}");
                }

                if l0.ffn_gate_shexp.ty == GgmlType::Q5_K
                    && l0.ffn_up_shexp.ty == GgmlType::Q5_K
                    && l0.ffn_down_shexp.ty == GgmlType::Q5_K
                    && l0.wo_a.ty == GgmlType::Q5_K
                    && l0.wo_b.ty == GgmlType::Q5_K
                {
                    let clamp = self.cfg.swiglu_clamp_shexp[0];
                    let ref_g = self.ctx.alloc_bytes(ff_exp * 4)?;
                    let r2_g = self.ctx.alloc_bytes(ff_exp * 4)?;
                    let mut wg = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
                    let mut wu = self.weight_bufs[l0.ffn_up_shexp.buf_idx].as_device_ptr();
                    let mut xq = self.gpu_moe_q8_x.as_device_ptr();
                    let mut og_r = ref_g.as_device_ptr();
                    let mut og_2 = r2_g.as_device_ptr();
                    let mut nf_i = ff_exp as i32;
                    let mut kd_i = d as i32;
                    let mut cl = clamp;
                    // SAFETY: shared expert Q5_K weights and output buffers match gate_up_swiglu kernel ABIs.
                    unsafe {
                        self.kernels.q5_k_gate_up_swiglu_m1.launch((div_ceil(ff_exp, 2), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void,
                            &mut og_r as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.q5_k_gate_up_swiglu_m1_sk5.launch((ff_exp as u32, 1, 1), (160, 1, 1), 0, &self.stream, &mut [
                            &mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void,
                            &mut og_2 as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hr = vec![0.0f32; ff_exp];
                    let mut h2 = vec![0.0f32; ff_exp];
                    ref_g.download_at_async(0, &mut hr, &self.stream)?;
                    r2_g.download_at_async(0, &mut h2, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_sk5 = Self::rel_diff(&hr, &h2);
                    eprintln!("[r2-check] Q5_K shexp_gu sk5 rel_l2={rel_sk5:.7}");
                    assert!(rel_sk5 < 1e-5, "Q5_K sk5 mismatch rel_l2={rel_sk5}");

                    self.quantize_q8_1(ref_g.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                    let dn_r = self.ctx.alloc_bytes(d * 4)?;
                    let dn_2 = self.ctx.alloc_bytes(d * 4)?;
                    let mut wd = self.weight_bufs[l0.ffn_down_shexp.buf_idx].as_device_ptr();
                    let mut mq = self.gpu_moe_q8_mid.as_device_ptr();
                    let mut dr = dn_r.as_device_ptr();
                    let mut d2 = dn_2.as_device_ptr();
                    // SAFETY: shexp down Q5_K weight, Q8_1 input, and output buffers match splitk Q5_K GEMV ABIs.
                    unsafe {
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_halfk.launch((div_ceil(d, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wd as *mut _ as *mut c_void, &mut mq as *mut _ as *mut c_void, &mut dr as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_sk3.launch((div_ceil(d, 4), 1, 1), (192, 1, 1), 0, &self.stream, &mut [
                            &mut wd as *mut _ as *mut c_void, &mut mq as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hdr = vec![0.0f32; d];
                    let mut hd2 = vec![0.0f32; d];
                    dn_r.download_at_async(0, &mut hdr, &self.stream)?;
                    dn_2.download_at_async(0, &mut hd2, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_sk3 = Self::rel_diff(&hdr, &hd2);
                    eprintln!("[r2-check] Q5_K shexp_down sk3 rel_l2={rel_sk3:.7}");
                    assert!(rel_sk3 < 1e-5, "Q5_K sk3 mismatch rel_l2={rel_sk3}");

                    let ng = self.cfg.o_group_count;
                    let out_g = self.cfg.o_lora_rank;
                    let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
                    let xg: Vec<f32> = (0..ng * in_g).map(|i| (((i * 19 + 3) as f32) * 0.017).sin() * 0.8).collect();
                    let dev_xg = self.ctx.alloc_bytes(xg.len() * 4)?;
                    dev_xg.upload_async(&xg, &self.stream)?;
                    self.quantize_q8_1(dev_xg.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, ng * in_g)?;
                    let wb_r = self.ctx.alloc_bytes(d * 4)?;
                    let wb_2 = self.ctx.alloc_bytes(d * 4)?;
                    let mut woa_p = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
                    let mut xq_a = self.x_q8_1.as_device_ptr();
                    let mut oa_p = self.oa.as_device_ptr();
                    let mut yq_a = self.cur_q8_1.as_device_ptr();
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    // SAFETY: wo_a weight, x_q8_1, and oa match k_grouped_gemv_q5_k_q8_1_m1 ABI.
                    unsafe {
                        self.kernels.grouped_gemv_q5_k_q8_1_m1.launch((div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut woa_p as *mut _ as *mut c_void, &mut xq_a as *mut _ as *mut c_void, &mut oa_p as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    self.quantize_q8_1(self.oa.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 1, ng * out_g)?;
                    let mut wob_p = self.weight_bufs[l0.wo_b.buf_idx].as_device_ptr();
                    let mut wbr_p = wb_r.as_device_ptr();
                    let mut wb2_p = wb_2.as_device_ptr();
                    let mut kob_i = l0.wo_b.k_in as i32;
                    // SAFETY: wo_a/wo_b weights and Q8_1/f32 buffers match fused Q5_K GEMV kernel ABIs.
                    unsafe {
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_halfk.launch((div_ceil(d, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wob_p as *mut _ as *mut c_void, &mut yq_a as *mut _ as *mut c_void, &mut wbr_p as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut kob_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.grouped_gemv_q5_k_q8_1_m1_q8out.launch(((ng * (out_g >> 5)) as u32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                            &mut woa_p as *mut _ as *mut c_void, &mut xq_a as *mut _ as *mut c_void, &mut yq_a as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_sk4.launch((div_ceil(d, 2), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wob_p as *mut _ as *mut c_void, &mut yq_a as *mut _ as *mut c_void, &mut wb2_p as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut kob_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hwr = vec![0.0f32; d];
                    let mut hw2 = vec![0.0f32; d];
                    wb_r.download_at_async(0, &mut hwr, &self.stream)?;
                    wb_2.download_at_async(0, &mut hw2, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_wo = Self::rel_diff(&hwr, &hw2);
                    eprintln!("[r2-check] wo_a->Q8_1 + wo_b(sk4) rel_l2={rel_wo:.6}");
                    assert!(rel_wo < 1e-4, "wo_a->Q8_1+sk4 mismatch rel_l2={rel_wo}");
                }

                {
                    let res_init: Vec<f32> = (0..hc * d).map(|i| (((i * 11 + 5) as f32) * 0.017).sin() * 0.7).collect();
                    let cur_init: Vec<f32> = (0..d).map(|i| (((i * 23 + 1) as f32) * 0.029).cos() * 0.5).collect();
                    let post_h = [1.1f32, 0.9, 1.05, 0.95];
                    let pre_h = [0.2f32, 0.3, 0.25, 0.25];
                    let comb_h: Vec<f32> = (0..16).map(|i| 0.2 + 0.05 * ((i % 4) as f32)).collect();

                    let d_res_r = self.ctx.alloc_bytes(hc * d * 4)?;
                    let d_res_f = self.ctx.alloc_bytes(hc * d * 4)?;
                    let d_cur_r = self.ctx.alloc_bytes(d * 4)?;
                    let d_cur_f = self.ctx.alloc_bytes(d * 4)?;
                    let d_post = self.ctx.alloc_bytes(hc * 4)?;
                    let d_pre = self.ctx.alloc_bytes(hc * 4)?;
                    let d_comb = self.ctx.alloc_bytes(16 * 4)?;
                    d_res_r.upload_async(&res_init, &self.stream)?;
                    d_res_f.upload_async(&res_init, &self.stream)?;
                    d_cur_r.upload_async(&cur_init, &self.stream)?;
                    d_cur_f.upload_async(&cur_init, &self.stream)?;
                    d_post.upload_async(&post_h, &self.stream)?;
                    d_pre.upload_async(&pre_h, &self.stream)?;
                    d_comb.upload_async(&comb_h, &self.stream)?;

                    {
                        let mut c = d_cur_r.as_device_ptr();
                        let mut r = d_res_r.as_device_ptr();
                        let mut p = d_post.as_device_ptr();
                        let mut cb = d_comb.as_device_ptr();
                        let mut nt1 = 1i32;
                        let mut di = d as i32;
                        // SAFETY: d_cur_r, d_res_r, d_post, and d_comb match k_hc_post_inplace ABI.
                        unsafe {
                            self.kernels.hc_post_inplace.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut c as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void,
                                &mut p as *mut _ as *mut c_void, &mut cb as *mut _ as *mut c_void,
                                &mut nt1 as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                            ])?;
                        }
                        self.launch_hc_pre_rms_norm_q8_1(
                            d_res_r.as_device_ptr(), d_pre.as_device_ptr(),
                            self.weight_bufs[l0.ffn_norm.buf_idx].as_device_ptr(),
                            d_cur_r.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 1, d, false,
                        )?;
                    }
                    {
                        let mut c = d_cur_f.as_device_ptr();
                        let mut r = d_res_f.as_device_ptr();
                        let mut p = d_post.as_device_ptr();
                        let mut cb = d_comb.as_device_ptr();
                        let mut pr = d_pre.as_device_ptr();
                        let mut nw = self.weight_bufs[l0.ffn_norm.buf_idx].as_device_ptr();
                        let mut yf = d_cur_f.as_device_ptr();
                        let mut yq = self.gpu_moe_q8_x.as_device_ptr();
                        let mut nt1 = 1i32;
                        let mut di = d as i32;
                        let mut eps = self.cfg.rms_eps;
                        // SAFETY: fused HC/RMSNorm/Q8_1 device buffers match k_hc_post_inplace_pre_rms_norm_q8_1 ABI.
                        unsafe {
                            self.kernels.hc_post_inplace_pre_rms_norm_q8_1.launch((1, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                                &mut c as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void,
                                &mut p as *mut _ as *mut c_void, &mut cb as *mut _ as *mut c_void,
                                &mut pr as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                                &mut yf as *mut _ as *mut c_void, &mut yq as *mut _ as *mut c_void,
                                &mut nt1 as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ])?;
                        }
                    }
                    let mut hrr = vec![0.0f32; hc * d];
                    let mut hrf = vec![0.0f32; hc * d];
                    let mut hcr = vec![0.0f32; d];
                    let mut hcf = vec![0.0f32; d];
                    d_res_r.download_at_async(0, &mut hrr, &self.stream)?;
                    d_res_f.download_at_async(0, &mut hrf, &self.stream)?;
                    d_cur_r.download_at_async(0, &mut hcr, &self.stream)?;
                    d_cur_f.download_at_async(0, &mut hcf, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_hr = Self::rel_diff(&hrr, &hrf);
                    let rel_hc = Self::rel_diff(&hcr, &hcf);
                    eprintln!("[r2-check] hc_post_inplace_pre_rms_norm_q8_1 rel_l2: res={rel_hr:.7} cur={rel_hc:.7}");
                    assert!(rel_hr < 1e-5 && rel_hc < 1e-5, "hc mega-fusion mismatch {rel_hr}/{rel_hc}");

                    let b_r = self.ctx.alloc_bytes(self.cfg.n_expert * 4)?;
                    let b_3 = self.ctx.alloc_bytes(self.cfg.n_expert * 4)?;
                    let mut wb = self.weight_bufs[l0.ffn_gate_inp.buf_idx].as_device_ptr();
                    let mut xb = dev_x.as_device_ptr();
                    let mut yr = b_r.as_device_ptr();
                    let mut y3 = b_3.as_device_ptr();
                    let mut ne_i = self.cfg.n_expert as i32;
                    let mut kd_i = d as i32;
                    // SAFETY: BF16 router weight and output buffers match gemv_bf16_f32_m1 kernel ABIs.
                    unsafe {
                        self.kernels.gemv_bf16_f32_m1_vec.launch((div_ceil(self.cfg.n_expert, 2), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wb as *mut _ as *mut c_void, &mut xb as *mut _ as *mut c_void, &mut yr as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.gemv_bf16_f32_m1_3rows.launch((div_ceil(self.cfg.n_expert, 3), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wb as *mut _ as *mut c_void, &mut xb as *mut _ as *mut c_void, &mut y3 as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hbr = vec![0.0f32; self.cfg.n_expert];
                    let mut hb3 = vec![0.0f32; self.cfg.n_expert];
                    b_r.download_at_async(0, &mut hbr, &self.stream)?;
                    b_3.download_at_async(0, &mut hb3, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_b3 = Self::rel_diff(&hbr, &hb3);
                    eprintln!("[r2-check] bf16_m1_3rows rel_l2={rel_b3:.7}");
                    assert!(rel_b3 < 1e-5, "bf16_3rows mismatch rel_l2={rel_b3}");
                }

                {
                    let nh = self.cfg.n_head;
                    let hd = DSV41_HEAD_DIM;
                    let swa = self.cfg.sliding_window;
                    let k_cnt = 96usize;
                    let q_h: Vec<f32> = (0..nh * hd).map(|i| (((i * 17 + 3) as f32) * 0.019).sin() * 0.6).collect();
                    let kv_h: Vec<f32> = (0..k_cnt * hd).map(|i| (((i * 11 + 5) as f32) * 0.013).cos() * 0.5).collect();
                    let pos_h: Vec<i32> = (0..k_cnt as i32).collect();
                    let dev_kv = self.ctx.alloc_bytes(k_cnt * hd * 4)?;
                    let dev_pt = self.ctx.alloc_bytes(k_cnt * 4)?;
                    self.q.upload_at_async(0, &q_h, &self.stream)?;
                    dev_kv.upload_async(&kv_h, &self.stream)?;
                    dev_pt.upload_async(&pos_h, &self.stream)?;
                    self.dev_pos.upload_at_async(0, &[(k_cnt - 1) as i32], &self.stream)?;
                    {
                        let mut kvp = dev_kv.as_device_ptr();
                        let mut rp = self.kv.raw_rings[0].as_device_ptr();
                        let mut pp = dev_pt.as_device_ptr();
                        let mut nt_i = k_cnt as i32;
                        let mut hd_i = hd as i32;
                        let mut rs_i = self.kv.raw_ring_size as i32;
                        // SAFETY: dev_kv, raw_rings[0], and dev_pt match k_kv_write_raw_f16 ABI.
                        unsafe {
                            self.kernels.kv_write_raw_f16.launch((div_ceil(k_cnt * hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                                &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                            ])?;
                        }
                    }
                    let out_ref = self.ctx.alloc_bytes(nh * hd * 4)?;
                    {
                        let mut qp = self.q.as_device_ptr();
                        let mut rp = self.kv.raw_rings[0].as_device_ptr();
                        let mut z0 = 0u64;
                        let mut pp = self.dev_pos.as_device_ptr();
                        let mut sp = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                        let mut op = out_ref.as_device_ptr();
                        let mut nt_i = 1i32;
                        let mut nh_i = nh as i32;
                        let mut hd_i = hd as i32;
                        let mut swa_i = swa as i32;
                        let mut rrs_i = self.kv.raw_ring_size as i32;
                        let mut cs_i = DSV41_COMP_STRIDE as i32;
                        let mut ks_i = 0i32;
                        let mut kqs = 1.0f32 / (hd as f32).sqrt();
                        let mut rvs_i = 0i32;
                        // SAFETY: q, raw_rings[0], sinks, and out_ref match k_dsv41_attn_f16 ABI.
                        unsafe {
                            self.kernels.dsv41_attn_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                                &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                                &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                                &mut rvs_i as *mut _ as *mut c_void,
                            ])?;
                        }
                    }
                    let mut ha_r = vec![0.0f32; nh * hd];
                    out_ref.download_at_async(0, &mut ha_r, &self.stream)?;
                    for (tag, mqa_fn, gx, sp_kv) in [
                        ("MQA_TC_m16n8k8", &self.kernels.dsv41_attn_mqa_tc_f16, div_ceil(nh, 16), 8usize),
                    ] {
                        let pa_b = align256(nh * sp_kv * hd * 2);
                        let pm_b = align256(nh * sp_kv * 4);
                        let mut pa = self.w_f16_stage.as_device_ptr();
                        let mut pm = pa + pa_b as u64;
                        let mut pl = pm + pm_b as u64;
                        let mut qp = self.q.as_device_ptr();
                        let mut rp = self.kv.raw_rings[0].as_device_ptr();
                        let mut z0 = 0u64;
                        let mut pp = self.dev_pos.as_device_ptr();
                        let mut sp = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                        let mut op = self.attn_out.as_device_ptr();
                        let mut nt_i = 1i32;
                        let mut nh_i = nh as i32;
                        let mut hd_i = hd as i32;
                        let mut swa_i = swa as i32;
                        let mut rrs_i = self.kv.raw_ring_size as i32;
                        let mut cs_i = DSV41_COMP_STRIDE as i32;
                        let mut ks_i = 0i32;
                        let mut kqs = 1.0f32 / (hd as f32).sqrt();
                        let mut sp_i = sp_kv as i32;
                        let mut rvs_i = 0i32;
                        let mut nn_i = (hd - self.cfg.n_rot) as i32;
                        let mut nr_i = self.cfg.n_rot as i32;
                        let mut fb = self.cfg.rope_freq_base;
                        let mut fs = 1.0f32;
                        let mut ef = 0.0f32;
                        let mut af = 1.0f32;
                        let mut co = 0i32;
                        let mut bf = 0.0f32;
                        let mut bs = 0.0f32;
                        // SAFETY: MQA TC partials inside w_f16_stage and attn_out satisfy MQA TC and split-reduce ABIs.
                        unsafe {
                            mqa_fn.launch((gx, sp_kv as u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                                &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                                &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                                &mut sp_i as *mut _ as *mut c_void, &mut rvs_i as *mut _ as *mut c_void,
                            ])?;
                            self.kernels.dsv41_attn_split_reduce_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut pa as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                                &mut pl as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut sp_i as *mut _ as *mut c_void,
                                &mut nn_i as *mut _ as *mut c_void, &mut nr_i as *mut _ as *mut c_void,
                                &mut fb as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
                                &mut ef as *mut _ as *mut c_void, &mut af as *mut _ as *mut c_void,
                                &mut co as *mut _ as *mut c_void, &mut bf as *mut _ as *mut c_void,
                                &mut bs as *mut _ as *mut c_void,
                            ])?;
                        }
                        let mut ha_t = vec![0.0f32; nh * hd];
                        self.attn_out.download_at_async(0, &mut ha_t, &self.stream)?;
                        self.stream.synchronize()?;
                        let rel = Self::rel_diff(&ha_r, &ha_t);
                        eprintln!("[r2-check] {tag} vs dsv41_attn_f16 rel_l2={rel:.6}");
                        assert!(rel < 2e-3, "{tag} mismatch rel_l2={rel}");
                    }
                    self.kv.raw_rings[0].memset_zero_async(0, self.kv.raw_rings[0].bytes(), &self.stream)?;
                }

                {
                    let nt_ds = 4usize;
                    let inp_h: Vec<f32> = (0..nt_ds * hc * d).map(|i| (((i * 13 + 7) as f32) * 0.011).sin()).collect();
                    let d_inp = self.ctx.alloc_bytes(inp_h.len() * 4)?;
                    let d_dst = self.ctx.alloc_bytes(nt_ds * 3 * d * 4)?;
                    d_inp.upload_async(&inp_h, &self.stream)?;
                    d_dst.memset_zero_async(0, nt_ds * 3 * d * 4, &self.stream)?;
                    self.launch_pool_mhc_mean(d_inp.as_device_ptr(), d_dst.as_device_ptr(), nt_ds, 1)?;
                    let mut h_dst = vec![0.0f32; nt_ds * 3 * d];
                    d_dst.download_at_async(0, &mut h_dst, &self.stream)?;
                    self.stream.synchronize()?;
                    let mut h_ref = vec![0.0f32; nt_ds * 3 * d];
                    for t in 0..nt_ds {
                        for i in 0..d {
                            let s = (0..4).map(|c| inp_h[(t * 4 + c) * d + i]).sum::<f32>() * 0.25;
                            h_ref[(t * 3 + 1) * d + i] = s;
                        }
                    }
                    let rel_pm = Self::rel_diff(&h_ref, &h_dst);
                    eprintln!("[dspark-check] k_pool_mhc_mean(M=4, slot=1) rel_l2={rel_pm:.7}");
                    assert!(rel_pm < 1e-6, "k_pool_mhc_mean mismatch rel_l2={rel_pm}");

                    let nh_ds = 4usize;
                    let hd = DSV41_HEAD_DIM;
                    let swa_ds = 128usize;
                    let comm_len = 150usize;
                    let q_h: Vec<f32> = (0..nt_ds * nh_ds * hd).map(|i| (((i * 7 + 3) as f32) * 0.021).sin() * 0.5).collect();
                    let ring_f32: Vec<f32> = (0..swa_ds * hd).map(|i| (((i * 5 + 1) as f32) * 0.017).cos() * 0.4).collect();
                    let blk_f32: Vec<f32> = (0..nt_ds * hd).map(|i| (((i * 11 + 9) as f32) * 0.019).sin() * 0.6).collect();
                    let sinks_h = [0.2f32, -0.3, 0.5, -0.1];
                    let d_q = self.ctx.alloc_bytes(q_h.len() * 4)?;
                    let d_ring_f32 = self.ctx.alloc_bytes(ring_f32.len() * 4)?;
                    let d_ring_f16 = self.ctx.alloc_bytes(ring_f32.len() * 2)?;
                    let d_blk = self.ctx.alloc_bytes(blk_f32.len() * 4)?;
                    let d_snk = self.ctx.alloc_bytes(nh_ds * 4)?;
                    let d_out = self.ctx.alloc_bytes(q_h.len() * 4)?;
                    d_q.upload_async(&q_h, &self.stream)?;
                    d_ring_f32.upload_async(&ring_f32, &self.stream)?;
                    self.f32_to_f16(d_ring_f32.as_device_ptr(), d_ring_f16.as_device_ptr(), ring_f32.len())?;
                    d_blk.upload_async(&blk_f32, &self.stream)?;
                    d_snk.upload_async(&sinks_h, &self.stream)?;
                    self.launch_dspark_attn_bidir_swa(
                        d_q.as_device_ptr(), d_ring_f16.as_device_ptr(), d_blk.as_device_ptr(),
                        d_snk.as_device_ptr(), d_out.as_device_ptr(),
                        nt_ds, nh_ds, swa_ds, comm_len,
                    )?;
                    let mut h_out = vec![0.0f32; q_h.len()];
                    d_out.download_at_async(0, &mut h_out, &self.stream)?;
                    self.stream.synchronize()?;

                    let kq_s = 1.0f64 / (hd as f64).sqrt();
                    let ring_start = comm_len.saturating_sub(swa_ds);
                    let n_ring = comm_len - ring_start;
                    let mut cpu_out = vec![0.0f32; q_h.len()];
                    for t in 0..nt_ds {
                        for h in 0..nh_ds {
                            let qv = &q_h[(t * nh_ds + h) * hd..((t * nh_ds + h) + 1) * hd];
                            let mut scores = Vec::with_capacity(n_ring + nt_ds);
                            let mut m = sinks_h[h] as f64;
                            for j in 0..(n_ring + nt_ds) {
                                let kv = if j < n_ring {
                                    let sl = (ring_start + j) % swa_ds;
                                    &ring_f32[sl * hd..(sl + 1) * hd]
                                } else {
                                    let bj = j - n_ring;
                                    &blk_f32[bj * hd..(bj + 1) * hd]
                                };
                                let dp: f64 = (0..hd).map(|i| (qv[i] as f64) * (kv[i] as f64)).sum();
                                let sc = dp * kq_s;
                                if sc > m { m = sc; }
                                scores.push(sc);
                            }
                            let mut l = (sinks_h[h] as f64 - m).exp();
                            let mut acc = vec![0.0f64; hd];
                            for (j, &sc) in scores.iter().enumerate() {
                                let p = (sc - m).exp();
                                l += p;
                                let kv = if j < n_ring {
                                    let sl = (ring_start + j) % swa_ds;
                                    &ring_f32[sl * hd..(sl + 1) * hd]
                                } else {
                                    let bj = j - n_ring;
                                    &blk_f32[bj * hd..(bj + 1) * hd]
                                };
                                for i in 0..hd {
                                    acc[i] += p * (kv[i] as f64);
                                }
                            }
                            for i in 0..hd {
                                cpu_out[(t * nh_ds + h) * hd + i] = (acc[i] / l) as f32;
                            }
                        }
                    }
                    let rel_ds = Self::rel_diff(&cpu_out, &h_out);
                    eprintln!("[dspark-check] k_dspark_attn_bidir_swa(M=4, comm=150) rel_l2={rel_ds:.6}");
                    assert!(rel_ds < 2e-3, "k_dspark_attn_bidir_swa mismatch rel_l2={rel_ds}");
                }
            }
        }
        verify_q6k_and_grouped_woa_kernels_on(&self.ctx, &self.stream, &self.kernels)?;
        verify_q3k_moe_kernels_on(&self.ctx, &self.stream, &self.kernels)?;
        Ok(())
    }

    fn verify_indexer_topk(&self) -> Result<(), String> {
        let nv = 4096usize;
        let top_k = 512usize;
        let mut scores = vec![0.0f32; nv];
        for (i, v) in scores.iter_mut().enumerate() {
            *v = if i % 97 == 0 {
                3.25
            } else if i % 13 == 0 {
                -0.0
            } else {
                ((i as f32) * 0.137).sin() * 10.0 + ((i % 29) as f32) * 0.25
            };
        }
        let d_sc = self.ctx.alloc_bytes(nv * 4)?;
        let d_nv = self.ctx.alloc_bytes(4)?;
        let d_out = self.ctx.alloc_bytes(top_k * 4)?;
        d_sc.upload_async(&scores, &self.stream)?;
        d_nv.upload_async(&[nv as i32], &self.stream)?;

        let mut scp = d_sc.as_device_ptr();
        let mut nvp = d_nv.as_device_ptr();
        let mut outp = d_out.as_device_ptr();
        let mut nt_i = 1i32;
        let mut mc_i = nv as i32;
        let mut tk_i = top_k as i32;
        // SAFETY: d_sc, d_nv, and d_out match k_indexer_topk_sort ABI.
        unsafe {
            self.kernels.indexer_topk_sort.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut scp as *mut _ as *mut c_void,
                    &mut nvp as *mut _ as *mut c_void,
                    &mut outp as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut mc_i as *mut _ as *mut c_void,
                    &mut tk_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        let mut gpu_ids = vec![0i32; top_k];
        d_out.download_at_async(0, &mut gpu_ids, &self.stream)?;
        self.stream.synchronize()?;

        let mut pairs: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut expected: Vec<i32> = pairs.into_iter().take(top_k).map(|(i, _)| i as i32).collect();
        expected.sort_unstable();
        assert_eq!(gpu_ids, expected, "radix topk_sort mismatch vs CPU reference");
        eprintln!("[radix-topk-check] nv={nv} top_k={top_k} EXACT MATCH (with ties & -0.0)!");
        Ok(())
    }

    fn profile_decode_kernels(&self) -> Result<(), String> {
        let nl = self.cfg.block_count;
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
        println!(
            "[cfg] blocks={nl} n_embd={d} n_head={} n_lora_q={} o_groups={ng} o_lora={out_g} in_g={in_g} n_ff_exp={ff_exp} n_expert={} top_k={} hc={} ple_layers={:?}",
            self.cfg.n_head, self.cfg.n_lora_q, self.cfg.n_expert, self.cfg.n_expert_used, self.cfg.hc_mult, self.cfg.ple_layers
        );
        let l0 = &self.layers[0];
        let show_w = |name: &str, w: DevWeight| {
            let b = self.weight_bufs[w.buf_idx].bytes();
            println!("  weight {name:16} ty={:?} n_out={:6} k_in={:5} bytes={:10} ({:.2} MiB)", w.ty, w.n_out, w.k_in, b, b as f64 / 1048576.0);
        };
        show_w("wq_a", l0.wq_a);
        show_w("wq_b", l0.wq_b);
        show_w("wkv", l0.wkv);
        show_w("wo_a", l0.wo_a);
        show_w("wo_b", l0.wo_b);
        show_w("hc_attn_fn", l0.hc_attn_fn);
        show_w("hc_ffn_fn", l0.hc_ffn_fn);
        show_w("ffn_gate_inp", l0.ffn_gate_inp);
        show_w("ffn_gate_shexp", l0.ffn_gate_shexp);
        show_w("ffn_up_shexp", l0.ffn_up_shexp);
        show_w("ffn_down_shexp", l0.ffn_down_shexp);
        show_w("output_weight", self.output_weight);
        let mut iq_counts = std::collections::BTreeMap::<String, usize>::new();
        for (il, lr) in self.moe.layers.iter().enumerate() {
            let key = format!("{:?}/{:?}/{:?}", lr.gate_ty, lr.up_ty, lr.down_ty);
            *iq_counts.entry(key).or_insert(0) += 1;
            if il == 0 || il == 1 || il == 5 || il == 20 || il == 39 {
                println!(
                    "  moe[{il:2}] gate={:?}({}B) up={:?}({}B) down={:?}({}B) tot={:.2} MiB",
                    lr.gate_ty, lr.gate_mat_bytes, lr.up_ty, lr.up_mat_bytes, lr.down_ty, lr.down_mat_bytes,
                    (lr.gate_mat_bytes + lr.up_mat_bytes + lr.down_mat_bytes) as f64 / 1048576.0
                );
            }
        }
        println!("  moe layer type dist: {iq_counts:?}");

        let ev0 = self.ctx.new_event()?;
        let ev1 = self.ctx.new_event()?;
        let reps = 8usize;

        let bench_40 = |label: &str, bytes_40: usize, f: &mut dyn FnMut(usize) -> Result<(), String>| -> Result<(), String> {
            for il in 0..nl { f(il)?; }
            self.stream.synchronize()?;
            ev0.record(&self.stream)?;
            for _ in 0..reps {
                for il in 0..nl { f(il)?; }
            }
            ev1.record(&self.stream)?;
            self.stream.synchronize()?;
            let ms_tok = (ev1.elapsed_ms_since(&ev0)? as f64) / (reps as f64);
            let gbps = (bytes_40 as f64) / (ms_tok * 1e6);
            println!("  [kprof] {label:22} {ms_tok:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", ms_tok * 1000.0 / nl as f64, bytes_40 as f64 / 1e6, gbps);
            Ok(())
        };

        self.quantize_q8_1(self.cur_f32.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 1, d)?;
        self.quantize_q8_1(self.qr.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, self.cfg.n_lora_q)?;
        self.quantize_q8_1(self.cur_f32.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 1, d)?;
        self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;

        let sum_b = |sel: fn(&TrunkLayer) -> DevWeight| -> usize {
            self.layers.iter().map(|l| self.weight_bufs[sel(l).buf_idx].bytes()).sum()
        };

        bench_40("hc_attn_fn+mix (F32)", sum_b(|l| l.hc_attn_fn), &mut |il| {
            let lyr = &self.layers[il];
            self.hc_mixes(
                self.inp_buf.as_device_ptr(),
                lyr.hc_attn_fn,
                lyr.hc_attn_scale,
                lyr.hc_attn_base,
                self.attn_pre.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                1,
            )
        })?;
        if self.layers[0].wq_a.is_q8_0_soa && self.layers[0].wkv.is_q8_0_soa {
            bench_40("wq_a+wkv (Q8_0 pair)", sum_b(|l| l.wq_a) + sum_b(|l| l.wkv), &mut |il| {
                let lyr = &self.layers[il];
                let mut w1 = self.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr();
                let mut w2 = self.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
                let mut xq = self.cur_q8_1.as_device_ptr();
                let mut y1 = self.qr.as_device_ptr();
                let mut y2 = self.kv_cur.as_device_ptr();
                let mut n1_i = lyr.wq_a.n_out as i32;
                let mut n2_i = lyr.wkv.n_out as i32;
                let mut k_i = lyr.wq_a.k_in as i32;
                // SAFETY: SoA Q8_0 weights and scratch buffers match k_gemv_q8_0_soa_pair_m1 ABI.
                unsafe {
                    self.kernels.gemv_q8_0_soa_pair_m1.launch(
                        (div_ceil(lyr.wq_a.n_out + lyr.wkv.n_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void, &mut y1 as *mut _ as *mut c_void,
                            &mut y2 as *mut _ as *mut c_void, &mut n1_i as *mut _ as *mut c_void,
                            &mut n2_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            })?;
        }
        bench_40("wq_a", sum_b(|l| l.wq_a), &mut |il| {
            self.matmul_q8_1(self.layers[il].wq_a, self.cur_q8_1.as_device_ptr(), self.cur_f32.as_device_ptr(), self.qr.as_device_ptr(), 1)
        })?;
        bench_40("wkv", sum_b(|l| l.wkv), &mut |il| {
            self.matmul_q8_1(self.layers[il].wkv, self.cur_q8_1.as_device_ptr(), self.cur_f32.as_device_ptr(), self.kv_cur.as_device_ptr(), 1)
        })?;
        bench_40("wq_b", sum_b(|l| l.wq_b), &mut |il| {
            self.matmul_q8_1(self.layers[il].wq_b, self.x_q8_1.as_device_ptr(), self.qr.as_device_ptr(), self.q.as_device_ptr(), 1)
        })?;
        bench_40("wo_a (grouped)", sum_b(|l| l.wo_a), &mut |il| {
            let mut w_p = self.weight_bufs[self.layers[il].wo_a.buf_idx].as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut yq_p = self.cur_q8_1.as_device_ptr();
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            // SAFETY: wo_a weight and Q8_1/f32 scratch buffers match grouped Q5_K GEMV kernel ABIs.
            unsafe {
                if self.opt_r2_q5k && (out_g & 31) == 0 && in_g <= 4096 {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1_q8out.launch(
                        ((ng * (out_g >> 5)) as u32, 1, 1), (512, 1, 1), 0, &self.stream,
                        &mut [&mut w_p as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut yq_p as *mut _ as *mut c_void, &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void],
                    )
                } else {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                        (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream,
                        &mut [&mut w_p as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut y_p as *mut _ as *mut c_void, &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void],
                    )
                }
            }
        })?;
        bench_40("wo_b", sum_b(|l| l.wo_b), &mut |il| {
            self.matmul_q8_1(self.layers[il].wo_b, self.cur_q8_1.as_device_ptr(), self.oa.as_device_ptr(), self.cur_f32.as_device_ptr(), 1)
        })?;
        bench_40("ffn_gate_inp (BF16)", sum_b(|l| l.ffn_gate_inp), &mut |il| {
            self.matmul(self.layers[il].ffn_gate_inp, self.cur_f32.as_device_ptr(), self.moe_logits.as_device_ptr(), 1, true)
        })?;
        bench_40("shexp gate+up+down", sum_b(|l| l.ffn_gate_shexp) + sum_b(|l| l.ffn_up_shexp) + sum_b(|l| l.ffn_down_shexp), &mut |il| {
            self.launch_layer_shexp(il, 0, 1)
        })?;
        bench_40("shexp gate", sum_b(|l| l.ffn_gate_shexp), &mut |il| {
            self.matmul_q8_1(self.layers[il].ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), self.cur_f32.as_device_ptr(), self.shexp_gate.as_device_ptr(), 1)
        })?;
        bench_40("shexp down", sum_b(|l| l.ffn_down_shexp), &mut |il| {
            self.matmul_q8_1(self.layers[il].ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), self.dev_moe_out.as_device_ptr(), 1)
        })?;

        {
            let ob = self.weight_bufs[self.output_weight.buf_idx].bytes();
            self.launch_head_m1()?;
            self.stream.synchronize()?;
            ev0.record(&self.stream)?;
            for _ in 0..20 {
                self.launch_head_m1()?;
            }
            ev1.record(&self.stream)?;
            self.stream.synchronize()?;
            let ms = (ev1.elapsed_ms_since(&ev0)? as f64) / 20.0;
            println!("  [kprof] {:22} {ms:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", "head (output.weight)", ms * 1000.0, ob as f64 / 1e6, ob as f64 / (ms * 1e6));
        }

        if self.vcache.enabled {
            let mut g_all = Vec::with_capacity(nl);
            let mut u_all = Vec::with_capacity(nl);
            let mut d_all = Vec::with_capacity(nl);
            let mut gu_bytes = 0usize;
            let mut dn_bytes = 0usize;
            for il in 0..nl {
                let mut gp = [0u64; 6];
                let mut up = [0u64; 6];
                let mut dp = [0u64; 6];
                let eids = self.vcache.first_resident_eids(il, 6);
                for (h, &eid) in eids.iter().enumerate() {
                    let loc = self
                        .vcache
                        .lookup(il, eid, &self.moe)
                        .ok_or_else(|| format!("resident expert ({il}, {eid}) missing from vcache"))?;
                    gp[h] = loc.gate_ptr;
                    up[h] = loc.up_ptr;
                    dp[h] = loc.down_ptr;
                }
                g_all.push(gp);
                u_all.push(up);
                d_all.push(dp);
                gu_bytes += 6 * (self.moe.layers[il].gate_mat_bytes + self.moe.layers[il].up_mat_bytes);
                dn_bytes += 6 * self.moe.layers[il].down_mat_bytes;
            }
            let wts = [0.2f32; 6];
            if !self.opt_gpu_soa {
                bench_40("moe6 gate_up (old)", gu_bytes, &mut |il| {
                    self.launch_moe6_gate_up_swiglu(self.moe.layers[il].gate_ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0)
                })?;
                bench_40("moe6 quant_mid (old)", 6 * nl * ff_exp * 4, &mut |_il| {
                    self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 6, ff_exp)
                })?;
                bench_40("moe6 down_add (old)", dn_bytes, &mut |il| {
                    self.launch_moe6_down_add(self.moe.layers[il].down_ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr())
                })?;
            }
            let gu_lbl = if self.opt_gpu_soa { "moe6_p gu_q8 (soa16)" } else { "moe6_p gu_q8 (new)" };
            let dn_lbl = if self.opt_gpu_soa { "moe6_p dn_p4 (soa16)" } else { "moe6_p down_p4 (new)" };
            bench_40(gu_lbl, gu_bytes, &mut |il| {
                self.launch_moe6_gate_up_swiglu_q8(self.moe.layers[il].gate_ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0, self.opt_gpu_soa)
            })?;
            bench_40(dn_lbl, dn_bytes, &mut |il| {
                self.launch_moe6_down_add_opt(self.moe.layers[il].down_ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr(), self.opt_gpu_soa)
            })?;

            for (tag, ty) in [
                ("IQ1_M", GgmlType::IQ1_M),
                ("IQ2_XXS", GgmlType::IQ2_XXS),
                ("IQ2_XS", GgmlType::IQ2_XS),
                ("IQ2_S", GgmlType::IQ2_S),
                ("IQ3_XXS", GgmlType::IQ3_XXS),
                ("IQ3_S", GgmlType::IQ3_S),
                ("Q3_K", GgmlType::Q3_K),
                ("MXFP4", GgmlType::MXFP4),
            ] {
                let gu_layers: Vec<usize> = (0..nl).filter(|&il| self.moe.layers[il].gate_ty == ty).collect();
                if !gu_layers.is_empty() {
                    let b_tot: usize = gu_layers.iter().map(|&il| 6 * (self.moe.layers[il].gate_mat_bytes + self.moe.layers[il].up_mat_bytes)).sum();
                    for &il in &gu_layers {
                        if self.opt_gpu_soa || self.opt_moe6 > 0 {
                            self.launch_moe6_gate_up_swiglu_q8(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0, self.opt_gpu_soa)?;
                        } else {
                            self.launch_moe6_gate_up_swiglu(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0)?;
                        }
                    }
                    self.stream.synchronize()?;
                    ev0.record(&self.stream)?;
                    for _ in 0..reps {
                        for &il in &gu_layers {
                            if self.opt_gpu_soa || self.opt_moe6 > 0 {
                                self.launch_moe6_gate_up_swiglu_q8(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0, self.opt_gpu_soa)?;
                            } else {
                                self.launch_moe6_gate_up_swiglu(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0)?;
                            }
                        }
                    }
                    ev1.record(&self.stream)?;
                    self.stream.synchronize()?;
                    let ms = (ev1.elapsed_ms_since(&ev0)? as f64) / (reps as f64);
                    println!("  [kprof] moe6_gu {:7} (n={:2})  {ms:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", tag, gu_layers.len(), ms * 1000.0 / gu_layers.len() as f64, b_tot as f64 / 1e6, b_tot as f64 / (ms * 1e6));
                }
                let dn_layers: Vec<usize> = (0..nl).filter(|&il| self.moe.layers[il].down_ty == ty).collect();
                if !dn_layers.is_empty() {
                    let b_tot: usize = dn_layers.iter().map(|&il| 6 * self.moe.layers[il].down_mat_bytes).sum();
                    for &il in &dn_layers {
                        if self.opt_gpu_soa || self.opt_moe6 > 0 {
                            self.launch_moe6_down_add_opt(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr(), self.opt_gpu_soa)?;
                        } else {
                            self.launch_moe6_down_add(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr())?;
                        }
                    }
                    self.stream.synchronize()?;
                    ev0.record(&self.stream)?;
                    for _ in 0..reps {
                        for &il in &dn_layers {
                            if self.opt_gpu_soa || self.opt_moe6 > 0 {
                                self.launch_moe6_down_add_opt(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr(), self.opt_gpu_soa)?;
                            } else {
                                self.launch_moe6_down_add(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr())?;
                            }
                        }
                    }
                    ev1.record(&self.stream)?;
                    self.stream.synchronize()?;
                    let ms = (ev1.elapsed_ms_since(&ev0)? as f64) / (reps as f64);
                    println!("  [kprof] moe6_dn {:7} (n={:2})  {ms:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", tag, dn_layers.len(), ms * 1000.0 / dn_layers.len() as f64, b_tot as f64 / 1e6, b_tot as f64 / (ms * 1e6));
                }
            }
        }

        let hc = self.cfg.hc_mult;
        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        bench_40("rms_norm (20480)", nl * hc * d * 8, &mut |_il| {
            self.rms_norm(self.inp_buf.as_device_ptr(), 0, self.hc_flat.as_device_ptr(), 1, hc * d)
        })?;
        bench_40("rms_norm (5120)", nl * d * 8, &mut |il| {
            self.rms_norm(self.cur_f32.as_device_ptr(), self.weight_bufs[self.layers[il].attn_norm.buf_idx].as_device_ptr(), self.cur_f32.as_device_ptr(), 1, d)
        })?;
        bench_40("hc_mix_sinkhorn", nl * 256, &mut |il| {
            let mut mixes = self.hc_mixes.as_device_ptr();
            let mut scale = self.weight_bufs[self.layers[il].hc_attn_scale.buf_idx].as_device_ptr();
            let mut base = self.weight_bufs[self.layers[il].hc_attn_base.buf_idx].as_device_ptr();
            let mut pre = self.attn_pre.as_device_ptr();
            let mut post = self.attn_post.as_device_ptr();
            let mut comb = self.attn_comb.as_device_ptr();
            let mut nt_i = 1i32;
            let mut iters = self.cfg.hc_sinkhorn_iters as i32;
            let mut eps = self.cfg.hc_eps;
            // SAFETY: hc_mixes, scale, base, and output buffers match k_hc_mix_sinkhorn ABI.
            unsafe {
                self.kernels.hc_mix_sinkhorn.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                    &mut mixes as *mut _ as *mut c_void, &mut scale as *mut _ as *mut c_void, &mut base as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void, &mut post as *mut _ as *mut c_void, &mut comb as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void, &mut iters as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                ])
            }
        })?;
        bench_40("hc_pre", nl * hc * d * 4, &mut |_il| {
            self.hc_pre(self.inp_buf.as_device_ptr(), self.attn_pre.as_device_ptr(), self.cur_f32.as_device_ptr(), 1)
        })?;
        bench_40("hc_post + dtod", nl * hc * d * 12, &mut |il| {
            self.launch_layer_ffn_post(il, 0, 1)
        })?;
        bench_40("rope_dsv41 (64h)", nl * self.cfg.n_head * self.cfg.n_rot * 8, &mut |il| {
            self.apply_rope(self.q.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, self.cfg.n_head, DSV41_HEAD_DIM, n_nope, self.cfg.compress_ratios[il] != 0, 1.0)
        })?;
        bench_40("quantize_q8_1 (32768)", nl * self.cfg.n_head * DSV41_HEAD_DIM * 5, &mut |_il| {
            self.quantize_q8_1(self.attn_out.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, self.cfg.n_head * DSV41_HEAD_DIM)
        })?;
        bench_40("quantize_q8_1 (8192)", nl * ng * out_g * 5, &mut |_il| {
            self.quantize_q8_1(self.oa.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, ng * out_g)
        })?;
        bench_40("moe_route (384)", nl * 384 * 8, &mut |il| {
            let mut l_p = self.moe_logits.as_device_ptr();
            let mut b_p = self.weight_bufs[self.layers[il].exp_probs_b.buf_idx].as_device_ptr();
            let mut ids_p = self.dev_topk_ids.as_device_ptr();
            let mut w_p = self.dev_topk_weights.as_device_ptr();
            let mut nt_i = 1i32;
            let mut ne_i = self.cfg.n_expert as i32;
            let mut tk_i = self.cfg.n_expert_used as i32;
            let mut ws = self.cfg.expert_weights_scale;
            // SAFETY: moe_logits, bias, and topk buffers match k_moe_route ABI.
            unsafe {
                self.kernels.moe_route.launch((1, 1, 1), (32, 1, 1), 0, &self.stream, &mut [
                    &mut l_p as *mut _ as *mut c_void, &mut b_p as *mut _ as *mut c_void,
                    &mut ids_p as *mut _ as *mut c_void, &mut w_p as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                    &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                ])
            }
        })?;
        bench_40("full pre_attn (no gr)", 0, &mut |il| {
            self.launch_layer_pre_attn(il, 0, 1, self.opt_engram)
        })?;
        bench_40("full post_attn (no gr)", 0, &mut |il| {
            self.launch_layer_post_attn(il, 0, 1, self.opt_r2_hc)
        })?;
        self.dev_pos.upload_at_async(0, &[127i32], &self.stream)?;
        bench_40("attn_mqa (active@128)", nl * 128 * DSV41_HEAD_DIM * 2, &mut |il| {
            self.launch_attn_mqa(il, 0, 0, 0, 1, 127, 0, 0, 0, 0, true)
        })?;
        Ok(())
    }

    fn dequantize_iq_row(ty: GgmlType, row: &[u8], out: &mut [f32]) -> Result<(), String> {
        match ty {
            GgmlType::IQ1_M => dequantize_row_iq1_m(row, out),
            GgmlType::IQ2_XXS => dequantize_row_iq2_xxs(row, out),
            GgmlType::IQ2_XS => dequantize_row_iq2_xs(row, out),
            GgmlType::IQ2_S => dequantize_row_iq2_s(row, out),
            GgmlType::IQ3_XXS => dequantize_row_iq3_xxs(row, out),
            GgmlType::IQ3_S => dequantize_row_iq3_s(row, out),
            GgmlType::Q3_K => dequantize_row_q3_k(row, out),
            GgmlType::MXFP4 => dequantize_row_mxfp4(row, out),
            other => return Err(format!("unsupported IQ self-test type {other:?}")),
        }
        Ok(())
    }

    fn verify_and_dequant_q8_1_blocks(x_f32: &[f32], raw_q8_1: &[u8]) -> Result<Vec<f64>, String> {
        if x_f32.len() % 32 != 0 {
            return Err(format!("Q8_1 length {} not multiple of 32", x_f32.len()));
        }
        let nb32 = x_f32.len() / 32;
        let expected_bytes = nb32 * BLOCK_Q8_1_BYTES;
        if raw_q8_1.len() != expected_bytes {
            return Err(format!(
                "Q8_1 byte length {} != expected {expected_bytes}",
                raw_q8_1.len()
            ));
        }
        let mut x_hat = Vec::with_capacity(x_f32.len());
        for b in 0..nb32 {
            let blk = &raw_q8_1[b * BLOCK_Q8_1_BYTES..(b + 1) * BLOCK_Q8_1_BYTES];
            let d_gpu = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            let s_gpu = f32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let src = &x_f32[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in src {
                assert!(v.is_finite(), "Q8_1 block {b} contains non-finite input {v}");
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d_cpu = if (d_gpu == 0.0f32 && amax <= 256.0f32 * f32::MIN_POSITIVE)
                || amax < 127.0f32 * f32::MIN_POSITIVE
            {
                0.0f32
            } else {
                amax / 127.0f32
            };
            let id_cpu = if d_cpu > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
            assert!(
                d_gpu.is_finite() && (d_gpu - d_cpu).abs() <= 1e-5 * d_cpu.abs() + 1e-7,
                "Q8_1 block {b} scale mismatch d_gpu={d_gpu} d_cpu={d_cpu}"
            );
            let mut sum_q_gpu = 0i32;
            for j in 0..32 {
                let q_gpu = blk[8 + j] as i8 as i32;
                let scaled = src[j] * id_cpu;
                let q_cpu = (scaled.round_ties_even() as i32).clamp(-127, 127);
                let diff = (q_gpu - q_cpu).abs();
                assert!(
                    diff <= 1,
                    "Q8_1 block {b} lane {j} quant mismatch q_gpu={q_gpu} q_cpu={q_cpu} scaled={scaled}"
                );
                if diff == 1 {
                    let tie_dist = (scaled.fract().abs() - 0.5f32).abs();
                    assert!(
                        tie_dist < 1e-3,
                        "Q8_1 block {b} lane {j} non-tie diff q_gpu={q_gpu} q_cpu={q_cpu} scaled={scaled}"
                    );
                }
                sum_q_gpu += q_gpu;
                x_hat.push((d_gpu as f64) * (q_gpu as f64));
            }
            let s_expected = d_gpu * (sum_q_gpu as f32);
            assert!(
                s_gpu.is_finite() && (s_gpu - s_expected).abs() <= 1e-5 * s_expected.abs() + 1e-7,
                "Q8_1 block {b} sum mismatch s_gpu={s_gpu} s_expected={s_expected}"
            );
        }
        Ok(x_hat)
    }

    fn ref_iq_matvec_f64_and_q8_1(
        ty: GgmlType,
        mat: &[u8],
        n_out: usize,
        k_in: usize,
        x_f32: &[f32],
        x_q8_1_hat: &[f64],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let rb = ty.nbytes(k_in).map_err(|e| e.to_string())?;
        let mut w_row = vec![0.0f32; k_in];
        let mut out_f64 = vec![0.0f32; n_out];
        let mut out_q8_1 = vec![0.0f32; n_out];
        for r in 0..n_out {
            let row = &mat[r * rb..(r + 1) * rb];
            Self::dequantize_iq_row(ty, row, &mut w_row)?;
            let mut sum_f64 = 0.0f64;
            let mut sum_q8_1 = 0.0f64;
            for k in 0..k_in {
                let w = w_row[k] as f64;
                sum_f64 += w * (x_f32[k] as f64);
                sum_q8_1 += w * x_q8_1_hat[k];
            }
            out_f64[r] = sum_f64 as f32;
            out_q8_1[r] = sum_q8_1 as f32;
        }
        Ok((out_f64, out_q8_1))
    }

    fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let df = (x - y) as f64;
            num += df * df;
            den += (x as f64) * (x as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }
}

fn verify_q6k_and_grouped_woa_kernels_on(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Kernels,
) -> Result<(), String> {
    let mut seed = 0x51a7_c3e9_1234_5678u64;
    let mut next_u64 = || -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let f16_scales: [u16; 8] = [
        0x3000, 0x3200, 0x3400, 0x3600, 0xb000, 0xb200, 0xb400, 0x2e00,
    ];

    {
        let n = 96usize;
        let k = 512usize;
        let nb = k / QK_K;
        let mut w_raw = vec![0u8; n * nb * 210];
        for b in 0..(n * nb) {
            let blk = &mut w_raw[b * 210..(b + 1) * 210];
            for byte in &mut blk[0..192] {
                *byte = (next_u64() >> 56) as u8;
            }
            for s in &mut blk[192..208] {
                let v = ((next_u64() >> 56) as i8).clamp(-60, 60);
                *s = v as u8;
            }
            let dh = f16_scales[((next_u64() >> 61) & 7) as usize].to_le_bytes();
            blk[208] = dh[0];
            blk[209] = dh[1];
        }
        let dev_w = ctx.alloc_bytes(w_raw.len())?;
        dev_w.upload_async(&w_raw, stream)?;

        let dev_f16 = ctx.alloc_bytes(n * k * 2)?;
        {
            let mut wp = dev_w.as_device_ptr();
            let mut dp = dev_f16.as_device_ptr();
            let mut ni = n as i32;
            let mut ki = k as i32;
            // SAFETY: dev_w holds n*nb Q6_K blocks and dev_f16 holds n*k f16 elements.
            unsafe {
                kernels.dequant_q6_k_f16.launch(
                    (div_ceil(n * nb, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut dp as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        let mut h_f16_bits = vec![0u16; n * k];
        dev_f16.download_at_async(0, &mut h_f16_bits, stream)?;
        stream.synchronize()?;
        let gpu_deq: Vec<f32> = h_f16_bits.iter().map(|&h| f16_to_f32(h)).collect();
        let mut ref_deq = vec![0.0f32; n * k];
        for r in 0..n {
            dequantize_row_q6_k(
                &w_raw[r * nb * 210..(r + 1) * nb * 210],
                &mut ref_deq[r * k..(r + 1) * k],
            );
        }
        let rel_deq = RuntimeSelfTest::rel_diff(&ref_deq, &gpu_deq);
        eprintln!("[q6k-check] k_dequant_q6_k_f16 vs ref rel_l2={rel_deq:.6}");
        assert!(rel_deq < 1e-3, "k_dequant_q6_k_f16 rel_l2={rel_deq}");

        let max_m = 8usize;
        let x_all: Vec<f32> = (0..max_m * k)
            .map(|i| (((i * 31 + 7) as f32) * 0.023).sin() * 1.15)
            .collect();
        let dev_x = ctx.alloc_bytes(x_all.len() * 4)?;
        let dev_xq = ctx.alloc_bytes(max_m * (k >> 5) * BLOCK_Q8_1_BYTES)?;
        let dev_y = ctx.alloc_bytes(max_m * n * 4)?;
        dev_x.upload_async(&x_all, stream)?;
        launch_quantize_q8_1(kernels, stream, dev_x.as_device_ptr(), dev_xq.as_device_ptr(), max_m, k)?;
        let mut raw_q8 = vec![0u8; max_m * (k >> 5) * BLOCK_Q8_1_BYTES];
        dev_xq.download_at_async(0, &mut raw_q8, stream)?;
        stream.synchronize()?;
        let x_q8_hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&x_all, &raw_q8)?;

        let mut ref_f64 = vec![0.0f32; max_m * n];
        let mut ref_q8 = vec![0.0f32; max_m * n];
        for m in 0..max_m {
            for r in 0..n {
                let mut sf = 0.0f64;
                let mut sq = 0.0f64;
                for j in 0..k {
                    let wv = ref_deq[r * k + j] as f64;
                    sf += wv * (x_all[m * k + j] as f64);
                    sq += wv * x_q8_hat[m * k + j];
                }
                ref_f64[m * n + r] = sf as f32;
                ref_q8[m * n + r] = sq as f32;
            }
        }

        {
            let mut wp = dev_w.as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut m4 = 4i32;
            let mut ni = n as i32;
            let mut ki = k as i32;
            // SAFETY: dev_w, dev_x, dev_y satisfy k_gemv_q6_k_f32 ABI for M=4.
            unsafe {
                kernels.gemv_q6_k_f32.launch(
                    (div_ceil(n, 4), 4, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_y = vec![0.0f32; 4 * n];
            dev_y.download_at_async(0, &mut h_y, stream)?;
            stream.synchronize()?;
            let rel_f32 = RuntimeSelfTest::rel_diff(&ref_f64[..4 * n], &h_y);
            eprintln!("[q6k-check] k_gemv_q6_k_f32(M=4) rel_l2={rel_f32:.7}");
            assert!(rel_f32 < 1e-5, "k_gemv_q6_k_f32 rel_l2={rel_f32}");
        }

        {
            let mut wp = dev_w.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut ni = n as i32;
            let mut ki = k as i32;
            // SAFETY: dev_w, dev_xq, dev_y satisfy k_gemv_q6_k_q8_1_m1 ABI.
            unsafe {
                kernels.gemv_q6_k_q8_1_m1.launch(
                    (div_ceil(n, 16), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_y = vec![0.0f32; n];
            dev_y.download_at_async(0, &mut h_y, stream)?;
            stream.synchronize()?;
            let rel_q = RuntimeSelfTest::rel_diff(&ref_q8[..n], &h_y);
            let rel_f = RuntimeSelfTest::rel_diff(&ref_f64[..n], &h_y);
            eprintln!("[q6k-check] k_gemv_q6_k_q8_1_m1 rel_q8={rel_q:.6} rel_f64={rel_f:.5}");
            assert!(rel_q < 1e-4 && rel_f < 0.015, "k_gemv_q6_k_q8_1_m1 rel_q8={rel_q} rel_f64={rel_f}");
        }

        for m_test in [1usize, 4usize, 8usize] {
            let mut wp = dev_w.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut mi = m_test as i32;
            let mut ni = n as i32;
            let mut ki = k as i32;
            // SAFETY: dev_w, dev_xq, dev_y satisfy k_gemv_q6_k_q8_1 ABI for M=m_test.
            unsafe {
                kernels.gemv_q6_k_q8_1.launch(
                    (div_ceil(n, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_y = vec![0.0f32; m_test * n];
            dev_y.download_at_async(0, &mut h_y, stream)?;
            stream.synchronize()?;
            let rel_q = RuntimeSelfTest::rel_diff(&ref_q8[..m_test * n], &h_y);
            let rel_f = RuntimeSelfTest::rel_diff(&ref_f64[..m_test * n], &h_y);
            eprintln!("[q6k-check] k_gemv_q6_k_q8_1(M={m_test}) rel_q8={rel_q:.6} rel_f64={rel_f:.5}");
            assert!(rel_q < 1e-4 && rel_f < 0.015, "k_gemv_q6_k_q8_1(M={m_test}) rel_q8={rel_q} rel_f64={rel_f}");
        }
    }

    {
        let ng = 8usize;
        let out_g = 16usize;
        let in_g = 512usize;
        let tot_out = ng * out_g;
        let tot_in = ng * in_g;
        let m_max = 4usize;

        let x_all: Vec<f32> = (0..m_max * tot_in)
            .map(|i| (((i * 29 + 11) as f32) * 0.017).cos() * 0.95)
            .collect();
        let dev_x = ctx.alloc_bytes(x_all.len() * 4)?;
        let dev_xq = ctx.alloc_bytes(m_max * (tot_in >> 5) * BLOCK_Q8_1_BYTES)?;
        let dev_y = ctx.alloc_bytes(m_max * tot_out * 4)?;
        dev_x.upload_async(&x_all, stream)?;
        launch_quantize_q8_1(kernels, stream, dev_x.as_device_ptr(), dev_xq.as_device_ptr(), m_max, tot_in)?;
        let mut raw_q8 = vec![0u8; m_max * (tot_in >> 5) * BLOCK_Q8_1_BYTES];
        dev_xq.download_at_async(0, &mut raw_q8, stream)?;
        stream.synchronize()?;
        let x_q8_hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&x_all, &raw_q8)?;

        let nb256 = in_g / QK_K;
        let mut w_q6 = vec![0u8; tot_out * nb256 * 210];
        for b in 0..(tot_out * nb256) {
            let blk = &mut w_q6[b * 210..(b + 1) * 210];
            for byte in &mut blk[0..192] {
                *byte = (next_u64() >> 56) as u8;
            }
            for s in &mut blk[192..208] {
                let v = ((next_u64() >> 56) as i8).clamp(-55, 55);
                *s = v as u8;
            }
            let dh = f16_scales[((next_u64() >> 61) & 7) as usize].to_le_bytes();
            blk[208] = dh[0];
            blk[209] = dh[1];
        }
        let mut w_q6_f32 = vec![0.0f32; tot_out * in_g];
        for r in 0..tot_out {
            dequantize_row_q6_k(
                &w_q6[r * nb256 * 210..(r + 1) * nb256 * 210],
                &mut w_q6_f32[r * in_g..(r + 1) * in_g],
            );
        }
        let mut ref_q6_f = vec![0.0f32; m_max * tot_out];
        let mut ref_q6_q = vec![0.0f32; m_max * tot_out];
        for m in 0..m_max {
            for g in 0..ng {
                let x_off = (m * ng + g) * in_g;
                for r in 0..out_g {
                    let oi = g * out_g + r;
                    let mut sf = 0.0f64;
                    let mut sq = 0.0f64;
                    for j in 0..in_g {
                        let wv = w_q6_f32[oi * in_g + j] as f64;
                        sf += wv * (x_all[x_off + j] as f64);
                        sq += wv * x_q8_hat[x_off + j];
                    }
                    ref_q6_f[m * tot_out + oi] = sf as f32;
                    ref_q6_q[m * tot_out + oi] = sq as f32;
                }
            }
        }
        let dev_wq6 = ctx.alloc_bytes(w_q6.len())?;
        dev_wq6.upload_async(&w_q6, stream)?;
        {
            let mut wp = dev_wq6.as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut mi = m_max as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            // SAFETY: dev_wq6, dev_x, dev_y satisfy k_grouped_gemv_q6_k_f32 ABI.
            unsafe {
                kernels.grouped_gemv_q6_k_f32.launch(
                    (div_ceil(tot_out, 4), m_max as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hy = vec![0.0f32; m_max * tot_out];
            dev_y.download_at_async(0, &mut hy, stream)?;
            stream.synchronize()?;
            let rel = RuntimeSelfTest::rel_diff(&ref_q6_f, &hy);
            eprintln!("[woa-check] grouped Q6_K f32(M=4) rel_l2={rel:.7}");
            assert!(rel < 1e-5, "grouped Q6_K f32 rel_l2={rel}");
        }
        for mt in [1usize, 4usize] {
            let mut wp = dev_wq6.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut mi = mt as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            // SAFETY: dev_wq6, dev_xq, dev_y satisfy k_grouped_gemv_q6_k_q8_1 ABI.
            unsafe {
                kernels.grouped_gemv_q6_k_q8_1.launch(
                    (div_ceil(tot_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hy = vec![0.0f32; mt * tot_out];
            dev_y.download_at_async(0, &mut hy, stream)?;
            stream.synchronize()?;
            let rel_q = RuntimeSelfTest::rel_diff(&ref_q6_q[..mt * tot_out], &hy);
            let rel_f = RuntimeSelfTest::rel_diff(&ref_q6_f[..mt * tot_out], &hy);
            eprintln!("[woa-check] grouped Q6_K q8_1(M={mt}) rel_q8={rel_q:.6} rel_f64={rel_f:.5}");
            assert!(rel_q < 1e-4 && rel_f < 0.015, "grouped Q6_K q8_1(M={mt}) rel_q8={rel_q} rel_f64={rel_f}");
        }

        let nb32 = in_g / 32;
        let mut w_q8_aos = vec![0u8; tot_out * nb32 * 34];
        for b in 0..(tot_out * nb32) {
            let blk = &mut w_q8_aos[b * 34..(b + 1) * 34];
            let dh = f16_scales[((next_u64() >> 61) & 7) as usize].to_le_bytes();
            blk[0] = dh[0];
            blk[1] = dh[1];
            for q in &mut blk[2..34] {
                *q = ((next_u64() >> 56) as i8).clamp(-120, 120) as u8;
            }
        }
        let grp_blks = out_g * nb32;
        let grp_bytes = grp_blks * 34;
        let mut w_q8_gsoa = vec![0u8; w_q8_aos.len()];
        for g in 0..ng {
            let src_g = &w_q8_aos[g * grp_bytes..(g + 1) * grp_bytes];
            let dst_g = &mut w_q8_gsoa[g * grp_bytes..(g + 1) * grp_bytes];
            let (qs_out, d_out) = dst_g.split_at_mut(grp_blks * 32);
            for b in 0..grp_blks {
                let s = &src_g[b * 34..(b + 1) * 34];
                d_out[b * 2..b * 2 + 2].copy_from_slice(&s[0..2]);
                qs_out[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
            }
        }
        let mut w_q8_f32 = vec![0.0f32; tot_out * in_g];
        for r in 0..tot_out {
            dequantize_row_q8_0(
                &w_q8_aos[r * nb32 * 34..(r + 1) * nb32 * 34],
                &mut w_q8_f32[r * in_g..(r + 1) * in_g],
            );
        }
        let mut ref_q8_f = vec![0.0f32; m_max * tot_out];
        let mut ref_q8_q = vec![0.0f32; m_max * tot_out];
        for m in 0..m_max {
            for g in 0..ng {
                let x_off = (m * ng + g) * in_g;
                for r in 0..out_g {
                    let oi = g * out_g + r;
                    let mut sf = 0.0f64;
                    let mut sq = 0.0f64;
                    for j in 0..in_g {
                        let wv = w_q8_f32[oi * in_g + j] as f64;
                        sf += wv * (x_all[x_off + j] as f64);
                        sq += wv * x_q8_hat[x_off + j];
                    }
                    ref_q8_f[m * tot_out + oi] = sf as f32;
                    ref_q8_q[m * tot_out + oi] = sq as f32;
                }
            }
        }
        let dev_wq8_aos = ctx.alloc_bytes(w_q8_aos.len())?;
        let dev_wq8_soa = ctx.alloc_bytes(w_q8_gsoa.len())?;
        dev_wq8_aos.upload_async(&w_q8_aos, stream)?;
        dev_wq8_soa.upload_async(&w_q8_gsoa, stream)?;

        for (label, dev_buf, f32_fn, q8_fn) in [
            (
                "Q8_0 AoS",
                &dev_wq8_aos,
                &kernels.grouped_gemv_q8_0_f32,
                &kernels.grouped_gemv_q8_0_q8_1,
            ),
            (
                "Q8_0 gSoA",
                &dev_wq8_soa,
                &kernels.grouped_gemv_q8_0_soa_f32,
                &kernels.grouped_gemv_q8_0_soa_q8_1_mt,
            ),
        ] {
            let mut wp = dev_buf.as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut mi = m_max as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            // SAFETY: dev_buf, dev_x, dev_y satisfy grouped Q8_0 f32 GEMV ABI.
            unsafe {
                f32_fn.launch(
                    (div_ceil(tot_out, 4), m_max as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hy = vec![0.0f32; m_max * tot_out];
            dev_y.download_at_async(0, &mut hy, stream)?;
            stream.synchronize()?;
            let rel_f32 = RuntimeSelfTest::rel_diff(&ref_q8_f, &hy);
            eprintln!("[woa-check] grouped {label} f32(M=4) rel_l2={rel_f32:.7}");
            assert!(rel_f32 < 1e-5, "grouped {label} f32 rel_l2={rel_f32}");

            for mt in [1usize, 4usize] {
                let mut wp = dev_buf.as_device_ptr();
                let mut xq = dev_xq.as_device_ptr();
                let mut yp = dev_y.as_device_ptr();
                let mut mi = mt as i32;
                // SAFETY: dev_buf, dev_xq, dev_y satisfy grouped Q8_0 Q8_1 GEMV ABI.
                unsafe {
                    q8_fn.launch(
                        (div_ceil(tot_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                let mut hy = vec![0.0f32; mt * tot_out];
                dev_y.download_at_async(0, &mut hy, stream)?;
                stream.synchronize()?;
                let rel_q = RuntimeSelfTest::rel_diff(&ref_q8_q[..mt * tot_out], &hy);
                let rel_f = RuntimeSelfTest::rel_diff(&ref_q8_f[..mt * tot_out], &hy);
                eprintln!("[woa-check] grouped {label} q8_1(M={mt}) rel_q8={rel_q:.6} rel_f64={rel_f:.5}");
                assert!(rel_q < 1e-4 && rel_f < 0.015, "grouped {label} q8_1(M={mt}) rel_q8={rel_q} rel_f64={rel_f}");
            }
        }

        {
            let mut wp = dev_wq8_soa.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut m4 = 4i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            // SAFETY: dev_wq8_soa holds per-group SoA Q8_0 with even out_g, matching k_grouped_gemv_q8_0_soa_q8_1_mt_2rows ABI.
            unsafe {
                kernels.grouped_gemv_q8_0_soa_q8_1_mt_2rows.launch(
                    (div_ceil(tot_out, 8), 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hy = vec![0.0f32; 4 * tot_out];
            dev_y.download_at_async(0, &mut hy, stream)?;
            stream.synchronize()?;
            let rel_q = RuntimeSelfTest::rel_diff(&ref_q8_q, &hy);
            eprintln!("[woa-check] grouped Q8_0 gSoA mt_2rows(M=4) rel_q8={rel_q:.6}");
            assert!(rel_q < 1e-4, "grouped Q8_0 gSoA mt_2rows rel_q8={rel_q}");
        }

        {
            let dev_f16 = ctx.alloc_bytes(tot_out * in_g * 2)?;
            let mut row_off_i = 0i32;
            let mut og_i = out_g as i32;
            let mut n_sub_i = out_g as i32;
            let mut ig_i = in_g as i32;
            for g in 0..ng {
                let mut wp = dev_wq8_soa.as_device_ptr() + (g * grp_bytes) as u64;
                let mut dp = dev_f16.as_device_ptr() + (g * out_g * in_g * 2) as u64;
                // SAFETY: each per-group slice g holds out_g * nb32 SoA Q8_0 blocks and dp holds out_g * in_g f16s.
                unsafe {
                    kernels.dequant_q8_0_soa_f16.launch(
                        (div_ceil(out_g * nb32, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut dp as *mut _ as *mut c_void,
                            &mut row_off_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut n_sub_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            let mut h_f16 = vec![0u16; tot_out * in_g];
            dev_f16.download_at_async(0, &mut h_f16, stream)?;
            stream.synchronize()?;
            let gpu_f32: Vec<f32> = h_f16.iter().map(|&h| f16_to_f32(h)).collect();
            let rel_deq = RuntimeSelfTest::rel_diff(&w_q8_f32, &gpu_f32);
            eprintln!("[woa-check] grouped Q8_0 gSoA dequant_f16 rel_l2={rel_deq:.6}");
            assert!(rel_deq < 1e-3, "grouped Q8_0 gSoA dequant_f16 rel_l2={rel_deq}");
        }
    }
    Ok(())
}

fn verify_q3k_moe_kernels_on(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Kernels,
) -> Result<(), String> {
    let mut seed = 0x33a9_f17c_89ab_cdefu64;
    let mut next_u64 = || -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let f16_scales: [u16; 8] = [
        0x2e00, 0x3000, 0x3200, 0x3400, 0xae00, 0xb000, 0xb200, 0x2c00,
    ];
    let mut gen_q3k_mat = |n_out: usize, k_in: usize| -> Vec<u8> {
        let nb = k_in / QK_K;
        let mut raw = vec![0u8; n_out * nb * BLOCK_Q3_K_BYTES];
        for b in 0..(n_out * nb) {
            let blk = &mut raw[b * BLOCK_Q3_K_BYTES..(b + 1) * BLOCK_Q3_K_BYTES];
            for byte in &mut blk[0..108] {
                *byte = (next_u64() >> 56) as u8;
            }
            let dh = f16_scales[((next_u64() >> 61) & 7) as usize].to_le_bytes();
            blk[108] = dh[0];
            blk[109] = dh[1];
        }
        raw
    };

    let ff_exp = 512usize;
    let d = 768usize;
    let clamp = 7.0f32;
    let nb_d = d / QK_K;
    let nb_ff = ff_exp / QK_K;

    let mat_g = gen_q3k_mat(ff_exp, d);
    let mat_u = gen_q3k_mat(ff_exp, d);
    let mat_d = gen_q3k_mat(d, ff_exp);

    let dev_g_aos = ctx.alloc_bytes(mat_g.len())?;
    let dev_u_aos = ctx.alloc_bytes(mat_u.len())?;
    let dev_d_aos = ctx.alloc_bytes(mat_d.len())?;
    dev_g_aos.upload_async(&mat_g, stream)?;
    dev_u_aos.upload_async(&mat_u, stream)?;
    dev_d_aos.upload_async(&mat_d, stream)?;

    let max_mat_bytes = mat_g.len().max(mat_d.len());
    let dev_oop_scratch = ctx.alloc_bytes(max_mat_bytes)?;
    let dev_g_soa = ctx.alloc_bytes(mat_g.len())?;
    let dev_u_soa = ctx.alloc_bytes(mat_u.len())?;
    let dev_d_soa = ctx.alloc_bytes(mat_d.len())?;
    dev_g_soa.upload_async(&mat_g, stream)?;
    dev_u_soa.upload_async(&mat_u, stream)?;
    dev_d_soa.upload_async(&mat_d, stream)?;
    Dsv41Runtime::launch_repack_iq_soa(
        kernels,
        GgmlType::Q3_K,
        dev_g_soa.as_device_ptr(),
        ff_exp,
        d,
        Some(&dev_oop_scratch),
        stream,
    )?;
    Dsv41Runtime::launch_repack_iq_soa(
        kernels,
        GgmlType::Q3_K,
        dev_u_soa.as_device_ptr(),
        ff_exp,
        d,
        Some(&dev_oop_scratch),
        stream,
    )?;
    Dsv41Runtime::launch_repack_iq_soa(
        kernels,
        GgmlType::Q3_K,
        dev_d_soa.as_device_ptr(),
        d,
        ff_exp,
        Some(&dev_oop_scratch),
        stream,
    )?;

    for (tag, raw, dev_soa, n_out, k_in) in [
        ("gate", &mat_g, &dev_g_soa, ff_exp, d),
        ("down", &mat_d, &dev_d_soa, d, ff_exp),
    ] {
        let nb = k_in / QK_K;
        let ng = r4_n_groups(n_out);
        let mut r4_blocks = vec![BlockQ3KR4::default(); ng * nb];
        // SAFETY: raw holds n_out * nb * 110 bytes and r4_blocks holds ng * nb BlockQ3KR4 entries.
        unsafe {
            repack_q3_k_r4_range(raw, n_out, nb, r4_blocks.as_mut_ptr(), 0, ng);
        }
        let r4_byte_len = r4_blocks.len() * core::mem::size_of::<BlockQ3KR4>();
        // SAFETY: BlockQ3KR4 is repr(C) plain-old-data; viewing as immutable byte slice is valid.
        let r4_bytes = unsafe {
            core::slice::from_raw_parts(r4_blocks.as_ptr() as *const u8, r4_byte_len)
        };
        let dev_r4 = ctx.alloc_bytes(r4_bytes.len())?;
        let dev_soa_from_r4 = ctx.alloc_bytes(raw.len())?;
        dev_r4.upload_async(r4_bytes, stream)?;
        let mut sp = dev_r4.as_device_ptr();
        let mut dp = dev_soa_from_r4.as_device_ptr();
        let mut ni = n_out as i32;
        let mut ki = k_in as i32;
        // SAFETY: dev_r4 holds packed BlockQ3KR4 and dev_soa_from_r4 is disjoint SoA16 output.
        unsafe {
            kernels.repack_r4_to_soa16_q3_k.launch(
                ((n_out >> 4) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut sp as *mut _ as *mut c_void,
                    &mut dp as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                    &mut ki as *mut _ as *mut c_void,
                ],
            )?;
        }
        let mut h_soa_raw = vec![0u8; raw.len()];
        let mut h_soa_r4 = vec![0u8; raw.len()];
        dev_soa.download_at_async(0, &mut h_soa_raw, stream)?;
        dev_soa_from_r4.download_at_async(0, &mut h_soa_r4, stream)?;
        stream.synchronize()?;
        assert_eq!(
            h_soa_raw, h_soa_r4,
            "Q3_K repack_r4_to_soa16 != repack_q3_k_soa16_oop on {tag}"
        );
        eprintln!("[q3k-check] repack R4->SoA16 vs raw->SoA16 ({tag} {n_out}x{k_in}) BIT-EXACT");
    }

    let mut ref_g_deq = vec![0.0f32; ff_exp * d];
    for r in 0..ff_exp {
        dequantize_row_q3_k(
            &mat_g[r * nb_d * BLOCK_Q3_K_BYTES..(r + 1) * nb_d * BLOCK_Q3_K_BYTES],
            &mut ref_g_deq[r * d..(r + 1) * d],
        );
    }
    let mut ref_u_deq = vec![0.0f32; ff_exp * d];
    for r in 0..ff_exp {
        dequantize_row_q3_k(
            &mat_u[r * nb_d * BLOCK_Q3_K_BYTES..(r + 1) * nb_d * BLOCK_Q3_K_BYTES],
            &mut ref_u_deq[r * d..(r + 1) * d],
        );
    }
    let mut ref_d_deq = vec![0.0f32; d * ff_exp];
    for r in 0..d {
        dequantize_row_q3_k(
            &mat_d[r * nb_ff * BLOCK_Q3_K_BYTES..(r + 1) * nb_ff * BLOCK_Q3_K_BYTES],
            &mut ref_d_deq[r * ff_exp..(r + 1) * ff_exp],
        );
    }

    {
        let dev_f16_aos = ctx.alloc_bytes(ff_exp * d * 2)?;
        let dev_f16_soa = ctx.alloc_bytes(ff_exp * d * 2)?;
        let mut wp_a = dev_g_aos.as_device_ptr();
        let mut dp_a = dev_f16_aos.as_device_ptr();
        let mut wp_s = dev_g_soa.as_device_ptr();
        let mut dp_s = dev_f16_soa.as_device_ptr();
        let mut ni = ff_exp as i32;
        let mut ki = d as i32;
        // SAFETY: dev_g_aos / dev_g_soa and f16 staging outputs satisfy Q3_K dequant ABIs.
        unsafe {
            kernels.dequant_q3_k_f16.launch(
                (div_ceil(ff_exp * nb_d, 8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut wp_a as *mut _ as *mut c_void,
                    &mut dp_a as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                    &mut ki as *mut _ as *mut c_void,
                ],
            )?;
            kernels.dequant_q3_k_soa16_f16.launch(
                (div_ceil((ff_exp >> 4) * nb_d, 8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut wp_s as *mut _ as *mut c_void,
                    &mut dp_s as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                    &mut ki as *mut _ as *mut c_void,
                ],
            )?;
        }
        let mut h_aos = vec![0u16; ff_exp * d];
        let mut h_soa = vec![0u16; ff_exp * d];
        dev_f16_aos.download_at_async(0, &mut h_aos, stream)?;
        dev_f16_soa.download_at_async(0, &mut h_soa, stream)?;
        stream.synchronize()?;
        assert_eq!(h_aos, h_soa, "Q3_K dequant_soa16_f16 != dequant_f16");
        let gpu_f32: Vec<f32> = h_aos.iter().map(|&h| f16_to_f32(h)).collect();
        let rel = RuntimeSelfTest::rel_diff(&ref_g_deq, &gpu_f32);
        eprintln!("[q3k-check] dequant_f16 AoS==SoA16 BIT-EXACT, vs ref rel_l2={rel:.6}");
        assert!(rel < 1e-3, "Q3_K dequant_f16 rel_l2={rel}");
    }

    let max_m = 8usize;
    let x_all: Vec<f32> = (0..max_m * d)
        .map(|i| (((i * 19 + 5) as f32) * 0.021).sin() * 1.1)
        .collect();
    let dev_x = ctx.alloc_bytes(x_all.len() * 4)?;
    let dev_xq = ctx.alloc_bytes(max_m * (d >> 5) * BLOCK_Q8_1_BYTES)?;
    dev_x.upload_async(&x_all, stream)?;
    launch_quantize_q8_1(kernels, stream, dev_x.as_device_ptr(), dev_xq.as_device_ptr(), max_m, d)?;
    let mut raw_q8 = vec![0u8; max_m * (d >> 5) * BLOCK_Q8_1_BYTES];
    dev_xq.download_at_async(0, &mut raw_q8, stream)?;
    stream.synchronize()?;
    let x_q8_hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&x_all, &raw_q8)?;

    let mut ref_g_f64 = vec![0.0f32; max_m * ff_exp];
    let mut ref_g_q8 = vec![0.0f32; max_m * ff_exp];
    for m in 0..max_m {
        for r in 0..ff_exp {
            let mut sf = 0.0f64;
            let mut sq = 0.0f64;
            for j in 0..d {
                let wv = ref_g_deq[r * d + j] as f64;
                sf += wv * (x_all[m * d + j] as f64);
                sq += wv * x_q8_hat[m * d + j];
            }
            ref_g_f64[m * ff_exp + r] = sf as f32;
            ref_g_q8[m * ff_exp + r] = sq as f32;
        }
    }

    {
        let dev_y_aos = ctx.alloc_bytes(max_m * ff_exp * 4)?;
        let dev_y_soa = ctx.alloc_bytes(max_m * ff_exp * 4)?;
        for m_test in [1usize, 4usize, 8usize] {
            let mut wp_a = dev_g_aos.as_device_ptr();
            let mut wp_s = dev_g_soa.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut ya = dev_y_aos.as_device_ptr();
            let mut ys = dev_y_soa.as_device_ptr();
            let mut mi = m_test as i32;
            let mut ni = ff_exp as i32;
            let mut ki = d as i32;
            // SAFETY: dev_g_aos/dev_g_soa, dev_xq, and output buffers satisfy Q3_K GEMV ABIs.
            unsafe {
                kernels.gemv_q3_k_q8_1.launch(
                    (div_ceil(ff_exp, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp_a as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut ya as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
                kernels.gemv_q3_k_soa16_q8_1.launch(
                    (div_ceil(ff_exp, 128), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp_s as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut ys as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut ha = vec![0.0f32; m_test * ff_exp];
            let mut hs = vec![0.0f32; m_test * ff_exp];
            dev_y_aos.download_at_async(0, &mut ha, stream)?;
            dev_y_soa.download_at_async(0, &mut hs, stream)?;
            stream.synchronize()?;
            let rel_a_q8 = RuntimeSelfTest::rel_diff(&ref_g_q8[..m_test * ff_exp], &ha);
            let rel_a_f64 = RuntimeSelfTest::rel_diff(&ref_g_f64[..m_test * ff_exp], &ha);
            let rel_s_q8 = RuntimeSelfTest::rel_diff(&ref_g_q8[..m_test * ff_exp], &hs);
            let rel_as = RuntimeSelfTest::rel_diff(&ha, &hs);
            eprintln!("[q3k-check] gemv(M={m_test}) AoS rel_q8={rel_a_q8:.6} rel_f64={rel_a_f64:.5} | SoA16 rel_q8={rel_s_q8:.6} AoS_vs_SoA={rel_as:.7}");
            assert!(
                rel_a_q8 < 1e-4 && rel_a_f64 < 0.015 && rel_s_q8 < 1e-4 && rel_as < 1e-5,
                "Q3_K gemv(M={m_test}) mismatch"
            );
        }
    }

    let mut cpu_swiglu_m = vec![0.0f32; 4 * ff_exp];
    let mut cpu_moe_f64_m = vec![0.0f32; 4 * d];
    for m in 0..4 {
        for r in 0..ff_exp {
            let mut sg = 0.0f64;
            let mut su = 0.0f64;
            for j in 0..d {
                let xq_v = x_q8_hat[m * d + j];
                sg += (ref_g_deq[r * d + j] as f64) * xq_v;
                su += (ref_u_deq[r * d + j] as f64) * xq_v;
            }
            let gf = sg as f32;
            let uf = su as f32;
            let silu = (gf / (1.0f32 + (-gf).exp())).min(clamp);
            let uc = uf.clamp(-clamp, clamp);
            cpu_swiglu_m[m * ff_exp + r] = silu * uc;
        }
        for r in 0..d {
            let mut sd = 0.0f64;
            for j in 0..ff_exp {
                sd += (ref_d_deq[r * ff_exp + j] as f64) * (cpu_swiglu_m[m * ff_exp + j] as f64);
            }
            cpu_moe_f64_m[m * d + r] = sd as f32;
        }
    }

    let dev_mid_f32 = ctx.alloc_bytes(6 * ff_exp * 4)?;
    let dev_mid_q8 = ctx.alloc_bytes(8 * (ff_exp >> 5) * BLOCK_Q8_1_BYTES)?;
    let dev_tmp_down = ctx.alloc_bytes(6 * d * 4)?;
    let dev_out_aos = ctx.alloc_bytes(4 * d * 4)?;
    let dev_out_soa = ctx.alloc_bytes(4 * d * 4)?;

    let mut h1_aos = Vec::new();
    for (n_hits, wts) in [(1usize, [1.0f32; 6]), (6usize, [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6])] {
        dev_out_aos.memset_zero_async(0, d * 4, stream)?;
        dev_out_soa.memset_zero_async(0, d * 4, stream)?;
        let ga = dev_g_aos.as_device_ptr();
        let ua = dev_u_aos.as_device_ptr();
        let da = dev_d_aos.as_device_ptr();
        let gs = dev_g_soa.as_device_ptr();
        let us = dev_u_soa.as_device_ptr();
        let ds = dev_d_soa.as_device_ptr();
        let (mut ga0, mut ga1, mut ga2, mut ga3, mut ga4, mut ga5) = (ga, ga, ga, ga, ga, ga);
        let (mut ua0, mut ua1, mut ua2, mut ua3, mut ua4, mut ua5) = (ua, ua, ua, ua, ua, ua);
        let (mut da0, mut da1, mut da2, mut da3, mut da4, mut da5) = (da, da, da, da, da, da);
        let (mut gs0, mut gs1, mut gs2, mut gs3, mut gs4, mut gs5) = (gs, gs, gs, gs, gs, gs);
        let (mut us0, mut us1, mut us2, mut us3, mut us4, mut us5) = (us, us, us, us, us, us);
        let (mut ds0, mut ds1, mut ds2, mut ds3, mut ds4, mut ds5) = (ds, ds, ds, ds, ds, ds);
        let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5) =
            (wts[0], wts[1], wts[2], wts[3], wts[4], wts[5]);
        let mut xq = dev_xq.as_device_ptr();
        let mut mid_f = dev_mid_f32.as_device_ptr();
        let mut mid_q = dev_mid_q8.as_device_ptr();
        let mut tmp_d = dev_tmp_down.as_device_ptr();
        let mut dst_a = dev_out_aos.as_device_ptr();
        let mut dst_s = dev_out_soa.as_device_ptr();
        let mut nh_i = n_hits as i32;
        let mut ff_i = ff_exp as i32;
        let mut d_i = d as i32;
        let mut cl = clamp;

        // SAFETY: AoS Q3_K expert buffers and scratch match k_moe6_q3_k_gate_up_swiglu and k_moe6_q3_k_down_add ABIs.
        unsafe {
            kernels.moe6_q3_k_gate_up_swiglu.launch(
                (div_ceil(ff_exp, 8), n_hits as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut ga0 as *mut _ as *mut c_void, &mut ga1 as *mut _ as *mut c_void, &mut ga2 as *mut _ as *mut c_void,
                    &mut ga3 as *mut _ as *mut c_void, &mut ga4 as *mut _ as *mut c_void, &mut ga5 as *mut _ as *mut c_void,
                    &mut ua0 as *mut _ as *mut c_void, &mut ua1 as *mut _ as *mut c_void, &mut ua2 as *mut _ as *mut c_void,
                    &mut ua3 as *mut _ as *mut c_void, &mut ua4 as *mut _ as *mut c_void, &mut ua5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut mid_f as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )?;
        }
        launch_quantize_q8_1(kernels, stream, mid_f, mid_q, n_hits, ff_exp)?;
        // SAFETY: AoS Q3_K down pointers, mid_q8, and dst_a satisfy k_moe6_q3_k_down_add ABI.
        unsafe {
            kernels.moe6_q3_k_down_add.launch(
                (div_ceil(d, 16), n_hits as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut da0 as *mut _ as *mut c_void, &mut da1 as *mut _ as *mut c_void, &mut da2 as *mut _ as *mut c_void,
                    &mut da3 as *mut _ as *mut c_void, &mut da4 as *mut _ as *mut c_void, &mut da5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut mid_q as *mut _ as *mut c_void, &mut dst_a as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                ],
            )?;
        }

        let gu_grid = (n_hits * (ff_exp >> 6)).min(272).max(1) as u32;
        let dn_grid = (n_hits * div_ceil(d, 128) as usize).min(272).max(1) as u32;
        // SAFETY: SoA16 Q3_K expert buffers and scratch match moe6_q3_k_soa16 + reduce_add ABIs.
        unsafe {
            kernels.moe6_q3_k_soa16_gate_up_swiglu_q8.launch(
                (gu_grid, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut gs0 as *mut _ as *mut c_void, &mut gs1 as *mut _ as *mut c_void, &mut gs2 as *mut _ as *mut c_void,
                    &mut gs3 as *mut _ as *mut c_void, &mut gs4 as *mut _ as *mut c_void, &mut gs5 as *mut _ as *mut c_void,
                    &mut us0 as *mut _ as *mut c_void, &mut us1 as *mut _ as *mut c_void, &mut us2 as *mut _ as *mut c_void,
                    &mut us3 as *mut _ as *mut c_void, &mut us4 as *mut _ as *mut c_void, &mut us5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut mid_q as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )?;
            kernels.moe6_q3_k_soa16_down_p4.launch(
                (dn_grid, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut ds0 as *mut _ as *mut c_void, &mut ds1 as *mut _ as *mut c_void, &mut ds2 as *mut _ as *mut c_void,
                    &mut ds3 as *mut _ as *mut c_void, &mut ds4 as *mut _ as *mut c_void, &mut ds5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut mid_q as *mut _ as *mut c_void, &mut tmp_d as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                ],
            )?;
            kernels.moe6_reduce_add.launch(
                (div_ceil(d >> 2, 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut dst_s as *mut _ as *mut c_void,
                    &mut tmp_d as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )?;
        }

        let mut ha = vec![0.0f32; d];
        let mut hs = vec![0.0f32; d];
        dev_out_aos.download_at_async(0, &mut ha, stream)?;
        dev_out_soa.download_at_async(0, &mut hs, stream)?;
        stream.synchronize()?;
        let rel_as = RuntimeSelfTest::rel_diff(&ha, &hs);
        if n_hits == 1 {
            let rel_cpu = RuntimeSelfTest::rel_diff(&cpu_moe_f64_m[..d], &ha);
            eprintln!("[q3k-check] moe6(h=1) AoS_vs_SoA={rel_as:.7} vs_cpu_f64={rel_cpu:.5}");
            assert!(rel_as < 1e-4 && rel_cpu < 0.02, "Q3_K moe6(h=1) mismatch");
            h1_aos = ha;
        } else {
            let ref6: Vec<f32> = h1_aos.iter().map(|&v| v * 2.1).collect();
            let rel_a6 = RuntimeSelfTest::rel_diff(&ref6, &ha);
            let rel_s6 = RuntimeSelfTest::rel_diff(&ref6, &hs);
            eprintln!("[q3k-check] moe6(h=6) AoS_vs_2.1x={rel_a6:.7} SoA_vs_2.1x={rel_s6:.7} AoS_vs_SoA={rel_as:.7}");
            assert!(rel_a6 < 1e-4 && rel_s6 < 1e-4 && rel_as < 1e-4, "Q3_K moe6(h=6) mismatch");
        }
    }

    {
        let descs_aos = [
            MoeGroupDesc {
                gate_ptr: dev_g_aos.as_device_ptr(),
                up_ptr: dev_u_aos.as_device_ptr(),
                down_ptr: dev_d_aos.as_device_ptr(),
                m_cnt: 4,
                mid_base: 0,
                tok_ids: [0, 1, 2, 3],
                weights: [0.4, 0.5, 0.6, 0.7],
            },
            MoeGroupDesc {
                gate_ptr: dev_g_aos.as_device_ptr(),
                up_ptr: dev_u_aos.as_device_ptr(),
                down_ptr: dev_d_aos.as_device_ptr(),
                m_cnt: 2,
                mid_base: 4,
                tok_ids: [0, 2, 0, 0],
                weights: [0.3, 0.2, 0.0, 0.0],
            },
        ];
        let descs_soa = [
            MoeGroupDesc {
                gate_ptr: dev_g_soa.as_device_ptr(),
                up_ptr: dev_u_soa.as_device_ptr(),
                down_ptr: dev_d_soa.as_device_ptr(),
                m_cnt: 4,
                mid_base: 0,
                tok_ids: [0, 1, 2, 3],
                weights: [0.4, 0.5, 0.6, 0.7],
            },
            MoeGroupDesc {
                gate_ptr: dev_g_soa.as_device_ptr(),
                up_ptr: dev_u_soa.as_device_ptr(),
                down_ptr: dev_d_soa.as_device_ptr(),
                m_cnt: 2,
                mid_base: 4,
                tok_ids: [0, 2, 0, 0],
                weights: [0.3, 0.2, 0.0, 0.0],
            },
        ];
        let d_bytes = core::mem::size_of::<MoeGroupDesc>() * 2;
        let dev_descs_aos = ctx.alloc_bytes(d_bytes)?;
        let dev_descs_soa = ctx.alloc_bytes(d_bytes)?;
        // SAFETY: descs_aos and descs_soa are repr(C) arrays live past stream.synchronize() below.
        unsafe {
            dev_descs_aos.upload_at_async_raw(0, descs_aos.as_ptr() as *const u8, d_bytes, stream)?;
            dev_descs_soa.upload_at_async_raw(0, descs_soa.as_ptr() as *const u8, d_bytes, stream)?;
        }
        dev_out_aos.memset_zero_async(0, 4 * d * 4, stream)?;
        dev_out_soa.memset_zero_async(0, 4 * d * 4, stream)?;

        let mut dp_a = dev_descs_aos.as_device_ptr();
        let mut dp_s = dev_descs_soa.as_device_ptr();
        let mut xq = dev_xq.as_device_ptr();
        let mut mid_q = dev_mid_q8.as_device_ptr();
        let mut dst_a = dev_out_aos.as_device_ptr();
        let mut dst_s = dev_out_soa.as_device_ptr();
        let mut nd_i = 2i32;
        let mut ff_i = ff_exp as i32;
        let mut d_i = d as i32;
        let mut cl = clamp;

        // SAFETY: AoS and SoA16 grouped Q3_K descriptors and scratch buffers satisfy grouped MoE ABIs.
        unsafe {
            kernels.moe_grouped_q3_k_gate_up_swiglu_q8.launch(
                ((2 * (ff_exp >> 5)).min(68).max(1) as u32, 1, 1),
                (1024, 1, 1),
                0,
                stream,
                &mut [
                    &mut dp_a as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut mid_q as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut cl as *mut _ as *mut c_void,
                ],
            )?;
            kernels.moe_grouped_q3_k_down_scatter_add.launch(
                ((2 * div_ceil(d, 8) as usize).min(272).max(1) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut dp_a as *mut _ as *mut c_void,
                    &mut mid_q as *mut _ as *mut c_void,
                    &mut dst_a as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                ],
            )?;
            kernels.moe_grouped_q3_k_soa16_gate_up_swiglu_q8.launch(
                ((2 * (ff_exp >> 6)).min(272).max(1) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut dp_s as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut mid_q as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut cl as *mut _ as *mut c_void,
                ],
            )?;
            kernels.moe_grouped_q3_k_soa16_down_scatter_add.launch(
                ((2 * div_ceil(d, 128) as usize).min(272).max(1) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut dp_s as *mut _ as *mut c_void,
                    &mut mid_q as *mut _ as *mut c_void,
                    &mut dst_s as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                ],
            )?;
        }

        let mut ha = vec![0.0f32; 4 * d];
        let mut hs = vec![0.0f32; 4 * d];
        dev_out_aos.download_at_async(0, &mut ha, stream)?;
        dev_out_soa.download_at_async(0, &mut hs, stream)?;
        stream.synchronize()?;

        let tok_w = [0.7f32, 0.5f32, 0.8f32, 0.7f32];
        let mut ref_all = vec![0.0f32; 4 * d];
        for m in 0..4 {
            for j in 0..d {
                ref_all[m * d + j] = cpu_moe_f64_m[m * d + j] * tok_w[m];
            }
        }
        let ref_t0: Vec<f32> = h1_aos.iter().map(|&v| v * 0.7).collect();
        let rel_t0 = RuntimeSelfTest::rel_diff(&ref_t0, &ha[..d]);
        let rel_as = RuntimeSelfTest::rel_diff(&ha, &hs);
        let rel_cpu = RuntimeSelfTest::rel_diff(&ref_all, &ha);
        eprintln!("[q3k-check] moe_grouped(M=4, 2 descs) tok0_vs_0.7x={rel_t0:.7} AoS_vs_SoA={rel_as:.7} vs_cpu_f64={rel_cpu:.5}");
        assert!(
            rel_t0 < 1e-4 && rel_as < 1e-4 && rel_cpu < 0.02,
            "Q3_K moe_grouped mismatch"
        );
    }
    Ok(())
}

fn verify_wave_d3_kernels_on(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Kernels,
) -> Result<(), String> {
    let mut seed = 0xd3a5_7c19_8b4e_2f01u64;
    let mut next_u64 = || -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let f16_scales: [u16; 8] = [
        0x3000, 0x3200, 0x3400, 0x3600, 0xb000, 0xb200, 0xb400, 0x2e00,
    ];

    for (n, k) in [(131usize, 256usize), (96usize, 512usize)] {
        let mut w_bf16 = vec![0u16; n * k];
        for (i, wv) in w_bf16.iter_mut().enumerate() {
            let f = (((i * 19 + 5) as f32) * 0.037).sin() * 0.85;
            *wv = (f.to_bits() >> 16) as u16;
        }
        let x: Vec<f32> = (0..k)
            .map(|j| (((j * 29 + 11) as f32) * 0.041).cos() * 1.1)
            .collect();
        let y0: Vec<f32> = (0..n)
            .map(|r| (((r * 13 + 3) as f32) * 0.07).sin() * 2.5)
            .collect();
        let mut ref_set = vec![0.0f32; n];
        let mut ref_add = vec![0.0f32; n];
        for r in 0..n {
            let mut s = 0.0f64;
            for j in 0..k {
                s += (bf16_to_f32(w_bf16[r * k + j]) as f64) * (x[j] as f64);
            }
            ref_set[r] = s as f32;
            ref_add[r] = (y0[r] as f64 + s) as f32;
        }
        let dev_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
        let dev_x = ctx.alloc_bytes(x.len() * 4)?;
        let dev_y = ctx.alloc_bytes(n * 4)?;
        dev_w.upload_async(&w_bf16, stream)?;
        dev_x.upload_async(&x, stream)?;
        dev_y.upload_async(&y0, stream)?;
        {
            let mut wp = dev_w.as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut add0 = 0i32;
            // SAFETY: dev_w, dev_x, dev_y satisfy k_gemv_bf16_f32_m1_add ABI.
            unsafe {
                kernels.gemv_bf16_f32_m1_add.launch(
                    (div_ceil(n, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                        &mut add0 as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_set = vec![0.0f32; n];
            dev_y.download_at_async(0, &mut h_set, stream)?;
            stream.synchronize()?;
            let rel_s = RuntimeSelfTest::rel_diff(&ref_set, &h_set);
            eprintln!("[wave-d3] k_gemv_bf16_f32_m1_add({n}x{k}, add=0) rel_l2={rel_s:.7}");
            assert!(rel_s < 1e-5, "k_gemv_bf16_f32_m1_add add=0 rel_l2={rel_s}");
        }
        dev_y.upload_async(&y0, stream)?;
        {
            let mut wp = dev_w.as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut add1 = 1i32;
            // SAFETY: dev_w, dev_x, dev_y satisfy k_gemv_bf16_f32_m1_add ABI with add_to_y=1.
            unsafe {
                kernels.gemv_bf16_f32_m1_add.launch(
                    (div_ceil(n, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                        &mut add1 as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_add = vec![0.0f32; n];
            dev_y.download_at_async(0, &mut h_add, stream)?;
            stream.synchronize()?;
            let rel_a = RuntimeSelfTest::rel_diff(&ref_add, &h_add);
            eprintln!("[wave-d3] k_gemv_bf16_f32_m1_add({n}x{k}, add=1) rel_l2={rel_a:.7}");
            assert!(rel_a < 1e-5, "k_gemv_bf16_f32_m1_add add=1 rel_l2={rel_a}");
        }
    }

    for (n, k) in [(97usize, 768usize), (64usize, 1536usize)] {
        let nb = k / QK_K;
        let mut w_raw = vec![0u8; n * nb * 210];
        for b in 0..(n * nb) {
            let blk = &mut w_raw[b * 210..(b + 1) * 210];
            for byte in &mut blk[0..192] {
                *byte = (next_u64() >> 56) as u8;
            }
            for s in &mut blk[192..208] {
                let v = ((next_u64() >> 56) as i8).clamp(-60, 60);
                *s = v as u8;
            }
            let dh = f16_scales[((next_u64() >> 61) & 7) as usize].to_le_bytes();
            blk[208] = dh[0];
            blk[209] = dh[1];
        }
        let mut ref_deq = vec![0.0f32; n * k];
        for r in 0..n {
            dequantize_row_q6_k(
                &w_raw[r * nb * 210..(r + 1) * nb * 210],
                &mut ref_deq[r * k..(r + 1) * k],
            );
        }
        let max_m = 8usize;
        let x_all: Vec<f32> = (0..max_m * k)
            .map(|i| (((i * 23 + 11) as f32) * 0.019).sin() * 1.1)
            .collect();
        let dev_w = ctx.alloc_bytes(w_raw.len())?;
        let dev_x = ctx.alloc_bytes(x_all.len() * 4)?;
        let dev_xq = ctx.alloc_bytes(max_m * (k >> 5) * BLOCK_Q8_1_BYTES)?;
        let dev_y = ctx.alloc_bytes(max_m * n * 4)?;
        dev_w.upload_async(&w_raw, stream)?;
        dev_x.upload_async(&x_all, stream)?;
        launch_quantize_q8_1(kernels, stream, dev_x.as_device_ptr(), dev_xq.as_device_ptr(), max_m, k)?;
        let mut raw_q8 = vec![0u8; max_m * (k >> 5) * BLOCK_Q8_1_BYTES];
        dev_xq.download_at_async(0, &mut raw_q8, stream)?;
        stream.synchronize()?;
        let x_q8_hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&x_all, &raw_q8)?;

        let mut ref_f64 = vec![0.0f32; max_m * n];
        let mut ref_q8 = vec![0.0f32; max_m * n];
        for m in 0..max_m {
            for r in 0..n {
                let mut sf = 0.0f64;
                let mut sq = 0.0f64;
                for j in 0..k {
                    let wv = ref_deq[r * k + j] as f64;
                    sf += wv * (x_all[m * k + j] as f64);
                    sq += wv * x_q8_hat[m * k + j];
                }
                ref_f64[m * n + r] = sf as f32;
                ref_q8[m * n + r] = sq as f32;
            }
        }

        {
            let mut wp = dev_w.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut ni = n as i32;
            let mut ki = k as i32;
            // SAFETY: dev_w, dev_xq, dev_y satisfy k_gemv_q6_k_q8_1_m1_splitk ABI.
            unsafe {
                kernels.gemv_q6_k_q8_1_m1_splitk.launch(
                    (n as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_y = vec![0.0f32; n];
            dev_y.download_at_async(0, &mut h_y, stream)?;
            stream.synchronize()?;
            let rel_q = RuntimeSelfTest::rel_diff(&ref_q8[..n], &h_y);
            let rel_f = RuntimeSelfTest::rel_diff(&ref_f64[..n], &h_y);
            eprintln!("[wave-d3] k_gemv_q6_k_q8_1_m1_splitk({n}x{k}) rel_q8={rel_q:.6} rel_f64={rel_f:.5}");
            assert!(
                rel_q < 1e-4 && rel_f < 0.015,
                "k_gemv_q6_k_q8_1_m1_splitk rel_q8={rel_q} rel_f64={rel_f}"
            );
        }

        for m_test in 1usize..=8usize {
            let mut wp = dev_w.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut mi = m_test as i32;
            let mut ni = n as i32;
            let mut ki = k as i32;
            // SAFETY: dev_w, dev_xq, dev_y satisfy k_gemv_q6_k_q8_1_mt_2rows ABI.
            unsafe {
                kernels.gemv_q6_k_q8_1_mt_2rows.launch(
                    (div_ceil(n, 8), 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_y = vec![0.0f32; m_test * n];
            dev_y.download_at_async(0, &mut h_y, stream)?;
            stream.synchronize()?;
            let rel_q = RuntimeSelfTest::rel_diff(&ref_q8[..m_test * n], &h_y);
            let rel_f = RuntimeSelfTest::rel_diff(&ref_f64[..m_test * n], &h_y);
            assert!(
                rel_q < 1e-4 && rel_f < 0.015,
                "k_gemv_q6_k_q8_1_mt_2rows({n}x{k}, M={m_test}) rel_q8={rel_q} rel_f64={rel_f}"
            );
        }
        eprintln!("[wave-d3] k_gemv_q6_k_q8_1_mt_2rows({n}x{k}, M=1..=8) PASS");
    }

    for (ng, out_g, in_g) in [(4usize, 19usize, 768usize), (4usize, 32usize, 512usize)] {
        let total_out = ng * out_g;
        let nb = in_g / QK_K;
        let mut w_raw = vec![0u8; total_out * nb * 210];
        for b in 0..(total_out * nb) {
            let blk = &mut w_raw[b * 210..(b + 1) * 210];
            for byte in &mut blk[0..192] {
                *byte = (next_u64() >> 56) as u8;
            }
            for s in &mut blk[192..208] {
                let v = ((next_u64() >> 56) as i8).clamp(-60, 60);
                *s = v as u8;
            }
            let dh = f16_scales[((next_u64() >> 61) & 7) as usize].to_le_bytes();
            blk[208] = dh[0];
            blk[209] = dh[1];
        }
        let mut ref_deq = vec![0.0f32; total_out * in_g];
        for r in 0..total_out {
            dequantize_row_q6_k(
                &w_raw[r * nb * 210..(r + 1) * nb * 210],
                &mut ref_deq[r * in_g..(r + 1) * in_g],
            );
        }
        let max_m = 8usize;
        let x_all: Vec<f32> = (0..max_m * ng * in_g)
            .map(|i| (((i * 17 + 5) as f32) * 0.021).sin() * 1.05)
            .collect();
        let dev_w = ctx.alloc_bytes(w_raw.len())?;
        let dev_x = ctx.alloc_bytes(x_all.len() * 4)?;
        let dev_xq = ctx.alloc_bytes(max_m * ng * (in_g >> 5) * BLOCK_Q8_1_BYTES)?;
        let dev_y = ctx.alloc_bytes(max_m * total_out * 4)?;
        dev_w.upload_async(&w_raw, stream)?;
        dev_x.upload_async(&x_all, stream)?;
        launch_quantize_q8_1(kernels, stream, dev_x.as_device_ptr(), dev_xq.as_device_ptr(), max_m * ng, in_g)?;
        let mut raw_q8 = vec![0u8; max_m * ng * (in_g >> 5) * BLOCK_Q8_1_BYTES];
        dev_xq.download_at_async(0, &mut raw_q8, stream)?;
        stream.synchronize()?;
        let x_q8_hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&x_all, &raw_q8)?;

        let mut ref_f64 = vec![0.0f32; max_m * total_out];
        let mut ref_q8 = vec![0.0f32; max_m * total_out];
        for m in 0..max_m {
            for g in 0..ng {
                for r in 0..out_g {
                    let out_idx = g * out_g + r;
                    let mut sf = 0.0f64;
                    let mut sq = 0.0f64;
                    let x_off = (m * ng + g) * in_g;
                    for j in 0..in_g {
                        let wv = ref_deq[out_idx * in_g + j] as f64;
                        sf += wv * (x_all[x_off + j] as f64);
                        sq += wv * x_q8_hat[x_off + j];
                    }
                    ref_f64[m * total_out + out_idx] = sf as f32;
                    ref_q8[m * total_out + out_idx] = sq as f32;
                }
            }
        }

        let pairs_per_group = (out_g + 1) >> 1;
        for m_test in [1usize, 2usize, 3usize, 4usize, 5usize, 8usize] {
            let mut wp = dev_w.as_device_ptr();
            let mut xq = dev_xq.as_device_ptr();
            let mut yp = dev_y.as_device_ptr();
            let mut mi = m_test as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            // SAFETY: dev_w, dev_xq, dev_y satisfy k_grouped_gemv_q6_k_q8_1_mt_2rows ABI.
            unsafe {
                kernels.grouped_gemv_q6_k_q8_1_mt_2rows.launch(
                    (div_ceil(ng * pairs_per_group, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut h_y = vec![0.0f32; m_test * total_out];
            dev_y.download_at_async(0, &mut h_y, stream)?;
            stream.synchronize()?;
            let rel_q = RuntimeSelfTest::rel_diff(&ref_q8[..m_test * total_out], &h_y);
            let rel_f = RuntimeSelfTest::rel_diff(&ref_f64[..m_test * total_out], &h_y);
            assert!(
                rel_q < 1e-4 && rel_f < 0.015,
                "k_grouped_gemv_q6_k_q8_1_mt_2rows({ng}x{out_g}x{in_g}, M={m_test}) rel_q8={rel_q} rel_f64={rel_f}"
            );
        }
        eprintln!("[wave-d3] k_grouped_gemv_q6_k_q8_1_mt_2rows({ng}x{out_g}x{in_g}) PASS");
    }

    {
        let n = 128usize;
        let k = 512usize;
        let nb32 = k >> 5;
        let total_blks = n * nb32;
        let make_q8_0_soa = |rng: &mut dyn FnMut() -> u64| -> (Vec<u8>, Vec<f32>) {
            let mut aos = vec![0u8; total_blks * 34];
            let mut soa = vec![0u8; total_blks * 34];
            let (qs_soa, d_soa) = soa.split_at_mut(total_blks * 32);
            for b in 0..total_blks {
                let dh = f16_scales[((rng() >> 61) & 7) as usize].to_le_bytes();
                aos[b * 34] = dh[0];
                aos[b * 34 + 1] = dh[1];
                d_soa[b * 2] = dh[0];
                d_soa[b * 2 + 1] = dh[1];
                for j in 0..32 {
                    let q = ((rng() >> 56) as i8).clamp(-120, 120) as u8;
                    aos[b * 34 + 2 + j] = q;
                    qs_soa[b * 32 + j] = q;
                }
            }
            let mut deq = vec![0.0f32; n * k];
            for r in 0..n {
                dequantize_row_q8_0(
                    &aos[r * nb32 * 34..(r + 1) * nb32 * 34],
                    &mut deq[r * k..(r + 1) * k],
                );
            }
            (soa, deq)
        };
        let (wg_soa, wg_deq) = make_q8_0_soa(&mut next_u64);
        let (wu_soa, wu_deq) = make_q8_0_soa(&mut next_u64);

        let max_m = 6usize;
        let clamp = 7.0f32;
        let x_all: Vec<f32> = (0..max_m * k)
            .map(|i| (((i * 29 + 3) as f32) * 0.025).sin() * 1.2)
            .collect();
        let dev_wg = ctx.alloc_bytes(wg_soa.len())?;
        let dev_wu = ctx.alloc_bytes(wu_soa.len())?;
        let dev_x = ctx.alloc_bytes(x_all.len() * 4)?;
        let dev_xq = ctx.alloc_bytes(max_m * nb32 * BLOCK_Q8_1_BYTES)?;
        let dev_mid_q8 = ctx.alloc_bytes(max_m * (n >> 5) * BLOCK_Q8_1_BYTES)?;
        dev_wg.upload_async(&wg_soa, stream)?;
        dev_wu.upload_async(&wu_soa, stream)?;
        dev_x.upload_async(&x_all, stream)?;
        launch_quantize_q8_1(kernels, stream, dev_x.as_device_ptr(), dev_xq.as_device_ptr(), max_m, k)?;
        let mut raw_xq = vec![0u8; max_m * nb32 * BLOCK_Q8_1_BYTES];
        dev_xq.download_at_async(0, &mut raw_xq, stream)?;
        stream.synchronize()?;
        let x_q8_hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&x_all, &raw_xq)?;

        let mut mid_ref = vec![0.0f32; max_m * n];
        for m in 0..max_m {
            for r in 0..n {
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for j in 0..k {
                    let xv = x_q8_hat[m * k + j];
                    sg += (wg_deq[r * k + j] as f64) * xv;
                    su += (wu_deq[r * k + j] as f64) * xv;
                }
                let g = sg as f32;
                let u = su as f32;
                let silu = (g / (1.0f32 + (-g).exp())).min(clamp);
                let uc = u.clamp(-clamp, clamp);
                mid_ref[m * n + r] = silu * uc;
            }
        }

        let m1_deq: Vec<f32> = {
            let mut wg_p = dev_wg.as_device_ptr();
            let mut wu_p = dev_wu.as_device_ptr();
            let mut xq_p = dev_xq.as_device_ptr();
            let mut mid_p = dev_mid_q8.as_device_ptr();
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut cl = clamp;
            // SAFETY: dev_wg, dev_wu, dev_xq, dev_mid_q8 satisfy k_q8_0_soa_gate_up_swiglu_q8_m1 ABI.
            unsafe {
                kernels.q8_0_soa_gate_up_swiglu_q8_m1.launch(
                    (div_ceil(n, 32), 1, 1),
                    (512, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wg_p as *mut _ as *mut c_void,
                        &mut wu_p as *mut _ as *mut c_void,
                        &mut xq_p as *mut _ as *mut c_void,
                        &mut mid_p as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                        &mut cl as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut raw_mid = vec![0u8; (n >> 5) * BLOCK_Q8_1_BYTES];
            dev_mid_q8.download_at_async(0, &mut raw_mid, stream)?;
            stream.synchronize()?;
            let hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&mid_ref[..n], &raw_mid)?;
            let got: Vec<f32> = hat.iter().map(|&v| v as f32).collect();
            let rel = RuntimeSelfTest::rel_diff(&mid_ref[..n], &got);
            eprintln!("[wave-d3] k_q8_0_soa_gate_up_swiglu_q8_m1 rel_l2={rel:.6}");
            assert!(rel < 0.015, "k_q8_0_soa_gate_up_swiglu_q8_m1 rel_l2={rel}");
            got
        };

        for m_test in [1usize, 2usize, 4usize, 5usize, 6usize] {
            let mut wg_p = dev_wg.as_device_ptr();
            let mut wu_p = dev_wu.as_device_ptr();
            let mut xq_p = dev_xq.as_device_ptr();
            let mut mid_p = dev_mid_q8.as_device_ptr();
            let mut mi = m_test as i32;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut cl = clamp;
            // SAFETY: dev_wg, dev_wu, dev_xq, dev_mid_q8 satisfy k_q8_0_soa_gate_up_swiglu_q8_mt ABI.
            unsafe {
                kernels.q8_0_soa_gate_up_swiglu_q8_mt.launch(
                    (div_ceil(n, 32), div_ceil(m_test, 4), 1),
                    (512, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut wg_p as *mut _ as *mut c_void,
                        &mut wu_p as *mut _ as *mut c_void,
                        &mut xq_p as *mut _ as *mut c_void,
                        &mut mid_p as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                        &mut cl as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut raw_mid = vec![0u8; m_test * (n >> 5) * BLOCK_Q8_1_BYTES];
            dev_mid_q8.download_at_async(0, &mut raw_mid, stream)?;
            stream.synchronize()?;
            let hat = RuntimeSelfTest::verify_and_dequant_q8_1_blocks(&mid_ref[..m_test * n], &raw_mid)?;
            let got: Vec<f32> = hat.iter().map(|&v| v as f32).collect();
            let rel = RuntimeSelfTest::rel_diff(&mid_ref[..m_test * n], &got);
            assert!(
                rel < 0.015,
                "k_q8_0_soa_gate_up_swiglu_q8_mt(M={m_test}) rel_l2={rel}"
            );
            if m_test == 1 {
                let rel_m1 = RuntimeSelfTest::rel_diff(&m1_deq, &got);
                assert!(
                    rel_m1 < 1e-4,
                    "k_q8_0_soa_gate_up_swiglu_q8_mt(M=1) vs m1 rel_l2={rel_m1}"
                );
            }
        }
        eprintln!("[wave-d3] k_q8_0_soa_gate_up_swiglu_q8_mt(M=1,2,4,5,6) PASS");
    }

    Ok(())
}

fn lora_selftest_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e16 = exp - 127 + 15;
    if e16 <= 0 {
        return sign;
    }
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    let rounded = (mant + 0x1000) >> 13;
    if rounded == 0x400 {
        sign | (((e16 + 1) as u16) << 10)
    } else {
        sign | ((e16 as u16) << 10) | (rounded as u16)
    }
}

fn verify_lora_r8_kernels_on(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Kernels,
    module: &CudaModule,
) -> Result<(), String> {
    let lora_ptx = Dsv41LoraPtx::from_module(module)?;
    let mut rng_state = 0x517C_C1B7_2722_0A95u64;
    let mut next_f32 = || -> f32 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng_state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (u - 0.5) * 0.5
    };

    let cases: &[(usize, usize, usize, &[f32])] = &[
        (2304, 5120, 1, &[1.0]),
        (2304, 5120, 3, &[0.0, 1.0, 0.5, 0.0]),
        (8192, 5120, 8, &[0.0, 1.25, 0.5, 0.0]),
        (6144, 25600, 4, &[0.0, 1.0, 0.75]),
        (256, 512, 3, &[
            1.0, 0.0, 0.5, 1.25, 0.0, 0.75, 1.5, 0.25,
            0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.25, 0.0,
            1.0, 0.75, 0.0, 1.5,
        ]),
    ];

    for &(in_dim, out_dim, rank, scales) in cases {
        let m = scales.len();
        let a: Vec<f32> = (0..rank * in_dim).map(|_| next_f32()).collect();
        let b_t: Vec<f32> = (0..rank * out_dim).map(|_| next_f32()).collect();
        let x: Vec<f32> = (0..m * in_dim).map(|_| next_f32()).collect();
        let y_init: Vec<f32> = (0..m * out_dim).map(|_| next_f32()).collect();
        let pair = Dsv41CpuLoraPair::new(rank, in_dim, out_dim, a.clone(), b_t.clone())?;

        let d_a = ctx.alloc_bytes(a.len() * 4)?;
        let d_b_t = ctx.alloc_bytes(b_t.len() * 4)?;
        let d_x_f32 = ctx.alloc_bytes(x.len() * 4)?;
        let d_y = ctx.alloc_bytes(y_init.len() * 4)?;
        let d_scales = ctx.alloc_bytes(scales.len() * 4)?;
        d_a.upload_async(&a, stream)?;
        d_b_t.upload_async(&b_t, stream)?;
        d_x_f32.upload_async(&x, stream)?;
        d_scales.upload_async(scales, stream)?;

        let mut y_ref = y_init.clone();
        pair.apply_add_batch(&x, &mut y_ref, scales)?;
        d_y.upload_async(&y_init, stream)?;
        lora_ptx.lora_add_r8_f32(
            d_a.as_device_ptr(),
            d_b_t.as_device_ptr(),
            d_x_f32.as_device_ptr(),
            d_y.as_device_ptr(),
            d_scales.as_device_ptr(),
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )?;
        let mut y_got = vec![0.0f32; m * out_dim];
        d_y.download_at_async(0, &mut y_got, stream)?;
        stream.synchronize()?;
        let rel_f32 = RuntimeSelfTest::rel_diff(&y_ref, &y_got);
        assert!(
            rel_f32 < 1e-4,
            "k_lora_add_r8_f32(in={in_dim},out={out_dim},r={rank},m={m}) rel_l2={rel_f32}"
        );
        for (row, &s) in scales.iter().enumerate() {
            if s == 0.0 {
                let base_sl = &y_init[row * out_dim..(row + 1) * out_dim];
                let got_sl = &y_got[row * out_dim..(row + 1) * out_dim];
                for o in 0..out_dim {
                    assert_eq!(
                        base_sl[o].to_bits(),
                        got_sl[o].to_bits(),
                        "k_lora_add_r8_f32 scale=0 row={row} o={o} modified"
                    );
                }
            }
        }

        let x_f16_bits: Vec<u16> = x.iter().map(|&v| lora_selftest_f32_to_f16(v)).collect();
        let x_f16_deq: Vec<f32> = x_f16_bits.iter().map(|&h| f16_to_f32(h)).collect();
        let d_x_f16 = ctx.alloc_bytes(x_f16_bits.len() * 2)?;
        d_x_f16.upload_async(&x_f16_bits, stream)?;
        let mut y_ref_f16 = y_init.clone();
        pair.apply_add_batch(&x_f16_deq, &mut y_ref_f16, scales)?;
        d_y.upload_async(&y_init, stream)?;
        lora_ptx.lora_add_r8_f16(
            d_a.as_device_ptr(),
            d_b_t.as_device_ptr(),
            d_x_f16.as_device_ptr(),
            d_y.as_device_ptr(),
            d_scales.as_device_ptr(),
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )?;
        d_y.download_at_async(0, &mut y_got, stream)?;
        stream.synchronize()?;
        let rel_f16 = RuntimeSelfTest::rel_diff(&y_ref_f16, &y_got);
        assert!(
            rel_f16 < 5e-4,
            "k_lora_add_r8_f16(in={in_dim},out={out_dim},r={rank},m={m}) rel_l2={rel_f16}"
        );
        for (row, &s) in scales.iter().enumerate() {
            if s == 0.0 {
                let base_sl = &y_init[row * out_dim..(row + 1) * out_dim];
                let got_sl = &y_got[row * out_dim..(row + 1) * out_dim];
                for o in 0..out_dim {
                    assert_eq!(
                        base_sl[o].to_bits(),
                        got_sl[o].to_bits(),
                        "k_lora_add_r8_f16 scale=0 row={row} o={o} modified"
                    );
                }
            }
        }

        let d_x_q8 = ctx.alloc_bytes(m * (in_dim >> 5) * BLOCK_Q8_1_BYTES)?;
        launch_quantize_q8_1(
            kernels,
            stream,
            d_x_f32.as_device_ptr(),
            d_x_q8.as_device_ptr(),
            m,
            in_dim,
        )?;
        d_y.upload_async(&y_init, stream)?;
        lora_ptx.lora_add_r8_q8_1(
            d_a.as_device_ptr(),
            d_b_t.as_device_ptr(),
            d_x_q8.as_device_ptr(),
            d_y.as_device_ptr(),
            d_scales.as_device_ptr(),
            m,
            in_dim,
            out_dim,
            rank,
            stream,
        )?;
        d_y.download_at_async(0, &mut y_got, stream)?;
        stream.synchronize()?;
        let rel_q8 = RuntimeSelfTest::rel_diff(&y_ref, &y_got);
        assert!(
            rel_q8 < 2e-2,
            "k_lora_add_r8_q8_1(in={in_dim},out={out_dim},r={rank},m={m}) rel_l2={rel_q8}"
        );
        for (row, &s) in scales.iter().enumerate() {
            if s == 0.0 {
                let base_sl = &y_init[row * out_dim..(row + 1) * out_dim];
                let got_sl = &y_got[row * out_dim..(row + 1) * out_dim];
                for o in 0..out_dim {
                    assert_eq!(
                        base_sl[o].to_bits(),
                        got_sl[o].to_bits(),
                        "k_lora_add_r8_q8_1 scale=0 row={row} o={o} modified"
                    );
                }
            }
        }
    }
    eprintln!("[lora-r8] k_lora_add_r8_{{f32,f16,q8_1}} (G=1/2/8, r=1/3/4/8, bit-exact scale=0) PASS");
    Ok(())
}

fn verify_compact_shortlist_kernels_on(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Kernels,
    module: &CudaModule,
) -> Result<(), String> {
    let cs_ptx = Dsv41CompactShortlistPtx::from_module(module)?;
    let mut rng: u64 = 0xD541_A3C0_5107_9921;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut next_f32 = || -> f32 {
        let u = (next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u - 0.5) * 8.0
    };

    let m_rows = 4usize;
    let vocab = 4099usize;
    let mut logits = vec![0.0f32; m_rows * vocab];
    for v in &mut logits {
        *v = next_f32();
    }
    logits[17] = 11.25;
    logits[3001] = 11.25;
    logits[vocab + 2048] = 9.5;
    logits[2 * vocab + 5] = 7.75;
    logits[3 * vocab + vocab - 1] = 10.0;

    let d_logits = ctx.alloc_bytes(logits.len() * 4)?;
    d_logits.upload_async(&logits, stream)?;

    let am_layout = Dsv41ArgmaxProbScratchLayout::for_batch(m_rows);
    let tk_layout = Dsv41CompactLogitsScratchLayout::for_batch(m_rows);
    let d_scratch = ctx.alloc_bytes(am_layout.total_bytes.max(tk_layout.total_bytes))?;
    let d_am_out = ctx.alloc_bytes(m_rows * core::mem::size_of::<Dsv41ArgmaxProbWire>())?;

    cs_ptx.argmax_prob(
        d_logits.as_device_ptr(),
        0,
        0.0,
        d_scratch.as_device_ptr(),
        am_layout,
        d_am_out.as_device_ptr(),
        m_rows,
        vocab,
        stream,
    )?;
    let mut am_greedy = vec![Dsv41ArgmaxProbWire::default(); m_rows];
    d_am_out.download_at_async(0, &mut am_greedy, stream)?;
    stream.synchronize()?;
    assert_eq!(am_greedy[0].token_id, 17, "argmax_prob tie-break must pick lower token id");
    assert_eq!(am_greedy[1].token_id, 2048);
    assert_eq!(am_greedy[2].token_id, 5);
    assert_eq!(am_greedy[3].token_id, (vocab - 1) as i32);

    cs_ptx.argmax_prob(
        d_logits.as_device_ptr(),
        0,
        1.0,
        d_scratch.as_device_ptr(),
        am_layout,
        d_am_out.as_device_ptr(),
        m_rows,
        vocab,
        stream,
    )?;
    let mut am_t1 = vec![Dsv41ArgmaxProbWire::default(); m_rows];
    d_am_out.download_at_async(0, &mut am_t1, stream)?;
    stream.synchronize()?;
    for r in 0..m_rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut z_ref = 0.0f64;
        for &v in row {
            z_ref += ((v - best_v) as f64).exp();
        }
        assert_eq!(am_t1[r].token_id, best_i as i32);
        assert_eq!(am_t1[r].max_logit.to_bits(), best_v.to_bits());
        let rel_z = ((am_t1[r].sum_exp_all - z_ref) / z_ref).abs();
        assert!(rel_z < 1e-4, "argmax_prob row={r} sum_exp_all rel={rel_z}");
        let p_ref = (1.0 / z_ref) as f32;
        assert!(
            (am_t1[r].top1_prob - p_ref).abs() < 1e-4,
            "argmax_prob row={r} top1_prob mismatch"
        );
    }

    let inv_temps = [0.0f32, 1.0, 1.0 / 0.7, 1.0 / 1.3];
    let d_inv = ctx.alloc_bytes(inv_temps.len() * 4)?;
    d_inv.upload_async(&inv_temps, stream)?;
    let d_tk_out = ctx.alloc_bytes(m_rows * core::mem::size_of::<Dsv41CompactLogitsWire>())?;
    cs_ptx.logits_topk64_z(
        d_logits.as_device_ptr(),
        d_inv.as_device_ptr(),
        0.0,
        DSV41_COMPACT_LOGITS_TOP_K,
        d_scratch.as_device_ptr(),
        tk_layout,
        d_tk_out.as_device_ptr(),
        m_rows,
        vocab,
        stream,
    )?;
    let mut tk_wires = vec![Dsv41CompactLogitsWire::default(); m_rows];
    d_tk_out.download_at_async(0, &mut tk_wires, stream)?;
    stream.synchronize()?;

    assert_eq!(tk_wires[0].count, 1);
    assert_eq!(tk_wires[0].ids[0], 17);
    assert_eq!(tk_wires[0].sum_exp_all, 1.0);
    for r in 1..m_rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut sorted: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let got_pairs = tk_wires[r].unpack_pairs(vocab);
        assert_eq!(got_pairs.len(), DSV41_COMPACT_LOGITS_TOP_K);
        for k in 0..DSV41_COMPACT_LOGITS_TOP_K {
            assert_eq!(
                got_pairs[k].0, sorted[k].0,
                "logits_topk64_z row={r} rank={k} id mismatch"
            );
            assert_eq!(
                got_pairs[k].1.to_bits(),
                sorted[k].1.to_bits(),
                "logits_topk64_z row={r} rank={k} val mismatch"
            );
        }
        let max_l = sorted[0].1;
        let inv_t = inv_temps[r] as f64;
        let mut z_ref = 0.0f64;
        for &v in row {
            z_ref += (((v - max_l) as f64) * inv_t).exp();
        }
        let rel_z = ((tk_wires[r].sum_exp_all - z_ref) / z_ref).abs();
        assert!(rel_z < 2e-4, "logits_topk64_z row={r} sum_exp_all rel={rel_z}");
    }

    let vocab_full = 64usize;
    let k_dim = 256usize;
    let m_sl = 3usize;
    let shortlist_ids = [59i32, 2, 41, 0, 63, 17, 100, -1];
    let n_sub = shortlist_ids.len();
    let x_host: Vec<f32> = (0..m_sl * k_dim).map(|_| next_f32() * 0.25).collect();
    let d_x_f32 = ctx.alloc_bytes(x_host.len() * 4)?;
    d_x_f32.upload_async(&x_host, stream)?;
    let d_x_q8 = ctx.alloc_bytes(m_sl * (k_dim >> 5) * BLOCK_Q8_1_BYTES)?;
    launch_quantize_q8_1(
        kernels,
        stream,
        d_x_f32.as_device_ptr(),
        d_x_q8.as_device_ptr(),
        m_sl,
        k_dim,
    )?;
    let d_sl_ids = ctx.alloc_bytes(n_sub * 4)?;
    d_sl_ids.upload_async(&shortlist_ids, stream)?;
    let d_y = ctx.alloc_bytes(m_sl * n_sub * 4)?;

    let check_shortlist = |ty: GgmlType,
                           is_soa: bool,
                           w_bytes: &[u8],
                           w_f32_ref: &[f32],
                           tol: f32|
     -> Result<(), String> {
        let d_w = ctx.alloc_bytes(w_bytes.len())?;
        d_w.upload_async(w_bytes, stream)?;
        let x_ptr = if Dsv41CompactShortlistPtx::shortlist_uses_q8_1(ty) {
            d_x_q8.as_device_ptr()
        } else {
            d_x_f32.as_device_ptr()
        };
        cs_ptx.lm_head_shortlist_dispatch(
            ty,
            is_soa,
            d_w.as_device_ptr(),
            d_sl_ids.as_device_ptr(),
            x_ptr,
            d_y.as_device_ptr(),
            m_sl,
            n_sub,
            vocab_full,
            k_dim,
            stream,
        )?;
        let mut y_got = vec![0.0f32; m_sl * n_sub];
        d_y.download_at_async(0, &mut y_got, stream)?;
        stream.synchronize()?;
        let mut ref_valid = Vec::new();
        let mut got_valid = Vec::new();
        for m in 0..m_sl {
            for (j, &rid) in shortlist_ids.iter().enumerate() {
                let got = y_got[m * n_sub + j];
                if rid < 0 || (rid as usize) >= vocab_full {
                    assert!(
                        got.is_infinite() && got.is_sign_negative(),
                        "shortlist {ty:?} soa={is_soa} OOB rid={rid} expected -inf, got {got}"
                    );
                } else {
                    let wr = &w_f32_ref[(rid as usize) * k_dim..(rid as usize + 1) * k_dim];
                    let xr = &x_host[m * k_dim..(m + 1) * k_dim];
                    let mut acc = 0.0f64;
                    for c in 0..k_dim {
                        acc += (wr[c] as f64) * (xr[c] as f64);
                    }
                    ref_valid.push(acc as f32);
                    got_valid.push(got);
                }
            }
        }
        let rel = RuntimeSelfTest::rel_diff(&ref_valid, &got_valid);
        assert!(
            rel < tol,
            "lm_head_shortlist {ty:?} soa={is_soa} rel_l2={rel} >= {tol}"
        );
        Ok(())
    };

    let w_f32: Vec<f32> = (0..vocab_full * k_dim).map(|_| next_f32() * 0.25).collect();
    let w_f32_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    check_shortlist(GgmlType::F32, false, &w_f32_bytes, &w_f32, 1e-5)?;

    let w_f16_bits: Vec<u16> = w_f32.iter().map(|&v| lora_selftest_f32_to_f16(v)).collect();
    let w_f16_ref: Vec<f32> = w_f16_bits.iter().map(|&h| f16_to_f32(h)).collect();
    let w_f16_bytes: Vec<u8> = w_f16_bits.iter().flat_map(|h| h.to_le_bytes()).collect();
    check_shortlist(GgmlType::F16, false, &w_f16_bytes, &w_f16_ref, 1e-4)?;

    let w_bf16_bits: Vec<u16> = w_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let w_bf16_ref: Vec<f32> = w_bf16_bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let w_bf16_bytes: Vec<u8> = w_bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    check_shortlist(GgmlType::BF16, false, &w_bf16_bytes, &w_bf16_ref, 1e-4)?;

    let nb32 = k_dim >> 5;
    let mut w_q8 = vec![0u8; vocab_full * nb32 * 34];
    for r in 0..vocab_full {
        for b in 0..nb32 {
            let off = (r * nb32 + b) * 34;
            let sc = lora_selftest_f32_to_f16(0.02 + (((r + b) % 7) as f32) * 0.005);
            w_q8[off..off + 2].copy_from_slice(&sc.to_le_bytes());
            for j in 0..32 {
                w_q8[off + 2 + j] = ((next_u64() & 0xff) as i8) as u8;
            }
        }
    }
    let mut w_q8_ref = vec![0.0f32; vocab_full * k_dim];
    for r in 0..vocab_full {
        dequantize_row_q8_0(
            &w_q8[r * nb32 * 34..(r + 1) * nb32 * 34],
            &mut w_q8_ref[r * k_dim..(r + 1) * k_dim],
        );
    }
    check_shortlist(GgmlType::Q8_0, false, &w_q8, &w_q8_ref, 2e-2)?;

    let total_q8_blks = vocab_full * nb32;
    let mut w_q8_soa = vec![0u8; total_q8_blks * 34];
    let (qs_soa, d_soa) = w_q8_soa.split_at_mut(total_q8_blks * 32);
    for b in 0..total_q8_blks {
        d_soa[b * 2..b * 2 + 2].copy_from_slice(&w_q8[b * 34..b * 34 + 2]);
        qs_soa[b * 32..(b + 1) * 32].copy_from_slice(&w_q8[b * 34 + 2..b * 34 + 34]);
    }
    check_shortlist(GgmlType::Q8_0, true, &w_q8_soa, &w_q8_ref, 2e-2)?;

    let mut w_q5k = vec![0u8; vocab_full * 176];
    let mut w_q5k_ref = vec![0.0f32; vocab_full * k_dim];
    for r in 0..vocab_full {
        let blk = &mut w_q5k[r * 176..(r + 1) * 176];
        let d_h = lora_selftest_f32_to_f16(0.03 + ((r % 5) as f32) * 0.004);
        let dm_h = lora_selftest_f32_to_f16(0.01 + ((r % 3) as f32) * 0.002);
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..4].copy_from_slice(&dm_h.to_le_bytes());
        for byte in &mut blk[4..176] {
            *byte = (next_u64() & 0xff) as u8;
        }
        dequantize_row_q5_k(blk, &mut w_q5k_ref[r * k_dim..(r + 1) * k_dim]);
    }
    check_shortlist(GgmlType::Q5_K, false, &w_q5k, &w_q5k_ref, 2e-2)?;

    let mut w_q6k = vec![0u8; vocab_full * 210];
    let mut w_q6k_ref = vec![0.0f32; vocab_full * k_dim];
    for r in 0..vocab_full {
        let blk = &mut w_q6k[r * 210..(r + 1) * 210];
        for byte in &mut blk[0..208] {
            *byte = (next_u64() & 0xff) as u8;
        }
        let d_h = lora_selftest_f32_to_f16(0.02 + ((r % 5) as f32) * 0.003);
        blk[208..210].copy_from_slice(&d_h.to_le_bytes());
        dequantize_row_q6_k(blk, &mut w_q6k_ref[r * k_dim..(r + 1) * k_dim]);
    }
    check_shortlist(GgmlType::Q6_K, false, &w_q6k, &w_q6k_ref, 2e-2)?;

    eprintln!(
        "[compact-shortlist] argmax_prob + logits_topk64_z + lm_head_shortlist_{{f32,f16,bf16,q8_0,q8_0_soa,q5_k,q6_k}} PASS"
    );
    Ok(())
}

fn verify_layer_major_prefill_and_shortlist_on(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Kernels,
) -> Result<(), String> {
    let spans = plan_layer_major_prefill_spans(32_000, 4_096, 16_384);
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].offset, spans[0].len, spans[0].n_chunks), (0, 16_384, 4));
    assert_eq!((spans[1].offset, spans[1].len, spans[1].n_chunks), (16_384, 15_616, 4));
    assert_eq!(parse_mem_available_mib("MemTotal: 160000000 kB\nMemAvailable: 12288000 kB\n"), Some(12_000));
    let waves = split_cpu_moe_waves(&[5_000, 6_000, 7_000, 4_000, 10_000], 12_000);
    assert_eq!(waves, vec![(0, 2), (2, 4), (4, 5)]);

    let mut rng: u64 = 0xD541_A770_414A_91C3;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut next_f32 = || -> f32 {
        let u = (next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u - 0.5) * 4.0
    };

    let nt = 48usize;
    let hc = 4usize;
    let d = 256usize;
    let shexp: Vec<f32> = (0..nt * d).map(|_| next_f32()).collect();
    let gpu_moe: Vec<f32> = (0..nt * d).map(|_| next_f32()).collect();
    let cpu_moe: Vec<f32> = (0..nt * d).map(|_| next_f32()).collect();
    let res_init: Vec<f32> = (0..nt * hc * d).map(|_| next_f32()).collect();
    let post: Vec<f32> = (0..nt * hc).map(|_| next_f32() * 0.5).collect();
    let comb: Vec<f32> = (0..nt * hc * hc).map(|_| next_f32() * 0.25).collect();

    let mut cpu_hc_res = res_init.clone();
    cpu_hc_post_inplace(&shexp, &mut cpu_hc_res, &post, &comb, nt, hc, d, None);

    let d_cur = ctx.alloc_bytes(shexp.len() * 4)?;
    let d_res = ctx.alloc_bytes(res_init.len() * 4)?;
    let d_post = ctx.alloc_bytes(post.len() * 4)?;
    let d_comb = ctx.alloc_bytes(comb.len() * 4)?;
    d_cur.upload_async(&shexp, stream)?;
    d_res.upload_async(&res_init, stream)?;
    d_post.upload_async(&post, stream)?;
    d_comb.upload_async(&comb, stream)?;
    {
        let mut cur_p = d_cur.as_device_ptr();
        let mut res_p = d_res.as_device_ptr();
        let mut post_p = d_post.as_device_ptr();
        let mut comb_p = d_comb.as_device_ptr();
        let mut nt_i = nt as i32;
        let mut d_i = d as i32;
        // SAFETY: device pointers and shapes match k_hc_post_inplace ABI.
        unsafe {
            kernels.hc_post_inplace.launch(
                (div_ceil(nt * (d / 4), 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut cur_p as *mut _ as *mut c_void,
                    &mut res_p as *mut _ as *mut c_void,
                    &mut post_p as *mut _ as *mut c_void,
                    &mut comb_p as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )?;
        }
    }
    let mut gpu_hc_res = vec![0.0f32; res_init.len()];
    d_res.download_at_async(0, &mut gpu_hc_res, stream)?;
    stream.synchronize()?;
    let rel_hc = RuntimeSelfTest::rel_diff(&gpu_hc_res, &cpu_hc_res);
    assert!(
        rel_hc < 1e-5,
        "cpu_hc_post_inplace vs GPU k_hc_post_inplace rel_l2={rel_hc} >= 1e-5"
    );

    let mut cpu_comb_res = res_init.clone();
    cpu_combine_and_hc_post_inplace(
        &shexp,
        Some(&gpu_moe),
        Some(&cpu_moe),
        &mut cpu_comb_res,
        &post,
        &comb,
        nt,
        hc,
        d,
        None,
    );
    let combined_ref: Vec<f32> = (0..nt * d)
        .map(|i| (shexp[i] + gpu_moe[i]) + cpu_moe[i])
        .collect();
    d_cur.upload_async(&combined_ref, stream)?;
    d_res.upload_async(&res_init, stream)?;
    {
        let mut cur_p = d_cur.as_device_ptr();
        let mut res_p = d_res.as_device_ptr();
        let mut post_p = d_post.as_device_ptr();
        let mut comb_p = d_comb.as_device_ptr();
        let mut nt_i = nt as i32;
        let mut d_i = d as i32;
        // SAFETY: device pointers and shapes match k_hc_post_inplace ABI.
        unsafe {
            kernels.hc_post_inplace.launch(
                (div_ceil(nt * (d / 4), 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut cur_p as *mut _ as *mut c_void,
                    &mut res_p as *mut _ as *mut c_void,
                    &mut post_p as *mut _ as *mut c_void,
                    &mut comb_p as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )?;
        }
    }
    d_res.download_at_async(0, &mut gpu_hc_res, stream)?;
    stream.synchronize()?;
    let rel_comb = RuntimeSelfTest::rel_diff(&gpu_hc_res, &cpu_comb_res);
    assert!(
        rel_comb < 1e-5,
        "cpu_combine_and_hc_post_inplace vs GPU rel_l2={rel_comb} >= 1e-5"
    );

    let span_rows = 96usize;
    let slab_plan = plan_gpu_row_slabs(&[32, 40, 24], span_rows);
    assert_eq!(slab_plan, vec![(0, 0, 32), (1, 32, 40), (2, 72, 24)]);
    let src_rows: Vec<f32> = (0..span_rows * d).map(|_| next_f32()).collect();
    let d_src = ctx.alloc_bytes(src_rows.len() * 4)?;
    d_src.upload_async(&src_rows, stream)?;
    let d_slabs = [
        ctx.alloc_bytes(32 * d * 4)?,
        ctx.alloc_bytes(40 * d * 4)?,
        ctx.alloc_bytes(24 * d * 4)?,
    ];
    for b in &d_slabs {
        // SAFETY: b covers b.bytes() mapped device bytes on stream.
        unsafe {
            stream.memset_d8_raw_async(b.as_device_ptr(), 0, b.bytes())?;
        }
    }
    let pairs: [(usize, f32); 9] = [
        (0, 0.5),
        (17, 0.25),
        (31, 0.75),
        (32, 1.0),
        (55, 0.4),
        (71, 0.6),
        (72, 0.8),
        (80, 0.3),
        (95, 0.9),
    ];
    let g_idxs: Vec<i32> = pairs.iter().map(|&(t, _)| t as i32).collect();
    let l_idxs: Vec<i32> = pairs
        .iter()
        .map(|&(t, _)| {
            if t < 32 {
                t as i32
            } else if t < 72 {
                (t - 32) as i32
            } else {
                (t - 72) as i32
            }
        })
        .collect();
    let wts: Vec<f32> = pairs.iter().map(|&(_, w)| w).collect();
    let d_gidxs = ctx.alloc_bytes(g_idxs.len() * 4)?;
    let d_lidxs = ctx.alloc_bytes(l_idxs.len() * 4)?;
    let d_wts = ctx.alloc_bytes(wts.len() * 4)?;
    let d_gathered = ctx.alloc_bytes(pairs.len() * d * 4)?;
    d_gidxs.upload_async(&g_idxs, stream)?;
    d_lidxs.upload_async(&l_idxs, stream)?;
    d_wts.upload_async(&wts, stream)?;
    {
        let mut s_p = d_src.as_device_ptr();
        let mut dst_p = d_gathered.as_device_ptr();
        let mut rp = d_gidxs.as_device_ptr();
        let mut m_i = pairs.len() as i32;
        let mut d_i = d as i32;
        // SAFETY: d_src, d_gathered, and d_gidxs match k_gather_rows_f32 ABI.
        unsafe {
            kernels.gather_rows_f32.launch(
                (div_ceil(pairs.len() * (d / 4), 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut dst_p as *mut _ as *mut c_void,
                    &mut rp as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )?;
        }
    }
    let runs: [(usize, usize, usize); 3] = [(0, 0, 3), (1, 3, 3), (2, 6, 3)];
    for &(si, r0, run_m) in &runs {
        let mut dst_p = d_slabs[si].as_device_ptr();
        let mut src_p = d_gathered.as_device_ptr() + (r0 * d * 4) as u64;
        let mut tp = d_lidxs.as_device_ptr() + (r0 * 4) as u64;
        let mut wp = d_wts.as_device_ptr() + (r0 * 4) as u64;
        let mut m_i = run_m as i32;
        let mut d_i = d as i32;
        // SAFETY: d_slabs[si], d_gathered slice, and local indices match k_weighted_add_rows ABI.
        unsafe {
            kernels.weighted_add_rows.launch(
                (div_ceil(run_m * (d / 4), 256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    &mut dst_p as *mut _ as *mut c_void,
                    &mut src_p as *mut _ as *mut c_void,
                    &mut tp as *mut _ as *mut c_void,
                    &mut wp as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )?;
        }
    }
    let mut slab_got = vec![0.0f32; span_rows * d];
    d_slabs[0].download_at_async(0, &mut slab_got[0..32 * d], stream)?;
    d_slabs[1].download_at_async(0, &mut slab_got[32 * d..72 * d], stream)?;
    d_slabs[2].download_at_async(0, &mut slab_got[72 * d..96 * d], stream)?;
    stream.synchronize()?;
    let mut slab_ref = vec![0.0f32; span_rows * d];
    for &(t, w) in &pairs {
        for j in 0..d {
            slab_ref[t * d + j] += w * src_rows[t * d + j];
        }
    }
    let rel_slab = RuntimeSelfTest::rel_diff(&slab_ref, &slab_got);
    assert!(
        rel_slab < 1e-6,
        "layer-major multi-slab gather+weighted_add rel_l2={rel_slab} >= 1e-6"
    );

    let vocab_tokens: Vec<String> = (0..128usize).map(|i| format!("tok_{i}")).collect();
    let mut counts = vec![0u64; 128];
    counts[99] = 5_000;
    counts[42] = 3_000;
    counts[17] = 1_500;
    let pv = PrunedDraftVocab::build_from_corpus_counts(
        &vocab_tokens,
        &[],
        None,
        &[0, 1, 2],
        &counts,
        16,
    )?;
    let txt = pv.format_shortlist_text(Some("self-test"));
    let rt_pv = PrunedDraftVocab::parse_shortlist_text(&txt, 128)?;
    assert_eq!(rt_pv.shortlist_ids(), pv.shortlist_ids());
    assert!(rt_pv.shortlist_ids().contains(&0));
    assert!(rt_pv.shortlist_ids().contains(&99));
    assert!(rt_pv.shortlist_ids().contains(&42));
    assert!(rt_pv.shortlist_ids().contains(&17));

    eprintln!(
        "[layer-major+shortlist] hc_post(rel={rel_hc:.2e}) + combine_hc(rel={rel_comb:.2e}) + multi-slab scatter(rel={rel_slab:.2e}) + corpus shortlist round-trip PASS"
    );
    Ok(())
}

fn verify_ortho_proj_kernels_on(ctx: &CudaContext, stream: &CudaStream) -> Result<(), String> {
    let ptx = OrthoProjPtx::load(ctx)?;
    let mut state: u64 = 0x517c_c1b7_2722_0a95;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (u * 2.0) - 1.0
    };

    let cases: &[(usize, usize, usize, usize)] = &[
        (4, 1, 256, 1),
        (4, 3, 512, 4),
        (4, 4, 512, 8),
        (4, 1, 257, 4),
    ];

    let mut worst_err = 0.0f64;
    let mut total_checks = 0usize;

    for &(nt, n_streams, d, rank) in cases {
        let mut basis_f64 = vec![0.0f64; rank * d];
        for j in 0..rank {
            for c in 0..d {
                basis_f64[j * d + c] = next_f32() as f64;
            }
            for prev in 0..j {
                let mut dot = 0.0f64;
                for c in 0..d {
                    dot += basis_f64[j * d + c] * basis_f64[prev * d + c];
                }
                for c in 0..d {
                    basis_f64[j * d + c] -= dot * basis_f64[prev * d + c];
                }
            }
            let mut n2 = 0.0f64;
            for c in 0..d {
                let v = basis_f64[j * d + c];
                n2 += v * v;
            }
            let inv = 1.0 / n2.sqrt();
            for c in 0..d {
                basis_f64[j * d + c] *= inv;
            }
        }
        let basis_f32: Vec<f32> = basis_f64.iter().map(|&v| v as f32).collect();
        let thresh_f32: Vec<f32> = (0..rank).map(|j| 0.35f32 + 0.12f32 * (j as f32)).collect();
        let layer = DeviceOrthoProjLayer::upload(
            ctx,
            stream,
            &basis_f32,
            Some(&thresh_f32),
            d,
            rank,
        )?;

        let total_rows = nt * n_streams;
        let mut x_orig = vec![0.0f32; total_rows * d];
        for r in 0..total_rows {
            let tok = r / n_streams;
            for c in 0..d {
                x_orig[r * d + c] = next_f32() * 0.25;
            }
            let push = if tok == 2 { -2.5f32 } else { 2.5f32 };
            for j in 0..rank {
                let mult = if tok == 2 {
                    push
                } else if (j + r) % 2 == 0 {
                    push
                } else {
                    -1.25f32
                };
                for c in 0..d {
                    x_orig[r * d + c] += mult * basis_f32[j * d + c];
                }
            }
        }

        let row_scales: Vec<f32> = vec![0.0f32, 1.0f32, 1.25f32, 0.5f32];
        let d_scales = ctx.alloc_bytes(nt * 4)?;
        d_scales.upload_async(&row_scales, stream)?;
        let d_x = ctx.alloc_bytes(x_orig.len() * 4)?;

        for &half_space in &[true, false] {
            d_x.upload_async(&x_orig, stream)?;
            ptx.apply_layer_f32(
                d_x.as_device_ptr(),
                &layer,
                d_scales.as_device_ptr(),
                nt,
                n_streams,
                half_space,
                stream,
            )?;
            let mut x_gpu = vec![0.0f32; x_orig.len()];
            d_x.download_async(&mut x_gpu, stream)?;
            stream.synchronize()?;

            for r in 0..total_rows {
                let tok = r / n_streams;
                let s = row_scales[tok] as f64;
                let mut ref_row: Vec<f64> = x_orig[r * d..(r + 1) * d]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let mut coeffs = [0.0f64; 8];
                let mut any_active = false;
                if s != 0.0 {
                    for j in 0..rank {
                        let mut dot = 0.0f64;
                        for c in 0..d {
                            dot += ref_row[c] * (basis_f32[j * d + c] as f64);
                        }
                        let excess = if half_space {
                            (dot - (thresh_f32[j] as f64)).max(0.0)
                        } else {
                            dot
                        };
                        coeffs[j] = s * excess;
                        if coeffs[j] != 0.0 {
                            any_active = true;
                        }
                    }
                    if any_active {
                        for j in 0..rank {
                            let cj = coeffs[j];
                            if cj != 0.0 {
                                for c in 0..d {
                                    ref_row[c] -= cj * (basis_f32[j * d + c] as f64);
                                }
                            }
                        }
                    }
                }
                for c in 0..d {
                    let got = x_gpu[r * d + c];
                    let orig = x_orig[r * d + c];
                    if s == 0.0 || !any_active {
                        assert_eq!(
                            got.to_bits(),
                            orig.to_bits(),
                            "k_ortho_proj_f32 must be bit-exact no-op when scale==0 or inactive half-space (nt={nt} ns={n_streams} d={d} rank={rank} half={half_space} r={r} c={c})"
                        );
                    } else {
                        let err = ((got as f64) - ref_row[c]).abs();
                        if err > worst_err {
                            worst_err = err;
                        }
                        assert!(
                            err <= 1e-5,
                            "k_ortho_proj_f32 max_err={err:.3e} > 1e-5 (nt={nt} ns={n_streams} d={d} rank={rank} half={half_space} r={r} c={c})"
                        );
                    }
                }
                total_checks += 1;
            }
        }
    }

    eprintln!(
        "[ortho-proj] k_ortho_proj_f32 self-test ({total_checks} row checks, half+full, n_streams={{1,3,4}}, rank={{1,4,8}}, aligned+unaligned, bit-exact no-op) max_err={worst_err:.2e} PASS"
    );
    Ok(())
}

fn test_wave_a10_ddio_mailbox(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Kernels,
) -> Result<(), String> {
    let mb_size = core::mem::size_of::<Dsv41HostMailbox>();
    let mut mapped = ctx.alloc_mapped_pinned_bytes(mb_size + 64)?;
    let addr = mapped.as_ptr() as usize;
    let byte_off = if (addr & 63) == 0 { 0 } else { 64 - (addr & 63) };
    mapped.as_mut_slice()[byte_off..byte_off + mb_size].fill(0);
    let d_seq_counter = ctx.alloc_bytes(8)?;
    d_seq_counter.memset_zero_async(0, 8, stream)?;

    let n_exp = 384usize;
    let top_k = 6usize;
    let d = 5120usize;
    let w_scale = 2.5f32;
    let mut rng = 0xa10d_d100_1234_5678u64;
    let mut next_f32 = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (((rng >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
    };

    let bias: Vec<f32> = (0..n_exp).map(|_| next_f32() * 0.2).collect();
    let steer_bias: Vec<f32> = (0..n_exp).map(|_| next_f32() * 0.35).collect();
    let d_bias = ctx.alloc_bytes(n_exp * 4)?;
    let d_steer = ctx.alloc_bytes(n_exp * 4)?;
    d_bias.upload_async(&bias, stream)?;
    d_steer.upload_async(&steer_bias, stream)?;

    let d_logits = ctx.alloc_bytes(8 * n_exp * 4)?;
    let d_cur = ctx.alloc_bytes(8 * d * 4)?;
    let d_scales = ctx.alloc_bytes(8 * 4)?;
    let d_ids_ref = ctx.alloc_bytes(8 * top_k * 4)?;
    let d_wts_ref = ctx.alloc_bytes(8 * top_k * 4)?;
    let d_ids_ddio = ctx.alloc_bytes(8 * top_k * 4)?;
    let d_wts_ddio = ctx.alloc_bytes(8 * top_k * 4)?;

    let mut expected_seq = 0u64;
    for &(nt, use_steer, logit_space) in &[
        (1usize, false, false),
        (4usize, true, false),
        (8usize, true, true),
    ] {
        let logits: Vec<f32> = (0..nt * n_exp).map(|_| next_f32() * 2.5).collect();
        let cur: Vec<f32> = (0..nt * d).map(|_| next_f32() * 1.5).collect();
        let scales: Vec<f32> = (0..nt)
            .map(|r| if use_steer && (r & 1) == 1 { 0.75f32 } else { 0.0f32 })
            .collect();
        d_logits.upload_async(&logits, stream)?;
        d_cur.upload_async(&cur, stream)?;
        d_scales.upload_async(&scales, stream)?;

        let mut l_p = d_logits.as_device_ptr();
        let mut b_p = d_bias.as_device_ptr();
        let mut sb_p: u64 = if use_steer { d_steer.as_device_ptr() } else { 0 };
        let mut rs_p: u64 = if use_steer { d_scales.as_device_ptr() } else { 0 };
        let mut ref_i_p = d_ids_ref.as_device_ptr();
        let mut ref_w_p = d_wts_ref.as_device_ptr();
        let mut nt_i = nt as i32;
        let mut ne_i = n_exp as i32;
        let mut tk_i = top_k as i32;
        let mut ws = w_scale;
        let mut sl_i = i32::from(logit_space);
        let (gx, bx) = if nt == 1 { (1u32, 32u32) } else { (div_ceil(nt, 4), 128u32) };
        // SAFETY: Buffers and scalar args match k_moe_route_warp[_steer] ABI.
        unsafe {
            if use_steer {
                kernels.moe_route_warp_steer.launch(
                    (gx, 1, 1),
                    (bx, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut l_p as *mut _ as *mut c_void,
                        &mut b_p as *mut _ as *mut c_void,
                        &mut sb_p as *mut _ as *mut c_void,
                        &mut rs_p as *mut _ as *mut c_void,
                        &mut ref_i_p as *mut _ as *mut c_void,
                        &mut ref_w_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                        &mut sl_i as *mut _ as *mut c_void,
                    ],
                )?;
            } else {
                kernels.moe_route_warp.launch(
                    (gx, 1, 1),
                    (bx, 1, 1),
                    0,
                    stream,
                    &mut [
                        &mut l_p as *mut _ as *mut c_void,
                        &mut b_p as *mut _ as *mut c_void,
                        &mut ref_i_p as *mut _ as *mut c_void,
                        &mut ref_w_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        let mut ref_ids = vec![0u32; nt * top_k];
        let mut ref_wts = vec![0.0f32; nt * top_k];
        d_ids_ref.download_async(&mut ref_ids, stream)?;
        d_wts_ref.download_async(&mut ref_wts, stream)?;
        stream.synchronize()?;

        let mut cur_p = d_cur.as_device_ptr();
        let mut di_p = d_ids_ddio.as_device_ptr();
        let mut dw_p = d_wts_ddio.as_device_ptr();
        let mut mb_i_p = mapped.as_device_ptr() + (byte_off + DSV41_MAILBOX_OFF_TOPK_IDS) as u64;
        let mut mb_w_p =
            mapped.as_device_ptr() + (byte_off + DSV41_MAILBOX_OFF_TOPK_WEIGHTS) as u64;
        let mut mb_c_p = mapped.as_device_ptr() + (byte_off + DSV41_MAILBOX_OFF_CUR_F32) as u64;
        let mut sc_p = d_seq_counter.as_device_ptr();
        let mut mb_s_p = mapped.as_device_ptr() + (byte_off + DSV41_MAILBOX_OFF_SEQ) as u64;
        let mut cur_len_i = (nt * d) as i32;
        let mut launch_ddio = |st: &CudaStream| -> Result<(), String> {
            // SAFETY: Buffers match k_moe_route_warp_ddio ABI and mapped mailbox stays live until stream sync.
            unsafe {
                kernels.moe_route_warp_ddio.launch(
                    (1, 1, 1),
                    (128, 1, 1),
                    0,
                    st,
                    &mut [
                        &mut l_p as *mut _ as *mut c_void,
                        &mut b_p as *mut _ as *mut c_void,
                        &mut sb_p as *mut _ as *mut c_void,
                        &mut rs_p as *mut _ as *mut c_void,
                        &mut cur_p as *mut _ as *mut c_void,
                        &mut di_p as *mut _ as *mut c_void,
                        &mut dw_p as *mut _ as *mut c_void,
                        &mut mb_i_p as *mut _ as *mut c_void,
                        &mut mb_w_p as *mut _ as *mut c_void,
                        &mut mb_c_p as *mut _ as *mut c_void,
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut mb_s_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut cur_len_i as *mut _ as *mut c_void,
                        &mut ws as *mut _ as *mut c_void,
                        &mut sl_i as *mut _ as *mut c_void,
                    ],
                )
            }
        };
        launch_ddio(stream)?;
        expected_seq += 1;
        // SAFETY: byte_off aligns mapped buffer to 64 B and holds an initialized Dsv41HostMailbox.
        let mb = unsafe { &*(mapped.as_ptr().add(byte_off) as *const Dsv41HostMailbox) };
        mb.wait_for_seq(expected_seq, Duration::from_millis(DSV41_MAILBOX_TIMEOUT_MS))?;
        assert_eq!(mb.current_seq(), expected_seq);
        assert_eq!(&mb.topk_ids[..nt * top_k], &ref_ids[..]);
        for i in 0..nt * top_k {
            assert_eq!(mb.topk_weights[i].to_bits(), ref_wts[i].to_bits());
        }
        for i in 0..nt * d {
            assert_eq!(mb.cur_f32[i].to_bits(), cur[i].to_bits());
        }
        stream.synchronize()?;

        if nt == 1 {
            let graph = stream.capture_graph(|st| launch_ddio(st))?;
            for _ in 0..3 {
                graph.launch(stream)?;
                expected_seq += 1;
                mb.wait_for_seq(expected_seq, Duration::from_millis(DSV41_MAILBOX_TIMEOUT_MS))?;
                assert_eq!(mb.current_seq(), expected_seq);
                assert_eq!(&mb.topk_ids[..top_k], &ref_ids[..]);
                assert_eq!(mb.cur_f32[d - 1].to_bits(), cur[d - 1].to_bits());
            }
            stream.synchronize()?;
        }
    }

    eprintln!(
        "[wave-a10] k_moe_route_warp_ddio self-test (nt={{1,4,8}}, steer+graph replay x3, seq={expected_seq}, bit-exact) PASS"
    );
    Ok(())
}

fn test_wave_a10_hist1024(
    ctx: &CudaContext,
    stream: &CudaStream,
    module: &CudaModule,
) -> Result<(), String> {
    let ptx = Dsv41CompactShortlistPtx::from_module(module)?;
    let vocab = 8192usize;
    let m = 4usize;
    let mut logits = vec![-25.0f32; m * vocab];
    let mut rng = 0xa10b_1570_cafe_babeu64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for pos in 0..vocab {
        let u = ((next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        logits[pos] = -12.0 + 4.0 * u;
        logits[vocab + pos] = -8.0 + 3.0 * u;
        logits[2 * vocab + pos] = -10.0 + 6.0 * u;
        logits[3 * vocab + pos] = if pos < 4096 { 2.0f32 } else { -30.0f32 };
    }
    for k in 0..24 {
        logits[k * 137] = 6.0 - (k as f32) * 0.18;
    }
    logits[vocab + 4242] = 9.25f32;
    for k in 0..160 {
        logits[2 * vocab + k * 41] = 8.0 - (k as f32) * 0.035;
    }

    let inv_temps = [1.0f32 / 0.7f32, 0.0f32, 1.0f32 / 0.8f32, 1.0f32];
    let top_ps = [0.90f32, 1.0f32, 1.0f32, 0.95f32];
    let top_ks = [0u32, 1u32, 128u32, 0u32];

    let layout = Dsv41Hist1024ScratchLayout::for_batch(m);
    let d_logits = ctx.alloc_bytes(m * vocab * 4)?;
    let d_inv = ctx.alloc_bytes(m * 4)?;
    let d_tp = ctx.alloc_bytes(m * 4)?;
    let d_tk = ctx.alloc_bytes(m * 4)?;
    let d_scratch = ctx.alloc_bytes(layout.total_bytes)?;
    let d_out = ctx.alloc_bytes(m * core::mem::size_of::<Dsv41Hist1024Wire>())?;
    d_logits.upload_async(&logits, stream)?;
    d_inv.upload_async(&inv_temps, stream)?;
    d_tp.upload_async(&top_ps, stream)?;
    d_tk.upload_async(&top_ks, stream)?;

    ptx.logits_hist1024(
        d_logits.as_device_ptr(),
        d_inv.as_device_ptr(),
        d_tp.as_device_ptr(),
        d_tk.as_device_ptr(),
        0.0,
        1.0,
        0,
        d_scratch.as_device_ptr(),
        layout,
        d_out.as_device_ptr(),
        m,
        vocab,
        stream,
    )?;
    let mut out = vec![Dsv41Hist1024Wire::default(); m];
    d_out.download_async(&mut out, stream)?;
    stream.synchronize()?;

    let (mut p0, z0) = out[0]
        .to_pairs_and_z(vocab)
        .ok_or("hist1024 row 0 unexpectedly overflowed")?;
    p0.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max0 = logits[..vocab]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let ref_z0: f64 = logits[..vocab]
        .iter()
        .map(|&v| (((v as f64) - (max0 as f64)) * (inv_temps[0] as f64)).exp())
        .sum();
    assert!(((z0 - ref_z0).abs() / ref_z0.max(1e-12)) <= 1e-6);
    let kept0: f64 = p0
        .iter()
        .map(|&(_, v)| (((v as f64) - (max0 as f64)) * (inv_temps[0] as f64)).exp())
        .sum();
    assert!(kept0 >= (0.9001f64) * ref_z0);
    assert_eq!(p0[0].0, 0);

    let (p1, _) = out[1]
        .to_pairs_and_z(vocab)
        .ok_or("hist1024 row 1 greedy failed")?;
    assert_eq!(p1.len(), 1);
    assert_eq!(p1[0].0, 4242);
    assert_eq!(p1[0].1.to_bits(), 9.25f32.to_bits());

    let (mut p2, _) = out[2]
        .to_pairs_and_z(vocab)
        .ok_or("hist1024 row 2 top_k=128 unexpectedly overflowed")?;
    assert!(p2.len() >= 128 && p2.len() <= DSV41_HIST1024_MAX_CANDS);
    p2.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut ref2: Vec<(usize, f32)> = logits[2 * vocab..3 * vocab]
        .iter()
        .copied()
        .enumerate()
        .collect();
    ref2.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for k in 0..128 {
        assert_eq!(p2[k].0, ref2[k].0);
        assert_eq!(p2[k].1.to_bits(), ref2[k].1.to_bits());
    }

    assert!(out[3].is_overflow());
    assert!(out[3].to_pairs_and_z(vocab).is_none());

    eprintln!(
        "[wave-a10] k_dsv41_logits_hist1024_s1/s2 self-test (peaked top_p=0.90 cnt={}, greedy, top_k=128 cnt={}, overflow=4096) PASS",
        p0.len(),
        p2.len(),
    );
    Ok(())
}
