use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::CudaStream;
use ti_format::gguf::GgmlType;

use crate::runtime::cuda_graphs::{DecodeGraphKey, PHASE_SHEXP};
use crate::runtime::{
    ty_uses_f32_act, MoeGroupDesc, MoeTopKDesc, Qwen4LayerDev, Qwen4Runtime, DECODE_BATCH_MAX,
    Q8_1_BLOCK_BYTES,
};
use crate::vcache::{ExpertSlotPtrs, LayerExpertLayout};

impl Qwen4Runtime {
    pub(crate) fn launch_shexp(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_shexp_predeq(layer, x_f32, x_q8, m, use_prefill_tc, None, None, None, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_shexp_predeq(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        use_prefill_tc: bool,
        pre_gate_f16: Option<u64>,
        pre_up_f16: Option<u64>,
        pre_down_f16: Option<u64>,
        x_f16_ready: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_sh = self.cfg.n_ff_shexp;
        let x_f16 = self.scratch.x_f16.as_device_ptr();
        let sc = self.scratch.shexp_gate_sc.as_device_ptr();
        let sg = self.scratch.shexp_g.as_device_ptr();
        let su = self.scratch.shexp_u.as_device_ptr();
        let sm_q8 = self.scratch.shexp_mid_q8.as_device_ptr();
        let sout = self.scratch.shexp_out.as_device_ptr();

        if m > DECODE_BATCH_MAX
            && layer.ffn_gate_inp_shexp.n_rows == 1
            && matches!(
                layer.ffn_gate_inp_shexp.ty,
                GgmlType::F32 | GgmlType::BF16 | GgmlType::F16
            )
        {
            let func = match layer.ffn_gate_inp_shexp.ty {
                GgmlType::F32 => &self.k.dot_vec_f32,
                GgmlType::BF16 => &self.k.dot_vec_bf16,
                GgmlType::F16 => &self.k.dot_vec_f16,
                _ => unreachable!(),
            };
            let mut w = layer.ffn_gate_inp_shexp.dptr();
            let mut x = x_f32;
            let mut y = sc;
            let mut mi = m as i32;
            let mut ki = d as i32;
            let mut params = [
                &mut w as *mut u64 as *mut c_void,
                &mut x as *mut u64 as *mut c_void,
                &mut y as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dot_vec_{f32,bf16,f16} ABI (8 tokens/CTA).
            unsafe {
                func.launch(
                    (((m + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        } else {
            self.launch_gemv(&layer.ffn_gate_inp_shexp, x_f32, x_q8, sc, m, stream)?;
        }
        if use_prefill_tc {
            if !x_f16_ready {
                self.launch_f32_to_f16(x_f32, x_f16, m * d, stream)?;
            }
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_gate_shexp,
                pre_gate_f16,
                x_f32,
                x_q8,
                x_f16,
                sg,
                m,
                stream,
            )?;
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_up_shexp,
                pre_up_f16,
                x_f32,
                x_q8,
                x_f16,
                su,
                m,
                stream,
            )?;
        } else {
            self.launch_gemv(&layer.ffn_gate_shexp, x_f32, x_q8, sg, m, stream)?;
            self.launch_gemv(&layer.ffn_up_shexp, x_f32, x_q8, su, m, stream)?;
        }

        if use_prefill_tc && m > DECODE_BATCH_MAX {
            self.launch_swiglu_f32_to_f16(sg, su, x_f16, m * ff_sh, stream)?;
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_down_shexp,
                pre_down_f16,
                sg,
                sm_q8,
                x_f16,
                sout,
                m,
                stream,
            )
        } else {
            if ty_uses_f32_act(layer.ffn_down_shexp.ty) {
                let mut g_p = sg;
                let mut u_p = su;
                let mut o_p = sg;
                let mut n = (m * ff_sh) as i32;
                let mut p = [
                    &mut g_p as *mut u64 as *mut c_void,
                    &mut u_p as *mut u64 as *mut c_void,
                    &mut o_p as *mut u64 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_swiglu_f32 ABI.
                unsafe {
                    self.k.swiglu_f32.launch(
                        (((m * ff_sh + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            } else {
                let nb32 = ff_sh / 32;
                let grid_x = ((m * nb32 + 3) / 4) as u32;
                let mut g_p = sg;
                let mut u_p = su;
                let mut q_p = sm_q8;
                let mut mi = m as i32;
                let mut ffi = ff_sh as i32;
                let mut p = [
                    &mut g_p as *mut u64 as *mut c_void,
                    &mut u_p as *mut u64 as *mut c_void,
                    &mut q_p as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_swiglu_q8_1(gate, up, out_q8, rows, K) ABI.
                unsafe {
                    self.k
                        .swiglu_q8_1
                        .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            self.launch_gemv(&layer.ffn_down_shexp, sg, sm_q8, sout, m, stream)
        }
    }

    pub(crate) fn launch_moe_topk_soa16(
        &self,
        lay: &LayerExpertLayout,
        desc_ptr: u64,
        x_q8: u64,
        mid_q8: u64,
        tmp_down: u64,
        n_hits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_hits == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let gu_tiles = (n_hits * (ff / 64)).min(256) as u32;
        let mut dp = desc_ptr;
        let mut xp = x_q8;
        let mut mp = mid_q8;
        let mut ffi = ff as i32;
        let mut di = d as i32;

        match lay.gate_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.gate_ty {
                    GgmlType::IQ4_XS => &self.k.moe_topk_iq4_xs_gu,
                    GgmlType::IQ4_NL => &self.k.moe_topk_iq4_nl_gu,
                    GgmlType::Q2_0 => &self.k.moe_topk_q2_0_gu,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_*_soa16_gu_q8 ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, gp_val) = match lay.gate_ty {
                    GgmlType::IQ3_S => (&self.k.moe_topk_iq3_s_gu, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_topk_iq3_xxs_gu, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_topk_iq2_s_gu, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_topk_iq2_xs_gu, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_topk_iq2_xxs_gu, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_topk_iq1_m_gu, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_iq*_soa16_gu_q8(desc, X, mid, grid, ff, K) ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 topk gate/up quant {other:?}")),
        }

        let dn_tiles = (n_hits * ((d + 127) / 128)).min(256) as u32;
        let mut tdp = tmp_down;
        match lay.down_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.down_ty {
                    GgmlType::IQ4_XS => &self.k.moe_topk_iq4_xs_dn,
                    GgmlType::IQ4_NL => &self.k.moe_topk_iq4_nl_dn,
                    GgmlType::Q2_0 => &self.k.moe_topk_q2_0_dn,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut tdp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_*_soa16_down_p4 ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, gp_val) = match lay.down_ty {
                    GgmlType::IQ3_S => (&self.k.moe_topk_iq3_s_dn, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_topk_iq3_xxs_dn, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_topk_iq2_s_dn, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_topk_iq2_xs_dn, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_topk_iq2_xxs_dn, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_topk_iq1_m_dn, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut tdp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_iq*_soa16_down_p4(desc, mid, out, grid, N, K) ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 topk down quant {other:?}")),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_grouped_soa16_raw(
        &self,
        lay: &LayerExpertLayout,
        groups_ptr: u64,
        x_q8: u64,
        mid_q8: u64,
        dst_out: u64,
        grid_groups: usize,
        nd_arg: i32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if grid_groups == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let gu_tiles = (grid_groups * (ff / 64)).min(256) as u32;
        let mut gp_d = groups_ptr;
        let mut xp = x_q8;
        let mut mp = mid_q8;
        let mut nd = nd_arg;
        let mut ffi = ff as i32;
        let mut di = d as i32;

        match lay.gate_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.gate_ty {
                    GgmlType::IQ4_XS => &self.k.moe_grouped_iq4_xs_gu,
                    GgmlType::IQ4_NL => &self.k.moe_grouped_iq4_nl_gu,
                    GgmlType::Q2_0 => &self.k.moe_grouped_q2_0_gu,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_*_soa16_gu_q8(descs, X, mid, n_descs, ff, K) ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_val) = match lay.gate_ty {
                    GgmlType::IQ3_S => (&self.k.moe_grouped_iq3_s_gu, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_grouped_iq3_xxs_gu, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_grouped_iq2_s_gu, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_grouped_iq2_xs_gu, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_grouped_iq2_xxs_gu, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_grouped_iq1_m_gu, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gtp = grid_val;
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut gtp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_iq*_soa16_gu_q8(descs, X, mid, grid, n_descs, ff, K) ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 grouped gate/up quant {other:?}")),
        }

        let dn_tiles = (grid_groups * ((d + 127) / 128)).min(256) as u32;
        let mut dstp = dst_out;
        match lay.down_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.down_ty {
                    GgmlType::IQ4_XS => &self.k.moe_grouped_iq4_xs_dn,
                    GgmlType::IQ4_NL => &self.k.moe_grouped_iq4_nl_dn,
                    GgmlType::Q2_0 => &self.k.moe_grouped_q2_0_dn,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut dstp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_*_soa16_down(descs, mid, dst, n_descs, N, K) ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_val) = match lay.down_ty {
                    GgmlType::IQ3_S => (&self.k.moe_grouped_iq3_s_dn, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_grouped_iq3_xxs_dn, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_grouped_iq2_s_dn, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_grouped_iq2_xs_dn, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_grouped_iq2_xxs_dn, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_grouped_iq1_m_dn, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gtp = grid_val;
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut dstp as *mut u64 as *mut c_void,
                    &mut gtp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_iq*_soa16_down(descs, mid, dst, grid, n_descs, N, K) ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 grouped down quant {other:?}")),
        }
        Ok(())
    }

    pub(crate) fn launch_moe_grouped_soa16(
        &self,
        lay: &LayerExpertLayout,
        groups_ptr: u64,
        x_q8: u64,
        mid_q8: u64,
        dst_out: u64,
        n_groups: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_moe_grouped_soa16_raw(
            lay,
            groups_ptr,
            x_q8,
            mid_q8,
            dst_out,
            n_groups,
            n_groups as i32,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_grouped_reduce_add_shexp(
        &self,
        dst_cur: u64,
        tmp_down: u64,
        shexp_out: u64,
        shexp_gate_scalars: u64,
        groups_ptr: u64,
        nd_arg: i32,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let mut dst = dst_cur;
        let mut td = tmp_down;
        let mut sh = shexp_out;
        let mut sc = shexp_gate_scalars;
        let mut gp = groups_ptr;
        let mut nd = nd_arg;
        let mut mi = m as i32;
        let mut ni = d as i32;
        let mut p = [
            &mut dst as *mut u64 as *mut c_void,
            &mut td as *mut u64 as *mut c_void,
            &mut sh as *mut u64 as *mut c_void,
            &mut sc as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut nd as *mut i32 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_moe_grouped_reduce_add_shexp ABI.
        unsafe {
            self.k.moe_grouped_reduce_add_shexp.launch(
                (((d + 255) / 256) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )
        }
    }

    pub(crate) fn launch_moe_raw_single_expert_add(
        &self,
        lay: &LayerExpertLayout,
        ptrs: ExpertSlotPtrs,
        weight: f32,
        x_f32: u64,
        x_q8: u64,
        dst_out: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let g_p = self.scratch.moe_tmp_g.as_device_ptr();
        let u_p = self.scratch.moe_tmp_u.as_device_ptr();
        let m_q8 = self.scratch.moe_mid_q8.as_device_ptr();
        let dn_p = self.scratch.moe_tmp_down.as_device_ptr();

        self.launch_gemv_raw(ptrs.gate_ptr, lay.gate_ty, false, x_f32, x_q8, g_p, 1, ff, d, stream)?;
        self.launch_gemv_raw(ptrs.up_ptr, lay.up_ty, false, x_f32, x_q8, u_p, 1, ff, d, stream)?;
        if ty_uses_f32_act(lay.down_ty) {
            let mut gp = g_p;
            let mut up = u_p;
            let mut op = g_p;
            let mut n = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_f32 ABI.
            unsafe {
                self.k
                    .swiglu_f32
                    .launch((((ff + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else {
            let nb32 = ff / 32;
            let mut gp = g_p;
            let mut up = u_p;
            let mut qp = m_q8;
            let mut mi = 1i32;
            let mut ffi = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ffi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_q8_1(gate, up, out_q8, rows, K) ABI.
            unsafe {
                self.k.swiglu_q8_1.launch(
                    (((nb32 + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv_raw(ptrs.down_ptr, lay.down_ty, false, g_p, m_q8, dn_p, 1, d, ff, stream)?;
        {
            let mut dp = dn_p;
            let mut w = weight;
            let mut n = d as i32;
            let mut p = [
                &mut dp as *mut u64 as *mut c_void,
                &mut w as *mut f32 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_scale_inplace ABI.
            unsafe {
                self.k
                    .scale_inplace
                    .launch((((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        self.launch_add_inplace(dst_out, dn_p, d, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_raw_fetch_single_add(
        &self,
        lay: &LayerExpertLayout,
        ptrs: ExpertSlotPtrs,
        weight: f32,
        x_f32: u64,
        x_q8: u64,
        dst_out: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let g_p = self.scratch.prefill_exp_g.as_device_ptr();
        let u_p = self.scratch.prefill_exp_u.as_device_ptr();
        let m_q8 = self.scratch.prefill_exp_mid_f16.as_device_ptr();
        let dn_p = self.scratch.fetch_exp_dn.as_device_ptr();

        self.launch_gemv_raw(ptrs.gate_ptr, lay.gate_ty, false, x_f32, x_q8, g_p, 1, ff, d, stream)?;
        self.launch_gemv_raw(ptrs.up_ptr, lay.up_ty, false, x_f32, x_q8, u_p, 1, ff, d, stream)?;
        if ty_uses_f32_act(lay.down_ty) {
            let mut gp = g_p;
            let mut up = u_p;
            let mut op = g_p;
            let mut n = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_f32 ABI.
            unsafe {
                self.k
                    .swiglu_f32
                    .launch((((ff + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else {
            let nb32 = ff / 32;
            let mut gp = g_p;
            let mut up = u_p;
            let mut qp = m_q8;
            let mut mi = 1i32;
            let mut ffi = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ffi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_q8_1(gate, up, out_q8, rows, K) ABI.
            unsafe {
                self.k.swiglu_q8_1.launch(
                    (((nb32 + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv_raw(ptrs.down_ptr, lay.down_ty, false, g_p, m_q8, dn_p, 1, d, ff, stream)?;
        {
            let mut dp = dn_p;
            let mut w = weight;
            let mut n = d as i32;
            let mut p = [
                &mut dp as *mut u64 as *mut c_void,
                &mut w as *mut f32 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_scale_inplace ABI.
            unsafe {
                self.k
                    .scale_inplace
                    .launch((((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        self.launch_add_inplace(dst_out, dn_p, d, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_route_to(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        dst_ids: u64,
        dst_wts: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_moe_route_to_predeq(
            layer,
            x_f32,
            x_q8,
            dst_ids,
            dst_wts,
            m,
            use_prefill_tc,
            None,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_route_to_predeq(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        dst_ids: u64,
        dst_wts: u64,
        m: usize,
        use_prefill_tc: bool,
        pre_gate_inp_f16: Option<u64>,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let rl = self.scratch.router_logits.as_device_ptr();
        if use_prefill_tc && m > DECODE_BATCH_MAX {
            let x_f16 = self.scratch.x_f16.as_device_ptr();
            self.launch_f32_to_f16(x_f32, x_f16, m * self.cfg.n_embd, stream)?;
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_gate_inp,
                pre_gate_inp_f16,
                x_f32,
                x_q8,
                x_f16,
                rl,
                m,
                stream,
            )?;
        } else {
            self.launch_gemv(&layer.ffn_gate_inp, x_f32, x_q8, rl, m, stream)?;
        }
        let mut rlp = rl;
        let mut ids = dst_ids;
        let mut wts = dst_wts;
        let mut mi = m as i32;
        let mut ei = self.cfg.n_expert as i32;
        let mut ki = self.cfg.n_expert_used as i32;
        let mut params = [
            &mut rlp as *mut u64 as *mut c_void,
            &mut ids as *mut u64 as *mut c_void,
            &mut wts as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ei as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        if crate::moe::can_use_warp_topk_router(m, self.cfg.n_expert, self.cfg.n_expert_used) {
            // SAFETY: Argument types match k_moe_route_softmax_topk_warp ABI (0 B SMEM, 1 warp/row).
            unsafe {
                self.k
                    .moe_route_softmax_topk_warp
                    .launch((m as u32, 1, 1), (32, 1, 1), 0, stream, &mut params)
            }
        } else {
            // SAFETY: Argument types match k_moe_route_softmax_topk ABI.
            unsafe {
                self.k
                    .moe_route_softmax_topk
                    .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            }
        }
    }

    pub(crate) fn launch_moe_route(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_moe_route_to(
            layer,
            x_f32,
            x_q8,
            self.scratch.topk_ids.as_device_ptr(),
            self.scratch.topk_wts.as_device_ptr(),
            m,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_moe_full_resident_m1_gpu(
        &self,
        il: usize,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        route_already_launched: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let lay = self.vcache.layouts[il];
        if !route_already_launched {
            self.launch_moe_route(layer, x_f32, x_q8, 1, stream)?;
        }
        self.launch_shexp(layer, x_f32, x_q8, 1, false, stream)?;

        let desc_p = self.scratch.moe_desc.as_device_ptr();
        {
            let mut ids = self.scratch.topk_ids.as_device_ptr();
            let mut wts = self.scratch.topk_wts.as_device_ptr();
            let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
            let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
            let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
            let mut dp = desc_p;
            let mut ki = k_top as i32;
            let mut p = [
                &mut ids as *mut u64 as *mut c_void,
                &mut wts as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_build_resident_topk_desc ABI.
            unsafe {
                self.k
                    .moe_build_resident_topk_desc
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }

        self.launch_moe_topk_soa16(
            &lay,
            desc_p,
            x_q8,
            self.scratch.moe_mid_q8.as_device_ptr(),
            self.scratch.moe_tmp_down.as_device_ptr(),
            k_top,
            stream,
        )?;
        self.scratch.block_out.memset_zero_async(0, d * 4, stream)?;
        {
            let mut dst = out_f32;
            let mut td = self.scratch.moe_tmp_down.as_device_ptr();
            let mut sh = self.scratch.shexp_out.as_device_ptr();
            let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
            let mut nh = k_top as i32;
            let mut n = d as i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut td as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut nh as *mut i32 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_reduce_add_shexp ABI.
            unsafe {
                self.k.moe_reduce_add_shexp.launch(
                    (((d + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_moe_full_resident_mt_gpu(
        &self,
        il: usize,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        route_already_launched: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let lay = self.vcache.layouts[il];
        if !route_already_launched {
            self.launch_moe_route(layer, x_f32, x_q8, m, stream)?;
        }
        self.launch_shexp(layer, x_f32, x_q8, m, false, stream)?;
        self.scratch
            .block_out
            .memset_zero_async(0, m * d * 4, stream)?;

        let groups_p = self.scratch.moe_groups.as_device_ptr();
        {
            let mut ids = self.scratch.topk_ids.as_device_ptr();
            let mut wts = self.scratch.topk_wts.as_device_ptr();
            let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
            let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
            let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
            let mut gp = groups_p;
            let mut mi = m as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut ids as *mut u64 as *mut c_void,
                &mut wts as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_build_resident_groups ABI (256T parallel).
            unsafe {
                self.k
                    .moe_build_resident_groups
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        let tmp_dn = self.scratch.prefill_exp_dn.as_device_ptr();
        let grid_groups = crate::runtime::plan::moe_grouped_chunk_grid_bound(
            m * k_top,
            self.cfg.n_expert,
            crate::runtime::plan::MOE_GROUPED_TILE_M,
        );
        self.launch_moe_grouped_soa16_raw(
            &lay,
            groups_p,
            x_q8,
            self.scratch.moe_mid_q8.as_device_ptr(),
            tmp_dn,
            grid_groups,
            -((m * k_top) as i32),
            stream,
        )?;
        self.launch_moe_grouped_reduce_add_shexp(
            out_f32,
            tmp_dn,
            self.scratch.shexp_out.as_device_ptr(),
            self.scratch.shexp_gate_sc.as_device_ptr(),
            groups_p,
            -((m * k_top) as i32),
            m,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_moe_hybrid_decode(
        &mut self,
        il: usize,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        is_mtp: bool,
        route_already_launched: bool,
        use_shexp_graph: bool,
        slot_id: usize,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let lay = self.vcache.layouts[il];

        if self.vcache.full_resident && lay.gu_soa16 && lay.down_soa16 {
            let layer_ref = if is_mtp {
                self.mtp_block
                    .as_ref()
                    .ok_or_else(|| "run_moe_hybrid_decode missing mtp_block".to_string())?
            } else {
                &self.layers[il]
            };
            if m == 1 {
                return self.run_moe_full_resident_m1_gpu(
                    il,
                    layer_ref,
                    x_f32,
                    x_q8,
                    out_f32,
                    route_already_launched,
                    &self.stream_compute,
                );
            }
            if m <= DECODE_BATCH_MAX && m * k_top <= 128 {
                return self.run_moe_full_resident_mt_gpu(
                    il,
                    layer_ref,
                    x_f32,
                    x_q8,
                    out_f32,
                    m,
                    route_already_launched,
                    &self.stream_compute,
                );
            }
        }

        if !route_already_launched {
            let layer_ref = if is_mtp {
                self.mtp_block
                    .as_ref()
                    .ok_or_else(|| "run_moe_hybrid_decode missing mtp_block".to_string())?
            } else {
                &self.layers[il]
            };
            self.launch_moe_route(layer_ref, x_f32, x_q8, m, &self.stream_compute)?;
        }
        self.ev_compute_done.record(&self.stream_compute)?;
        self.stream_dma.wait_event(&self.ev_compute_done)?;

        {
            let ids_slice = self.scratch.h_router_ids.as_mut_slice();
            // SAFETY: h_router_ids is pinned and holds >= m * k_top i32 elements.
            let ids_i32 = unsafe {
                core::slice::from_raw_parts_mut(ids_slice.as_mut_ptr() as *mut i32, m * k_top)
            };
            self.scratch
                .topk_ids
                .download_at_async(0, ids_i32, &self.stream_dma)?;
            let wts_slice = self.scratch.h_router_wts.as_mut_slice();
            // SAFETY: h_router_wts is pinned and holds >= m * k_top f32 elements.
            let wts_f32 = unsafe {
                core::slice::from_raw_parts_mut(wts_slice.as_mut_ptr() as *mut f32, m * k_top)
            };
            self.scratch
                .topk_wts
                .download_at_async(0, wts_f32, &self.stream_dma)?;
            let x_slice = self.scratch.h_mixed_f32.as_mut_slice();
            // SAFETY: h_mixed_f32 is pinned and holds >= m * d f32 elements.
            let x_host = unsafe {
                core::slice::from_raw_parts_mut(x_slice.as_mut_ptr() as *mut f32, m * d)
            };
            self.scratch
                .mixed_f32
                .download_at_async(0, x_host, &self.stream_dma)?;
        }

        if use_shexp_graph && m == 1 && !is_mtp {
            let key = DecodeGraphKey {
                slot_id,
                layer: il,
                phase: PHASE_SHEXP,
                batch_m: 1,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = (|| -> Result<(), String> {
                    self.launch_shexp(
                        &self.layers[il],
                        x_f32,
                        x_q8,
                        1,
                        false,
                        &self.stream_compute,
                    )?;
                    self.scratch
                        .block_out
                        .memset_zero_async(0, d * 4, &self.stream_compute)
                })();
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                self.graphs
                    .insert_synced_and_launch(key, exec, &self.stream_compute)?;
                self.stats.graph_launches += 1;
            }
        } else {
            let layer_ref = if is_mtp {
                self.mtp_block
                    .as_ref()
                    .ok_or_else(|| "run_moe_hybrid_decode missing mtp_block".to_string())?
            } else {
                &self.layers[il]
            };
            self.launch_shexp(layer_ref, x_f32, x_q8, m, false, &self.stream_compute)?;
            self.scratch
                .block_out
                .memset_zero_async(0, m * d * 4, &self.stream_compute)?;
        }

        self.stream_dma.synchronize()?;

        self.dec_ids.clear();
        {
            let s = self.scratch.h_router_ids.as_slice();
            // SAFETY: h_router_ids contains m * k_top valid i32 entries after sync.
            let src = unsafe { core::slice::from_raw_parts(s.as_ptr() as *const i32, m * k_top) };
            self.dec_ids.extend_from_slice(src);
        }
        self.dec_wts.clear();
        {
            let s = self.scratch.h_router_wts.as_slice();
            // SAFETY: h_router_wts contains m * k_top valid f32 entries after sync.
            let src = unsafe { core::slice::from_raw_parts(s.as_ptr() as *const f32, m * k_top) };
            self.dec_wts.extend_from_slice(src);
        }

        self.dec_cpu_jobs.clear();
        self.dec_gpu_hits_m1.clear();
        self.dec_missed_eids.clear();
        self.dec_host_scratch.gpu_hit_entries.clear();
        self.dec_host_scratch.miss_sorted.clear();
        self.dec_host_scratch.miss_spans.clear();
        self.dec_host_scratch.pcie_staged.clear();

        for t in 0..m {
            for k in 0..k_top {
                let eid = self.dec_ids[t * k_top + k] as usize;
                let w = self.dec_wts[t * k_top + k];
                if let Some(ptrs) = self.vcache.lookup(il, eid) {
                    if m == 1 {
                        self.dec_gpu_hits_m1.push((ptrs, w));
                    } else {
                        self.dec_host_scratch
                            .gpu_hit_entries
                            .push((eid, ptrs, t, w));
                    }
                    continue;
                }
                self.dec_cpu_jobs.push((t, eid, w));
                if !self.dec_missed_eids.contains(&eid) {
                    self.dec_missed_eids.push(eid);
                }
            }
        }
        if self.dec_host_scratch.gpu_hit_entries.len() > 1 {
            self.dec_host_scratch
                .gpu_hit_entries
                .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        }

        let mut pcie_span_count = 0usize;
        if !self.dec_cpu_jobs.is_empty() {
            for &(t, eid, w) in &self.dec_cpu_jobs {
                self.dec_host_scratch.miss_sorted.push((eid, t, w));
            }
            self.dec_host_scratch
                .miss_sorted
                .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let n_sorted = self.dec_host_scratch.miss_sorted.len();
            let mut run_start = 0usize;
            while run_start < n_sorted {
                let eid = self.dec_host_scratch.miss_sorted[run_start].0;
                let mut run_end = run_start + 1;
                while run_end < n_sorted && self.dec_host_scratch.miss_sorted[run_end].0 == eid {
                    run_end += 1;
                }
                self.dec_host_scratch
                    .miss_spans
                    .push((eid, run_start, run_end - run_start));
                run_start = run_end;
            }
            self.dec_host_scratch
                .miss_spans
                .sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            let r4_active = self.cpu_moe.r4_store().is_some();
            let shared_cnt = if m >= 2 {
                self.dec_host_scratch
                    .miss_spans
                    .iter()
                    .take_while(|s| s.2 >= 2)
                    .count()
            } else {
                self.dec_host_scratch.miss_spans.len()
            };
            let n_pcie = if m == 1 && r4_active {
                0
            } else {
                self.vcache.pcie_auto.pcie_miss_count_for_m(
                    m,
                    shared_cnt,
                    self.rt_cfg.decode_pcie_auto && !self.deterministic,
                )
            };
            if n_pcie > 0 && n_pcie < self.dec_host_scratch.miss_spans.len() {
                pcie_span_count = n_pcie;
                self.dec_cpu_jobs.clear();
                for &(_, start, len) in &self.dec_host_scratch.miss_spans[n_pcie..] {
                    for &(eid, t, w) in &self.dec_host_scratch.miss_sorted[start..start + len] {
                        self.dec_cpu_jobs.push((t, eid, w));
                    }
                }
            }
        }

        let has_cpu = !self.dec_cpu_jobs.is_empty();
        let cpu_miss_bytes = self.dec_cpu_jobs.len().saturating_mul(lay.slot_stride);
        let t_cpu0 = Instant::now();
        if has_cpu {
            let x_ptr = self.scratch.h_mixed_f32.as_ptr() as *const f32;
            let out_ptr = self.scratch.h_cpu_moe_out.as_mut_ptr() as *mut f32;
            let jobs_ptr = self.dec_cpu_jobs.as_ptr();
            let jobs_len = self.dec_cpu_jobs.len();
            // SAFETY: h_mixed_f32, dec_cpu_jobs, and h_cpu_moe_out remain live and untouched until finish_bg.
            let (x_slice, jobs_slice, out_slice) = unsafe {
                (
                    core::slice::from_raw_parts(x_ptr, m * d),
                    core::slice::from_raw_parts(jobs_ptr, jobs_len),
                    core::slice::from_raw_parts_mut(out_ptr, m * d),
                )
            };
            // SAFETY: jobs_slice, x_slice, and out_slice remain live until finish_bg below.
            unsafe {
                self.cpu_moe
                    .launch_layer_batch_bg(self.cpu_pool, il, x_slice, m, jobs_slice, out_slice);
            }
        }

        let t_pcie0 = Instant::now();
        if pcie_span_count > 0 {
            let lyr = self.cpu_moe.layers[il];
            let r4_store = self.cpu_moe.r4_store();
            let dax_ok = self.rt_cfg.dax_dma
                && r4_store.is_none()
                && self
                    .dax_window
                    .ensure_layer_pinned(&self.ctx, &lyr, self.cfg.n_expert);
            let mut idx = 0usize;
            while idx < pcie_span_count {
                if dax_ok {
                    let (eid, span_start, span_len) = self.dec_host_scratch.miss_spans[idx];
                    let (si, ptrs) = self.vcache.dma_ring.stage_expert_direct_dax(
                        &lyr,
                        &lay,
                        eid,
                        &self.stream_dma,
                    )?;
                    self.dec_host_scratch
                        .pcie_staged
                        .push((si, ptrs, eid, span_start, span_len));
                    idx += 1;
                } else {
                    let take = (pcie_span_count - idx).min(3);
                    let mut eids = [0usize; 3];
                    for j in 0..take {
                        eids[j] = self.dec_host_scratch.miss_spans[idx + j].0;
                    }
                    self.dec_host_scratch.dma_batch_buf.clear();
                    self.vcache.dma_ring.stage_experts_batch_r4(
                        il,
                        &lyr,
                        &lay,
                        &eids[..take],
                        &self.stream_dma,
                        r4_store.as_ref(),
                        None,
                        &mut self.dec_host_scratch.dma_batch_buf,
                    )?;
                    for j in 0..take {
                        let (si, ptrs) = self.dec_host_scratch.dma_batch_buf[j];
                        let (eid, span_start, span_len) =
                            self.dec_host_scratch.miss_spans[idx + j];
                        self.dec_host_scratch
                            .pcie_staged
                            .push((si, ptrs, eid, span_start, span_len));
                    }
                    idx += take;
                }
            }
            self.stats.pcie_dma_us += t_pcie0.elapsed().as_micros() as u64;
        }

        let t_gpu0 = Instant::now();
        if m == 1 {
            if !self.dec_gpu_hits_m1.is_empty() && lay.gu_soa16 && lay.down_soa16 {
                let mut desc = MoeTopKDesc::default();
                let n_hits = self.dec_gpu_hits_m1.len();
                desc.n_hits = n_hits as i32;
                for (i, &(ptrs, w)) in self.dec_gpu_hits_m1.iter().enumerate() {
                    desc.g_ptrs[i] = ptrs.gate_ptr;
                    desc.u_ptrs[i] = ptrs.up_ptr;
                    desc.d_ptrs[i] = ptrs.down_ptr;
                    desc.weights[i] = w;
                }
                let db = core::mem::size_of::<MoeTopKDesc>();
                // SAFETY: MoeTopKDesc is repr(C) POD matching device struct layout.
                let src_bytes = unsafe {
                    core::slice::from_raw_parts(&desc as *const MoeTopKDesc as *const u8, db)
                };
                self.scratch.h_moe_desc.as_mut_slice()[..db].copy_from_slice(src_bytes);
                // SAFETY: h_moe_desc is pinned host memory of size >= db, kept live across stream_compute.
                unsafe {
                    self.scratch.moe_desc.upload_at_async_raw(
                        0,
                        self.scratch.h_moe_desc.as_ptr(),
                        db,
                        &self.stream_compute,
                    )?;
                }
                self.launch_moe_topk_soa16(
                    &lay,
                    self.scratch.moe_desc.as_device_ptr(),
                    x_q8,
                    self.scratch.moe_mid_q8.as_device_ptr(),
                    self.scratch.moe_tmp_down.as_device_ptr(),
                    n_hits,
                    &self.stream_compute,
                )?;
                let mut dst = out_f32;
                let mut td = self.scratch.moe_tmp_down.as_device_ptr();
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut nh = n_hits as i32;
                let mut n = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut td as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut nh as *mut i32 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_reduce_add_shexp ABI.
                unsafe {
                    self.k.moe_reduce_add_shexp.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            } else {
                for i in 0..self.dec_gpu_hits_m1.len() {
                    let (ptrs, w) = self.dec_gpu_hits_m1[i];
                    self.launch_moe_raw_single_expert_add(
                        &lay,
                        ptrs,
                        w,
                        x_f32,
                        x_q8,
                        out_f32,
                        &self.stream_compute,
                    )?;
                }
                let mut dst = out_f32;
                let mut td = self.scratch.moe_tmp_down.as_device_ptr();
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut nh = 0i32;
                let mut n = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut td as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut nh as *mut i32 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_reduce_add_shexp ABI.
                unsafe {
                    self.k.moe_reduce_add_shexp.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
        } else {
            if !self.dec_host_scratch.gpu_hit_entries.is_empty() && lay.gu_soa16 && lay.down_soa16 {
                let hits = &self.dec_host_scratch.gpu_hit_entries;
                let groups = &mut self.dec_host_scratch.moe_groups;
                groups.clear();
                let mut mid_cur = 0i32;
                let hits_len = hits.len();
                let mut run_start = 0usize;
                while run_start < hits_len {
                    let eid = hits[run_start].0;
                    let ptrs = hits[run_start].1;
                    let mut run_end = run_start + 1;
                    while run_end < hits_len && hits[run_end].0 == eid {
                        run_end += 1;
                    }
                    for chunk in hits[run_start..run_end].chunks(4) {
                        let mut gd = MoeGroupDesc {
                            gate_ptr: ptrs.gate_ptr,
                            up_ptr: ptrs.up_ptr,
                            down_ptr: ptrs.down_ptr,
                            m_cnt: chunk.len() as i32,
                            mid_base: mid_cur,
                            tok_ids: [0; 4],
                            weights: [0.0; 4],
                        };
                        for (i, &(_, _, t, w)) in chunk.iter().enumerate() {
                            gd.tok_ids[i] = t as i32;
                            gd.weights[i] = w;
                        }
                        mid_cur += chunk.len() as i32;
                        groups.push(gd);
                    }
                    run_start = run_end;
                }
                let n_groups = groups.len();
                let gbytes = n_groups * core::mem::size_of::<MoeGroupDesc>();
                // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
                let src_b = unsafe {
                    core::slice::from_raw_parts(groups.as_ptr() as *const u8, gbytes)
                };
                self.scratch.h_moe_groups.as_mut_slice()[..gbytes].copy_from_slice(src_b);
                // SAFETY: h_moe_groups is pinned host memory of size >= gbytes, kept live across stream_compute.
                unsafe {
                    self.scratch.moe_groups.upload_at_async_raw(
                        0,
                        self.scratch.h_moe_groups.as_ptr(),
                        gbytes,
                        &self.stream_compute,
                    )?;
                }
                let tmp_dn = self.scratch.prefill_exp_dn.as_device_ptr();
                self.launch_moe_grouped_soa16(
                    &lay,
                    self.scratch.moe_groups.as_device_ptr(),
                    x_q8,
                    self.scratch.moe_mid_q8.as_device_ptr(),
                    tmp_dn,
                    n_groups,
                    &self.stream_compute,
                )?;
                self.launch_moe_grouped_reduce_add_shexp(
                    out_f32,
                    tmp_dn,
                    self.scratch.shexp_out.as_device_ptr(),
                    self.scratch.shexp_gate_sc.as_device_ptr(),
                    self.scratch.moe_groups.as_device_ptr(),
                    n_groups as i32,
                    m,
                    &self.stream_compute,
                )?;
            } else {
                let x_q8_stride = (d / 32) * Q8_1_BLOCK_BYTES;
                for idx in 0..self.dec_host_scratch.gpu_hit_entries.len() {
                    let (_, ptrs, t, w) = self.dec_host_scratch.gpu_hit_entries[idx];
                    self.launch_moe_raw_single_expert_add(
                        &lay,
                        ptrs,
                        w,
                        x_f32 + (t * d * 4) as u64,
                        x_q8 + (t * x_q8_stride) as u64,
                        out_f32 + (t * d * 4) as u64,
                        &self.stream_compute,
                    )?;
                }
                let mut dst = out_f32;
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut mi = m as i32;
                let mut di = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_shexp_gate_add_mt ABI.
                unsafe {
                    self.k.shexp_gate_add_mt.launch(
                        (((m * d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
        }
        if !self.dec_host_scratch.pcie_staged.is_empty() {
            let ff_dim = self.cfg.n_ff_exp;
            let x_q8_stride = (d / 32) * Q8_1_BLOCK_BYTES;
            let n_staged = self.dec_host_scratch.pcie_staged.len();
            for p_idx in 0..n_staged {
                let (si, ring_ptrs, eid, span_start, span_len) =
                    self.dec_host_scratch.pcie_staged[p_idx];
                self.stream_compute
                    .wait_event(&self.vcache.dma_ring.dma_done_events[si])?;
                for s_idx in span_start..span_start + span_len {
                    let (_, t, w) = self.dec_host_scratch.miss_sorted[s_idx];
                    self.launch_moe_raw_single_expert_add(
                        &lay,
                        ring_ptrs,
                        w,
                        x_f32 + (t * d * 4) as u64,
                        x_q8 + (t * x_q8_stride) as u64,
                        out_f32 + (t * d * 4) as u64,
                        &self.stream_compute,
                    )?;
                }
                if self.vcache.can_promote_this_token() {
                    let k_ref = &self.k;
                    let _ = self.vcache.maybe_admit_from_ring_d2d(
                        il,
                        eid,
                        ring_ptrs.gate_ptr,
                        &self.stream_compute,
                        |_il, ptrs, l, st| {
                            Self::repack_expert_slot_soa16(k_ref, d, ff_dim, ptrs, l, st)
                        },
                    )?;
                }
                self.vcache
                    .dma_ring
                    .mark_ring_slot_done(si, &self.stream_compute)?;
            }
            let pcie_us = t_pcie0.elapsed().as_micros() as u64;
            self.vcache
                .pcie_auto
                .observe_pcie(n_staged.saturating_mul(lay.slot_stride), pcie_us);
        }
        self.stats.moe_gpu_us += t_gpu0.elapsed().as_micros() as u64;

        if has_cpu {
            self.cpu_moe.finish_bg(self.cpu_pool);
            let cpu_us = t_cpu0.elapsed().as_micros() as u64;
            self.stats.moe_cpu_us += cpu_us;
            self.vcache.pcie_auto.observe_cpu(cpu_miss_bytes, cpu_us);
            self.launch_add_inplace_from_mapped(
                out_f32,
                self.scratch.h_cpu_moe_out.as_device_ptr(),
                m * d,
                &self.stream_compute,
            )?;
        }

        if self.vcache.can_h2d_promote_this_token() && !self.dec_missed_eids.is_empty() {
            let lyr = self.cpu_moe.layers[il];
            let r4_store = self.cpu_moe.r4_store();
            let k_ref = &self.k;
            let ff_dim = self.cfg.n_ff_exp;
            for i in 0..self.dec_missed_eids.len() {
                if !self.vcache.can_h2d_promote_this_token() {
                    break;
                }
                let eid = self.dec_missed_eids[i];
                let _ = self.vcache.maybe_promote_r4(
                    il,
                    eid,
                    &lyr,
                    r4_store.as_deref(),
                    &self.stream_dma,
                    |_il, ptrs, l, st| Self::repack_expert_slot_soa16(k_ref, d, ff_dim, ptrs, l, st),
                    |_il, src_r4, dst_soa, l, st| {
                        Self::repack_expert_slot_r4_to_soa16(k_ref, d, ff_dim, src_r4, dst_soa, l, st)
                    },
                )?;
            }
            self.has_pending_promote = self.vcache.has_pending_promotes();
        }
        Ok(())
    }

}
