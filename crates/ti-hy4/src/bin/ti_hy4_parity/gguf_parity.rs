use std::path::{Path, PathBuf};
use std::time::Instant;

use ti_hy4::attn::AttnPrecision;
use ti_hy4::dfly2::DraftMode;
use ti_hy4::gguf::{
    DFly21QuantMode, DFly21Weights, Hy4GgufCpuRuntime, Hy4GgufRuntime, Hy4GgufRuntimeOptions,
};
use ti_hy4::{argmax_f32, compare_f32, BatchTokenStep};
use ti_kv::KvDtype;
use ti_sched::SamplingParams;

pub struct GgufParityArgs {
    pub gguf: PathBuf,
    pub engram: Option<PathBuf>,
    pub dfly21: Option<PathBuf>,
    pub dfly21_quant: DFly21QuantMode,
    pub ref_json: Option<PathBuf>,
    pub use_gpu: bool,
    pub check_determinism: bool,
    pub kv_q8: bool,
    pub fp16_act: bool,
    pub use_cuda_graphs: bool,
    pub prefill_chunk: usize,
    pub vram_experts_mib: usize,
    pub max_kv_tokens: usize,
    pub gen_steps: usize,
    pub threads: usize,
    pub dfly_max_k: usize,
    pub dfly_conf: f32,
    pub expert_profile: Option<PathBuf>,
    pub record_expert_profile: Option<PathBuf>,
    pub decensor_basis: Option<PathBuf>,
    pub decensor_strength: f32,
    pub router_steer: Option<PathBuf>,
    pub router_steer_strength: f32,
    pub hist1024: bool,
    pub hugetlb_1g: bool,
}

struct RefOracleJson {
    prompt_ids: Vec<i32>,
    output_ids: Vec<i32>,
    logits: Vec<f32>,
    top1_id: Option<i32>,
}

fn extract_json_i32_array(doc: &str, key: &str) -> Option<Vec<i32>> {
    let pat = format!("\"{key}\"");
    let pos = doc.find(&pat)?;
    let rest = &doc[pos + pat.len()..];
    let lb = rest.find('[')?;
    let after = &rest[lb + 1..];
    let rb = after.find(']')?;
    let body = &after[..rb];
    let mut out = Vec::new();
    for tok in body.split(',') {
        let s = tok.trim();
        if s.is_empty() {
            continue;
        }
        out.push(s.parse::<i32>().ok()?);
    }
    Some(out)
}

fn extract_json_f32_array(doc: &str, key: &str) -> Option<Vec<f32>> {
    let pat = format!("\"{key}\"");
    let pos = doc.find(&pat)?;
    let rest = &doc[pos + pat.len()..];
    let lb = rest.find('[')?;
    let after = &rest[lb + 1..];
    let rb = after.find(']')?;
    let body = &after[..rb];
    let mut out = Vec::new();
    for tok in body.split(',') {
        let s = tok.trim();
        if s.is_empty() {
            continue;
        }
        out.push(s.parse::<f32>().ok()?);
    }
    Some(out)
}

fn extract_json_i32_scalar(doc: &str, key: &str) -> Option<i32> {
    let pat = format!("\"{key}\"");
    let pos = doc.find(&pat)?;
    let rest = &doc[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit() && c != '-')
        .unwrap_or(after.len());
    after[..end].parse::<i32>().ok()
}

fn load_ref_oracle_json(path: &Path) -> Result<RefOracleJson, String> {
    let txt = std::fs::read_to_string(path)
        .map_err(|e| format!("failed reading --ref-json {}: {e}", path.display()))?;
    let prompt_ids = extract_json_i32_array(&txt, "prompt_ids")
        .or_else(|| extract_json_i32_array(&txt, "tokens"))
        .ok_or_else(|| format!("{}: missing prompt_ids/tokens array", path.display()))?;
    let output_ids = extract_json_i32_array(&txt, "output_ids")
        .or_else(|| extract_json_i32_array(&txt, "gen_ids"))
        .or_else(|| extract_json_i32_array(&txt, "greedy_ids"))
        .unwrap_or_default();
    let logits = extract_json_f32_array(&txt, "last_logits")
        .or_else(|| extract_json_f32_array(&txt, "logits"))
        .or_else(|| extract_json_f32_array(&txt, "ref_logits"))
        .unwrap_or_default();
    let top1_id = extract_json_i32_scalar(&txt, "top1_id")
        .or_else(|| extract_json_i32_scalar(&txt, "top1"));
    Ok(RefOracleJson {
        prompt_ids,
        output_ids,
        logits,
        top1_id,
    })
}

fn gpu_prefill_with_radix(
    rt: &mut Hy4GgufRuntime,
    prompt_ids: &[i32],
    commit: bool,
) -> Result<(usize, Vec<f32>), String> {
    let mut seq = rt.allocate_seq(prompt_ids)?;
    let cached = seq.cached_tokens;
    let mut history: Vec<i32> = Vec::with_capacity(prompt_ids.len());
    history.extend_from_slice(&prompt_ids[..cached]);
    let mut step0_logits = Vec::new();
    let mut offset = cached;
    let chunk_cap = rt.max_chunk().max(1);
    while offset < prompt_ids.len() {
        let end = (offset + chunk_cap).min(prompt_ids.len());
        let sub = &prompt_ids[offset..end];
        let phys = rt.reserve_positions(&mut seq, sub.len())?;
        let positions: Vec<i32> = (offset..end).map(|p| p as i32).collect();
        history.extend_from_slice(sub);
        let hist_refs: Vec<&[i32]> = vec![history.as_slice(); sub.len()];
        let seq_refs: Vec<&ti_kv::SeqKvState> = vec![&seq; sub.len()];
        let want_last = end == prompt_ids.len();
        let lrows: Vec<usize> = if want_last {
            vec![sub.len() - 1]
        } else {
            Vec::new()
        };
        let batch = BatchTokenStep {
            tokens: sub,
            positions: &positions,
            tok_histories: &hist_refs,
            seq_states: &seq_refs,
            phys_slots: &phys,
            logit_rows: &lrows,
        };
        let out = rt.step_batch(&batch)?;
        if want_last {
            step0_logits = out;
        }
        offset = end;
    }
    if commit {
        rt.commit_prefix(&seq, prompt_ids);
    }
    rt.free_seq(seq);
    Ok((cached, step0_logits))
}

fn gpu_greedy_rollout(
    rt: &mut Hy4GgufRuntime,
    prompt_ids: &[i32],
    gen_steps: usize,
    use_spec: bool,
) -> Result<(Vec<f32>, Vec<i32>, usize, usize), String> {
    let mut seq = rt.allocate_seq(prompt_ids)?;
    let mut history: Vec<i32> = Vec::with_capacity(prompt_ids.len() + gen_steps);
    let mut step0_logits = Vec::new();
    let mut offset = 0usize;
    let chunk_cap = rt.max_chunk().max(1);
    while offset < prompt_ids.len() {
        let end = (offset + chunk_cap).min(prompt_ids.len());
        let sub = &prompt_ids[offset..end];
        let phys = rt.reserve_positions(&mut seq, sub.len())?;
        let positions: Vec<i32> = (offset..end).map(|p| p as i32).collect();
        history.extend_from_slice(sub);
        let hist_refs: Vec<&[i32]> = vec![history.as_slice(); sub.len()];
        let seq_refs: Vec<&ti_kv::SeqKvState> = vec![&seq; sub.len()];
        let want_last = end == prompt_ids.len();
        let lrows: Vec<usize> = if want_last {
            vec![sub.len() - 1]
        } else {
            Vec::new()
        };
        let batch = BatchTokenStep {
            tokens: sub,
            positions: &positions,
            tok_histories: &hist_refs,
            seq_states: &seq_refs,
            phys_slots: &phys,
            logit_rows: &lrows,
        };
        let out = rt.step_batch(&batch)?;
        if want_last {
            step0_logits = out;
        }
        offset = end;
    }

    let mut generated = Vec::with_capacity(gen_steps);
    let mut drafted_total = 0usize;
    let mut accepted_total = 0usize;
    let mut next_tok = argmax_f32(&step0_logits).0 as i32;
    let sampling = SamplingParams::default();
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;

    while generated.len() < gen_steps {
        generated.push(next_tok);
        if generated.len() >= gen_steps {
            break;
        }
        let anchor_pos = history.len();
        if use_spec && rt.has_dfly21() {
            let max_d = (gen_steps - generated.len()).min(7);
            let drafts = rt.draft_tokens_with_history(
                next_tok,
                anchor_pos,
                &seq,
                &history,
                max_d,
                &sampling,
                &mut rng_state,
            )?;
            if !drafts.is_empty() {
                drafted_total += drafts.len();
                let m = 1 + drafts.len();
                let mut toks = Vec::with_capacity(m);
                toks.push(next_tok);
                for d in &drafts {
                    toks.push(d.token_id);
                }
                let orig_len = seq.seq_len;
                let phys = rt.reserve_positions(&mut seq, m)?;
                let swa_slots: Vec<usize> = phys.iter().map(|p| p.1).collect();
                rt.snapshot_swa_for_spec(&swa_slots)?;
                let positions: Vec<i32> = (0..m).map(|j| (anchor_pos + j) as i32).collect();
                history.extend_from_slice(&toks);
                let hist_refs: Vec<&[i32]> = vec![history.as_slice(); m];
                let seq_refs: Vec<&ti_kv::SeqKvState> = vec![&seq; m];
                let lrows: Vec<usize> = (0..m).collect();
                let batch = BatchTokenStep {
                    tokens: &toks,
                    positions: &positions,
                    tok_histories: &hist_refs,
                    seq_states: &seq_refs,
                    phys_slots: &phys,
                    logit_rows: &lrows,
                };
                let logits = rt.step_batch(&batch)?;
                let v = rt.vocab_size();
                let mut acc = 0usize;
                let mut bonus_tok = 0i32;
                for j in 0..m {
                    let row = &logits[j * v..(j + 1) * v];
                    let pred = argmax_f32(row).0 as i32;
                    if j < drafts.len() && pred == drafts[j].token_id {
                        acc += 1;
                        if generated.len() < gen_steps {
                            generated.push(pred);
                        }
                    } else {
                        bonus_tok = pred;
                        break;
                    }
                    if j + 1 == m {
                        bonus_tok = pred;
                    }
                }
                accepted_total += acc;
                let new_len = orig_len + 1 + acc;
                history.truncate(anchor_pos + 1 + acc);
                rt.finish_spec_verify(&mut seq, new_len, acc, &swa_slots, 1 + acc)?;
                next_tok = bonus_tok;
                continue;
            }
        }

        let phys = rt.reserve_positions(&mut seq, 1)?;
        let pos_arr = [anchor_pos as i32];
        history.push(next_tok);
        let hist_refs = [history.as_slice()];
        let seq_refs = [&seq];
        let lrows = [0usize];
        let tok_arr = [next_tok];
        let batch = BatchTokenStep {
            tokens: &tok_arr,
            positions: &pos_arr,
            tok_histories: &hist_refs,
            seq_states: &seq_refs,
            phys_slots: &phys,
            logit_rows: &lrows,
        };
        let out = rt.step_batch(&batch)?;
        next_tok = argmax_f32(&out).0 as i32;
    }

    rt.free_seq(seq);
    Ok((step0_logits, generated, drafted_total, accepted_total))
}

pub fn run_gguf_parity(args: GgufParityArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let oracle_opt = if let Some(ref p) = args.ref_json {
        Some(load_ref_oracle_json(p)?)
    } else {
        None
    };

    if args.use_gpu {
        let draft_mode = if args.dfly21.is_some() {
            DraftMode::Dfly2
        } else {
            DraftMode::Off
        };
        let opts = Hy4GgufRuntimeOptions {
            threads: args.threads,
            vram_experts_mib: args.vram_experts_mib,
            max_kv_tokens: args.max_kv_tokens,
            kv_dtype: if args.kv_q8 { KvDtype::Q8 } else { KvDtype::Fp16 },
            max_swa_slots: 2,
            use_cuda_graphs: args.use_cuda_graphs,
            prefill_chunk: args.prefill_chunk,
            draft_mode,
            dfly21_path: args.dfly21.clone(),
            dfly21_quant: args.dfly21_quant,
            dfly_max_k: args.dfly_max_k,
            dfly_conf_threshold: args.dfly_conf,
            expert_profile_path: args.expert_profile.clone(),
            record_profile_path: args.record_expert_profile.clone(),
            decensor_basis_path: args.decensor_basis.clone(),
            decensor_strength: args.decensor_strength,
            router_steer_path: args.router_steer.clone(),
            router_steer_strength: args.router_steer_strength,
            hist1024_sampling: args.hist1024,
            hugetlb_1g: args.hugetlb_1g,
            deterministic: args.check_determinism,
            prec: AttnPrecision {
                kv_q8: args.kv_q8,
                fp16_act: args.fp16_act,
            },
            ..Hy4GgufRuntimeOptions::default()
        };
        let mut rt = Hy4GgufRuntime::open(&args.gguf, args.engram.as_deref(), opts)?;
        println!(
            "HY4_GGUF_GPU_LOAD_OK load_s={:.2} vram_mib={:.1} zone_a_gib={:.2} vram_experts={} engram={} dfly21={} hist1024={}",
            t0.elapsed().as_secs_f64(),
            rt.vram_used_bytes() as f64 / (1024.0 * 1024.0),
            rt.zone_a_used_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            rt.vram_expert_count(),
            rt.has_engram(),
            rt.has_dfly21(),
            rt.hist1024_sampling(),
        );

        let prompt_ids: Vec<i32> = if let Some(ref o) = oracle_opt {
            o.prompt_ids.clone()
        } else {
            vec![rt.cfg().bos, 1, 2, 3]
        };
        let gen_n = args.gen_steps.max(1);
        let (logits1, gen1, _, _) = gpu_greedy_rollout(&mut rt, &prompt_ids, gen_n, false)?;
        let (got_top1, got_v1) = argmax_f32(&logits1);
        println!(
            "HY4_GGUF_GPU_STEP_OK prompt_len={} top1={} ({:.4}) gen_ids={:?}",
            prompt_ids.len(),
            got_top1,
            got_v1,
            gen1
        );

        if let Some(ref o) = oracle_opt {
            if let Some(expected_top1) = o.top1_id {
                if got_top1 as i32 != expected_top1 {
                    return Err(format!(
                        "HY4 GGUF GPU top1 mismatch: got {got_top1} != ref {expected_top1}"
                    ));
                }
            }
            if !o.logits.is_empty() && o.logits.len() == logits1.len() {
                let st = compare_f32(&logits1, &o.logits);
                let (ref_top1, ref_v1) = argmax_f32(&o.logits);
                println!(
                    "HY4_GGUF_GPU_ORACLE rel_l2={:.4e} cos={:.6} top1={} ({:.4}) vs ref={} ({:.4})",
                    st.rel_l2, st.cosine, got_top1, got_v1, ref_top1, ref_v1
                );
                if st.cosine < 0.99 || got_top1 != ref_top1 {
                    return Err(format!(
                        "HY4 GGUF GPU oracle parity failed: cos={:.6} top1={got_top1} vs {ref_top1}",
                        st.cosine
                    ));
                }
            }
            if !o.output_ids.is_empty() {
                let cmp_len = o.output_ids.len().min(gen1.len());
                if gen1[..cmp_len] != o.output_ids[..cmp_len] {
                    return Err(format!(
                        "HY4 GGUF GPU greedy mismatch: got {:?} vs ref {:?}",
                        &gen1[..cmp_len],
                        &o.output_ids[..cmp_len]
                    ));
                }
            }
            println!("HY4_GGUF_GPU_ORACLE_OK");
        }

        if args.check_determinism {
            let (logits2, gen2, _, _) = gpu_greedy_rollout(&mut rt, &prompt_ids, gen_n, false)?;
            if gen1 != gen2 {
                return Err(format!(
                    "HY4 GGUF determinism FAILED: run1={gen1:?} vs run2={gen2:?}"
                ));
            }
            let max_diff = logits1
                .iter()
                .zip(logits2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if max_diff > 0.0 {
                return Err(format!(
                    "HY4 GGUF bit-exact determinism FAILED: max_logit_diff={max_diff:.6e}"
                ));
            }
            let mut p36: Vec<i32> = Vec::with_capacity(36);
            for i in 0..36usize {
                let tok = if i < prompt_ids.len() {
                    prompt_ids[i]
                } else {
                    100 + (i as i32)
                };
                p36.push(tok.clamp(0, (rt.vocab_size() as i32).saturating_sub(1)));
            }
            let (cached_cold, logits_cold36) = gpu_prefill_with_radix(&mut rt, &p36, true)?;
            let (cached_warm, logits_warm4) = gpu_prefill_with_radix(&mut rt, &p36, false)?;
            if cached_warm != 32 {
                return Err(format!(
                    "HY4 GGUF radix m=36 vs 32+4 FAILED: expected cached_warm=32, got {cached_warm} (cold={cached_cold})"
                ));
            }
            let top1_cold36 = argmax_f32(&logits_cold36).0;
            let top1_warm4 = argmax_f32(&logits_warm4).0;
            let radix_max_diff = logits_cold36
                .iter()
                .zip(logits_warm4.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let radix_st = compare_f32(&logits_cold36, &logits_warm4);
            if top1_cold36 != top1_warm4 || radix_st.rel_l2 > 1e-4 {
                return Err(format!(
                    "HY4 GGUF cold m=36 vs warm 32+4 parity FAILED: top1={top1_cold36} vs {top1_warm4} max_diff={radix_max_diff:.6e} rel_l2={:.6e}",
                    radix_st.rel_l2
                ));
            }
            if rt.has_dfly21() {
                let (_logits_s, gen_s, drafted, accepted) =
                    gpu_greedy_rollout(&mut rt, &prompt_ids, gen_n, true)?;
                if gen_s != gen1 {
                    return Err(format!(
                        "HY4 GGUF DFly2.1 greedy invariance FAILED: spec={gen_s:?} vs base={gen1:?}"
                    ));
                }
                println!(
                    "HY4_GGUF_DETERMINISM_OK tokens={gen_n} exact_repeat=true max_logit_diff=0.0 radix36_vs_32p4_exact={} radix_max_diff={radix_max_diff:.6e} dfly21_exact=true dfly21_acc={accepted}/{drafted}",
                    radix_max_diff == 0.0
                );
            } else {
                println!(
                    "HY4_GGUF_DETERMINISM_OK tokens={gen_n} exact_repeat=true max_logit_diff=0.0 radix36_vs_32p4_exact={} radix_max_diff={radix_max_diff:.6e}",
                    radix_max_diff == 0.0
                );
            }
        }
        return Ok(());
    }

    let mut cpu = Hy4GgufCpuRuntime::open(&args.gguf, args.engram.as_deref())?;
    if let Some(ref dpath) = args.dfly21 {
        let dw = DFly21Weights::load(dpath, args.dfly21_quant, &cpu.cfg)?;
        cpu.set_dfly21(Some(dw));
    }
    let prompt_ids: Vec<i32> = if let Some(ref o) = oracle_opt {
        o.prompt_ids.clone()
    } else {
        vec![cpu.cfg.bos, 1, 2, 3]
    };
    let mut state = cpu.new_state();
    let out = cpu.forward_chunk(&mut state, &prompt_ids)?;
    let v = cpu.cfg.vocab;
    let last_logits = if out.logits.len() >= v {
        &out.logits[out.logits.len() - v..]
    } else {
        out.logits.as_slice()
    };
    let (top1, top1_v) = argmax_f32(last_logits);
    println!(
        "HY4_GGUF_CPU_OK load_and_prefill_s={:.2} top1={} ({:.4})",
        t0.elapsed().as_secs_f64(),
        top1,
        top1_v
    );
    if let Some(ref o) = oracle_opt {
        if !o.logits.is_empty() && o.logits.len() == last_logits.len() {
            let st = compare_f32(last_logits, &o.logits);
            let (ref_top1, _) = argmax_f32(&o.logits);
            if st.cosine < 0.99 || top1 != ref_top1 {
                return Err(format!(
                    "HY4 GGUF CPU oracle parity failed: cos={:.6} top1={top1} vs {ref_top1}",
                    st.cosine
                ));
            }
        }
        println!("HY4_GGUF_CPU_ORACLE_OK");
    }
    Ok(())
}
