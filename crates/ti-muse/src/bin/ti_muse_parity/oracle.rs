use std::collections::BTreeMap;
use std::path::Path;

use ti_format::json::{parse_json, JVal};
use ti_muse::tokenizer_gpt4o::MuseTokenizer;

#[derive(Clone, Debug)]
pub struct OracleTokenizerCase {
    pub id: String,
    pub text: String,
    pub parse_special: bool,
    pub tokens_with_bos: Vec<i32>,
    pub tokens_without_bos: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct OracleTokenLogprob {
    pub id: i32,
    pub token: String,
    pub logprob: f32,
}

#[derive(Clone, Debug)]
pub struct OracleEvalCase {
    pub id: String,
    pub kind: String,
    pub prompt: String,
    pub prompt_ids: Vec<i32>,
    pub max_tokens: usize,
    pub output_text: String,
    pub output_ids: Vec<i32>,
    pub logprobs: Vec<OracleTokenLogprob>,
    pub step0_top20: Vec<OracleTokenLogprob>,
}

#[derive(Clone, Debug)]
pub struct OracleTensorCheckpoint {
    pub dtype: String,
    pub shape: String,
    pub sum: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleLayerCheckpoints {
    pub prompt_id: String,
    pub tensors: BTreeMap<String, OracleTensorCheckpoint>,
}

#[derive(Clone, Debug)]
pub struct OracleDFlash2Check {
    pub prompt_id: String,
    pub output_text: String,
    pub output_ids: Vec<i32>,
    pub exact_match_vs_base: bool,
    pub draft_n: usize,
    pub draft_n_accepted: usize,
}

#[derive(Clone, Debug)]
pub struct OracleDoc {
    pub model: String,
    pub tokenizer_cases: Vec<OracleTokenizerCase>,
    pub cases: Vec<OracleEvalCase>,
    pub layer_checkpoints: Option<OracleLayerCheckpoints>,
    pub dflash2_check: Option<OracleDFlash2Check>,
}

#[derive(Clone, Copy, Debug)]
pub struct Step0ParityReport {
    pub ref_top1_id: i32,
    pub cand_top1_id: i32,
    pub ref_top1_lp: f32,
    pub cand_top1_lp: f32,
    pub max_top20_lp_abs_diff: f32,
    pub mean_top20_lp_abs_diff: f32,
    pub top1_match: bool,
}

fn parse_i32_array(val: &JVal, label: &str) -> Result<Vec<i32>, String> {
    let arr = val
        .as_arr()
        .map_err(|e| format!("oracle field {label}: {e}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let v = item
            .as_i64()
            .map_err(|e| format!("oracle field {label}[{idx}]: {e}"))?;
        let v32 = i32::try_from(v)
            .map_err(|_| format!("oracle field {label}[{idx}]={v} out of i32 range"))?;
        out.push(v32);
    }
    Ok(out)
}

fn parse_logprob_array(val: &JVal, label: &str) -> Result<Vec<OracleTokenLogprob>, String> {
    let arr = val
        .as_arr()
        .map_err(|e| format!("oracle field {label}: {e}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .req("id")
            .and_then(JVal::as_i64)
            .map_err(|e| format!("oracle {label}[{idx}].id: {e}"))? as i32;
        let token = item
            .get("token")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_string();
        let lp = item
            .req("logprob")
            .and_then(JVal::as_f64)
            .map_err(|e| format!("oracle {label}[{idx}].logprob: {e}"))? as f32;
        out.push(OracleTokenLogprob {
            id,
            token,
            logprob: lp,
        });
    }
    Ok(out)
}

impl OracleDoc {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path)
            .map_err(|e| format!("failed to read oracle {}: {e}", path.display()))?;
        Self::parse_bytes(&raw)
    }

    pub fn parse_bytes(raw: &[u8]) -> Result<Self, String> {
        let root = parse_json(raw, true).map_err(|e| format!("oracle JSON parse error: {e}"))?;
        let model = root
            .get("model")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("muse-glimmer")
            .to_string();

        let mut tokenizer_cases = Vec::new();
        if let Some(arr_val) = root.get("tokenizer_cases") {
            let arr = arr_val
                .as_arr()
                .map_err(|e| format!("oracle tokenizer_cases: {e}"))?;
            for (idx, item) in arr.iter().enumerate() {
                let id = item
                    .req("id")
                    .and_then(JVal::as_str)
                    .map_err(|e| format!("tokenizer_cases[{idx}].id: {e}"))?
                    .to_string();
                let text = item
                    .req("text")
                    .and_then(JVal::as_str)
                    .map_err(|e| format!("tokenizer_cases[{idx}].text: {e}"))?
                    .to_string();
                let parse_special = match item.get("parse_special") {
                    Some(JVal::Bool(b)) => *b,
                    _ => false,
                };
                let tokens_with_bos = parse_i32_array(
                    item.req("tokens_with_bos")?,
                    &format!("tokenizer_cases[{idx}].tokens_with_bos"),
                )?;
                let tokens_without_bos = parse_i32_array(
                    item.req("tokens_without_bos")?,
                    &format!("tokenizer_cases[{idx}].tokens_without_bos"),
                )?;
                tokenizer_cases.push(OracleTokenizerCase {
                    id,
                    text,
                    parse_special,
                    tokens_with_bos,
                    tokens_without_bos,
                });
            }
        }

        let mut cases = Vec::new();
        if let Some(arr_val) = root.get("cases") {
            let arr = arr_val
                .as_arr()
                .map_err(|e| format!("oracle cases: {e}"))?;
            for (idx, item) in arr.iter().enumerate() {
                let id = item
                    .req("id")
                    .and_then(JVal::as_str)
                    .map_err(|e| format!("cases[{idx}].id: {e}"))?
                    .to_string();
                let kind = item
                    .get("kind")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("completion")
                    .to_string();
                let prompt = item
                    .get("prompt")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("")
                    .to_string();
                let prompt_ids = parse_i32_array(
                    item.req("prompt_ids")?,
                    &format!("cases[{idx}].prompt_ids"),
                )?;
                let max_tokens = item
                    .get("max_tokens")
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(16)
                    .max(1) as usize;
                let output_text = item
                    .get("output_text")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("")
                    .to_string();
                let output_ids = if let Some(v) = item.get("output_ids_from_logprobs") {
                    parse_i32_array(v, &format!("cases[{idx}].output_ids_from_logprobs"))?
                } else if let Some(v) = item.get("output_ids_retok") {
                    parse_i32_array(v, &format!("cases[{idx}].output_ids_retok"))?
                } else if let Some(v) = item.get("output_ids") {
                    parse_i32_array(v, &format!("cases[{idx}].output_ids"))?
                } else {
                    Vec::new()
                };
                let logprobs = match item.get("logprobs") {
                    Some(v) => parse_logprob_array(v, &format!("cases[{idx}].logprobs"))?,
                    None => Vec::new(),
                };
                let step0_top20 = match item.get("step0_top20") {
                    Some(v) => parse_logprob_array(v, &format!("cases[{idx}].step0_top20"))?,
                    None => Vec::new(),
                };
                cases.push(OracleEvalCase {
                    id,
                    kind,
                    prompt,
                    prompt_ids,
                    max_tokens,
                    output_text,
                    output_ids,
                    logprobs,
                    step0_top20,
                });
            }
        }

        let layer_checkpoints = if let Some(lc) = root.get("layer_checkpoints") {
            let prompt_id = lc
                .get("prompt_id")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("token_16_short")
                .to_string();
            let mut tensors = BTreeMap::new();
            if let Some(JVal::Obj(map)) = lc.get("tensors") {
                for (name, tv) in map {
                    let dtype = tv
                        .get("dtype")
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or("f32")
                        .to_string();
                    let shape = tv
                        .get("shape")
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or("")
                        .to_string();
                    let sum = match tv.get("sum") {
                        Some(JVal::Str(s)) => s.trim().parse::<f64>().ok(),
                        Some(JVal::Float(f)) => Some(*f),
                        Some(JVal::Int(i)) => Some(*i as f64),
                        _ => None,
                    };
                    tensors.insert(name.clone(), OracleTensorCheckpoint { dtype, shape, sum });
                }
            }
            Some(OracleLayerCheckpoints { prompt_id, tensors })
        } else {
            None
        };

        let dflash2_check = if let Some(dc) = root.get("dflash2_check") {
            let prompt_id = dc
                .get("prompt_id")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("token_16_short")
                .to_string();
            let output_text = dc
                .get("output_text")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("")
                .to_string();
            let output_ids = match dc.get("output_ids") {
                Some(v) => parse_i32_array(v, "dflash2_check.output_ids")?,
                None => Vec::new(),
            };
            let exact_match_vs_base = match dc.get("exact_match_vs_base") {
                Some(JVal::Bool(b)) => *b,
                _ => false,
            };
            let timings = dc.get("timings");
            let draft_n = timings
                .and_then(|t| t.get("draft_n"))
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(0)
                .max(0) as usize;
            let draft_n_accepted = timings
                .and_then(|t| t.get("draft_n_accepted"))
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(0)
                .max(0) as usize;
            Some(OracleDFlash2Check {
                prompt_id,
                output_text,
                output_ids,
                exact_match_vs_base,
                draft_n,
                draft_n_accepted,
            })
        } else {
            None
        };

        Ok(Self {
            model,
            tokenizer_cases,
            cases,
            layer_checkpoints,
            dflash2_check,
        })
    }
}

pub fn verify_tokenizer_oracle(
    tok: &MuseTokenizer,
    doc: &OracleDoc,
) -> Result<usize, String> {
    let mut checked = 0usize;
    for tc in &doc.tokenizer_cases {
        let got_bos = tok.encode(&tc.text, true, tc.parse_special);
        if got_bos != tc.tokens_with_bos {
            return Err(format!(
                "tokenizer case '{}' with_bos mismatch: got {:?}, expected {:?}",
                tc.id, got_bos, tc.tokens_with_bos
            ));
        }
        let got_nobos = tok.encode(&tc.text, false, tc.parse_special);
        if got_nobos != tc.tokens_without_bos {
            return Err(format!(
                "tokenizer case '{}' without_bos mismatch: got {:?}, expected {:?}",
                tc.id, got_nobos, tc.tokens_without_bos
            ));
        }
        checked += 1;
    }
    Ok(checked)
}

pub fn check_step0_logits(
    logits: &[f32],
    case: &OracleEvalCase,
    max_abs_lp_tol: f32,
) -> Result<Step0ParityReport, String> {
    if logits.is_empty() {
        return Err("check_step0_logits requires non-empty logits".to_string());
    }
    let ref_list = if !case.step0_top20.is_empty() {
        &case.step0_top20
    } else if !case.logprobs.is_empty() {
        &case.logprobs[..1]
    } else {
        return Err(format!(
            "oracle case '{}' has neither step0_top20 nor logprobs",
            case.id
        ));
    };

    let mut max_l = f64::NEG_INFINITY;
    let mut cand_top1_id = 0i32;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("non-finite logit at vocab index {idx}: {v}"));
        }
        let vf = v as f64;
        if vf > max_l {
            max_l = vf;
            cand_top1_id = idx as i32;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v as f64) - max_l).exp();
    }
    let lse = max_l + sum_exp.ln();

    let ref_top1 = &ref_list[0];
    let cand_top1_lp = (logits[cand_top1_id as usize] as f64 - lse) as f32;
    let mut max_diff = 0.0f32;
    let mut sum_diff = 0.0f64;
    for entry in ref_list {
        let idx = usize::try_from(entry.id)
            .map_err(|_| format!("invalid oracle token id {}", entry.id))?;
        if idx >= logits.len() {
            return Err(format!(
                "oracle token id {} ('{}') >= vocab len {}",
                entry.id,
                entry.token,
                logits.len()
            ));
        }
        let cand_lp = (logits[idx] as f64 - lse) as f32;
        let diff = (cand_lp - entry.logprob).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        sum_diff += diff as f64;
    }
    let mean_diff = (sum_diff / (ref_list.len() as f64)) as f32;
    let top1_match = cand_top1_id == ref_top1.id;
    let report = Step0ParityReport {
        ref_top1_id: ref_top1.id,
        cand_top1_id,
        ref_top1_lp: ref_top1.logprob,
        cand_top1_lp,
        max_top20_lp_abs_diff: max_diff,
        mean_top20_lp_abs_diff: mean_diff,
        top1_match,
    };
    if !top1_match {
        return Err(format!(
            "case '{}' step-0 argmax mismatch: cand={} (lp={:.4}) vs ref={} (lp={:.4})",
            case.id, cand_top1_id, cand_top1_lp, ref_top1.id, ref_top1.logprob
        ));
    }
    if max_diff > max_abs_lp_tol {
        return Err(format!(
            "case '{}' step-0 logprob diff {:.5} > tol {:.5} (mean={:.5})",
            case.id, max_diff, max_abs_lp_tol, mean_diff
        ));
    }
    Ok(report)
}

fn parse_shape_elems(shape: &str) -> Option<usize> {
    let mut prod = 1usize;
    let mut saw_any = false;
    for part in shape.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let dim = trimmed.parse::<usize>().ok()?;
        prod = prod.checked_mul(dim)?;
        saw_any = true;
    }
    if saw_any && prod > 0 {
        Some(prod)
    } else {
        None
    }
}

pub fn check_checkpoint_sum(
    name: &str,
    values: &[f32],
    ckpt: &OracleTensorCheckpoint,
    rel_tol: f64,
) -> Result<f64, String> {
    let Some(ref_sum) = ckpt.sum else {
        return Ok(0.0);
    };
    let slice = match parse_shape_elems(&ckpt.shape) {
        Some(expected_elems)
            if values.len() > expected_elems && values.len() % expected_elems == 0 =>
        {
            &values[values.len() - expected_elems..]
        }
        _ => values,
    };
    let mut sum = 0.0f64;
    let mut l1_norm = 0.0f64;
    for (idx, &v) in slice.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("checkpoint '{name}' non-finite value at {idx}: {v}"));
        }
        let vf = v as f64;
        sum += vf;
        l1_norm += vf.abs();
    }
    let abs_diff = (sum - ref_sum).abs();
    let rel_l1 = abs_diff / l1_norm.max(1e-3);
    let l1_cap = if name == "result_output" {
        0.01f64
    } else {
        0.005f64
    };
    let is_early_layer = matches!(
        name,
        "embd_norm"
            | "attn_norm-0"
            | "Qcur_normed-0"
            | "Qcur_rope-0"
            | "attn_gate_sig-0"
            | "attn_post_norm-0"
            | "ffn_post_norm-0"
            | "l_out-0"
            | "l_out-1"
            | "l_out-2"
            | "l_out-3"
    );
    if is_early_layer {
        let rel_sum = abs_diff / ref_sum.abs().max(1e-3);
        if rel_sum > rel_tol && rel_l1 > l1_cap {
            return Err(format!(
                "checkpoint '{name}' ({} [{}]) sum mismatch: got {:.6}, ref {:.6}, rel={:.5} > {:.5}, rel_l1={:.5} > {:.5}",
                ckpt.dtype, ckpt.shape, sum, ref_sum, rel_sum, rel_tol, rel_l1, l1_cap
            ));
        }
        return Ok(rel_sum.min(rel_l1));
    }
    if rel_l1 > l1_cap {
        return Err(format!(
            "checkpoint '{name}' ({} [{}]) L1-normalized sum mismatch: got {:.6}, ref {:.6}, l1={:.3}, rel_l1={:.5} > {:.5}",
            ckpt.dtype, ckpt.shape, sum, ref_sum, l1_norm, rel_l1, l1_cap
        ));
    }
    Ok(rel_l1)
}
