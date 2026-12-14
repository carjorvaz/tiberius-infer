use std::os::unix::fs::FileExt;
use std::path::Path;
use ti_dsv41::dspark::{DsparkBlockOutput, DsparkDraftToken, PrunedDraftVocab};
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel};
use ti_format::gguf::{resolve_split_shards, GgufModel, GGUF_MAGIC};
use ti_format::json::parse_json;
use ti_format::sha256::{format_hex, sha256, Sha256};
use ti_format::zstd_dec::decompress_zstd;
use ti_format::{parse_hy4_manifest_json, StrataFile, StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE};
use ti_sched::{specinfer_verify_step, SamplingParams};
use ti_server::dsv41_runner::{Dsv41ModelRunner, Dsv41SpecMode};
use ti_server::http::ToolTagHoldback;
use ti_server::telemetry::EngineKind;
use ti_server::tokenizer::{
    format_dsv41_prompt, format_glm4_prompt, format_hy4_prompt, json_escape, jval_to_json,
    parse_assistant_completion, parse_dsv41_completion, parse_glm4_completion,
    parse_glm4_completion_with_tools, split_cjk_kana, split_glm4_regex, split_numbers_1_to_3,
    ChatDialect, ChatMessage, Hy4Tokenizer, PreTokenizerKind, ReasoningEffort, StreamUtf8Decoder,
    ToolCall, ToolSpec, GLM4_ARG_KEY_CLOSE_ID, GLM4_ARG_KEY_OPEN_ID, GLM4_ARG_VAL_CLOSE_ID,
    GLM4_ARG_VAL_OPEN_ID, GLM4_ASST_ID, GLM4_ENDOFTEXT_ID, GLM4_GMASK_ID, GLM4_NOTHINK_ID,
    GLM4_OBS_ID, GLM4_SOP_ID, GLM4_SYS_ID, GLM4_THINK_CLOSE_ID, GLM4_THINK_OPEN_ID,
    GLM4_TOOL_CALL_CLOSE_ID, GLM4_TOOL_CALL_OPEN_ID, GLM4_TOOL_RESP_CLOSE_ID,
    GLM4_TOOL_RESP_OPEN_ID, GLM4_USER_ID, GLM4_VOCAB_SIZE, HY4_BOS_ID, HY4_THINK_CLOSE_ID,
    HY4_THINK_OPEN_ID, QWEN_THINK_CLOSE_ID, QWEN_TOOL_CALL_CLOSE, QWEN_TOOL_CALL_CLOSE_ID,
    QWEN_TOOL_CALL_OPEN, QWEN_TOOL_CALL_OPEN_ID, TOK_BOS, TOK_EOS, TOK_MID, TOK_REASON_MODE,
    TOK_THINK_CLOSE, TOK_THINK_OPEN,
};
use crate::harness::{check_close_f64, check_invariant, SimFailure, SimRng, TempDirGuard, TempFileGuard};
use super::SUITE;

const TEST_ZSTD_FRAME: &[u8] = &[
    0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x91, 0x00, 0x00, 0x7b, 0x22, 0x68, 0x65, 0x6c, 0x6c,
    0x6f, 0x22, 0x3a, 0x22, 0x73, 0x74, 0x72, 0x61, 0x74, 0x61, 0x22, 0x7d, 0x9e, 0x99, 0xa6,
    0x87,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn reference_sha256(msg: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = msg.to_vec();
    let bit_len = (msg.len() as u64) * 8;
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let delta = [a, b, c, d, e, f, g, hh];
        for i in 0..8 {
            h[i] = h[i].wrapping_add(delta[i]);
        }
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub(super) fn run_sha256_dst(seed: u64, run_const: bool) -> Result<u64, SimFailure> {
    let scenario = "sha256_fips_and_random_chunk_splits";
    let mut rng = SimRng::new(seed ^ 0x54A2_0001);
    let mut checks = 0u64;

    if run_const {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            format_hex(&sha256(b""))
                == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                && format_hex(&sha256(b"abc"))
                    == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "NIST FIPS 180-4 empty and abc vectors",
            || "FIPS vector mismatch".to_string(),
        )?;
        let long_msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let mut h_inc = Sha256::new();
        h_inc.update(&long_msg[..17]);
        h_inc.update(&long_msg[17..]);
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            format_hex(&h_inc.finalize())
                == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            "NIST 56-byte chunked vector",
            || "NIST chunked vector mismatch".to_string(),
        )?;
        checks += 2;
    }

    for step in 0..8u64 {
        let len = match step {
            0 => 0,
            1 => 55,
            2 => 56,
            3 => 63,
            4 => 64,
            5 => 65,
            _ => rng.range_usize(1, 300),
        };
        let mut data = vec![0u8; len];
        rng.fill_bytes(&mut data);
        let exp = reference_sha256(&data);
        let oneshot = sha256(&data);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            oneshot == exp,
            "sha256 oneshot matches independent reference oracle",
            || format!("len={len} got={} exp={}", format_hex(&oneshot), format_hex(&exp)),
        )?;

        let mut h1 = Sha256::new();
        for b in &data {
            h1.update(std::slice::from_ref(b));
        }
        let mut hr = Sha256::new();
        let mut off = 0usize;
        while off < data.len() {
            let take = rng.range_usize(1, (data.len() - off).min(29));
            hr.update(&data[off..off + take]);
            off += take;
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            h1.finalize() == exp && hr.finalize() == exp,
            "sha256 1-byte and random-chunk incremental updates match reference",
            || format!("len={len}"),
        )?;
        checks += 2;
    }
    Ok(checks)
}

pub(super) fn run_json_and_canonical_fuzz(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "json_parser_and_canonical_serializer_chaos";
    let mut rng = SimRng::new(seed ^ 0x4501_0002);

    let schema_variants = [
        br#"{"required":["key"],"properties":{"key":{"type":"string"}},"type":"object"}"#.as_slice(),
        br#"{"type":"object","required":["key"],"properties":{"key":{"type":"string"}}}"#.as_slice(),
        br#"{"properties":{"key":{"type":"string"}},"type":"object","required":["key"]}"#.as_slice(),
    ];
    let expected = r#"{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}"#;
    for (i, raw) in schema_variants.iter().enumerate() {
        let val = parse_json(raw, true).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, i as u64, "parse canonical schema", e)
        })?;
        let out = jval_to_json(&val);
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            out == expected,
            "jval_to_json produces exact deterministic canonical schema order",
            || format!("got={out} expected={expected}"),
        )?;
    }

    let keys: Vec<String> = (0..8).map(|i| format!("k_{}_{}", i, rng.next_u32() % 97)).collect();
    let mut pairs: Vec<(String, i64)> = keys
        .iter()
        .map(|k| (k.clone(), rng.range_i32(-5000, 5000) as i64))
        .collect();
    let mut s1 = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            s1.push(',');
        }
        s1.push_str(&format!("\"{k}\":{v}"));
    }
    s1.push('}');
    rng.shuffle(&mut pairs);
    let mut s2 = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            s2.push(',');
        }
        s2.push_str(&format!("\"{k}\":{v}"));
    }
    s2.push('}');
    let v1 = parse_json(s1.as_bytes(), true).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "parse shuffled json 1", e)
    })?;
    let v2 = parse_json(s2.as_bytes(), true).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "parse shuffled json 2", e)
    })?;
    let c1 = jval_to_json(&v1);
    let c2 = jval_to_json(&v2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        c1 == c2,
        "jval_to_json is invariant to input JSON object key ordering",
        || format!("c1={c1} c2={c2}"),
    )?;

    let mut checks = 4u64;
    for step in 0..24u64 {
        let mut junk = vec![0u8; rng.range_usize(0, 96)];
        let mode = rng.next_usize(4);
        match mode {
            0 => rng.fill_bytes(&mut junk),
            1 => {
                let alphabet = b"{}[]:,\"\\0123456789truefalsenull-.eE \n\t\r";
                for b in &mut junk {
                    *b = alphabet[rng.next_usize(alphabet.len())];
                }
            }
            2 => {
                let mut mutated = s1.as_bytes().to_vec();
                let cut = rng.range_usize(0, mutated.len());
                mutated.truncate(cut);
                if !mutated.is_empty() {
                    let pos = rng.next_usize(mutated.len());
                    mutated[pos] ^= rng.next_u8() | 1;
                }
                junk = mutated;
            }
            _ => {
                let depth = rng.range_usize(1, 32);
                junk.clear();
                for _ in 0..depth {
                    junk.push(b'[');
                }
                junk.push(b'1');
                for _ in 0..depth.saturating_sub(1) {
                    junk.push(b']');
                }
            }
        }
        let keep = rng.chance(1, 2);
        if let Ok(parsed) = parse_json(&junk, keep) {
            let reser = jval_to_json(&parsed);
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 5,
                !reser.is_empty(),
                "any accepted JSON serializes cleanly without panic",
                || "empty canonical output".to_string(),
            )?;
        }
        checks += 1;
    }

    Ok(checks)
}

pub(super) fn run_strata_zstd_gguf_dst(
    seed: u64,
    run_heavy_io: bool,
    run_const: bool,
) -> Result<u64, SimFailure> {
    let scenario = "strata_zstd_gguf_roundtrip_and_corrupt_rejection";
    let mut rng = SimRng::new(seed ^ 0x57FA_0003);
    let mut checks = 0u64;

    if run_const {
        let manifest_json = br#"{
        "config": {
            "text_config": {
                "num_hidden_layers": 2,
                "hidden_size": 3072,
                "hc_mult": 4,
                "vocab_size": 120832,
                "rms_norm_eps": 1e-5,
                "hc_eps": 1e-6,
                "hc_magnitude": 2.0,
                "q_lora_rank": 1024,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "qk_head_dim": 256,
                "v_head_dim": 256,
                "sliding_window": 512,
                "compressed_indexer_compress_ratio": 4,
                "index_topk": 2048,
                "compressed_indexer_num_attention_heads": 16,
                "compressed_indexer_head_dim": 128,
                "swiglu_limit": 10.0,
                "routed_scaling_factor": 3.998,
                "n_routed_experts": 512,
                "num_experts_per_tok": 16,
                "num_attention_heads": 32,
                "swa_num_attention_heads": 64,
                "bos_token_id": 120000,
                "eos_token_id": 120025,
                "rope_parameters": {
                    "deepseek_sparse_attention": { "rope_theta": 10000000.0 },
                    "sliding_attention": { "rope_theta": 10000.0 }
                },
                "layer_types": ["sliding_attention", "deepseek_sparse_attention"]
            }
        },
        "engram_meta": {
            "ple_layers": [1],
            "ple_ngram_size": 3,
            "ple_heads_per_ngram": 8,
            "engram_pad_id": 1,
            "engram_token_map": [10, 11],
            "ple_layer_multipliers": [3, 5, 7],
            "ple_head_vocab_sizes": [17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17],
            "ple_head_offsets": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
        },
        "trunk_tensors": [
            { "name": "model.embed_tokens.weight", "format": "Q8_ROW", "shape": [120832, 3072], "offset": 0, "bytes": 4096 }
        ],
        "chat_template": "ignored-when-false",
        "tokenizer_json": "{\"huge\":\"skipped\"}"
    }"#;
        let m_fast = parse_hy4_manifest_json(manifest_json, false).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 0, "parse_hy4_manifest_json(false)", e)
        })?;
        let m_full = parse_hy4_manifest_json(manifest_json, true).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 0, "parse_hy4_manifest_json(true)", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            m_fast.config.n_layers == 2
                && m_fast.config.is_swa == vec![true, false]
                && m_fast.engram.pad_cid == 11
                && m_fast.trunk_tensors.len() == 1
                && m_fast.tokenizer_json.is_none()
                && m_full.tokenizer_json.as_deref() == Some("{\"huge\":\"skipped\"}")
                && parse_hy4_manifest_json(b"{}", false).is_err(),
            "Hy4 manifest parser honors keep_tokenizer and rejects incomplete JSON",
            || "manifest parser mismatch".to_string(),
        )?;

        let dec = decompress_zstd(TEST_ZSTD_FRAME).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 1, "decompress_zstd", e)
        })?;
        let j = parse_json(&dec, false).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 1, "parse decompressed json", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            dec == br#"{"hello":"strata"}"#
                && j.req("hello").and_then(|v| v.as_str()).ok() == Some("strata")
                && decompress_zstd(&[0xDE, 0xAD, 0xBE, 0xEF]).is_err(),
            "zstd decompress + json roundtrip and corrupt frame rejection",
            || "zstd roundtrip failed".to_string(),
        )?;
        checks += 2;
    }

    let n_shards = rng.range_usize(2, 8);
    let split_path = format!("/data/models/DeepSeek-V4.1-IQ2_XXS-00001-of-{n_shards:05}.gguf");
    let shards = resolve_split_shards(Path::new(&split_path)).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "resolve_split_shards", e.to_string())
    })?;
    let single = resolve_split_shards(Path::new("/tmp/single_model.gguf")).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "resolve_split_shards single", e.to_string())
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        shards.len() == n_shards
            && shards[0]
                .to_string_lossy()
                .ends_with(&format!("00001-of-{n_shards:05}.gguf"))
            && shards[n_shards - 1]
                .to_string_lossy()
                .ends_with(&format!("{n_shards:05}-of-{n_shards:05}.gguf"))
            && single.len() == 1,
        "GGUF multi-shard split filename detection",
        || format!("shards.len()={} exp={n_shards}", shards.len()),
    )?;
    checks += 1;

    if run_heavy_io {
        let mut img = vec![0u8; 3 * STRATA_PAGE_SIZE];
        img[0..8].copy_from_slice(&STRATA_MAGIC);
        img[8..12].copy_from_slice(&1u32.to_le_bytes());
        img[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
        img[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
        let s0_len = TEST_ZSTD_FRAME.len();
        img[STRATA_PAGE_SIZE..STRATA_PAGE_SIZE + s0_len].copy_from_slice(TEST_ZSTD_FRAME);
        img[0x10..0x18].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        img[0x18..0x20].copy_from_slice(&(s0_len as u64).to_le_bytes());
        let s3_off = 0x10 + 3 * 64;
        img[s3_off..s3_off + 8].copy_from_slice(&((2 * STRATA_PAGE_SIZE) as u64).to_le_bytes());
        img[s3_off + 8..s3_off + 16].copy_from_slice(&34u64.to_le_bytes());
        img[s3_off + 52..s3_off + 56].copy_from_slice(&1u32.to_le_bytes());
        let p2 = 2 * STRATA_PAGE_SIZE;
        let eid = (rng.next_usize(512)) as u16;
        let load_ord = (rng.next_usize(512)) as u16;
        img[p2..p2 + 2].copy_from_slice(&eid.to_le_bytes());
        img[p2 + 2] = 4;
        img[p2 + 3] = 4;
        img[p2 + 8..p2 + 16].copy_from_slice(&4096u64.to_le_bytes());
        img[p2 + 16..p2 + 20].copy_from_slice(&1024u32.to_le_bytes());
        img[p2 + 32..p2 + 34].copy_from_slice(&load_ord.to_le_bytes());
        let mut engram_sha = [0u8; 32];
        rng.fill_bytes(&mut engram_sha);
        img[0x190..0x1B0].copy_from_slice(&engram_sha);

        let st_guard = TempFileGuard::new("strata_ok", seed, "strata");
        std::fs::write(st_guard.path(), &img).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 3, "write synthetic strata", e.to_string())
        })?;
        let sf = StrataFile::open(st_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 3, "open synthetic strata", e.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            sf.header().format_minor() == 1
                && sf.header().profile == StrataProfile::Tiered
                && sf.header().engram_shard_sha256 == engram_sha
                && sf.manifest_json() == br#"{"hello":"strata"}"#
                && sf.experts().len() == 1
                && sf.experts()[0].expert_id == eid
                && sf.experts()[0].body_bytes == 1024
                && sf.vram_load_order() == &[load_ord],
            "synthetic .strata v1.1 header, manifest, expert directory, and vram_load_order roundtrip",
            || "strata roundtrip mismatch".to_string(),
        )?;

        let bad_st = TempFileGuard::new("strata_bad", seed, "strata");
        let mut bad_img = img[..512].to_vec();
        bad_img[0] ^= 0xFF;
        std::fs::write(bad_st.path(), &bad_img).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 4, "write bad strata", e.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            StrataFile::open(bad_st.path()).is_err(),
            "corrupt/truncated .strata cleanly rejected",
            || "bad strata unexpectedly opened".to_string(),
        )?;

        let build_gguf_bytes = |arch: &str, tname: &str, vals: &[f32]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&2u64.to_le_bytes());
            let k0 = b"general.architecture";
            buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
            buf.extend_from_slice(k0);
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
            buf.extend_from_slice(arch.as_bytes());
            let k1 = b"test.arr";
            buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
            buf.extend_from_slice(k1);
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&3u64.to_le_bytes());
            for x in [3i32, 7, 11] {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            buf.extend_from_slice(tname.as_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        };

        let vals = [1.5f32, -2.0, 3.25, 4.5];
        let g_buf = build_gguf_bytes("deepseek41", "blk.0.w", &vals);
        let gg_guard = TempFileGuard::new("gguf_ok", seed, "gguf");
        std::fs::write(gg_guard.path(), &g_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 5, "write synthetic gguf", e.to_string())
        })?;
        let gm = GgufModel::open(gg_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 5, "open synthetic gguf", e.to_string())
        })?;
        let got_f32: Vec<f32> = gm
            .tensor_bytes("blk.0.w")
            .unwrap_or(&[])
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            gm.meta("general.architecture").and_then(|m| m.as_str()) == Some("deepseek41")
                && gm.meta("test.arr").and_then(|m| m.as_i32_slice()) == Some(&[3i32, 7, 11][..])
                && got_f32 == vals,
            "synthetic GGUF v3 mmap roundtrip exact",
            || format!("got={got_f32:?}"),
        )?;

        let gm_nommap = GgufModel::open_with_mmap_limit(gg_guard.path(), 0).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 6, "open_with_mmap_limit(0)", e.to_string())
        })?;
        let (file, off, nbytes) = gm_nommap.tensor_file_loc("blk.0.w").ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 6, "tensor_file_loc present", "None".to_string())
        })?;
        let mut raw = vec![0u8; nbytes];
        file.read_exact_at(&mut raw, off).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 6, "read_exact_at", e.to_string())
        })?;
        let nommap_f32: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            gm_nommap.tensor_bytes("blk.0.w").is_none() && nbytes == 16 && nommap_f32 == vals,
            "non-mmap GGUF tensor_file_loc read_exact_at parity",
            || format!("nbytes={nbytes} got={nommap_f32:?}"),
        )?;

        let shard_dir = TempDirGuard::new("gguf_multi", seed).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "create multi-shard dir", e)
        })?;
        let s1_path = shard_dir.path().join("model-00001-of-00002.gguf");
        let s2_path = shard_dir.path().join("model-00002-of-00002.gguf");
        let vals2 = [-7.5f32, 0.25, 9.0, -1.25];
        std::fs::write(&s1_path, &g_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "write shard 1", e.to_string())
        })?;
        std::fs::write(&s2_path, build_gguf_bytes("deepseek41", "blk.1.w", &vals2)).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "write shard 2", e.to_string())
        })?;
        let multi = GgufModel::open(&s1_path).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "open 2-shard gguf", e.to_string())
        })?;
        let got2: Vec<f32> = multi
            .tensor_bytes("blk.1.w")
            .unwrap_or(&[])
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            multi.tensor_bytes("blk.0.w").is_some() && got2 == vals2,
            "multi-shard GGUF resolves tensors across both shards",
            || format!("got2={got2:?}"),
        )?;

        let bad_gg = TempFileGuard::new("gguf_bad", seed, "gguf");
        for trunc in [0usize, 3, 12, 28, g_buf.len() - 4] {
            std::fs::write(bad_gg.path(), &g_buf[..trunc]).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 8, "write trunc gguf", e.to_string())
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                8,
                GgufModel::open(bad_gg.path()).is_err(),
                "truncated GGUF cleanly rejected without panic",
                || format!("trunc={trunc} unexpectedly opened"),
            )?;
        }

        let n_frames = rng.range_usize(2, 6);
        let mut multi_zstd = Vec::with_capacity(TEST_ZSTD_FRAME.len() * n_frames);
        let mut exp_multi = Vec::with_capacity(18 * n_frames);
        for _ in 0..n_frames {
            multi_zstd.extend_from_slice(TEST_ZSTD_FRAME);
            exp_multi.extend_from_slice(br#"{"hello":"strata"}"#);
        }
        let got_multi = decompress_zstd(&multi_zstd).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 9, "decompress_zstd multi-frame", e)
        })?;
        let cut = rng.range_usize(1, TEST_ZSTD_FRAME.len() - 1);
        let mut flipped = TEST_ZSTD_FRAME.to_vec();
        let flip_idx = if rng.chance(1, 4) {
            rng.next_usize(4)
        } else {
            rng.range_usize(9, TEST_ZSTD_FRAME.len() - 1)
        };
        flipped[flip_idx] ^= 1u8 << (rng.next_usize(8) as u8);
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            got_multi == exp_multi
                && decompress_zstd(&TEST_ZSTD_FRAME[..cut]).is_err()
                && decompress_zstd(&flipped).is_err(),
            "decompress_zstd decodes concatenated multi-frame inputs bit-exact and rejects truncated/bit-flipped frames",
            || format!("n_frames={n_frames} got_len={} cut={cut} flip_idx={flip_idx}", got_multi.len()),
        )?;
        checks += 7;
    }

    Ok(checks)
}

pub(super) fn run_tokenizer_and_chat_parser_dst(seed: u64, run_const: bool) -> Result<u64, SimFailure> {
    let scenario = "bpe_utf8_streaming_and_chat_tool_parsers";
    let mut rng = SimRng::new(seed ^ 0x70CE_0004);
    let mut checks = 0u64;

    if run_const {
        let mini_json = r#"{
        "added_tokens": [
            {"id": 120000, "content": "<｜hy_start:opensource｜>", "special": true},
            {"id": 120025, "content": "<｜hy_end:opensource｜>", "special": true},
            {"id": 120029, "content": "<think:opensource>", "special": false},
            {"id": 120030, "content": "</think:opensource>", "special": false}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7,
                "he": 8, "ll": 9, "hel": 10, "hell": 11, "hello": 12,
                "Ġw": 13, "or": 14, "ld": 15, "Ġwor": 16, "Ġworld": 17,
                "1": 18, "2": 19, "3": 20, "4": 21,
                "å": 22, "¥": 23, "½": 24, "ç": 25, "¨": 26, "ĭ": 27,
                "123": 28
            },
            "merges": [
                ["h", "e"], ["l", "l"], ["he", "l"], ["hel", "l"], ["hell", "o"],
                ["Ġ", "w"], ["o", "r"], ["l", "d"], ["Ġw", "or"], ["Ġwor", "ld"]
            ]
        }
    }"#;
        let tok = Hy4Tokenizer::from_tokenizer_json(mini_json).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 0, "Hy4Tokenizer::from_tokenizer_json", e)
        })?;
        let ids = tok.encode("<think:opensource>hello world", true);
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            ids == vec![HY4_BOS_ID, HY4_THINK_OPEN_ID, 12, 17]
                && tok.decode(&ids, false) == "<｜hy_start:opensource｜><think:opensource>hello world"
                && tok.decode(&ids, true) == "<think:opensource>hello world"
                && split_numbers_1_to_3("abc1234xyz") == vec!["abc", "123", "4", "xyz"]
                && split_cjk_kana("好的，hello") == vec!["好的", "，hello"],
            "BPE encode/decode and pretokenizer splits exact",
            || format!("ids={ids:?}"),
        )?;

        let mut dec_cjk = StreamUtf8Decoder::default();
        let c0 = dec_cjk.push_token(&tok, 22, false);
        let c1 = dec_cjk.push_token(&tok, 23, false);
        let c2 = dec_cjk.push_token(&tok, 24, false);
        let cf = dec_cjk.flush();
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            c0.is_empty() && c1.is_empty() && c2 == "好" && cf.is_empty(),
            "StreamUtf8Decoder holds partial 3-byte CJK sequence until complete",
            || format!("c0={c0:?} c1={c1:?} c2={c2:?} cf={cf:?}"),
        )?;
        checks += 2;
    }

    let mock_tok = Hy4Tokenizer::mock_tokenizer();
    let utf8_samples = [
        "hello world 42!",
        "café résumé naïve — λx.x",
        "好的，测试中文UTF-8边界！",
        "mix 🚀🔥⚡ + 日本語 + ASCII 12345",
    ];
    let sample_str = utf8_samples[rng.next_usize(utf8_samples.len())];
    let mut dec_1b = StreamUtf8Decoder::default();
    let mut out_1b = String::new();
    for &b in sample_str.as_bytes() {
        out_1b.push_str(&dec_1b.push_token(&mock_tok, b as i32, false));
    }
    out_1b.push_str(&dec_1b.flush());
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        out_1b == sample_str,
        "1-byte UTF-8 boundary streaming reconstructs exact multi-byte string",
        || format!("got={out_1b:?} exp={sample_str:?}"),
    )?;

    let mut dec_junk = StreamUtf8Decoder::default();
    for _ in 0..32 {
        let _ = dec_junk.push_token(&mock_tok, rng.next_u8() as i32, false);
    }
    let _ = dec_junk.flush();

    let hy4_msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: "What is the secret?".to_string(),
        reasoning_content: None,
        tool_calls: vec![],
    }];
    let hy4_tools = vec![ToolSpec {
        name: "lookup_secret".to_string(),
        description: "Lookup a secret key".to_string(),
        parameters_json: r#"{"type":"object"}"#.to_string(),
    }];
    let hy4_prompt = format_hy4_prompt(&hy4_msgs, &hy4_tools, ReasoningEffort::High, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        hy4_prompt.contains("reasoning_effort:high")
            && hy4_prompt.contains("lookup_secret")
            && hy4_prompt.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"),
        "format_hy4_prompt includes effort, tools, and open think suffix",
        || format!("prompt={hy4_prompt}"),
    )?;

    let arg_val = format!("val_{}", rng.next_u32() % 1000);
    let raw_hy4 = format!(
        "checking...</think:opensource><tool_call:opensource>lookup_secret<arg_key:opensource>key</arg_key:opensource><arg_value:opensource>{arg_val}</arg_value:opensource></tool_call:opensource>"
    );
    let parsed_hy4 = parse_assistant_completion(&raw_hy4, true);
    let mut dec_hy4 = StreamUtf8Decoder::default();
    let mut streamed_hy4 = String::new();
    for &b in raw_hy4.as_bytes() {
        streamed_hy4.push_str(&dec_hy4.push_token(&mock_tok, b as i32, false));
    }
    streamed_hy4.push_str(&dec_hy4.flush());
    let parsed_hy4_stream = parse_assistant_completion(&streamed_hy4, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        parsed_hy4.reasoning_content == "checking..."
            && parsed_hy4.tool_calls.len() == 1
            && parsed_hy4.tool_calls[0].name == "lookup_secret"
            && parsed_hy4.tool_calls[0].arguments_json == format!(r#"{{"key":"{arg_val}"}}"#)
            && parsed_hy4_stream.reasoning_content == parsed_hy4.reasoning_content
            && parsed_hy4_stream.content == parsed_hy4.content
            && parsed_hy4_stream.tool_calls.len() == parsed_hy4.tool_calls.len()
            && parsed_hy4_stream.tool_calls[0].arguments_json == parsed_hy4.tool_calls[0].arguments_json,
        "Hy4 completion parser exact and invariant under 1-byte UTF-8 streaming",
        || format!("parsed={parsed_hy4:?}"),
    )?;

    let dsv_msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: "Be concise.".to_string(),
            reasoning_content: None,
            tool_calls: vec![],
        },
        ChatMessage {
            role: "user".to_string(),
            content: "Check weather in Lisbon".to_string(),
            reasoning_content: None,
            tool_calls: vec![],
        },
    ];
    let dsv_tools = vec![ToolSpec {
        name: "get_weather".to_string(),
        description: "Fetch weather".to_string(),
        parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.to_string(),
    }];
    let p_think = format_dsv41_prompt(&dsv_msgs, &dsv_tools, ReasoningEffort::High, true);
    let p_chat = format_dsv41_prompt(&dsv_msgs, &[], ReasoningEffort::NoThink, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        p_think.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75")
            && p_think.contains("<｜DSML｜ calls>")
            && p_think.contains("<｜User｜>Check weather in Lisbon")
            && p_think.ends_with("<｜Assistant｜><think>")
            && p_chat.ends_with("<｜Assistant｜></think>")
            && !p_chat.contains("Reasoning Effort:"),
        "DSV41 chat template handles High think vs NoThink cleanly",
        || "dsv41 prompt mismatch".to_string(),
    )?;

    let days = rng.range_usize(1, 14);
    let raw_dsml = format!(
        "Need Lisbon weather.</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Lisbon</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">{days}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    let parsed_dsml = parse_dsv41_completion(&raw_dsml, true);
    let mut dec_dsml = StreamUtf8Decoder::default();
    let mut streamed_dsml = String::new();
    for &b in raw_dsml.as_bytes() {
        streamed_dsml.push_str(&dec_dsml.push_token(&mock_tok, b as i32, false));
    }
    streamed_dsml.push_str(&dec_dsml.flush());
    let parsed_dsml_stream = parse_dsv41_completion(&streamed_dsml, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        parsed_dsml.reasoning_content == "Need Lisbon weather."
            && parsed_dsml.content.is_empty()
            && parsed_dsml.tool_calls.len() == 1
            && parsed_dsml.tool_calls[0].name == "get_weather"
            && parsed_dsml.tool_calls[0].arguments_json
                == format!(r#"{{"city":"Lisbon","days":{days}}}"#)
            && parsed_dsml_stream.reasoning_content == parsed_dsml.reasoning_content
            && parsed_dsml_stream.tool_calls.len() == 1
            && parsed_dsml_stream.tool_calls[0].arguments_json
                == parsed_dsml.tool_calls[0].arguments_json,
        "DSML completion parser exact and invariant under 1-byte UTF-8 streaming",
        || format!("parsed={parsed_dsml:?}"),
    )?;

    let tag_frags = [
        "<think:opensource>",
        "</think:opensource>",
        "<tool_call:opensource>",
        "</tool_call:opensource>",
        "<arg_key:opensource>",
        "</arg_key:opensource>",
        "<arg_value:opensource>",
        "</arg_value:opensource>",
        "<think>",
        "</think>",
        "<｜DSML｜ calls>",
        "</｜DSML｜ calls>",
        "<｜DSML｜ invoke name=\"fn\">",
        "</｜DSML｜ invoke>",
        "<｜DSML｜ parameter name=\"x\" string=\"true\">",
        "</｜DSML｜ parameter>",
        "abc",
        "123",
        "\"",
        "<",
        ">",
    ];
    for _ in 0..16 {
        let mut s = String::new();
        let n_frags = rng.range_usize(1, 10);
        for _ in 0..n_frags {
            let frag = tag_frags[rng.next_usize(tag_frags.len())];
            if rng.chance(1, 4) && frag.len() > 2 {
                let mut cut = rng.range_usize(1, frag.len() - 1);
                while cut > 0 && !frag.is_char_boundary(cut) {
                    cut -= 1;
                }
                s.push_str(&frag[..cut]);
            } else {
                s.push_str(frag);
            }
        }
        let _ = parse_assistant_completion(&s, rng.chance(1, 2));
        let _ = parse_dsv41_completion(&s, rng.chance(1, 2));
    }

    checks += 8;
    Ok(checks)
}

pub(super) fn run_dsv41_server_runner_invariants(seed: u64, run_mc: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_runner_prefix_reuse_and_suffix_specinfer";
    let mut rng = SimRng::new(seed ^ 0xD547_0005);

    let kv100: Vec<i32> = (0..100).collect();
    let mut p45: Vec<i32> = (0..45).collect();
    p45.push(999);
    let kv_long: Vec<i32> = (0..2050).collect();
    let mut p_long: Vec<i32> = (0..2001).collect();
    p_long.push(9999);
    let kv_wrap: Vec<i32> = (0..2400).collect();
    let mut p_wrap: Vec<i32> = (0..2001).collect();
    p_wrap.push(9999);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        Dsv41ModelRunner::compute_safe_prefix_reuse(&[1, 2, 3], &[1, 2, 3, 4], 512, 800) == 3
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&[1, 2, 3], &[1, 2, 3], 512, 800) == 2
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&kv100, &p45, 512, 800) == 44
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_long, &p_long, 512, 800) == 2000
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_wrap, &p_wrap, 512, 800) == 0,
        "compute_safe_prefix_reuse exact edge rules",
        || "exact prefix reuse edge rule failed".to_string(),
    )?;

    for step in 0..48u64 {
        let swa = [64usize, 128, 256, 512][rng.next_usize(4)];
        let ring = swa + rng.range_usize(16, 600);
        let kv_len = rng.range_usize(0, ring + swa + 400);
        let kv: Vec<i32> = (0..kv_len as i32).collect();
        let share = if kv_len == 0 { 0 } else { rng.range_usize(0, kv_len) };
        let tail = rng.range_usize(0, 20);
        let mut prompt: Vec<i32> = kv[..share].to_vec();
        for t in 0..tail {
            prompt.push(1_000_000 + t as i32);
        }
        let reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(&kv, &prompt, swa, ring);
        let lcp = kv
            .iter()
            .zip(&prompt)
            .take_while(|(a, b)| a == b)
            .count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 1,
            reuse <= lcp && (prompt.is_empty() || reuse < prompt.len()),
            "safe prefix reuse <= lcp and always leaves >= 1 trailing token",
            || format!("kv_len={kv_len} prompt_len={} lcp={lcp} reuse={reuse}", prompt.len()),
        )?;
        if prompt.len() <= 1 || kv.is_empty() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 1,
                reuse == 0,
                "empty kv or <=1 token prompt forces reuse == 0",
                || format!("kv_len={kv_len} prompt_len={} reuse={reuse}", prompt.len()),
            )?;
        }
        if reuse > 0 && reuse < kv_len {
            let q_min = reuse.saturating_sub(swa + 2);
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 1,
                reuse % 2 == 0 && reuse >= 2 && kv_len <= q_min + ring,
                "rewind prefix reuse must be even >= 2 and within un-overwritten SWA ring",
                || format!("kv_len={kv_len} reuse={reuse} swa={swa} ring={ring} q_min={q_min}"),
            )?;
        }
        if lcp == kv_len && kv_len > 0 && prompt.len() > kv_len {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 1,
                reuse == kv_len,
                "pure prefix extension preserves full kv_len even when odd",
                || format!("kv_len={kv_len} prompt_len={} reuse={reuse}", prompt.len()),
            )?;
        }
    }

    let b_swa = [128usize, 256, 512][rng.next_usize(3)];
    let b_ring = b_swa + rng.range_usize(64, 512);
    let target_even = (b_swa + rng.range_usize(10, 200)) & !1;
    let q_min_exact = target_even.saturating_sub(b_swa + 2);
    let exact_ok_len = q_min_exact + b_ring;
    let exact_fail_len = exact_ok_len + 1;
    let kv_ok: Vec<i32> = (0..exact_ok_len as i32).collect();
    let kv_fail: Vec<i32> = (0..exact_fail_len as i32).collect();
    let mut p_bound: Vec<i32> = (0..target_even as i32).collect();
    p_bound.push(9_999_999);
    let r_ok = Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_ok, &p_bound, b_swa, b_ring);
    let r_fail = Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_fail, &p_bound, b_swa, b_ring);
    check_invariant(
        SUITE,
        scenario,
        seed,
        49,
        r_ok == target_even && r_fail == 0,
        "compute_safe_prefix_reuse exact wraparound boundary (q_min + ring vs +1)",
        || format!("target_even={target_even} r_ok={r_ok} r_fail={r_fail} swa={b_swa} ring={b_ring}"),
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        Dsv41SpecMode::parse("off") == Some(Dsv41SpecMode::Off)
            && Dsv41SpecMode::parse("suffix") == Some(Dsv41SpecMode::Suffix)
            && Dsv41SpecMode::parse("dspark") == Some(Dsv41SpecMode::Dspark)
            && Dsv41SpecMode::parse("hybrid") == Some(Dsv41SpecMode::Hybrid)
            && Dsv41SpecMode::parse("bogus").is_none(),
        "Dsv41SpecMode::parse exact variants",
        || "Dsv41SpecMode::parse mismatch".to_string(),
    )?;

    let mut drafter = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: VerifyCostModel::tiberius_regime_b(),
        ..Default::default()
    });
    let base_tok = rng.range_i32(0, 200);
    let seq: Vec<i32> = (0..24).map(|i| base_tok + i).collect();
    drafter.extend_tokens(&seq);
    drafter.extend_tokens(&seq);
    let ctx: Vec<i32> = (1..6).map(|i| base_tok + i).collect();
    let plan_stoch = drafter.draft(&ctx, base_tok + 6, 5, 0.8, 16);
    let cands_stoch = Dsv41ModelRunner::suffix_plan_to_candidates(&plan_stoch);
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        cands_stoch.len() == plan_stoch.tokens.len()
            && !cands_stoch.is_empty()
            && cands_stoch[0].token_id == base_tok + 7
            && cands_stoch[0].q_dist == vec![(base_tok + 7, 1.0)],
        "suffix_plan_to_candidates preserves 1-hot q_dist for stochastic plans",
        || format!("cands={cands_stoch:?}"),
    )?;
    let plan_greedy = drafter.draft(&ctx, base_tok + 6, 5, 0.0, 0);
    let cands_greedy = Dsv41ModelRunner::suffix_plan_to_candidates(&plan_greedy);
    check_invariant(
        SUITE,
        scenario,
        seed,
        52,
        cands_greedy.len() == plan_greedy.tokens.len()
            && !cands_greedy.is_empty()
            && cands_greedy
                .iter()
                .zip(&plan_greedy.tokens)
                .all(|(c, t)| c.token_id == t.token_id && c.q_dist.is_empty()),
        "suffix_plan_to_candidates preserves exact token_ids and empty q_dist for greedy plans",
        || format!("cands={cands_greedy:?}"),
    )?;

    let empty_ds = DsparkBlockOutput::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        53,
        Dsv41ModelRunner::dspark_output_to_candidates(&empty_ds).is_empty(),
        "dspark_output_to_candidates handles empty block cleanly",
        || "expected empty candidates".to_string(),
    )?;

    let pruned = PrunedDraftVocab::build(64, 16, &[0, 1, 2], None);
    let n_ds = rng.range_usize(1, 5);
    let mut ds_tokens = Vec::with_capacity(n_ds);
    let mut raw_confs = Vec::with_capacity(n_ds);
    for pos in 0..n_ds {
        let mut draft_logits = vec![-25.0f32; 16];
        let a = rng.next_usize(16);
        let b = (a + 1 + rng.next_usize(15)) % 16;
        draft_logits[a] = 0.5 + rng.next_f32() * 2.0;
        draft_logits[b] = 0.5 + rng.next_f32() * 2.0;
        let (tok_id, q_dist) = if pos % 2 == 0 {
            pruned.sample_pruned_draft(&draft_logits, 1.0, 0, 8, rng.next_f64())
        } else {
            (pruned.to_full_id(a), Vec::new())
        };
        let conf = rng.next_f32();
        raw_confs.push(conf);
        ds_tokens.push(DsparkDraftToken {
            token_id: tok_id,
            raw_conf: conf,
            q_dist,
        });
    }
    let ds_out = DsparkBlockOutput {
        tokens: ds_tokens.clone(),
        raw_confs,
        low_roi_step: rng.chance(1, 2),
        draft_elapsed_ms: 1.5,
    };
    let ds_cands = Dsv41ModelRunner::dspark_output_to_candidates(&ds_out);
    check_invariant(
        SUITE,
        scenario,
        seed,
        54,
        ds_cands.len() == ds_tokens.len()
            && ds_cands.iter().zip(&ds_tokens).all(|(c, t)| {
                c.token_id == t.token_id
                    && c.q_dist.len() == t.q_dist.len()
                    && c.q_dist
                        .iter()
                        .zip(&t.q_dist)
                        .all(|((id1, p1), (id2, p2))| id1 == id2 && p1.to_bits() == p2.to_bits())
            }),
        "dspark_output_to_candidates preserves exact token_id and bit-identical sparse q_dist",
        || format!("ds_cands={ds_cands:?}"),
    )?;

    if run_mc {
        let mut logits = vec![-20.0f32; 16];
        let tok_a = (base_tok + 7) as usize % 16;
        let tok_b = (tok_a + 2) % 16;
        logits[tok_a] = 0.0;
        logits[tok_b] = 0.0;
        let cand_1hot = ti_sched::DraftCandidate {
            token_id: tok_a as i32,
            q_dist: vec![(tok_a as i32, 1.0)],
        };
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            seed,
            stop_tokens: Vec::new(),
            ..Default::default()
        };
        let mut verify_rng = rng.next_u64() | 1;
        let mut ca = 0usize;
        let mut cb = 0usize;
        let trials = 4000usize;
        for _ in 0..trials {
            let (_, tok) = specinfer_verify_step(&logits, &cand_1hot, &params, &mut verify_rng);
            if tok == tok_a as i32 {
                ca += 1;
            } else if tok == tok_b as i32 {
                cb += 1;
            }
        }
        check_close_f64(SUITE, scenario, seed, 55, "1-hot suffix SpecInfer p(a)", ca as f64 / trials as f64, 0.5, 0.035, 0.0)?;
        check_close_f64(SUITE, scenario, seed, 55, "1-hot suffix SpecInfer p(b)", cb as f64 / trials as f64, 0.5, 0.035, 0.0)?;

        let mut target_logits = vec![-30.0f32; 64];
        let id0 = pruned.to_full_id(0) as usize;
        let id1 = pruned.to_full_id(1) as usize;
        let id_out = (0..64i32)
            .find(|&id| pruned.to_active_idx(id).is_none())
            .unwrap_or(63) as usize;
        target_logits[id0] = 0.0;
        target_logits[id1] = 0.0;
        target_logits[id_out] = 0.0;
        let mut dlogits = vec![-40.0f32; 16];
        dlogits[0] = 1.0;
        dlogits[1] = 0.0;
        let mut ds_c0 = 0usize;
        let mut ds_c1 = 0usize;
        let mut ds_cout = 0usize;
        for _ in 0..trials {
            let (tid, qd) = pruned.sample_pruned_draft(&dlogits, 1.0, 0, 8, rng.next_f64());
            let blk = DsparkBlockOutput {
                tokens: vec![DsparkDraftToken {
                    token_id: tid,
                    raw_conf: 0.9,
                    q_dist: qd,
                }],
                raw_confs: vec![0.9],
                low_roi_step: false,
                draft_elapsed_ms: 1.0,
            };
            let converted = Dsv41ModelRunner::dspark_output_to_candidates(&blk);
            let (_, tok) = specinfer_verify_step(&target_logits, &converted[0], &params, &mut verify_rng);
            if tok == id0 as i32 {
                ds_c0 += 1;
            } else if tok == id1 as i32 {
                ds_c1 += 1;
            } else if tok == id_out as i32 {
                ds_cout += 1;
            }
        }
        check_close_f64(SUITE, scenario, seed, 56, "dspark_output_to_candidates SpecInfer p(id0)", ds_c0 as f64 / trials as f64, 1.0 / 3.0, 0.035, 0.0)?;
        check_close_f64(SUITE, scenario, seed, 56, "dspark_output_to_candidates SpecInfer p(id1)", ds_c1 as f64 / trials as f64, 1.0 / 3.0, 0.035, 0.0)?;
        check_close_f64(SUITE, scenario, seed, 56, "dspark_output_to_candidates SpecInfer p(out)", ds_cout as f64 / trials as f64, 1.0 / 3.0, 0.035, 0.0)?;
    }

    Ok(56)
}

pub(super) fn stream_holdback_chunked(
    dialect: ChatDialect,
    text: &str,
    max_chunk_chars: usize,
    rng: &mut SimRng,
) -> (String, bool) {
    let mut filter = ToolTagHoldback::for_dialect(dialect);
    let mut out = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    while pos < chars.len() {
        let take = if max_chunk_chars <= 1 {
            1
        } else {
            rng.range_usize(1, max_chunk_chars).min(chars.len() - pos)
        };
        let chunk: String = chars[pos..pos + take].iter().collect();
        out.push_str(&filter.push(&chunk));
        pos += take;
    }
    out.push_str(&filter.flush());
    (out, filter.in_tool())
}

pub(super) fn build_byte_reply_tokens(think: &str, post_think: &str) -> Vec<i32> {
    let mut ids = Vec::with_capacity(think.len() + 1 + post_think.len());
    for &b in think.as_bytes() {
        ids.push(b as i32);
    }
    ids.push(HY4_THINK_CLOSE_ID);
    for &b in post_think.as_bytes() {
        ids.push(b as i32);
    }
    ids
}

pub(super) fn build_qwen_byte_reply_tokens(think: &str, post_think: &str) -> Vec<i32> {
    let mut ids = Vec::with_capacity(think.len() + 1 + post_think.len());
    for &b in think.as_bytes() {
        ids.push(b as i32);
    }
    ids.push(QWEN_THINK_CLOSE_ID);
    let mut rest = post_think;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix(QWEN_TOOL_CALL_OPEN) {
            ids.push(QWEN_TOOL_CALL_OPEN_ID);
            rest = after;
        } else if let Some(after) = rest.strip_prefix(QWEN_TOOL_CALL_CLOSE) {
            ids.push(QWEN_TOOL_CALL_CLOSE_ID);
            rest = after;
        } else {
            let b = rest.as_bytes()[0];
            ids.push(b as i32);
            rest = &rest[1..];
        }
    }
    ids
}

pub(super) fn build_overlap_added_token_test_tokenizer() -> Result<Hy4Tokenizer, String> {
    let mut vocab_entries = Vec::new();
    let mut id = 1usize;
    for b in 33u8..=126u8 {
        let s = (b as char).to_string();
        vocab_entries.push(format!("{}:{}", json_escape(&s), id));
        id += 1;
    }
    vocab_entries.push(format!("\"\\u0120\":{id}"));
    id += 1;
    vocab_entries.push(format!("\"\\u010a\":{id}"));
    let added = [
        (300, "<|pfx|>", false),
        (301, "<|pfx|>_ext", false),
        (302, TOK_BOS, true),
        (303, TOK_MID, true),
        (304, TOK_EOS, true),
        (305, TOK_REASON_MODE, false),
        (306, TOK_THINK_OPEN, false),
        (307, TOK_THINK_CLOSE, false),
    ];
    let added_json: Vec<String> = added
        .iter()
        .map(|&(aid, content, sp)| {
            format!(
                "{{\"id\":{aid},\"content\":{},\"special\":{sp}}}",
                json_escape(content)
            )
        })
        .collect();
    let json = format!(
        "{{\"model\":{{\"vocab\":{{{}}},\"merges\":[]}},\"added_tokens\":[{}]}}",
        vocab_entries.join(","),
        added_json.join(",")
    );
    Hy4Tokenizer::from_tokenizer_json(&json)
}

pub(super) fn build_bpe_respell_test_tokenizer() -> Result<Hy4Tokenizer, String> {
    let json = r#"{
        "model": {
            "vocab": {
                "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "x": 7, "y": 8,
                "ab": 10, "cd": 11, "bc": 12, "ef": 13, "de": 14, "abcd": 15,
                "ac": 16, "bd": 17, "cf": 18, "fa": 19
            },
            "merges": ["a b", "c d", "b c", "e f", "d e", "ab cd", "a c", "b d", "c f", "f a"]
        },
        "added_tokens": [
            {"id": 20, "content": "<|im_start|>", "special": true},
            {"id": 21, "content": "<|im_end|>", "special": true}
        ]
    }"#;
    Hy4Tokenizer::from_tokenizer_json(json)
}

pub(super) fn push_ascii_ids(out: &mut Vec<i32>, s: &str) {
    for &b in s.as_bytes() {
        out.push(b as i32);
    }
}

pub(super) fn run_glm4_dialect_and_hf_tokenizer_dst(
    seed: u64,
    run_const: bool,
) -> Result<u64, SimFailure> {
    let scenario = "glm4_dialect_and_hf_tokenizer";
    let mut rng = SimRng::new(seed ^ 0x6144_7001_0009);
    let mut checks = 0u64;

    if run_const {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            EngineKind::Glm53.as_str() == "glm53"
                && EngineKind::Glm53.as_u64() == 4
                && EngineKind::from_u64(4) == EngineKind::Glm53
                && GLM4_VOCAB_SIZE == 154_880
                && GLM4_ENDOFTEXT_ID == 154_820
                && GLM4_GMASK_ID == 154_822
                && GLM4_SOP_ID == 154_824
                && GLM4_SYS_ID == 154_826
                && GLM4_USER_ID == 154_827
                && GLM4_ASST_ID == 154_828
                && GLM4_OBS_ID == 154_829
                && GLM4_THINK_OPEN_ID == 154_841
                && GLM4_THINK_CLOSE_ID == 154_842
                && GLM4_TOOL_CALL_OPEN_ID == 154_843
                && GLM4_TOOL_CALL_CLOSE_ID == 154_844
                && GLM4_TOOL_RESP_OPEN_ID == 154_845
                && GLM4_TOOL_RESP_CLOSE_ID == 154_846
                && GLM4_ARG_KEY_OPEN_ID == 154_847
                && GLM4_ARG_KEY_CLOSE_ID == 154_848
                && GLM4_ARG_VAL_OPEN_ID == 154_849
                && GLM4_ARG_VAL_CLOSE_ID == 154_850
                && GLM4_NOTHINK_ID == 154_851,
            "GLM-5.3 EngineKind and special token ID constants match real HF tokenizer.json",
            || "GLM4 constant mismatch".to_string(),
        )?;
        checks += 1;

        let tok = Hy4Tokenizer::mock_glm4_tokenizer();
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            tok.vocab_size() == GLM4_VOCAB_SIZE
                && tok.dialect == ChatDialect::Glm4
                && tok.pre_tokenizer() == PreTokenizerKind::Glm4
                && tok.eos_id == GLM4_ENDOFTEXT_ID
                && tok.stop_tokens == vec![GLM4_ENDOFTEXT_ID, GLM4_USER_ID, GLM4_OBS_ID],
            "mock_glm4_tokenizer sets Glm4 dialect, PreTokenizerKind::Glm4, and real stop tokens",
            || format!("dialect={:?} eos={} stops={:?}", tok.dialect, tok.eos_id, tok.stop_tokens),
        )?;
        checks += 1;

        let tools = vec![ToolSpec {
            name: "get_weather".to_string(),
            description: "Fetch weather for a city".to_string(),
            parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}"#.to_string(),
        }];
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Be concise.".to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Weather in Tokyo?".to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "".to_string(),
                reasoning_content: Some("Need weather tool.".to_string()),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments_json: r#"{"city":"Tokyo","units":"celsius"}"#.to_string(),
                }],
            },
            ChatMessage {
                role: "tool".to_string(),
                content: r#"{"temp_c":21}"#.to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
        ];

        let prompt_max = format_glm4_prompt(&msgs, &tools, ReasoningEffort::Max, true);
        let prompt_nothink = format_glm4_prompt(&msgs[..2], &[], ReasoningEffort::NoThink, true);
        let prompt_low = format_glm4_prompt(&msgs[..2], &[], ReasoningEffort::Low, true);
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            prompt_max.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Max")
                && prompt_max.contains("<tools>")
                && prompt_max.contains("<|user|>Weather in Tokyo?")
                && prompt_max.contains("<|assistant|><think>Need weather tool.</think>")
                && prompt_max.contains("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value>")
                && prompt_max.contains("<|observation|><tool_response>{\"temp_c\":21}</tool_response>")
                && prompt_max.ends_with("<|assistant|><think>")
                && prompt_nothink.ends_with("<|assistant|><think></think>")
                && prompt_low.contains("Reasoning Effort: Low"),
            "format_glm4_prompt renders [gMASK]<sop>, Reasoning Effort, XML tools, <think>, and <|observation|>",
            || format!("prompt_max={prompt_max:?}"),
        )?;
        checks += 1;

        let ids = tok.encode_chat_prompt(&msgs, &tools, ReasoningEffort::High, true);
        let decoded = tok.decode(&ids, false);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            ids.len() >= 10
                && ids[0] == GLM4_GMASK_ID
                && ids[1] == GLM4_SOP_ID
                && ids.contains(&GLM4_SYS_ID)
                && ids.contains(&GLM4_USER_ID)
                && ids.contains(&GLM4_ASST_ID)
                && ids.contains(&GLM4_OBS_ID)
                && ids.contains(&GLM4_THINK_OPEN_ID)
                && ids.contains(&GLM4_THINK_CLOSE_ID)
                && ids.contains(&GLM4_TOOL_CALL_OPEN_ID)
                && ids.contains(&GLM4_TOOL_CALL_CLOSE_ID)
                && decoded.contains("Weather in Tokyo?"),
            "encode_chat_prompt emits exact GLM-5.3 special/control token IDs and decodes cleanly",
            || format!("first4={:?} len={}", &ids[..ids.len().min(4)], ids.len()),
        )?;
        checks += 1;

        let raw_comp = "Step 1: check city.\n</think>Here is the result:\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call><tool_call>ping<arg_key>ok</arg_key><arg_value>true</arg_value></tool_call>";
        let parsed = parse_glm4_completion_with_tools(raw_comp, true, &tools);
        let parsed_unclosed = parse_glm4_completion("still thinking...", true);
        let parsed_nothink = parse_glm4_completion("Plain answer.", false);
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            parsed.reasoning_content == "Step 1: check city."
                && parsed.content == "Here is the result:"
                && parsed.tool_calls.len() == 2
                && parsed.tool_calls[0].name == "get_weather"
                && parsed.tool_calls[0].arguments_json.contains("\"city\":\"Tokyo\"")
                && parsed.tool_calls[0].arguments_json.contains("\"days\":3")
                && parsed.tool_calls[1].name == "ping"
                && parsed.tool_calls[1].arguments_json.contains("\"ok\":true")
                && parsed_unclosed.reasoning_content == "still thinking..."
                && parsed_unclosed.content.is_empty()
                && parsed_nothink.reasoning_content.is_empty()
                && parsed_nothink.content == "Plain answer.",
            "parse_glm4_completion separates <think>...</think> reasoning and parses multi-call <tool_call> XML args",
            || format!("parsed={parsed:?}"),
        )?;
        checks += 1;

        let hf_tok_json = r#"{
            "model": {
                "vocab": { "h": 0, "i": 1, "hi": 2, "!": 3 },
                "merges": ["h i"]
            },
            "added_tokens": [
                {"id": 10, "content": "<|endoftext|>", "special": true},
                {"id": 11, "content": "[gMASK]", "special": true},
                {"id": 12, "content": "<sop>", "special": true},
                {"id": 13, "content": "<|system|>", "special": true},
                {"id": 14, "content": "<|user|>", "special": true},
                {"id": 15, "content": "<|assistant|>", "special": true},
                {"id": 16, "content": "<|observation|>", "special": true},
                {"id": 17, "content": "<think>", "special": false},
                {"id": 18, "content": "</think>", "special": false},
                {"id": 19, "content": "<tool_call>", "special": false},
                {"id": 20, "content": "</tool_call>", "special": false}
            ]
        }"#;
        let hf_cfg_json = r#"{"eos_token": "<|endoftext|>", "tokenizer_class": "TokenizersBackend"}"#;
        let hf_gen_json = r#"{"eos_token_id": [10, 14, 16]}"#;
        let hf_tok = Hy4Tokenizer::from_hf_tokenizer_json_with_gen(
            hf_tok_json,
            Some(hf_cfg_json),
            Some(hf_gen_json),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "from_hf_tokenizer_json_with_gen", e))?;
        let hf_ids = hf_tok.encode("hi!", false);
        let hf_dec = hf_tok.decode(&hf_ids, false);
        let split = split_glm4_regex("Hello, 12345 world!\n");
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            hf_tok.dialect == ChatDialect::Glm4
                && hf_tok.eos_id == 10
                && hf_tok.stop_tokens.contains(&10)
                && hf_tok.stop_tokens.contains(&14)
                && hf_tok.stop_tokens.contains(&16)
                && hf_ids == vec![2, 3]
                && hf_dec == "hi!"
                && split.concat() == "Hello, 12345 world!\n",
            "from_hf_tokenizer_json_with_gen detects Glm4 dialect, multi-EOS stops, BPE merges, and lossless split_glm4_regex",
            || format!("dialect={:?} stops={:?} ids={hf_ids:?}", hf_tok.dialect, hf_tok.stop_tokens),
        )?;
        checks += 1;
    }

    let prefix_text = "Visible answer before tool call. ";
    let full_stream = format!(
        "{prefix_text}<tool_call>lookup<arg_key>q</arg_key><arg_value>seed_{seed}</arg_value></tool_call>"
    );
    let mut filter = ToolTagHoldback::for_dialect(ChatDialect::Glm4);
    let mut emitted = String::new();
    let bytes = full_stream.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let step = 1 + rng.next_usize(5);
        let end = (pos + step).min(bytes.len());
        let chunk = std::str::from_utf8(&bytes[pos..end]).unwrap_or("");
        emitted.push_str(&filter.push(chunk));
        pos = end;
    }
    emitted.push_str(&filter.flush());
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        filter.in_tool()
            && !emitted.contains("<tool_call>")
            && emitted == prefix_text,
        "ToolTagHoldback::for_dialect(Glm4) never leaks <tool_call> across arbitrary chunk splits",
        || format!("in_tool={} emitted={emitted:?}", filter.in_tool()),
    )?;
    checks += 1;

    let direct_tools = vec![
        ToolSpec {
            name: "lookup_secret".to_string(),
            description: "Retrieve verification token".to_string(),
            parameters_json: r#"{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}"#.to_string(),
        },
        ToolSpec {
            name: "search_docs".to_string(),
            description: "Search documentation".to_string(),
            parameters_json: r#"{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}"#.to_string(),
        },
    ];
    let rand_val = format!("alpha_{seed}");
    let rand_limit = 1 + (rng.next_usize(20) as i64);
    let direct_raw = format!(
        "<tool_call>lookup_secret<key>{rand_val}</key></tool_call><tool_call>search_docs<query>rust_xml</query><limit>{rand_limit}</limit></tool_call><tool_call><lookup_secret><key>wrapped_{seed}</key></lookup_secret></tool_call>"
    );
    let direct_parsed = parse_glm4_completion_with_tools(&direct_raw, false, &direct_tools);
    let names_clean = direct_parsed
        .tool_calls
        .iter()
        .all(|tc| !tc.name.contains('<') && !tc.name.contains('>'));
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        names_clean
            && direct_parsed.tool_calls.len() == 3
            && direct_parsed.tool_calls[0].name == "lookup_secret"
            && direct_parsed.tool_calls[0]
                .arguments_json
                .contains(&format!("\"key\":\"{rand_val}\""))
            && direct_parsed.tool_calls[1].name == "search_docs"
            && direct_parsed.tool_calls[1]
                .arguments_json
                .contains("\"query\":\"rust_xml\"")
            && direct_parsed.tool_calls[1]
                .arguments_json
                .contains(&format!("\"limit\":{rand_limit}"))
            && direct_parsed.tool_calls[2].name == "lookup_secret"
            && direct_parsed.tool_calls[2]
                .arguments_json
                .contains(&format!("\"key\":\"wrapped_{seed}\"")),
        "GLM-4 direct XML tool calls strip <key>...</key> out of function.name and parse typed JSON args cleanly",
        || format!("direct_parsed={direct_parsed:?}"),
    )?;
    checks += 1;

    let tok_glm = Hy4Tokenizer::mock_glm4_tokenizer();
    let mut ids_std_arg = vec![GLM4_TOOL_CALL_OPEN_ID];
    ids_std_arg.extend(tok_glm.encode("lookup_secret", false));
    ids_std_arg.push(GLM4_ARG_KEY_OPEN_ID);
    ids_std_arg.extend(tok_glm.encode("key", false));
    ids_std_arg.push(GLM4_ARG_KEY_CLOSE_ID);
    ids_std_arg.push(GLM4_ARG_VAL_OPEN_ID);
    ids_std_arg.extend(tok_glm.encode(&rand_val, false));
    ids_std_arg.push(GLM4_ARG_VAL_CLOSE_ID);
    ids_std_arg.push(GLM4_TOOL_CALL_CLOSE_ID);
    let p_std = tok_glm.parse_completion_tokens_with_tools(&ids_std_arg, false, &direct_tools);

    let mut ids_compact = vec![GLM4_TOOL_CALL_OPEN_ID];
    ids_compact.extend(tok_glm.encode(&format!("lookup_secret<key>{rand_val}</key>"), false));
    ids_compact.push(GLM4_TOOL_CALL_CLOSE_ID);
    let p_compact = tok_glm.parse_completion_tokens_with_tools(&ids_compact, false, &direct_tools);

    let mut ids_param_attr = vec![GLM4_TOOL_CALL_OPEN_ID];
    ids_param_attr.extend(
        tok_glm.encode(&format!("lookup_secret<parameter=key>{rand_val}</parameter>"), false),
    );
    ids_param_attr.push(GLM4_TOOL_CALL_CLOSE_ID);
    let p_param = tok_glm.parse_completion_tokens_with_tools(&ids_param_attr, false, &direct_tools);

    let mut ids_unclosed_obs = vec![GLM4_TOOL_CALL_OPEN_ID];
    ids_unclosed_obs.extend(tok_glm.encode(&format!("lookup_secret<key>{rand_val}</key>"), false));
    ids_unclosed_obs.push(GLM4_OBS_ID);
    let p_unclosed =
        tok_glm.parse_completion_tokens_with_tools(&ids_unclosed_obs, false, &direct_tools);

    let ids_bpe_split = tok_glm.encode_segment(
        &format!("<tool_call>lookup_secret<key>{rand_val}</key></tool_call>"),
        false,
    );
    let p_bpe = tok_glm.parse_completion_tokens_with_tools(&ids_bpe_split, false, &direct_tools);

    let ids_fenced = tok_glm.encode_segment(
        &format!("```xml\n<tool_call>lookup_secret<key>{rand_val}</key></tool_call>\n```"),
        false,
    );
    let p_fenced = tok_glm.parse_completion_tokens_with_tools(&ids_fenced, false, &direct_tools);

    let exp_arg = format!("\"key\":\"{rand_val}\"");
    let check_lookup = |p: &ti_server::tokenizer::ParsedCompletion| -> bool {
        p.tool_calls.len() == 1
            && p.tool_calls[0].name == "lookup_secret"
            && !p.tool_calls[0].name.contains('<')
            && !p.tool_calls[0].name.contains('>')
            && p.tool_calls[0].arguments_json.contains(&exp_arg)
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        check_lookup(&p_std)
            && check_lookup(&p_compact)
            && check_lookup(&p_param)
            && check_lookup(&p_unclosed)
            && check_lookup(&p_bpe)
            && p_fenced.tool_calls.is_empty(),
        "GLM-4 token-ID parse_completion_tokens_with_tools detects standard <arg_key>, compact <key>, <parameter=...>, stop-terminated, and BPE-split tool calls with clean name while ignoring fenced examples",
        || {
            format!(
                "std={:?} compact={:?} param={:?} unclosed={:?} bpe={:?} fenced={:?}",
                p_std.tool_calls,
                p_compact.tool_calls,
                p_param.tool_calls,
                p_unclosed.tool_calls,
                p_bpe.tool_calls,
                p_fenced.tool_calls
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}
