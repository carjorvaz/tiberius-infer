use std::collections::BTreeMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use ti_format::gguf::{
    parse_mountinfo_is_dax, resolve_split_shards, GgmlType, GgufArray, GgufModel, GgufValue,
    GGUF_MAGIC, GGUF_VERSION,
};
use ti_format::json::{parse_json, JVal};
use ti_format::safetensors::{
    classify_shard_dax_paths, parse_safetensors_header_bytes, parse_safetensors_index_json,
    resolve_shard_path, write_safetensors_bytes, write_safetensors_index_json, SafetensorsDtype,
    SafetensorsModel, SafetensorsWriteEntry, SAFETENSORS_DATA_ALIGNMENT,
};
use ti_format::sha256::{format_hex, sha256, Sha256};
use ti_format::zstd_dec::{decompress_zstd, decompress_zstd_with_lib};
use ti_format::{
    StrataFile, StrataHeader, StrataProfile, WeightFormat, STRATA_MAGIC, STRATA_NUM_SECTIONS,
    STRATA_PAGE_SIZE,
};

use crate::harness::{
    check_invariant, run_seeds_parallel, sim_threads, FaultConfig, SimConfig, SimFailure,
    SimReport, SimRng, TempDirGuard, TempFileGuard,
};

pub const SUITE: &str = "format_dst";

const TEST_ZSTD_FRAME: &[u8] = &[
    0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x91, 0x00, 0x00, 0x7b, 0x22, 0x68, 0x65, 0x6c, 0x6c,
    0x6f, 0x22, 0x3a, 0x22, 0x73, 0x74, 0x72, 0x61, 0x74, 0x61, 0x22, 0x7d, 0x9e, 0x99, 0xa6,
    0x87,
];

#[inline]
fn fold_digest(acc: &mut u64, v: u64) {
    *acc = acc
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(v ^ (*acc >> 31));
}

#[inline]
fn fold_bytes(acc: &mut u64, bytes: &[u8]) {
    fold_digest(acc, bytes.len() as u64);
    for &b in bytes {
        fold_digest(acc, b as u64);
    }
}

fn encode_zstd_block_header(last: bool, block_type: u8, block_size: usize) -> [u8; 3] {
    let hdr = (last as u32) | (((block_type & 3) as u32) << 1) | ((block_size as u32) << 3);
    [hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8]
}

fn wrap_zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(9 + payload.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    if payload.is_empty() {
        frame.extend_from_slice(&encode_zstd_block_header(true, 0, 0));
        return frame;
    }
    let chunk_max = 65536usize;
    let mut off = 0usize;
    while off < payload.len() {
        let end = (off + chunk_max).min(payload.len());
        let is_last = end == payload.len();
        frame.extend_from_slice(&encode_zstd_block_header(is_last, 0, end - off));
        frame.extend_from_slice(&payload[off..end]);
        off = end;
    }
    frame
}

fn wrap_zstd_rle_frame(byte: u8, repeat: usize) -> Vec<u8> {
    let mut frame = Vec::with_capacity(10);
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(true, 1, repeat));
    frame.push(byte);
    frame
}

fn wrap_zstd_multiblock_frame(
    p0: &[u8],
    rle_byte: u8,
    rle_len: usize,
    cmp_lits: &[u8],
    p3: &[u8],
) -> Vec<u8> {
    assert!(cmp_lits.len() <= 31);
    let mut frame = Vec::with_capacity(32 + p0.len() + cmp_lits.len() + p3.len());
    frame.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40]);
    frame.extend_from_slice(&encode_zstd_block_header(false, 0, p0.len()));
    frame.extend_from_slice(p0);
    frame.extend_from_slice(&encode_zstd_block_header(false, 1, rle_len));
    frame.push(rle_byte);
    frame.extend_from_slice(&encode_zstd_block_header(false, 2, 2 + cmp_lits.len()));
    frame.push((cmp_lits.len() as u8) << 3);
    frame.extend_from_slice(cmp_lits);
    frame.push(0x00);
    frame.extend_from_slice(&encode_zstd_block_header(true, 0, p3.len()));
    frame.extend_from_slice(p3);
    frame
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_gguf_val(buf: &mut Vec<u8>, val: &GgufValue) {
    match val {
        GgufValue::U8(v) => {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.push(*v);
        }
        GgufValue::I8(v) => {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.push(*v as u8);
        }
        GgufValue::U16(v) => {
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::I16(v) => {
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::U32(v) => {
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::I32(v) => {
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::F32(v) => {
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::Bool(v) => {
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(u8::from(*v));
        }
        GgufValue::String(s) => {
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_gguf_str(buf, s);
        }
        GgufValue::Array(arr) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            push_gguf_array_body(buf, arr);
        }
        GgufValue::U64(v) => {
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::I64(v) => {
            buf.extend_from_slice(&11u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::F64(v) => {
            buf.extend_from_slice(&12u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn push_gguf_array_body(buf: &mut Vec<u8>, arr: &GgufArray) {
    match arr {
        GgufArray::U8(v) => {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v);
        }
        GgufArray::I8(v) => {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.push(x as u8);
            }
        }
        GgufArray::U16(v) => {
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I16(v) => {
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::U32(v) => {
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I32(v) => {
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F32(v) => {
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::Bool(v) => {
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.push(u8::from(x));
            }
        }
        GgufArray::String(v) => {
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for s in v {
                push_gguf_str(buf, s);
            }
        }
        GgufArray::U64(v) => {
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I64(v) => {
            buf.extend_from_slice(&11u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F64(v) => {
            buf.extend_from_slice(&12u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::Nested(v) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for inner in v {
                if let GgufValue::Array(a) = inner {
                    push_gguf_array_body(buf, a);
                }
            }
        }
    }
}

fn align_up_usize(pos: usize, align: usize) -> usize {
    (pos + align - 1) & !(align - 1)
}

fn build_unpadded_meta_gguf(kvs: &[(&str, GgufValue)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_gguf_str(&mut out, k);
        push_gguf_val(&mut out, v);
    }
    out
}

pub(crate) fn build_gguf_image(
    alignment: usize,
    kvs: &[(&str, GgufValue)],
    tensors: &[(&str, &[u64], GgmlType, &[u8])],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_gguf_str(&mut out, k);
        push_gguf_val(&mut out, v);
    }
    let mut rel_off = 0usize;
    let mut rel_offs = Vec::with_capacity(tensors.len());
    for (name, dims, ty, data) in tensors {
        rel_off = align_up_usize(rel_off, alignment);
        rel_offs.push(rel_off);
        push_gguf_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(*ty as u32).to_le_bytes());
        out.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off += data.len();
    }
    let data_start = align_up_usize(out.len(), alignment);
    out.resize(data_start + rel_off, 0);
    for ((_, _, _, data), off) in tensors.iter().zip(rel_offs.iter()) {
        let start = data_start + *off;
        out[start..start + data.len()].copy_from_slice(data);
    }
    out
}

fn build_strata_image(
    flags: u32,
    profile: StrataProfile,
    sec0_manifest_raw: &[u8],
    sec1_trunk: &[u8],
    sec3_experts: &[u8],
    sec3_flags: u32,
    sec4_engram: &[u8],
    engram_sha: [u8; 32],
) -> Vec<u8> {
    let sec0_zstd = if sec0_manifest_raw.is_empty() {
        Vec::new()
    } else {
        wrap_zstd_raw_frame(sec0_manifest_raw)
    };
    let payloads: [(&[u8], u32); STRATA_NUM_SECTIONS] = [
        (&sec0_zstd, 0),
        (sec1_trunk, 0),
        (&[], 0),
        (sec3_experts, sec3_flags),
        (sec4_engram, 0),
        (&[], 0),
    ];
    let mut img = vec![0u8; STRATA_PAGE_SIZE];
    img[0..8].copy_from_slice(&STRATA_MAGIC);
    img[8..12].copy_from_slice(&flags.to_le_bytes());
    img[12..14].copy_from_slice(&(profile as u16).to_le_bytes());
    img[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
    img[0x190..0x1b0].copy_from_slice(&engram_sha);

    let mut cur_off = STRATA_PAGE_SIZE;
    for (i, &(data, sflags)) in payloads.iter().enumerate() {
        let entry_off = 0x10 + i * 64;
        if data.is_empty() {
            img[entry_off + 48..entry_off + 52].copy_from_slice(&(i as u32).to_le_bytes());
            img[entry_off + 52..entry_off + 56].copy_from_slice(&sflags.to_le_bytes());
            continue;
        }
        cur_off = align_up_usize(cur_off, STRATA_PAGE_SIZE);
        let digest = sha256(data);
        img[entry_off..entry_off + 8].copy_from_slice(&(cur_off as u64).to_le_bytes());
        img[entry_off + 8..entry_off + 16].copy_from_slice(&(data.len() as u64).to_le_bytes());
        img[entry_off + 16..entry_off + 48].copy_from_slice(&digest);
        img[entry_off + 48..entry_off + 52].copy_from_slice(&(i as u32).to_le_bytes());
        img[entry_off + 52..entry_off + 56].copy_from_slice(&sflags.to_le_bytes());
        img.resize(cur_off + data.len(), 0);
        img[cur_off..cur_off + data.len()].copy_from_slice(data);
        cur_off += data.len();
    }
    img
}

fn encode_expert_entry_le(
    expert_id: u16,
    gu_code_id: u8,
    dn_code_id: u8,
    cluster_id: u16,
    flags: u16,
    body_offset: u64,
    body_bytes: u32,
    dn_offset: u32,
    aux_offsets: [u32; 2],
) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..2].copy_from_slice(&expert_id.to_le_bytes());
    out[2] = gu_code_id;
    out[3] = dn_code_id;
    out[4..6].copy_from_slice(&cluster_id.to_le_bytes());
    out[6..8].copy_from_slice(&flags.to_le_bytes());
    out[8..16].copy_from_slice(&body_offset.to_le_bytes());
    out[16..20].copy_from_slice(&body_bytes.to_le_bytes());
    out[20..24].copy_from_slice(&dn_offset.to_le_bytes());
    out[24..28].copy_from_slice(&aux_offsets[0].to_le_bytes());
    out[28..32].copy_from_slice(&aux_offsets[1].to_le_bytes());
    out
}

fn run_zstd_dst(seed: u64, faults: FaultConfig) -> Result<(u64, u64), SimFailure> {
    let scenario = "zstd_dec_roundtrip_and_faults";
    let mut rng = SimRng::new(seed ^ 0xF04A_0001);
    let mut checks = 0u64;
    let mut digest = 0xD100_0001u64;

    let empty = decompress_zstd(&[])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "empty zstd", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        empty.is_empty(),
        "empty zstd input returns empty vec",
        || format!("len={}", empty.len()),
    )?;

    let dec_ref = decompress_zstd(TEST_ZSTD_FRAME)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "TEST_ZSTD_FRAME", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        dec_ref == br#"{"hello":"strata"}"#,
        "TEST_ZSTD_FRAME exact decode",
        || format!("got={:?}", String::from_utf8_lossy(&dec_ref)),
    )?;
    fold_bytes(&mut digest, &dec_ref);

    let mut raw_buf = vec![0u8; 32 + rng.next_usize(96)];
    rng.fill_bytes(&mut raw_buf);
    let raw_frame = wrap_zstd_raw_frame(&raw_buf);
    let dec_raw = decompress_zstd(&raw_frame)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "raw frame", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        dec_raw == raw_buf,
        "raw zstd frame exact roundtrip",
        || format!("got={} exp={}", dec_raw.len(), raw_buf.len()),
    )?;
    fold_bytes(&mut digest, &dec_raw);

    let rle_b = rng.next_u8();
    let rle_n = 16 + rng.next_usize(96);
    let rle_frame = wrap_zstd_rle_frame(rle_b, rle_n);
    let dec_rle = decompress_zstd(&rle_frame)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "rle frame", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        dec_rle.len() == rle_n && dec_rle.iter().all(|&b| b == rle_b),
        "rle zstd frame exact roundtrip",
        || format!("got={} exp={rle_n}", dec_rle.len()),
    )?;
    fold_bytes(&mut digest, &dec_rle);

    let mut p0 = vec![0u8; 12 + rng.next_usize(32)];
    let mut cmp_lits = vec![0u8; 8 + rng.next_usize(20)];
    let mut p3 = vec![0u8; 10 + rng.next_usize(32)];
    rng.fill_bytes(&mut p0);
    rng.fill_bytes(&mut cmp_lits);
    rng.fill_bytes(&mut p3);
    let mb_frame = wrap_zstd_multiblock_frame(&p0, rle_b, 21, &cmp_lits, &p3);
    let dec_mb = decompress_zstd_with_lib(&mb_frame, Some("/nonexistent/libzstd.so"))
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "multi-block frame", e))?;
    let mut exp_mb = Vec::new();
    exp_mb.extend_from_slice(&p0);
    exp_mb.resize(p0.len() + 21, rle_b);
    exp_mb.extend_from_slice(&cmp_lits);
    exp_mb.extend_from_slice(&p3);
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        dec_mb == exp_mb,
        "multi-block raw+RLE+compressed+raw zstd frame exact roundtrip",
        || format!("got={} exp={}", dec_mb.len(), exp_mb.len()),
    )?;
    fold_bytes(&mut digest, &dec_mb);
    checks += 4;

    let mut bad_cksum = TEST_ZSTD_FRAME.to_vec();
    let last_idx = bad_cksum.len() - 1;
    bad_cksum[last_idx] ^= 0x01;
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        decompress_zstd(&bad_cksum).is_err(),
        "corrupted XXH checksum rejected by zstd_dec",
        || "expected checksum error".to_string(),
    )?;

    let mut reserved_blk = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x40];
    reserved_blk.extend_from_slice(&encode_zstd_block_header(true, 3, 4));
    reserved_blk.extend_from_slice(&[0u8; 4]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        decompress_zstd(&reserved_blk).is_err(),
        "reserved block_type=3 rejected by zstd_dec",
        || "expected reserved block error".to_string(),
    )?;

    for trial in 0..8usize {
        let cut = 1 + rng.next_usize(mb_frame.len() - 1);
        let res = decompress_zstd(&mb_frame[..cut]);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (20 + trial) as u64,
            res.is_err(),
            "truncated multi-block zstd frame rejected",
            || format!("cut={cut}/{}", mb_frame.len()),
        )?;
        fold_digest(&mut digest, u64::from(res.is_err()));
    }

    let n_fuzz = 6usize + ((faults.corrupt_byte_pct as usize) % 6);
    for trial in 0..n_fuzz {
        let mut mutated = mb_frame.clone();
        let pos = rng.next_usize(4);
        mutated[pos] ^= 1u8 << (rng.next_usize(8) as u8);
        let res = decompress_zstd(&mutated);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (40 + trial) as u64,
            res.is_err(),
            "corrupted zstd magic rejected",
            || format!("trial={trial} pos={pos}"),
        )?;
        fold_digest(&mut digest, u64::from(res.is_err()));
    }
    checks += 2;

    Ok((checks, digest))
}

fn run_gguf_dst(seed: u64, faults: FaultConfig) -> Result<(u64, u64), SimFailure> {
    let scenario = "gguf_roundtrip_shards_and_faults";
    let mut rng = SimRng::new(seed ^ 0xF04A_0002);
    let mut checks = 0u64;
    let mut digest = 0xD100_0002u64;

    let align = if rng.chance(1, 2) { 32usize } else { 64usize };
    let v_u8 = rng.next_u8();
    let v_i8 = rng.next_u8() as i8;
    let v_u16 = (rng.next_u32() & 0xffff) as u16;
    let v_i16 = (rng.next_u32() & 0xffff) as i16;
    let v_u32 = rng.next_u32();
    let v_i32 = rng.next_u32() as i32;
    let v_f32 = rng.signed_f32(10.0);
    let v_bool = rng.chance(1, 2);
    let v_u64 = rng.next_u64();
    let v_i64 = rng.next_u64() as i64;
    let v_f64 = (rng.next_f64() - 0.5) * 100.0;
    let kvs: Vec<(&str, GgufValue)> = vec![
        ("general.alignment", GgufValue::U32(align as u32)),
        ("k.u8", GgufValue::U8(v_u8)),
        ("k.i8", GgufValue::I8(v_i8)),
        ("k.u16", GgufValue::U16(v_u16)),
        ("k.i16", GgufValue::I16(v_i16)),
        ("k.u32", GgufValue::U32(v_u32)),
        ("k.i32", GgufValue::I32(v_i32)),
        ("k.f32", GgufValue::F32(v_f32)),
        ("k.bool", GgufValue::Bool(v_bool)),
        ("k.str", GgufValue::String(format!("tiberius-seed-{seed:x}"))),
        ("k.u64", GgufValue::U64(v_u64)),
        ("k.i64", GgufValue::I64(v_i64)),
        ("k.f64", GgufValue::F64(v_f64)),
        ("a.u8", GgufValue::Array(GgufArray::U8(vec![1, 2, 3, v_u8]))),
        ("a.u32", GgufValue::Array(GgufArray::U32(vec![7, v_u32]))),
        ("a.f32", GgufValue::Array(GgufArray::F32(vec![1.5, v_f32]))),
        (
            "a.str",
            GgufValue::Array(GgufArray::String(vec!["alpha".to_string(), "beta".to_string()])),
        ),
        (
            "a.nested",
            GgufValue::Array(GgufArray::Nested(vec![
                GgufValue::Array(GgufArray::U16(vec![10, 20])),
                GgufValue::Array(GgufArray::I64(vec![-5, 42])),
            ])),
        ),
    ];

    let mut t_f32 = vec![0u8; GgmlType::F32.nbytes(16).unwrap()];
    let mut t_q8 = vec![0u8; GgmlType::Q8_0.nbytes(64).unwrap()];
    let mut t_iq3s = vec![0u8; GgmlType::IQ3_S.nbytes(256).unwrap()];
    let mut t_iq4nl = vec![0u8; GgmlType::IQ4_NL.nbytes(64).unwrap()];
    let mut t_q20 = vec![0u8; GgmlType::Q2_0.nbytes(64).unwrap()];
    rng.fill_bytes(&mut t_f32);
    rng.fill_bytes(&mut t_q8);
    rng.fill_bytes(&mut t_iq3s);
    rng.fill_bytes(&mut t_iq4nl);
    rng.fill_bytes(&mut t_q20);

    let tensors: Vec<(&str, &[u64], GgmlType, &[u8])> = vec![
        ("blk.0.norm.weight", &[16][..], GgmlType::F32, t_f32.as_slice()),
        ("blk.0.q8.weight", &[64][..], GgmlType::Q8_0, t_q8.as_slice()),
        ("blk.0.iq3s.weight", &[256][..], GgmlType::IQ3_S, t_iq3s.as_slice()),
        ("blk.0.iq4nl.weight", &[64][..], GgmlType::IQ4_NL, t_iq4nl.as_slice()),
        ("blk.0.q20.weight", &[64][..], GgmlType::Q2_0, t_q20.as_slice()),
    ];

    let img = build_gguf_image(align, &kvs, &tensors);
    let tf = TempFileGuard::new("fmt_gguf", seed, "gguf");
    std::fs::write(tf.path(), &img)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write gguf", format!("{e}")))?;

    let m_mmap = GgufModel::open(tf.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "open mmap gguf", format!("{e}")))?;
    let m_file = GgufModel::open_with_mmap_limit(tf.path(), 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "open file-only gguf", format!("{e}")))?;

    for (k, exp) in &kvs {
        let got_m = m_mmap.meta(k);
        let got_f = m_file.meta(k);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            got_m == Some(exp) && got_f == Some(exp),
            "GGUF metadata roundtrip identical for mmap and file-only",
            || format!("key={k} got_m={got_m:?} got_f={got_f:?}"),
        )?;
    }

    for (ti, &(name, dims, ty, exp_bytes)) in tensors.iter().enumerate() {
        let info = m_mmap.tensor_info(name).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, (10 + ti) as u64, "missing tensor", name.to_string())
        })?;
        let mmap_bytes = m_mmap.tensor_bytes(name).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, (10 + ti) as u64, "missing mmap bytes", name.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (20 + ti) as u64,
            info.dims == dims && info.ggml_type == ty && mmap_bytes == exp_bytes,
            "GGUF mmap tensor payload and metadata exact",
            || format!("tensor={name}"),
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (30 + ti) as u64,
            m_file.tensor_bytes(name).is_none(),
            "FileOnly GGUF returns None from tensor_bytes",
            || format!("tensor={name}"),
        )?;
        let (file_ref, file_off, nbytes) = m_file.tensor_file_loc(name).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, (40 + ti) as u64, "missing file loc", name.to_string())
        })?;
        let mut read_back = vec![0u8; nbytes];
        file_ref.read_exact_at(&mut read_back, file_off).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, (41 + ti) as u64, "read_exact_at", format!("{e}"))
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            (50 + ti) as u64,
            read_back == exp_bytes,
            "GGUF FileOnly pread payload matches exact bytes",
            || format!("tensor={name}"),
        )?;
        fold_bytes(&mut digest, &read_back);
    }
    checks += 3;

    let td = TempDirGuard::new("fmt_gguf_split", seed)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 60, "temp dir", e))?;
    let s1_path = td.path().join("synth-00001-of-00002.gguf");
    let s2_path = td.path().join("synth-00002-of-00002.gguf");
    let s1_kvs = vec![
        ("general.alignment", GgufValue::U32(32)),
        ("split.count", GgufValue::U32(2)),
        ("split.tensors.count", GgufValue::U32(3)),
    ];
    let s2_kvs = vec![
        ("general.alignment", GgufValue::U32(64)),
        ("skip.arr", GgufValue::Array(GgufArray::String(vec!["x".to_string(), "yy".to_string()]))),
        (
            "skip.nested",
            GgufValue::Array(GgufArray::Nested(vec![GgufValue::Array(GgufArray::U32(vec![1, 2]))])),
        ),
    ];
    let s1_img = build_gguf_image(
        32,
        &s1_kvs,
        &[
            ("s0.t0", &[16][..], GgmlType::F32, t_f32.as_slice()),
            ("s0.t1", &[64][..], GgmlType::Q8_0, t_q8.as_slice()),
        ],
    );
    let s2_img = build_gguf_image(
        64,
        &s2_kvs,
        &[("s1.t0", &[64][..], GgmlType::Q2_0, t_q20.as_slice())],
    );
    std::fs::write(&s1_path, &s1_img)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 61, "write shard 1", format!("{e}")))?;
    std::fs::write(&s2_path, &s2_img)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 62, "write shard 2", format!("{e}")))?;
    let split_model = GgufModel::open(&s1_path)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 63, "open split gguf", format!("{e}")))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        64,
        split_model.shards.len() == 2
            && split_model.tensor_bytes("s0.t0") == Some(t_f32.as_slice())
            && split_model.tensor_bytes("s0.t1") == Some(t_q8.as_slice())
            && split_model.tensor_bytes("s1.t0") == Some(t_q20.as_slice())
            && split_model.meta("skip.arr").is_none(),
        "split 2-shard GGUF merges tensors and ignores non-zero shard metadata",
        || format!("shards={}", split_model.shards.len()),
    )?;
    fold_digest(&mut digest, split_model.tensors.len() as u64);

    let mut meta_only_kvs = vec![
        ("general.alignment", GgufValue::U32(align as u32)),
        ("general.architecture", GgufValue::String("deepseek41".to_string())),
        ("unpadded.tag", GgufValue::String(format!("m-{seed:x}"))),
    ];
    let mut meta_only_img = build_unpadded_meta_gguf(&meta_only_kvs);
    if meta_only_img.len() % align == 0 {
        meta_only_kvs[2].1 = GgufValue::String(format!("m-{seed:x}x"));
        meta_only_img = build_unpadded_meta_gguf(&meta_only_kvs);
    }
    let meta_only_tf = TempFileGuard::new("fmt_gguf_meta0", seed, "gguf");
    std::fs::write(meta_only_tf.path(), &meta_only_img).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 66, "write 0-tensor gguf", format!("{e}"))
    })?;
    let meta0_mmap = GgufModel::open(meta_only_tf.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 67, "open mmap 0-tensor gguf", format!("{e}"))
    })?;
    let meta0_file = GgufModel::open_with_mmap_limit(meta_only_tf.path(), 0).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 68, "open file-only 0-tensor gguf", format!("{e}"))
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        69,
        meta_only_img.len() % align != 0
            && meta0_mmap.shards.len() == 1
            && meta0_mmap.shards[0].tensor_count == 0
            && meta0_mmap.shards[0].data_start == meta_only_img.len()
            && meta0_mmap.tensors.is_empty()
            && meta0_mmap.meta("general.architecture")
                == Some(&GgufValue::String("deepseek41".to_string()))
            && meta0_file.shards.len() == 1
            && meta0_file.shards[0].tensor_count == 0
            && meta0_file.shards[0].data_start == meta_only_img.len()
            && meta0_file.meta("general.architecture")
                == Some(&GgufValue::String("deepseek41".to_string())),
        "unpadded 0-tensor metadata-only GGUF opens cleanly via mmap and FileOnly",
        || format!("len={} align={align}", meta_only_img.len()),
    )?;
    fold_digest(&mut digest, meta0_mmap.shards[0].data_start as u64);

    let td_meta = TempDirGuard::new("fmt_gguf_meta_split", seed)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 70, "temp dir meta split", e))?;
    let m1_path = td_meta.path().join("meta-00001-of-00003.gguf");
    let m2_path = td_meta.path().join("meta-00002-of-00003.gguf");
    let m3_path = td_meta.path().join("meta-00003-of-00003.gguf");
    let mut m1_kvs = vec![
        ("general.alignment", GgufValue::U32(32)),
        ("general.architecture", GgufValue::String("deepseek41".to_string())),
        ("split.count", GgufValue::U32(3)),
        ("split.tensors.count", GgufValue::U32(3)),
        ("unpadded.pad", GgufValue::String(format!("s1-{seed:x}"))),
    ];
    let mut m1_img = build_unpadded_meta_gguf(&m1_kvs);
    if m1_img.len() % 32 == 0 {
        m1_kvs[4].1 = GgufValue::String(format!("s1-{seed:x}!"));
        m1_img = build_unpadded_meta_gguf(&m1_kvs);
    }
    let m2_img = build_gguf_image(
        32,
        &[("general.alignment", GgufValue::U32(32))],
        &[
            ("ms.t0", &[16][..], GgmlType::F32, t_f32.as_slice()),
            ("ms.t1", &[64][..], GgmlType::Q8_0, t_q8.as_slice()),
        ],
    );
    let m3_img = build_gguf_image(
        64,
        &[
            ("general.alignment", GgufValue::U32(64)),
            ("skip.meta3", GgufValue::U32(99)),
        ],
        &[("ms.t2", &[64][..], GgmlType::Q2_0, t_q20.as_slice())],
    );
    std::fs::write(&m1_path, &m1_img)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 71, "write meta shard 1", format!("{e}")))?;
    std::fs::write(&m2_path, &m2_img)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 72, "write meta shard 2", format!("{e}")))?;
    std::fs::write(&m3_path, &m3_img)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 73, "write meta shard 3", format!("{e}")))?;
    let msplit_mmap = GgufModel::open(&m1_path)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 74, "open mmap meta-split gguf", format!("{e}")))?;
    let msplit_file = GgufModel::open_with_mmap_limit(&m1_path, 0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 75, "open file meta-split gguf", format!("{e}")))?;
    let mut msplit_pread_ok = true;
    for &(tname, exp_bytes) in &[
        ("ms.t0", t_f32.as_slice()),
        ("ms.t1", t_q8.as_slice()),
        ("ms.t2", t_q20.as_slice()),
    ] {
        let Some((fref, foff, nbytes)) = msplit_file.tensor_file_loc(tname) else {
            msplit_pread_ok = false;
            continue;
        };
        let mut rb = vec![0u8; nbytes];
        if fref.read_exact_at(&mut rb, foff).is_err() || rb != exp_bytes {
            msplit_pread_ok = false;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        76,
        m1_img.len() % 32 != 0
            && msplit_mmap.shards.len() == 3
            && msplit_mmap.shards[0].tensor_count == 0
            && msplit_mmap.shards[0].data_start == m1_img.len()
            && msplit_mmap.shards[1].tensor_count == 2
            && msplit_mmap.shards[2].tensor_count == 1
            && msplit_mmap.tensors.len() == 3
            && msplit_mmap.meta("general.architecture")
                == Some(&GgufValue::String("deepseek41".to_string()))
            && msplit_mmap.meta("skip.meta3").is_none()
            && msplit_mmap.tensor_bytes("ms.t0") == Some(t_f32.as_slice())
            && msplit_mmap.tensor_bytes("ms.t1") == Some(t_q8.as_slice())
            && msplit_mmap.tensor_bytes("ms.t2") == Some(t_q20.as_slice())
            && msplit_file.shards.len() == 3
            && msplit_file.shards[0].data_start == m1_img.len()
            && msplit_pread_ok,
        "multi-shard GGUF with unpadded 0-tensor Shard 1 loads all tensors and metadata cleanly",
        || format!("s1_len={} shards={}", m1_img.len(), msplit_mmap.shards.len()),
    )?;
    fold_digest(&mut digest, msplit_mmap.tensors.len() as u64);
    checks += 2;

    check_invariant(
        SUITE,
        scenario,
        seed,
        65,
        resolve_split_shards(Path::new("/tmp/a-00001-of-00000.gguf")).is_err()
            && resolve_split_shards(Path::new("/tmp/a-00001-of-04097.gguf")).is_err()
            && resolve_split_shards(Path::new("/tmp/a-00001-of-00003.gguf"))
                .map(|v| v.len())
                .unwrap_or(0)
                == 3
            && resolve_split_shards(Path::new("/tmp/plain.gguf"))
                .map(|v| v.len())
                .unwrap_or(0)
                == 1,
        "resolve_split_shards bounds and naming invariants",
        || "resolve_split_shards mismatch".to_string(),
    )?;

    let mountinfo = "\
10 1 8:1 / / rw,relatime - ext4 /dev/sda1 rw
20 10 259:0 / /optane-pool rw,relatime - ext4 /dev/pmem0 rw,dax=always
21 20 259:1 / /optane-pool/nodax rw,relatime - ext4 /dev/pmem1 rw,dax=never
22 20 259:2 / /optane-pool/inodedax rw,relatime - ext4 /dev/pmem2 rw,dax=inode
23 10 259:3 / /mnt/my\\040pmem rw,dax - xfs /dev/pmem3 rw
";
    check_invariant(
        SUITE,
        scenario,
        seed,
        66,
        parse_mountinfo_is_dax(mountinfo, Path::new("/optane-pool/models/a.gguf"))
            && !parse_mountinfo_is_dax(mountinfo, Path::new("/optane-pool/nodax/a.gguf"))
            && !parse_mountinfo_is_dax(mountinfo, Path::new("/optane-pool/inodedax/a.gguf"))
            && parse_mountinfo_is_dax(mountinfo, Path::new("/mnt/my pmem/a.gguf"))
            && !parse_mountinfo_is_dax(mountinfo, Path::new("/data/a.gguf"))
            && !parse_mountinfo_is_dax(mountinfo, Path::new("relative/a.gguf")),
        "parse_mountinfo_is_dax handles dax=always/never/inode, octal escapes, and longest prefix",
        || "parse_mountinfo_is_dax mismatch".to_string(),
    )?;
    checks += 2;

    let fault_tf = TempFileGuard::new("fmt_gguf_fault", seed, "gguf");
    let mut bad_cases: Vec<(&str, Vec<u8>)> = Vec::new();
    bad_cases.push(("empty", Vec::new()));

    let mut bad_magic = img.clone();
    bad_magic[0] ^= 0xff;
    bad_cases.push(("bad_magic", bad_magic));

    let mut bad_ver = img.clone();
    bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
    bad_cases.push(("bad_version", bad_ver));

    let mut trunc_meta0 = meta_only_img.clone();
    trunc_meta0.truncate(meta_only_img.len() - 1);
    bad_cases.push(("truncated_0tensor_meta", trunc_meta0));

    bad_cases.push((
        "bad_alignment_0tensor",
        build_unpadded_meta_gguf(&[("general.alignment", GgufValue::U32(48))]),
    ));

    bad_cases.push((
        "bad_alignment_48",
        build_gguf_image(
            32,
            &[("general.alignment", GgufValue::U32(48))],
            &[("t", &[16][..], GgmlType::F32, t_f32.as_slice())],
        ),
    ));

    bad_cases.push((
        "dup_tensor",
        build_gguf_image(
            32,
            &[],
            &[
                ("dup", &[16][..], GgmlType::F32, t_f32.as_slice()),
                ("dup", &[16][..], GgmlType::F32, t_f32.as_slice()),
            ],
        ),
    ));

    bad_cases.push((
        "split_count_mismatch",
        build_gguf_image(
            32,
            &[("split.count", GgufValue::U32(3))],
            &[("t", &[16][..], GgmlType::F32, t_f32.as_slice())],
        ),
    ));

    let mut trunc_data = img.clone();
    trunc_data.truncate(img.len() - 7);
    bad_cases.push(("truncated_tensor_data", trunc_data));

    let mut deep_arr = Vec::new();
    deep_arr.extend_from_slice(&GGUF_MAGIC);
    deep_arr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    deep_arr.extend_from_slice(&0u64.to_le_bytes());
    deep_arr.extend_from_slice(&1u64.to_le_bytes());
    push_gguf_str(&mut deep_arr, "deep");
    deep_arr.extend_from_slice(&9u32.to_le_bytes());
    for _ in 0..34 {
        deep_arr.extend_from_slice(&9u32.to_le_bytes());
        deep_arr.extend_from_slice(&1u64.to_le_bytes());
    }
    deep_arr.extend_from_slice(&0u32.to_le_bytes());
    deep_arr.extend_from_slice(&0u64.to_le_bytes());
    deep_arr.resize(align_up_usize(deep_arr.len(), 32), 0);
    bad_cases.push(("nested_array_depth_34", deep_arr));

    let mut too_many_dims = Vec::new();
    too_many_dims.extend_from_slice(&GGUF_MAGIC);
    too_many_dims.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    too_many_dims.extend_from_slice(&1u64.to_le_bytes());
    too_many_dims.extend_from_slice(&0u64.to_le_bytes());
    push_gguf_str(&mut too_many_dims, "bad_dims");
    too_many_dims.extend_from_slice(&17u32.to_le_bytes());
    for _ in 0..17 {
        too_many_dims.extend_from_slice(&1u64.to_le_bytes());
    }
    too_many_dims.extend_from_slice(&0u32.to_le_bytes());
    too_many_dims.extend_from_slice(&0u64.to_le_bytes());
    too_many_dims.resize(align_up_usize(too_many_dims.len(), 32) + 32, 0);
    bad_cases.push(("too_many_dims_17", too_many_dims));

    let mut bad_ggml_ty = Vec::new();
    bad_ggml_ty.extend_from_slice(&GGUF_MAGIC);
    bad_ggml_ty.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    bad_ggml_ty.extend_from_slice(&1u64.to_le_bytes());
    bad_ggml_ty.extend_from_slice(&0u64.to_le_bytes());
    push_gguf_str(&mut bad_ggml_ty, "bad_ty");
    bad_ggml_ty.extend_from_slice(&1u32.to_le_bytes());
    bad_ggml_ty.extend_from_slice(&16u64.to_le_bytes());
    bad_ggml_ty.extend_from_slice(&999u32.to_le_bytes());
    bad_ggml_ty.extend_from_slice(&0u64.to_le_bytes());
    bad_ggml_ty.resize(align_up_usize(bad_ggml_ty.len(), 32) + 64, 0);
    bad_cases.push(("unknown_ggml_type", bad_ggml_ty));

    for (bi, (label, bytes)) in bad_cases.iter().enumerate() {
        std::fs::write(fault_tf.path(), bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + bi) as u64, "write fault gguf", format!("{e}")))?;
        let r_mmap = GgufModel::open(fault_tf.path());
        let r_file = GgufModel::open_with_mmap_limit(fault_tf.path(), 0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (120 + bi) as u64,
            r_mmap.is_err() && r_file.is_err(),
            "adversarial GGUF rejected by both mmap and file-only loaders",
            || format!("case={label} mmap={:?} file={:?}", r_mmap.is_ok(), r_file.is_ok()),
        )?;
        fold_digest(&mut digest, u64::from(r_mmap.is_err()) ^ ((bi as u64) << 4));
    }

    let n_mut = 4usize + ((faults.corrupt_byte_pct as usize) % 4);
    for mi in 0..n_mut {
        let mut mutated = img.clone();
        let cut = 1 + rng.next_usize(img.len().min(64));
        mutated.truncate(cut);
        std::fs::write(fault_tf.path(), &mutated)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (200 + mi) as u64, "write mut gguf", format!("{e}")))?;
        let res = GgufModel::open(fault_tf.path());
        fold_digest(&mut digest, u64::from(res.is_ok()));
    }
    checks += 2;

    Ok((checks, digest))
}

fn run_strata_dst(seed: u64, faults: FaultConfig) -> Result<(u64, u64), SimFailure> {
    let scenario = "strata_roundtrip_sha_and_faults";
    let mut rng = SimRng::new(seed ^ 0xF04A_0003);
    let mut checks = 0u64;
    let mut digest = 0xD100_0003u64;

    let mut msg = vec![0u8; 64 + rng.next_usize(128)];
    rng.fill_bytes(&mut msg);
    let d_oneshot = sha256(&msg);
    let mut hasher = Sha256::new();
    let split = 1 + rng.next_usize(msg.len() - 1);
    hasher.update(&msg[..split]);
    hasher.update(&msg[split..]);
    let d_stream = hasher.finalize();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        d_oneshot == d_stream && format_hex(&d_oneshot).len() == 64,
        "streaming Sha256 matches one-shot sha256",
        || format!("hex={}", format_hex(&d_oneshot)),
    )?;
    fold_bytes(&mut digest, &d_oneshot);

    let hy4_manifest_json = br#"{
        "config": {
            "text_config": {
                "num_hidden_layers": 2,
                "layer_types": ["sliding_attention", "deepseek_sparse_attention"],
                "rope_parameters": {
                    "deepseek_sparse_attention": {"rope_theta": 1000000.0},
                    "sliding_attention": {"rope_theta": 10000.0}
                },
                "hidden_size": 1536,
                "hc_mult": 4,
                "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                "hc_eps": 1e-6,
                "hc_magnitude": 1.0,
                "q_lora_rank": 64,
                "kv_lora_rank": 32,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "qk_head_dim": 32,
                "v_head_dim": 16,
                "sliding_window": 128,
                "compressed_indexer_compress_ratio": 4,
                "index_topk": 16,
                "compressed_indexer_num_attention_heads": 2,
                "compressed_indexer_head_dim": 16,
                "swiglu_limit": 10.0,
                "routed_scaling_factor": 2.5,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "num_attention_heads": 4,
                "swa_num_attention_heads": 4,
                "bos_token_id": 1,
                "eos_token_id": 2
            }
        },
        "engram_meta": {
            "ple_ngram_size": 3,
            "ple_heads_per_ngram": 2,
            "engram_pad_id": 0,
            "ple_layers": [0, 1],
            "engram_token_map": [0, 1, 2, 3],
            "ple_layer_multipliers": [101, 103, 107, 109],
            "ple_head_vocab_sizes": [17, 19, 23, 29],
            "ple_head_offsets": [0, 17, 36, 59],
            "total_rows": 88,
            "total_pages": 4,
            "module_row_counts": [36, 52]
        },
        "trunk_tensors": [
            {"name": "embed_tokens", "format": "Q8_ROW", "shape": [128, 1536], "offset": 0, "bytes": 256},
            {"name": "norm.weight", "format": "F32", "shape": [1536], "offset": 256, "bytes": 64}
        ],
        "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
        "tokenizer_json": "{\"version\":\"1.0\",\"note\":\"quoted\\\"escape\"}"
    }"#;

    let mut trunk_payload = vec![0u8; 320];
    rng.fill_bytes(&mut trunk_payload);
    let mut sec3_v10 = Vec::new();
    let e0 = encode_expert_entry_le(0, 4, 4, 1, 0, 4096, 1024, 512, [10, 20]);
    let e1 = encode_expert_entry_le(1, 2, 3, 2, 1, 8192, 2048, 1024, [30, 40]);
    sec3_v10.extend_from_slice(&e0);
    sec3_v10.extend_from_slice(&e1);

    let img_v10 = build_strata_image(
        0,
        StrataProfile::Tiered,
        hy4_manifest_json,
        &trunk_payload,
        &sec3_v10,
        0,
        &[],
        d_oneshot,
    );
    let tf_v10 = TempFileGuard::new("fmt_strata_v10", seed, "strata");
    std::fs::write(tf_v10.path(), &img_v10)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "write strata v10", format!("{e}")))?;

    let sf10 = StrataFile::open(tf_v10.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "open strata v10", e))?;
    let (_, ok0) = sf10
        .verify_section_sha256(0)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "sha sec0", e))?;
    let (_, ok1) = sf10
        .verify_section_sha256(1)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "sha sec1", e))?;
    let (_, ok3) = sf10
        .verify_section_sha256(3)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "sha sec3", e))?;
    let man_no_tok = sf10
        .parse_hy4_manifest(false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "manifest no_tok", e))?;
    let man_with_tok = sf10
        .parse_hy4_manifest(true)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "manifest with_tok", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        sf10.header().profile == StrataProfile::Tiered
            && sf10.header().format_minor() == 0
            && sf10.header().engram_shard_sha256 == d_oneshot
            && ok0
            && ok1
            && ok3
            && sf10.experts().len() == 2
            && sf10.experts()[0].expert_id == 0
            && sf10.experts()[1].body_offset == 8192
            && sf10.vram_load_order().is_empty()
            && sf10.section_slice(1).ok() == Some(trunk_payload.as_slice())
            && sf10.section_slice(STRATA_NUM_SECTIONS).is_err()
            && sf10.verify_section_sha256(STRATA_NUM_SECTIONS).is_err()
            && man_no_tok.chat_template.is_none()
            && man_no_tok.tokenizer_json.is_none()
            && man_with_tok.chat_template.is_some()
            && man_with_tok.tokenizer_json.is_some()
            && man_with_tok.trunk_tensors.get("embed_tokens").map(|t| t.format)
                == Some(WeightFormat::Q8Row),
        "Strata v1.0 Tiered roundtrip, SHA-256, experts, and manifest exact",
        || format!("ok0={ok0} ok1={ok1} ok3={ok3} experts={}", sf10.experts().len()),
    )?;
    fold_digest(&mut digest, sf10.file_len() as u64);
    checks += 2;

    let mut sec3_v11 = sec3_v10.clone();
    sec3_v11.extend_from_slice(&1u16.to_le_bytes());
    sec3_v11.extend_from_slice(&0u16.to_le_bytes());
    let img_v11 = build_strata_image(
        1,
        StrataProfile::Unified,
        hy4_manifest_json,
        &trunk_payload,
        &sec3_v11,
        1,
        &[],
        [0u8; 32],
    );
    let tf_v11 = TempFileGuard::new("fmt_strata_v11", seed, "strata");
    std::fs::write(tf_v11.path(), &img_v11)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "write strata v11", format!("{e}")))?;
    let sf11 = StrataFile::open(tf_v11.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "open strata v11", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        sf11.header().profile == StrataProfile::Unified
            && sf11.header().format_minor() == 1
            && sf11.experts().len() == 2
            && sf11.vram_load_order() == [1u16, 0u16],
        "Strata v1.1 Unified parses 34B Section 3 with vram_load_order",
        || format!("order={:?}", sf11.vram_load_order()),
    )?;
    fold_digest(&mut digest, sf11.vram_load_order().len() as u64);

    let mut engram_sec4 = vec![0u8; 512];
    rng.fill_bytes(&mut engram_sec4);
    let engram_json = br#"{
        "engram_meta": {
            "ple_ngram_size": 3,
            "ple_heads_per_ngram": 2,
            "engram_pad_id": 1,
            "ple_layers": [2, 5],
            "engram_token_map": [10, 20, 30],
            "ple_layer_multipliers": [3, 5, 7, 11],
            "ple_head_vocab_sizes": [13, 17, 19, 23],
            "ple_head_offsets": [0, 13, 30, 49]
        }
    }"#;
    let img_eng = build_strata_image(
        0,
        StrataProfile::EngramShard,
        engram_json,
        &[],
        &[],
        0,
        &engram_sec4,
        [0u8; 32],
    );
    let tf_eng = TempFileGuard::new("fmt_strata_eng", seed, "strata");
    std::fs::write(tf_eng.path(), &img_eng)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "write engram strata", format!("{e}")))?;
    let sf_eng = StrataFile::open(tf_eng.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "open engram strata", e))?;
    let (_, eng_ok) = sf_eng
        .verify_section_sha256(4)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "verify engram sec4", e))?;
    let ecfg = sf_eng
        .parse_engram_cfg()
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 16, "parse engram cfg", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        eng_ok && ecfg.n_mod == 2 && ecfg.n_cols == 4 && ecfg.pad_cid == 20,
        "EngramShard Section 4 SHA-256 and EngramCfg roundtrip exact",
        || format!("eng_ok={eng_ok} pad_cid={}", ecfg.pad_cid),
    )?;

    let mut img_eng_corrupt = img_eng.clone();
    let flip_idx = img_eng_corrupt.len() - 1 - (rng.next_usize(engram_sec4.len()));
    img_eng_corrupt[flip_idx] ^= 0x80;
    std::fs::write(tf_eng.path(), &img_eng_corrupt)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 18, "write corrupt engram", format!("{e}")))?;
    let sf_eng_bad = StrataFile::open(tf_eng.path())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 19, "open corrupt engram", e))?;
    let (_, eng_bad_ok) = sf_eng_bad
        .verify_section_sha256(4)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "verify corrupt engram", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        !eng_bad_ok,
        "single-bit flip in Section 4 fails verify_section_sha256",
        || format!("flip_idx={flip_idx}"),
    )?;
    fold_digest(&mut digest, u64::from(!eng_bad_ok));
    checks += 2;

    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        StrataHeader::parse(&img_v10[..STRATA_PAGE_SIZE - 1]).is_err(),
        "short strata header rejected",
        || "expected short header err".to_string(),
    )?;

    let mut bad_hdr_cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut bad_magic = img_v10.clone();
    bad_magic[0] ^= 0x01;
    bad_hdr_cases.push(("bad_magic", bad_magic));

    let mut bad_prof = img_v10.clone();
    bad_prof[12..14].copy_from_slice(&99u16.to_le_bytes());
    bad_hdr_cases.push(("bad_profile", bad_prof));

    let mut bad_nsec = img_v10.clone();
    bad_nsec[14..16].copy_from_slice(&5u16.to_le_bytes());
    bad_hdr_cases.push(("bad_num_sections", bad_nsec));

    let mut unaligned = img_v10.clone();
    unaligned[0x10..0x18].copy_from_slice(&4097u64.to_le_bytes());
    bad_hdr_cases.push(("unaligned_sec0", unaligned));

    let mut oob_sec = img_v10.clone();
    oob_sec[0x18..0x20].copy_from_slice(&((img_v10.len() as u64) + 1024).to_le_bytes());
    bad_hdr_cases.push(("oob_sec0", oob_sec));

    let mut bad_s3_v10 = img_v10.clone();
    let s3_entry = 0x10 + 3 * 64;
    bad_s3_v10[s3_entry + 8..s3_entry + 16].copy_from_slice(&33u64.to_le_bytes());
    bad_hdr_cases.push(("bad_sec3_mod32", bad_s3_v10));

    let mut bad_s3_v11 = img_v11.clone();
    bad_s3_v11[s3_entry + 8..s3_entry + 16].copy_from_slice(&35u64.to_le_bytes());
    bad_hdr_cases.push(("bad_sec3_mod34", bad_s3_v11));

    let mut bad_zstd = img_v10.clone();
    let s0_off = u64::from_le_bytes(img_v10[0x10..0x18].try_into().unwrap()) as usize;
    bad_zstd[s0_off] ^= 0xff;
    bad_hdr_cases.push(("corrupt_sec0_zstd", bad_zstd));

    let fault_sf = TempFileGuard::new("fmt_strata_fault", seed, "strata");
    for (bi, (label, bytes)) in bad_hdr_cases.iter().enumerate() {
        std::fs::write(fault_sf.path(), bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (40 + bi) as u64, "write fault strata", format!("{e}")))?;
        let res = StrataFile::open(fault_sf.path());
        check_invariant(
            SUITE,
            scenario,
            seed,
            (60 + bi) as u64,
            res.is_err(),
            "adversarial .strata image rejected cleanly",
            || format!("case={label}"),
        )?;
        fold_digest(&mut digest, u64::from(res.is_err()) ^ ((bi as u64) << 3));
    }
    let _ = faults.corrupt_byte_pct;
    checks += 1;

    Ok((checks, digest))
}

fn run_json_dst(seed: u64, faults: FaultConfig) -> Result<(u64, u64), SimFailure> {
    let scenario = "json_depth_escapes_and_faults";
    let mut rng = SimRng::new(seed ^ 0xF04A_0004);
    let mut checks = 0u64;
    let mut digest = 0xD100_0004u64;

    let mut arr_128 = String::with_capacity(260);
    for _ in 0..128 {
        arr_128.push('[');
    }
    arr_128.push('1');
    for _ in 0..128 {
        arr_128.push(']');
    }
    let mut arr_129 = String::with_capacity(262);
    arr_129.push('[');
    arr_129.push_str(&arr_128);
    arr_129.push(']');

    let mut obj_128 = String::new();
    for _ in 0..128 {
        obj_128.push_str("{\"a\":");
    }
    obj_128.push('0');
    for _ in 0..128 {
        obj_128.push('}');
    }
    let obj_129 = format!("{{\"a\":{obj_128}}}");

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        parse_json(arr_128.as_bytes(), false).is_ok()
            && parse_json(arr_129.as_bytes(), false).is_err()
            && parse_json(obj_128.as_bytes(), false).is_ok()
            && parse_json(obj_129.as_bytes(), false).is_err(),
        "JSON parser accepts nesting depth 128 and rejects depth 129",
        || "MAX_JSON_DEPTH=128 boundary violated".to_string(),
    )?;
    fold_digest(&mut digest, 128);

    let esc_doc = br#"{"s":"a\"b\\c\/d\be\ff\ng\rh\ti\u0041\uD83D\uDE00","n":-9223372036854775808,"p":9223372036854775807,"f":1.25e-3,"t":true,"fa":false,"nu":null,"tokenizer_json":"sk\"ip","chat_template":"tmpl\\x"}"#;
    let v_no_tok = parse_json(esc_doc, false)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "parse esc_doc false", e))?;
    let v_tok = parse_json(esc_doc, true)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse esc_doc true", e))?;
    let expected_s = "a\"b\\c/d\x08e\x0cf\ng\rh\tiA\u{1F600}";
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        v_no_tok.req("s").and_then(JVal::as_str).ok() == Some(expected_s)
            && v_no_tok.req("n").and_then(JVal::as_i64).ok() == Some(i64::MIN)
            && v_no_tok.req("p").and_then(JVal::as_i64).ok() == Some(i64::MAX)
            && v_no_tok.get("tokenizer_json").is_none()
            && v_no_tok.get("chat_template").is_none()
            && v_tok.get("tokenizer_json").and_then(|v| v.as_str().ok()) == Some("sk\"ip")
            && v_tok.get("chat_template").and_then(|v| v.as_str().ok()) == Some("tmpl\\x"),
        "JSON escapes, UTF-16 surrogates, i64 limits, and keep_tokenizer skip exact",
        || format!("s={:?}", v_no_tok.get("s")),
    )?;
    fold_bytes(&mut digest, expected_s.as_bytes());
    checks += 2;

    let malformed: &[&[u8]] = &[
        b"",
        b"   ",
        b"{} trailing",
        b"[1, 2,]",
        b"{\"a\":1,}",
        b"tru",
        b"fals",
        b"nul",
        b"\"unterminated",
        b"\"bad\\qescape\"",
        b"\"bad\\u12\"",
        b"\"bad\\uZZZZ\"",
        b"\"bad\\uD83D\\u0041\"",
        b"1e400",
        b"-",
        b"{1:2}",
        b"{\"a\" 1}",
        b"{\"tokenizer_json\":\"unterminated",
    ];
    for (mi, &doc) in malformed.iter().enumerate() {
        let res = parse_json(doc, false);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (10 + mi) as u64,
            res.is_err(),
            "malformed JSON rejected cleanly",
            || format!("idx={mi} doc={:?}", String::from_utf8_lossy(doc)),
        )?;
        fold_digest(&mut digest, u64::from(res.is_err()));
    }

    let n_fuzz = 12usize + ((faults.corrupt_byte_pct as usize) % 12);
    for fi in 0..n_fuzz {
        let mut buf = esc_doc.to_vec();
        let n_flips = 1 + rng.next_usize(4);
        for _ in 0..n_flips {
            let idx = rng.next_usize(buf.len());
            buf[idx] = rng.next_u8();
        }
        if rng.chance(1, 3) {
            let cut = rng.next_usize(buf.len());
            buf.truncate(cut);
        }
        let r0 = parse_json(&buf, false);
        let r1 = parse_json(&buf, true);
        fold_digest(&mut digest, u64::from(r0.is_ok()) | (u64::from(r1.is_ok()) << 1) | ((fi as u64) << 8));
    }
    checks += 2;

    Ok((checks, digest))
}

fn run_safetensors_dst(seed: u64, faults: FaultConfig) -> Result<(u64, u64), SimFailure> {
    let scenario = "safetensors_multishard_and_fuzz";
    let mut rng = SimRng::new(seed ^ 0x5AFE_7E45_0005);
    let mut digest = 0u64;
    let mut checks = 0u64;

    let dir_a = TempDirGuard::new("st_pool", seed)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "create pool tempdir", e))?;
    let dir_b = TempDirGuard::new("st_pmem0", seed)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "create pmem0 tempdir", e))?;

    let mut trellis_bytes = vec![0u8; 2 * 2 * 16 * 3 * 2];
    for b in &mut trellis_bytes {
        *b = rng.next_u8();
    }
    let mut suh_bytes = vec![0u8; 32 * 2];
    for b in &mut suh_bytes {
        *b = rng.next_u8();
    }
    let mut fp8_bytes = vec![0u8; 16 * 32];
    for b in &mut fp8_bytes {
        *b = rng.next_u8();
    }
    let mut scale_inv_bytes = vec![0u8; 4];
    for b in &mut scale_inv_bytes {
        *b = rng.next_u8();
    }
    let mut int8_bytes = vec![0u8; 8 * 64];
    for b in &mut int8_bytes {
        *b = rng.next_u8();
    }
    let mut norm_bytes = vec![0u8; 16 * 4];
    for b in &mut norm_bytes {
        *b = rng.next_u8();
    }

    let mut meta0 = BTreeMap::new();
    meta0.insert("format".to_string(), "exlr8-e4m3-v4".to_string());
    meta0.insert("profile".to_string(), "tiberius-hxh".to_string());

    let shard0_bytes = write_safetensors_bytes(
        Some(&meta0),
        &[
            SafetensorsWriteEntry {
                name: "model.layers.3.mlp.experts.0.gate_proj.trellis",
                dtype: SafetensorsDtype::I16,
                shape: &[2, 2, 48],
                data: &trellis_bytes,
            },
            SafetensorsWriteEntry {
                name: "model.layers.3.mlp.experts.suh",
                dtype: SafetensorsDtype::F16,
                shape: &[32],
                data: &suh_bytes,
            },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "write shard0", e))?;

    let shard1_bytes = write_safetensors_bytes(
        None,
        &[
            SafetensorsWriteEntry {
                name: "model.layers.0.self_attn.q_a_proj.weight",
                dtype: SafetensorsDtype::F8E4M3,
                shape: &[16, 32],
                data: &fp8_bytes,
            },
            SafetensorsWriteEntry {
                name: "model.layers.0.self_attn.q_a_proj.weight_scale_inv",
                dtype: SafetensorsDtype::F32,
                shape: &[1, 1],
                data: &scale_inv_bytes,
            },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "write shard1", e))?;

    let shard2_bytes = write_safetensors_bytes(
        None,
        &[
            SafetensorsWriteEntry {
                name: "model.layers.78.mlp.experts.0.down_proj.weight",
                dtype: SafetensorsDtype::I8,
                shape: &[8, 64],
                data: &int8_bytes,
            },
            SafetensorsWriteEntry {
                name: "model.norm.weight",
                dtype: SafetensorsDtype::F32,
                shape: &[16],
                data: &norm_bytes,
            },
        ],
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "write shard2", e))?;

    let s0_name = "model-00001-of-00003.safetensors";
    let s1_name = "model-00002-of-00003.safetensors";
    let s2_name = "model-00003-of-00003.safetensors";
    let s0_path = dir_a.path().join(s0_name);
    let s1_path = dir_a.path().join(s1_name);
    let s2_path = dir_b.path().join(s2_name);
    std::fs::write(&s0_path, &shard0_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "save shard0", e.to_string()))?;
    std::fs::write(&s1_path, &shard1_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "save shard1", e.to_string()))?;
    std::fs::write(&s2_path, &shard2_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "save shard2", e.to_string()))?;

    let mut weight_map = BTreeMap::new();
    weight_map.insert(
        "model.layers.3.mlp.experts.0.gate_proj.trellis".to_string(),
        s0_name.to_string(),
    );
    weight_map.insert(
        "model.layers.3.mlp.experts.suh".to_string(),
        s0_name.to_string(),
    );
    weight_map.insert(
        "model.layers.0.self_attn.q_a_proj.weight".to_string(),
        s1_name.to_string(),
    );
    weight_map.insert(
        "model.layers.0.self_attn.q_a_proj.weight_scale_inv".to_string(),
        s1_name.to_string(),
    );
    weight_map.insert(
        "model.layers.78.mlp.experts.0.down_proj.weight".to_string(),
        s2_name.to_string(),
    );
    weight_map.insert("model.norm.weight".to_string(), s2_name.to_string());

    let total_size = (shard0_bytes.len() + shard1_bytes.len() + shard2_bytes.len()) as u64;
    let idx_bytes = write_safetensors_index_json(&weight_map, total_size);
    let (parsed_wm, parsed_shards) = parse_safetensors_index_json(&idx_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "parse index json", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        parsed_wm == weight_map && parsed_shards == vec![s0_name, s1_name, s2_name],
        "safetensors index JSON round-trips weight_map and sorted unique shards",
        || format!("shards={parsed_shards:?}"),
    )?;
    checks += 1;

    let idx_path = dir_a.path().join("model.safetensors.index.json");
    std::fs::write(&idx_path, &idx_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "save index json", e.to_string()))?;

    let extra_dirs = vec![dir_b.path().to_path_buf()];
    let model = SafetensorsModel::open_with_search_dirs(dir_a.path(), &extra_dirs)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "open_with_search_dirs", e.to_string()))?;
    let model_by_idx = SafetensorsModel::open_with_search_dirs(&idx_path, &extra_dirs)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "open by index", e.to_string()))?;

    let expected_pairs: &[(&str, SafetensorsDtype, &[u64], &[u8])] = &[
        (
            "model.layers.3.mlp.experts.0.gate_proj.trellis",
            SafetensorsDtype::I16,
            &[2, 2, 48][..],
            trellis_bytes.as_slice(),
        ),
        (
            "model.layers.3.mlp.experts.suh",
            SafetensorsDtype::F16,
            &[32][..],
            suh_bytes.as_slice(),
        ),
        (
            "model.layers.0.self_attn.q_a_proj.weight",
            SafetensorsDtype::F8E4M3,
            &[16, 32][..],
            fp8_bytes.as_slice(),
        ),
        (
            "model.layers.0.self_attn.q_a_proj.weight_scale_inv",
            SafetensorsDtype::F32,
            &[1, 1][..],
            scale_inv_bytes.as_slice(),
        ),
        (
            "model.layers.78.mlp.experts.0.down_proj.weight",
            SafetensorsDtype::I8,
            &[8, 64][..],
            int8_bytes.as_slice(),
        ),
        ("model.norm.weight", SafetensorsDtype::F32, &[16][..], norm_bytes.as_slice()),
    ];

    let mut all_ok = model.shard_count() == 3
        && model.tensor_count() == expected_pairs.len()
        && model_by_idx.tensor_count() == expected_pairs.len()
        && model.meta("format") == Some("exlr8-e4m3-v4")
        && model.meta("profile") == Some("tiberius-hxh");

    for sh in &model.shards {
        all_ok &= sh.data_start % SAFETENSORS_DATA_ALIGNMENT == 0;
    }
    for &(name, dtype, shape, payload) in expected_pairs {
        let info = model.tensor_info(name);
        let bytes = model.tensor_bytes(name);
        let loc = model.tensor_file_loc(name);
        let file_match = if let Some((file, off, len)) = loc {
            let mut tmp = vec![0u8; len];
            file.read_exact_at(&mut tmp, off).is_ok() && tmp.as_slice() == payload
        } else {
            false
        };
        let aligned = info.is_some_and(|i| i.file_offset % SAFETENSORS_DATA_ALIGNMENT == 0);
        all_ok &= info.is_some_and(|i| i.dtype == dtype && i.shape.as_slice() == shape && i.nbytes == payload.len())
            && bytes == Some(payload)
            && file_match
            && aligned;
        fold_bytes(&mut digest, payload);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        all_ok,
        "multi-shard split-dir SafetensorsModel preserves 64B alignment, metadata, dtype, shape, and exact bytes",
        || format!("shards={} tensors={}", model.shard_count(), model.tensor_count()),
    )?;
    checks += 1;

    let file_only = SafetensorsModel::open_shards_with_mmap_limit(
        &[s0_path.clone(), s1_path.clone(), s2_path.clone()],
        0,
        false,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "open FileOnly", e.to_string()))?;
    let mut fo_ok = file_only.tensor_count() == expected_pairs.len();
    for &(name, _, _, payload) in expected_pairs {
        fo_ok &= file_only.tensor_bytes(name).is_none();
        if let Some((f, off, len)) = file_only.tensor_file_loc(name) {
            let mut tmp = vec![0u8; len];
            fo_ok &= f.read_exact_at(&mut tmp, off).is_ok() && tmp.as_slice() == payload;
        } else {
            fo_ok = false;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        13,
        fo_ok,
        "FileOnly safetensors fallback skips mmap while serving exact tensor_file_loc pread",
        || "FileOnly safetensors read mismatch".to_string(),
    )?;
    checks += 1;

    let single_open = SafetensorsModel::open(&s0_path)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "open single shard", e.to_string()))?;
    let s2_link = dir_a.path().join("linked-shard2.safetensors");
    std::os::unix::fs::symlink(&s2_path, &s2_link)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "symlink shard2", e.to_string()))?;
    let linked_open = SafetensorsModel::open(&s2_link)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "open symlinked shard", e.to_string()))?;
    let exp_s2_canon = std::fs::canonicalize(&s2_path).unwrap_or_else(|_| s2_path.clone());
    check_invariant(
        SUITE,
        scenario,
        seed,
        14,
        single_open.shard_count() == 1
            && single_open.tensor_bytes("model.layers.3.mlp.experts.suh") == Some(suh_bytes.as_slice())
            && linked_open.shard_count() == 1
            && linked_open.shards[0].canonical_path == exp_s2_canon
            && linked_open.tensor_bytes("model.norm.weight") == Some(norm_bytes.as_slice()),
        "single-shard and symlinked SafetensorsModel::open preserve canonical_path and exact bytes",
        || format!("shards={} canon={:?}", linked_open.shard_count(), linked_open.shards[0].canonical_path),
    )?;
    checks += 1;

    let mountinfo = "101 25 259:1 / /optane-pool rw,relatime shared:44 - ext4 /dev/pmem1 rw,dax=always\n\
                     102 25 259:0 / /optane rw,relatime shared:45 - ext4 /dev/pmem0 rw,dax=always\n\
                     103 25 8:16 / /data rw,relatime shared:46 - ext4 /dev/sda1 rw\n";
    let dax_flags = classify_shard_dax_paths(
        mountinfo,
        &[
            PathBuf::from("/optane-pool/models/glm53-exlr8/model-00001.safetensors"),
            PathBuf::from("/optane/glm53-exlr8/model-00002.safetensors"),
            PathBuf::from("/data/models/glm53-exlr8/model-00003.safetensors"),
        ],
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        15,
        dax_flags == vec![true, true, false],
        "classify_shard_dax_paths accurately tags dual-Optane (/optane-pool + /optane) vs /data",
        || format!("dax_flags={dax_flags:?}"),
    )?;
    checks += 1;

    let unsafe_rels = [
        "",
        "../escape.safetensors",
        "/etc/passwd",
        "sub/../../escape.safetensors",
    ];
    let mut trav_rejected = true;
    for bad in unsafe_rels {
        trav_rejected &= resolve_shard_path(dir_a.path(), &extra_dirs, bad).is_err();
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        16,
        trav_rejected && resolve_shard_path(dir_a.path(), &extra_dirs, s2_name).is_ok(),
        "resolve_shard_path blocks path traversal and resolves extra_dirs cleanly",
        || "resolve_shard_path validation failed".to_string(),
    )?;
    checks += 1;

    let dup_open = SafetensorsModel::open_shards(&[s0_path.clone(), s0_path.clone()]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        dup_open.is_err(),
        "SafetensorsModel rejects duplicate tensor names across shards",
        || format!("res={}", dup_open.is_ok()),
    )?;
    checks += 1;

    let make_raw_st = |hdr: &str| -> Vec<u8> {
        let mut v = Vec::with_capacity(8 + hdr.len());
        v.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        v.extend_from_slice(hdr.as_bytes());
        v
    };
    let bad_rev = make_raw_st(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,4]}}"#);
    let bad_span = make_raw_st(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#);
    let bad_eof = make_raw_st(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#);
    let bad_dtype = make_raw_st(r#"{"a":{"dtype":"NOPE","shape":[2],"data_offsets":[0,8]}}"#);
    let bad_meta = make_raw_st(r#"{"__metadata__":{"nested":[1,2]}}"#);
    let malformed_hdrs: [(&[u8], usize); 9] = [
        (&b""[..], 0),
        (&b"\x00\x00\x00\x00\x00\x00\x00\x00"[..], 8),
        (&b"\x10\x00\x00\x00\x00\x00\x00\x00{}"[..], 10),
        (&b"\x02\x00\x00\x00\x00\x00\x00\x00[]"[..], 10),
        (bad_rev.as_slice(), bad_rev.len() + 16),
        (bad_span.as_slice(), bad_span.len() + 16),
        (bad_eof.as_slice(), bad_eof.len() + 4),
        (bad_dtype.as_slice(), bad_dtype.len() + 16),
        (bad_meta.as_slice(), bad_meta.len()),
    ];
    for (mi, &(raw, flen)) in malformed_hdrs.iter().enumerate() {
        let res = parse_safetensors_header_bytes(raw, flen);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (20 + mi) as u64,
            res.is_err(),
            "malformed safetensors header rejected cleanly",
            || format!("idx={mi} ok={}", res.is_ok()),
        )?;
        fold_digest(&mut digest, u64::from(res.is_err()));
    }
    checks += 1;

    let n_fuzz = 10usize + ((faults.corrupt_byte_pct as usize) % 10);
    for fi in 0..n_fuzz {
        let mut buf = shard0_bytes.clone();
        let n_flips = 1 + rng.next_usize(4);
        for _ in 0..n_flips {
            let idx = rng.next_usize(buf.len());
            buf[idx] ^= 1u8.wrapping_shl(rng.next_usize(8) as u32);
        }
        if rng.chance(1, 2) {
            let cut = rng.next_usize(buf.len());
            buf.truncate(cut);
        }
        let r = parse_safetensors_header_bytes(&buf, buf.len());
        fold_digest(&mut digest, u64::from(r.is_ok()) | ((fi as u64) << 4));
    }
    checks += 1;

    Ok((checks, digest))
}

fn run_single_seed(seed: u64) -> Result<(u64, u64), SimFailure> {
    let faults = FaultConfig::for_seed(seed);
    let (c1, d1) = run_zstd_dst(seed, faults)?;
    let (c2, d2) = run_gguf_dst(seed, faults)?;
    let (c3, d3) = run_strata_dst(seed, faults)?;
    let (c4, d4) = run_json_dst(seed, faults)?;
    let (c5, d5) = run_safetensors_dst(seed, faults)?;
    let mut digest = 0u64;
    fold_digest(&mut digest, d1);
    fold_digest(&mut digest, d2);
    fold_digest(&mut digest, d3);
    fold_digest(&mut digest, d4);
    fold_digest(&mut digest, d5);
    Ok((c1 + c2 + c3 + c4 + c5, digest))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_seed_digest: Option<(u64, u64)> = None;

    let per_seed = run_seeds_parallel(&cfg.seeds, sim_threads(), |_, seed| {
        let (checks, digest) = run_single_seed(seed)?;
        Ok((seed, checks, digest))
    })?;

    for (seed, checks, digest) in per_seed {
        if first_seed_digest.is_none() {
            first_seed_digest = Some((seed, digest));
        }
        report.seeds_run += 1;
        report.ticks_total += 32;
        report.checks_passed += checks;
    }

    if let Some((seed0, exp_digest)) = first_seed_digest {
        let (_, replay_digest) = run_single_seed(seed0)?;
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed0,
            0,
            replay_digest == exp_digest,
            "format_dst deterministic replay digest matches bit-exact",
            || format!("replay=0x{replay_digest:016x} exp=0x{exp_digest:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
