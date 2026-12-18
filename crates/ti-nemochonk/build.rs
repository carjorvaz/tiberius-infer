use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const KERNEL_CU: &str = "kernels/nemochonk_sm75.cu";
const KERNEL_HEADERS: &[&str] = &[
    "kernels/nemochonk_sm75/common.cuh",
    "kernels/nemochonk_sm75/norms_hc.cuh",
    "kernels/nemochonk_sm75/dense_gemv.cuh",
    "kernels/nemochonk_sm75/gdp_sm75.cuh",
    "kernels/nemochonk_sm75/mqa_dsa_sm75.cuh",
    "kernels/nemochonk_sm75/moe_mxfp4_sm75.cuh",
    "kernels/nemochonk_sm75/mtp_sample.cuh",
];
const NVCC_FLAGS: &[&str] = &["-O3", "-arch=sm_75", "-std=c++17", "--use_fast_math", "-ptx"];

fn fnv1a64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn should_skip_ptx() -> bool {
    if env::var_os("CARGO_CFG_MIRI").is_some() {
        return true;
    }
    if env::var("CARGO_CFG_TARGET_OS").ok().as_deref() != Some("linux") {
        return true;
    }
    if let Ok(raw) = env::var("TI_SKIP_PTX") {
        let low = raw.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "1" | "true" | "yes" | "on") {
            return true;
        }
    }
    false
}

fn find_cuda_home() -> Option<PathBuf> {
    for key in ["CUDA_HOME", "CUDA_PATH", "TI_CUDA_HOME"] {
        if let Ok(val) = env::var(key) {
            if !val.is_empty() && Path::new(&val).exists() {
                return Some(PathBuf::from(val));
            }
        }
    }
    None
}

fn find_nvcc() -> PathBuf {
    if let Ok(val) = env::var("CUDA_NVCC") {
        if !val.is_empty() && Path::new(&val).exists() {
            return PathBuf::from(val);
        }
    }
    if let Some(home) = find_cuda_home() {
        let cand = home.join("bin").join("nvcc");
        if cand.exists() {
            return cand;
        }
    }
    PathBuf::from("nvcc")
}

fn audit_compiled_ptx_sm75(ptx: &str) -> Result<(), String> {
    if ptx.is_empty() {
        return Err("compiled nemochonk_sm75.ptx is empty".to_string());
    }
    if !ptx.lines().any(|line| line.contains(".target sm_75")) {
        return Err("compiled nemochonk_sm75.ptx missing `.target sm_75`".to_string());
    }
    for bad in [
        "m16n8k16",
        "m16n8k32",
        "cp.async",
        ".bf16",
        ".tf32",
        "wgmma.",
        ".target sm_80",
        ".target sm_86",
        ".target sm_89",
        ".target sm_90",
    ] {
        if let Some((idx, line)) = ptx.lines().enumerate().find(|(_, l)| l.contains(bad)) {
            return Err(format!(
                "forbidden non-sm_75 PTX opcode `{bad}` at line {}: {}",
                idx + 1,
                line.trim()
            ));
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    println!("cargo:rerun-if-changed={KERNEL_CU}");
    for hdr in KERNEL_HEADERS {
        println!("cargo:rerun-if-changed={hdr}");
    }
    for env_key in [
        "TI_SKIP_PTX",
        "TI_NEMOCHONK_PTX_PATH",
        "TI_PTX_DIR",
        "CUDA_NVCC",
        "CUDA_HOME",
        "CUDA_PATH",
        "TI_CUDA_HOME",
    ] {
        println!("cargo:rerun-if-env-changed={env_key}");
    }

    if should_skip_ptx() {
        println!("cargo:rustc-env=TI_NEMOCHONK_BUILD_PTX=");
        return Ok(());
    }

    let nvcc = find_nvcc();
    let ver_out = match Command::new(&nvcc).arg("--version").output() {
        Ok(out) if out.status.success() => out,
        _ => {
            println!("cargo:rustc-env=TI_NEMOCHONK_BUILD_PTX=");
            return Ok(());
        }
    };

    let out_dir = match env::var_os("OUT_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => {
            println!("cargo:rustc-env=TI_NEMOCHONK_BUILD_PTX=");
            return Ok(());
        }
    };

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    hash = fnv1a64_update(hash, &ver_out.stdout);
    hash = fnv1a64_update(hash, &ver_out.stderr);
    for flag in NVCC_FLAGS {
        hash = fnv1a64_update(hash, flag.as_bytes());
        hash = fnv1a64_update(hash, b"\n");
    }
    let cu_bytes = fs::read(KERNEL_CU).map_err(|e| format!("failed reading {KERNEL_CU}: {e}"))?;
    hash = fnv1a64_update(hash, KERNEL_CU.as_bytes());
    hash = fnv1a64_update(hash, &cu_bytes);
    for hdr in KERNEL_HEADERS {
        let bytes = fs::read(hdr).map_err(|e| format!("failed reading {hdr}: {e}"))?;
        hash = fnv1a64_update(hash, hdr.as_bytes());
        hash = fnv1a64_update(hash, &bytes);
    }
    let hash_hex = format!("{hash:016x}");

    let ptx_path = out_dir.join("nemochonk_sm75.ptx");
    let hash_path = out_dir.join("nemochonk_sm75.hash");
    if ptx_path.is_file() {
        if let Ok(prev_hash) = fs::read_to_string(&hash_path) {
            if prev_hash.trim() == hash_hex {
                println!("cargo:rustc-env=TI_NEMOCHONK_BUILD_PTX={}", ptx_path.display());
                return Ok(());
            }
        }
    }

    let tmp_ptx = out_dir.join(format!("nemochonk_sm75.{}.tmp.ptx", std::process::id()));
    let mut cmd = Command::new(&nvcc);
    cmd.args(NVCC_FLAGS);
    if let Some(home) = find_cuda_home() {
        let inc = home.join("include");
        if inc.exists() {
            cmd.arg("-I").arg(inc);
        }
    }
    let compile_out = cmd
        .arg(KERNEL_CU)
        .arg("-o")
        .arg(&tmp_ptx)
        .output()
        .map_err(|e| {
            let _ = fs::remove_file(&tmp_ptx);
            format!("failed invoking nvcc ({}): {e}", nvcc.display())
        })?;
    if !compile_out.status.success() {
        let _ = fs::remove_file(&tmp_ptx);
        return Err(format!(
            "nvcc sm_75 compile failed for {KERNEL_CU} ({}):\n{}\n{}",
            compile_out.status,
            String::from_utf8_lossy(&compile_out.stdout),
            String::from_utf8_lossy(&compile_out.stderr)
        ));
    }

    let ptx_txt = fs::read_to_string(&tmp_ptx).map_err(|e| {
        let _ = fs::remove_file(&tmp_ptx);
        format!("failed reading {}: {e}", tmp_ptx.display())
    })?;
    if let Err(err) = audit_compiled_ptx_sm75(&ptx_txt) {
        let _ = fs::remove_file(&tmp_ptx);
        return Err(err);
    }

    fs::rename(&tmp_ptx, &ptx_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_ptx);
        format!("failed committing {}: {e}", ptx_path.display())
    })?;
    let _ = fs::write(&hash_path, format!("{hash_hex}\n"));
    println!("cargo:rustc-env=TI_NEMOCHONK_BUILD_PTX={}", ptx_path.display());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ti-nemochonk build.rs error: {err}");
            ExitCode::FAILURE
        }
    }
}
