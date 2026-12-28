use ti_ptxgen::{
    emit_module_ptx, emit_recipe_module, EpilogueOp, KernelOpKind, KernelRecipe, PtxModule,
    QuantFormat, DEFAULT_MAX_PTX_BYTES,
};

use crate::graph_cache::LruCacheCore;
use crate::ptx::{audit_ptx_opcodes, audit_ptx_sm75};
use crate::{CudaContext, CudaModule, CudaStream};

pub const DEFAULT_PTXGEN_MODULE_CACHE_CAPACITY: usize = 64;
pub const PTXGEN_MAX_BYTES: usize = DEFAULT_MAX_PTX_BYTES;

pub fn parse_ptxgen_env_with<F>(mut get: F) -> Result<bool, String>
where
    F: FnMut(&str) -> Option<String>,
{
    let Some(raw) = get("TI_PTXGEN") else {
        return Ok(false);
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "" | "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!(
            "invalid TI_PTXGEN={raw:?} (expected 1|0|true|false|on|off)"
        )),
    }
}

pub fn ptxgen_enabled_from_env() -> bool {
    parse_ptxgen_env_with(|k| std::env::var(k).ok()).unwrap_or(false)
}

#[inline]
pub fn fnv1a_64_ptx(stem: &str, ptx_src: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in stem.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xffu64;
    h = h.wrapping_mul(0x100000001b3);
    for &b in ptx_src.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn audit_ptxgen_source(stem: &str, ptx_src: &str) -> Result<(), String> {
    if stem.is_empty() {
        return Err("ptxgen module stem must be non-empty".to_string());
    }
    if ptx_src.is_empty() {
        return Err(format!("ptxgen module '{stem}' produced empty PTX"));
    }
    if ptx_src.len() > PTXGEN_MAX_BYTES {
        return Err(format!(
            "ptxgen module '{stem}' PTX size {} B exceeds cap {PTXGEN_MAX_BYTES} B",
            ptx_src.len()
        ));
    }
    if !ptx_src.lines().any(|l| l.trim_start().starts_with(".version ")) {
        return Err(format!("ptxgen module '{stem}' missing `.version` directive"));
    }
    audit_ptx_sm75(ptx_src).map_err(|e| format!("ptxgen module '{stem}': {e}"))?;
    audit_ptx_opcodes(stem, ptx_src.as_bytes())?;
    Ok(())
}

pub fn audit_and_load_ptx_source(
    ctx: &CudaContext,
    stem: &str,
    ptx_src: &str,
) -> Result<CudaModule, String> {
    audit_ptxgen_source(stem, ptx_src)?;
    let mut buf = Vec::with_capacity(ptx_src.len().saturating_add(1));
    buf.extend_from_slice(ptx_src.as_bytes());
    buf.push(0);
    ctx.load_ptx(&buf)
        .map_err(|e| format!("ptxgen cuModuleLoadData('{stem}') failed: {e}"))
}

pub fn emit_and_load_ptxgen_module(
    ctx: &CudaContext,
    module: &PtxModule,
) -> Result<CudaModule, String> {
    let ptx_src = emit_module_ptx(module)
        .map_err(|e| format!("ti_ptxgen emit '{}' failed: {e:?}", module.name))?;
    audit_and_load_ptx_source(ctx, &module.name, &ptx_src)
}

pub fn load_ptxgen_recipe_module(
    ctx: &CudaContext,
    op: KernelOpKind,
    quant: QuantFormat,
    recipe: KernelRecipe,
    epilogue: EpilogueOp,
) -> Result<(PtxModule, String, CudaModule), String> {
    let module = emit_recipe_module(op, quant, recipe, epilogue)
        .map_err(|e| format!("ti_ptxgen emit_recipe_module failed: {e:?}"))?;
    let ptx_src = emit_module_ptx(&module)
        .map_err(|e| format!("ti_ptxgen emit '{}' failed: {e:?}", module.name))?;
    let loaded = audit_and_load_ptx_source(ctx, &module.name, &ptx_src)?;
    Ok((module, ptx_src, loaded))
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PtxGenCacheKey {
    pub module_name: String,
    pub content_hash: u64,
    pub ptx_len: usize,
}

impl PtxGenCacheKey {
    pub fn from_source(stem: &str, ptx_src: &str) -> Self {
        Self {
            module_name: stem.to_string(),
            content_hash: fnv1a_64_ptx(stem, ptx_src),
            ptx_len: ptx_src.len(),
        }
    }
}

pub struct PtxGenModuleCache {
    core: LruCacheCore<PtxGenCacheKey, CudaModule>,
    hits: u64,
    misses: u64,
}

impl PtxGenModuleCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            core: LruCacheCore::new(capacity),
            hits: 0,
            misses: 0,
        }
    }

    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_PTXGEN_MODULE_CACHE_CAPACITY)
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.core.capacity()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.core.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.core.evictions()
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn contains(&self, key: &PtxGenCacheKey) -> bool {
        self.core.contains_key(key)
    }

    pub fn get_or_load_source(
        &mut self,
        ctx: &CudaContext,
        stem: &str,
        ptx_src: &str,
        sync_stream: Option<&CudaStream>,
    ) -> Result<&CudaModule, String> {
        let key = PtxGenCacheKey::from_source(stem, ptx_src);
        if self.core.contains_key(&key) {
            self.hits = self.hits.saturating_add(1);
            return self
                .core
                .get(&key)
                .ok_or_else(|| format!("ptxgen cache lookup missing '{stem}'"));
        }
        self.misses = self.misses.saturating_add(1);
        let module = audit_and_load_ptx_source(ctx, stem, ptx_src)?;
        let inserted = self.core.insert_with_sync_ref(key, module, || {
            if let Some(s) = sync_stream {
                s.synchronize()?;
            }
            Ok::<(), String>(())
        })?;
        inserted.ok_or_else(|| {
            format!(
                "ptxgen module cache capacity=0 cannot store module '{stem}'"
            )
        })
    }

    pub fn get_or_load_module(
        &mut self,
        ctx: &CudaContext,
        module: &PtxModule,
        sync_stream: Option<&CudaStream>,
    ) -> Result<&CudaModule, String> {
        let ptx_src = emit_module_ptx(module)
            .map_err(|e| format!("ti_ptxgen emit '{}' failed: {e:?}", module.name))?;
        self.get_or_load_source(ctx, &module.name, &ptx_src, sync_stream)
    }

    pub fn clear_synced(&mut self, stream: &CudaStream) -> Result<usize, String> {
        self.core.clear_with_sync(|| stream.synchronize())
    }

    pub fn clear(&mut self) {
        self.core.clear();
    }
}
