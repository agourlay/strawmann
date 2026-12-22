//! Saved JSON: histories read back, and what a failure leaves behind.
use anyhow::{Context, Result};
use std::fs;
use std::path::Path;

pub(super) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

pub(super) fn write_manifest(dir: &Path, mut manifest: serde_json::Value) -> Result<()> {
    for (field, key) in [
        ("commit", "GITHUB_SHA"),
        ("qdrant_revision", "MODEL_QDRANT_REVISION"),
    ] {
        manifest[field] = std::env::var(key).ok().into();
    }
    if let Ok(json) = std::env::var("MODEL_EXECUTABLES")
        && let Ok(hashes) = serde_json::from_str(&json)
    {
        manifest["executable_sha256"] = hashes;
    }
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}
