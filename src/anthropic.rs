use anyhow::{Context, Result, bail, ensure};
use blocks::history;
use serde_json::{Value, json};

mod blocks;
#[cfg(test)]
mod tests;

fn only(v: &Value, allowed: &str) -> Result<()> {
    for key in v.as_object().context("expected object")?.keys() {
        ensure!(
            allowed.split_ascii_whitespace().any(|k| k == key),
            "unsupported field: {key}"
        );
    }
    Ok(())
}

fn required<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("missing or invalid {key}"))
}
