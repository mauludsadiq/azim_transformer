use anyhow::Result;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs;

pub fn canonical_json<T: Serialize>(x: &T) -> Result<Vec<u8>> {
    // Deterministic JSON:
    // - object keys sorted lexicographically
    // - arrays preserved in order
    // - no whitespace
    // This matches the "sort_keys + separators" intent from Python implementations.
    let v = serde_json::to_value(x)?;
    let s = canonicalize_value(&v);
    Ok(s.into_bytes())
}

fn canonicalize_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => serde_json::to_string(s).unwrap(),
        serde_json::Value::Array(a) => {
            let mut out = String::from("[");
            for (i, el) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonicalize_value(el));
            }
            out.push(']');
            out
        }
        serde_json::Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push(':');
                out.push_str(&canonicalize_value(&m[*k]));
            }
            out.push('}');
            out
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

pub fn sha256_file_hex(path: &str) -> Result<String> {
    let b = fs::read(path)?;
    Ok(sha256_hex(&b))
}

pub fn trunc64_hex_from_sha256(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let full = h.finalize();
    hex::encode(&full[..8])
}

pub fn cid64_from_parts(parts: &[Vec<u8>]) -> String {
    // CID = trunc64(SHA256(concat(parts)))
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    let full = h.finalize();
    hex::encode(&full[..8])
}
