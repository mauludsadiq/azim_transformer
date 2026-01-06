use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;

#[derive(Clone, Serialize, Deserialize)]
pub struct Vocab {
    pub id_to_tok: Vec<String>,
    #[serde(default)]
    pub tok_to_id: HashMap<String, usize>,
    pub unk: usize,
    pub stop: usize,
}

impl Vocab {
    pub fn from_json_file(path: &str) -> Result<Self> {
        let b = fs::read(path)?;
        let mut v: Vocab = serde_json::from_slice(&b)?;
        let mut m = HashMap::new();
        for (i, t) in v.id_to_tok.iter().enumerate() {
            m.insert(t.clone(), i);
        }
        v.tok_to_id = m;
        Ok(v)
    }

    pub fn encode_whitespace(&self, s: &str) -> Vec<usize> {
        s.split_whitespace()
            .map(|t| *self.tok_to_id.get(t).unwrap_or(&self.unk))
            .collect()
    }

    pub fn decode_whitespace(&self, ids: &[usize]) -> String {
        let toks: Vec<&str> = ids.iter().map(|&i| self.id_to_tok[i].as_str()).collect();
        toks.join(" ")
    }
}
