use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

use crate::types::{CanonicalDraft, PolicyCheck, Provenance};

pub const FARDBITS_MU: &str = "e8a3e7ff3a5d14ac";
pub const FARDBITS_URL: &str = "http://127.0.0.1:9417/collapse";

#[derive(Serialize)]
struct FardProvenance<'a> {
    digest: &'a str,
    page: Option<i32>,
}

#[derive(Serialize)]
struct FardCheck<'a> {
    id: &'a str,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'a str>,
}

#[derive(Serialize)]
struct FardDraft<'a> {
    jurisdiction: &'a str,
    subject: &'a str,
    canonical: &'a serde_json::Value,
    proposal: bool,
    policy_checks: Vec<FardCheck<'a>>,
    confidence: f32,
    sources: &'a Vec<String>,
}

#[derive(Serialize)]
struct FardDigestReq<'a> {
    draft: FardDraft<'a>,
    provenance: Vec<FardProvenance<'a>>,
}

#[derive(Deserialize)]
struct FardDigestResp {
    digest: String,
    mu: String,
}

fn mk_checks<'a>(checks: &'a [PolicyCheck]) -> Vec<FardCheck<'a>> {
    checks
        .iter()
        .map(|c| FardCheck {
            id: &c.id,
            ok: c.ok,
            note: c.note.as_deref(),
        })
        .collect()
}

pub async fn fardbits_digest(draft: &CanonicalDraft, prov: &[Provenance]) -> Result<String> {
    let client = reqwest::Client::new();
    let req = FardDigestReq {
        draft: FardDraft {
            jurisdiction: &draft.jurisdiction,
            subject: &draft.subject,
            canonical: &draft.canonical,
            proposal: draft.proposal,
            policy_checks: mk_checks(&draft.policy_checks),
            confidence: draft.confidence,
            sources: &draft.sources,
        },
        provenance: prov
            .iter()
            .map(|p| FardProvenance {
                digest: p.digest.as_str(),
                page: p.page,
            })
            .collect(),
    };

    let resp = client
        .post(FARDBITS_URL)
        .json(&req)
        .send()
        .await?
        .error_for_status()?;
    let d: FardDigestResp = resp.json().await?;

    if d.mu != FARDBITS_MU {
        return Err(anyhow!(
            "mu mismatch: got {} expected {}",
            d.mu,
            FARDBITS_MU
        ));
    }
    Ok(d.digest)
}

pub fn sign_advice(key_id: &str, digest: &str) -> String {
    format!("ed25519:{}:{}", key_id, digest)
}
