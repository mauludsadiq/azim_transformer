use axum::{routing::post, Json, Router};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;

use runlock::{canonical_json, cid64_from_parts};

pub const MU: &str = "e8a3e7ff3a5d14ac";

#[derive(Deserialize)]
pub struct FardProvenance {
    pub digest: String,
    pub page: Option<i32>,
}

#[derive(Deserialize)]
pub struct FardCheck {
    pub id: String,
    pub ok: bool,
    pub note: Option<String>,
}

#[derive(Deserialize)]
pub struct FardDraft {
    pub jurisdiction: String,
    pub subject: String,
    pub canonical: serde_json::Value,
    pub proposal: bool,
    pub policy_checks: Vec<FardCheck>,
    pub confidence: f32,
    pub sources: Vec<String>,
}

#[derive(Deserialize)]
pub struct FardDigestReq {
    pub draft: FardDraft,
    pub provenance: Vec<FardProvenance>,
}

#[derive(Serialize)]
pub struct FardDigestResp {
    pub digest: String,
    pub mu: String,
}

#[tokio::main]
async fn main() {
    let app = Router::new()
        .route("/collapse", post(collapse))
        .route("/verify", post(verify));

    let addr: SocketAddr = "127.0.0.1:9417".parse().unwrap();
    println!("fardbits listening on http://{}", addr);
    axum::serve(tokio::net::TcpListener::bind(addr).await.unwrap(), app)
        .await
        .unwrap();
}

async fn collapse(Json(req): Json<FardDigestReq>) -> Json<FardDigestResp> {
    Json(FardDigestResp {
        digest: compute_digest(&req).unwrap(),
        mu: MU.to_string(),
    })
}

async fn verify(Json(req): Json<FardDigestReq>) -> Json<FardDigestResp> {
    Json(FardDigestResp {
        digest: compute_digest(&req).unwrap(),
        mu: MU.to_string(),
    })
}

fn compute_digest(req: &FardDigestReq) -> anyhow::Result<String> {
    // Digest = trunc64(SHA256(
    //   {"mu":MU},
    //   {"jurisdiction":..., "subject":...},
    //   canonical,
    //   [policy_ids],
    //   [prov_digests]
    // ))
    //
    // Canonicalization is deterministic via runlock::canonical_json.
    let mu_part = canonical_json(&serde_json::json!({"mu": MU}))?;
    let hdr_part = canonical_json(&serde_json::json!({
        "jurisdiction": req.draft.jurisdiction,
        "subject": req.draft.subject
    }))?;

    let canon_part = canonical_json(&req.draft.canonical)?;

    let mut policy_ids: Vec<String> = req
        .draft
        .policy_checks
        .iter()
        .map(|c| c.id.clone())
        .collect();
    policy_ids.sort();
    let policy_part = canonical_json(&policy_ids)?;

    let mut prov_digests: Vec<String> = req.provenance.iter().map(|p| p.digest.clone()).collect();
    prov_digests.sort();
    let prov_part = canonical_json(&prov_digests)?;

    Ok(cid64_from_parts(&[
        mu_part,
        hdr_part,
        canon_part,
        policy_part,
        prov_part,
    ]))
}
