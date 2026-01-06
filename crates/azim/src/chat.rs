use axum::extract::{Json, State};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::Mutex;

use crate::types::{ChatReq, ChatResp, EmptyVec, NonEmptyVec, SourceView};
use retriever::Retriever;

#[derive(Default)]
struct Session {
    topic: Option<String>,
    turns: Vec<(String, String)>,
}

pub struct AppState {
    sessions: Mutex<HashMap<String, Session>>,
    pub retriever: Retriever,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            retriever: Retriever::new(),
        }
    }
}

pub async fn chat(State(st): State<Arc<AppState>>, Json(req): Json<ChatReq>) -> Json<ChatResp> {
    let sid = if req.session_id.trim().is_empty() {
        "local".to_string()
    } else {
        req.session_id.clone()
    };

    let msg = req.message.trim().to_string();

    let mut sessions = st.sessions.lock().await;
    let sess = sessions.entry(sid.clone()).or_insert_with(Session::default);

    if sess.turns.is_empty() && msg.is_empty() {
        let reply =
            "Say a topic (example: 'snow') or ask a factual question (example: 'What is snow?')."
                .to_string();
        sess.turns.push(("azim".to_string(), reply.clone()));
        return Json(ChatResp::Conversational {
            session_id: sid,
            reply,
            sources: EmptyVec::new(),
            confidence: None,
        });
    }

    if sess.turns.is_empty() && !msg.is_empty() && !looks_factual(&msg) {
        sess.topic = Some(msg.clone());
        sess.turns.push(("user".to_string(), msg));
        let reply = "OK. What do you want to know about that topic?".to_string();
        sess.turns.push(("azim".to_string(), reply.clone()));
        return Json(ChatResp::Conversational {
            session_id: sid,
            reply,
            sources: EmptyVec::new(),
            confidence: None,
        });
    }

    let effective = if msg.is_empty() {
        sess.topic.clone().unwrap_or_else(|| "anything".to_string())
    } else {
        msg.clone()
    };

    if looks_factual(&effective) {
        let got = st.retriever.retrieve(&effective).await;

        match got {
            Ok(srcs) if !srcs.is_empty() => {
                let views: Vec<SourceView> = srcs
                    .iter()
                    .map(|s| SourceView {
                        title: s.title.clone(),
                        url: s.url.clone(),
                    })
                    .collect();

                let mut reply = String::new();
                if let Some(s0) = srcs.get(0) {
                    let first = s0
                        .snippet
                        .lines()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if !first.is_empty() {
                        reply.push_str(&first);
                        reply.push_str("\n\n");
                    }
                }
                reply.push_str("Ask a specific follow-up and Azim will keep using these sources.");

                let head = views[0].clone();
                let tail = views.into_iter().skip(1).collect::<Vec<_>>();
                let sources = NonEmptyVec::new(head, tail);

                sess.turns.push(("user".to_string(), effective));
                sess.turns.push(("azim".to_string(), reply.clone()));

                return Json(ChatResp::Factual {
                    session_id: sid,
                    reply,
                    sources,
                    confidence: None,
                });
            }
            _ => {
                let reply = "I could not find a trusted source for that query. Rephrase as a topic (example: 'snow') or ask a narrower question."
                    .to_string();

                sess.turns.push(("user".to_string(), effective));
                sess.turns.push(("azim".to_string(), reply.clone()));

                return Json(ChatResp::Refusal {
                    session_id: sid,
                    reply,
                    sources: EmptyVec::new(),
                    confidence: None,
                });
            }
        }
    }

    let t = sess.topic.clone().unwrap_or_else(|| "that".to_string());
    let reply = format!("What do you want to know about {t}?");
    sess.turns.push(("user".to_string(), effective));
    sess.turns.push(("azim".to_string(), reply.clone()));

    Json(ChatResp::Conversational {
        session_id: sid,
        reply,
        sources: EmptyVec::new(),
        confidence: None,
    })
}

fn looks_factual(s: &str) -> bool {
    let t = s.trim().to_lowercase();
    if t.is_empty() {
        return false;
    }
    let starters = [
        "what is", "what are", "how does", "how do", "why", "when", "where", "define", "explain",
        "latest", "current", "today",
    ];
    starters.iter().any(|p| t.starts_with(p)) || t.ends_with('?')
}
