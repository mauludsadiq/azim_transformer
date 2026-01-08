use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Support {
    pub pdf_digest: String,
    pub excerpt: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Source {
    Pdf {
        digest: String,
        title: String,
        page: u32,
    },
    Url {
        url: String,
        title: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CanonicalDraft {
    pub jurisdiction: String,
    pub claims: Vec<String>,
    pub policy_checks: Vec<String>,
    pub recommended_actions: Vec<String>,
    pub confidence: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CanonicalizeReq {
    pub jurisdiction: String,
    pub evidence: Vec<Support>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CanonicalizeResp {
    pub proposal_id: String,
    pub canonical_draft: CanonicalDraft,
    pub policy_checks: Vec<String>,
    pub confidence: f64,
    pub proposal_digest: String,
    pub mu: String,
    pub advice_sig: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatReq {
    pub session_id: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct SourceView {
    pub title: String,
    pub url: String,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Factual,
    Conversational,
}

#[derive(Clone, Debug)]
pub struct EmptyVec<T>(Vec<T>);

impl<T> EmptyVec<T> {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn as_slice(&self) -> &[T] {
        &self.0
    }
}

#[derive(Clone, Debug)]
pub struct NonEmptyVec<T> {
    pub head: T,
    pub tail: Vec<T>,
}

impl<T> NonEmptyVec<T> {
    pub fn new(head: T, tail: Vec<T>) -> Self {
        Self { head, tail }
    }

    pub fn from_vec(mut v: Vec<T>) -> Option<Self> {
        if v.is_empty() {
            return None;
        }
        let head = v.remove(0);
        Some(Self { head, tail: v })
    }

    pub fn to_vec_cloned(&self) -> Vec<T>
    where
        T: Clone,
    {
        let mut out = Vec::with_capacity(1 + self.tail.len());
        out.push(self.head.clone());
        out.extend(self.tail.iter().cloned());
        out
    }
}

#[derive(Clone, Debug)]
pub enum ChatResp {
    Factual {
        session_id: String,
        reply: String,
        sources: NonEmptyVec<SourceView>,
        confidence: Option<f64>,
    },
    Refusal {
        session_id: String,
        reply: String,
        sources: EmptyVec<SourceView>,
        confidence: Option<f64>,
    },
    Conversational {
        session_id: String,
        reply: String,
        sources: EmptyVec<SourceView>,
        confidence: Option<f64>,
    },
}

impl Serialize for ChatResp {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut st = serializer.serialize_struct("ChatResp", 5)?;

        match self {
            ChatResp::Factual {
                session_id,
                reply,
                sources,
                confidence,
            } => {
                st.serialize_field("session_id", session_id)?;
                st.serialize_field("reply", reply)?;
                st.serialize_field("mode", &Mode::Factual)?;
                let v = sources.to_vec_cloned();
                st.serialize_field("sources", &v)?;
                st.serialize_field("confidence", confidence)?;
            }
            ChatResp::Refusal {
                session_id,
                reply,
                sources,
                confidence,
            } => {
                st.serialize_field("session_id", session_id)?;
                st.serialize_field("reply", reply)?;
                st.serialize_field("mode", &Mode::Factual)?;
                st.serialize_field("sources", sources.as_slice())?;
                st.serialize_field("confidence", confidence)?;
            }
            ChatResp::Conversational {
                session_id,
                reply,
                sources,
                confidence,
            } => {
                st.serialize_field("session_id", session_id)?;
                st.serialize_field("reply", reply)?;
                st.serialize_field("mode", &Mode::Conversational)?;
                st.serialize_field("sources", sources.as_slice())?;
                st.serialize_field("confidence", confidence)?;
            }
        }

        st.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn v(resp: &ChatResp) -> Value {
        serde_json::to_value(resp).expect("serialize ChatResp")
    }

    #[test]
    fn conversational_has_empty_sources_and_conversational_mode() {
        let r = ChatResp::Conversational {
            session_id: "s".to_string(),
            reply: "hi".to_string(),
            sources: EmptyVec::new(),
            confidence: None,
        };
        let j = v(&r);
        assert_eq!(j["mode"], "conversational");
        assert!(j["sources"].is_array());
        assert_eq!(j["sources"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn refusal_has_empty_sources_and_factual_mode() {
        let r = ChatResp::Refusal {
            session_id: "s".to_string(),
            reply: "no".to_string(),
            sources: EmptyVec::new(),
            confidence: None,
        };
        let j = v(&r);
        assert_eq!(j["mode"], "factual");
        assert!(j["sources"].is_array());
        assert_eq!(j["sources"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn factual_has_nonempty_sources_and_factual_mode() {
        let s0 = SourceView {
            title: "t".to_string(),
            url: "u".to_string(),
        };
        let r = ChatResp::Factual {
            session_id: "s".to_string(),
            reply: "fact".to_string(),
            sources: NonEmptyVec::new(s0, vec![]),
            confidence: None,
        };
        let j = v(&r);
        assert_eq!(j["mode"], "factual");
        assert!(j["sources"].is_array());
        assert!(j["sources"].as_array().unwrap().len() >= 1);
    }
}
