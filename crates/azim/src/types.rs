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

#[derive(Clone, Deserialize)]
pub struct ChatReq {
    pub session_id: String,
    pub message: String,
}

#[derive(Clone, Serialize)]
pub struct SourceView {
    pub title: String,
    pub url: String,
}

#[derive(Clone, Debug)]
pub struct EmptyVec<T>(std::marker::PhantomData<T>);

impl<T> EmptyVec<T> {
    pub fn new() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<T> Default for EmptyVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Serialize for EmptyVec<T> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeSeq;
        let seq = serializer.serialize_seq(Some(0))?;
        seq.end()
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
pub struct NonEmptyVec<T>(Vec<T>);

impl<T> NonEmptyVec<T> {
    pub fn new(head: T, mut tail: Vec<T>) -> Self {
        let mut v = Vec::with_capacity(1 + tail.len());
        v.push(head);
        v.append(&mut tail);
        Self(v)
    }

    pub fn from_vec(v: Vec<T>) -> Option<Self> {
        if v.is_empty() {
            None
        } else {
            Some(Self(v))
        }
    }

    pub fn into_vec(self) -> Vec<T> {
        self.0
    }

    pub fn as_slice(&self) -> &[T] {
        &self.0
    }
}

#[derive(Clone, Serialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum ChatResp {
    Conversational {
        session_id: String,
        reply: String,
        sources: EmptyVec<SourceView>,
        confidence: Option<f64>,
    },
    Refusal {
        session_id: String,
        reply: String,
        sources: EmptyVec<SourceView>,
        confidence: Option<f64>,
    },
    Factual {
        session_id: String,
        reply: String,
        sources: NonEmptyVec<SourceView>,
        confidence: Option<f64>,
    },
}
