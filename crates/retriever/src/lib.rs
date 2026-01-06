use anyhow::{anyhow, Result};
use reqwest::Client;
use serde::Deserialize;

#[derive(Clone, Debug)]
pub struct Source {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

pub struct Retriever {
    client: Client,
}

impl Retriever {
    pub fn new() -> Self {
        let client = Client::builder()
            .user_agent("AzimRetriever/0.1 (+trusted-domains)")
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .expect("reqwest client build");
        Self { client }
    }

    pub async fn retrieve(&self, query: &str) -> Result<Vec<Source>> {
        let q = query.trim();
        if q.is_empty() {
            return Err(anyhow!("empty query"));
        }

        let mut sources = Vec::new();

        for cand in candidates_from_query(q) {
            if let Ok(src) = self.fetch_wiki_summary(&cand).await {
                sources.push(src);
                break;
            }
            if let Ok(title) = self.wiki_opensearch_title(&cand).await {
                if let Ok(src) = self.fetch_wiki_summary(&title).await {
                    sources.push(src);
                    break;
                }
            }
        }

        if sources.is_empty() {
            return Err(anyhow!("no trusted sources found"));
        }

        Ok(sources)
    }

    async fn fetch_wiki_summary(&self, title: &str) -> Result<Source> {
        let t = title.trim();
        if t.is_empty() {
            return Err(anyhow!("empty title"));
        }

        let url = format!(
            "https://en.wikipedia.org/api/rest_v1/page/summary/{}",
            urlencoding::encode(t)
        );

        let resp = self.client.get(url).send().await?;
        if !resp.status().is_success() {
            return Err(anyhow!("wikipedia summary http {}", resp.status()));
        }

        let body = resp.text().await?;
        let parsed: WikiSummary = serde_json::from_str(&body)?;

        let page_url = parsed
            .content_urls
            .and_then(|c| c.desktop)
            .map(|d| d.page)
            .unwrap_or_else(|| {
                format!("https://en.wikipedia.org/wiki/{}", wiki_slug(&parsed.title))
            });

        let snippet = parsed.extract.unwrap_or_else(|| "".to_string());

        Ok(Source {
            title: format!("Wikipedia: {}", parsed.title),
            url: page_url,
            snippet,
        })
    }

    async fn wiki_opensearch_title(&self, q: &str) -> Result<String> {
        let url = format!(
            "https://en.wikipedia.org/w/api.php?action=opensearch&search={}&limit=1&namespace=0&format=json",
            urlencoding::encode(q)
        );

        let resp = self.client.get(url).send().await?;
        if !resp.status().is_success() {
            return Err(anyhow!("wikipedia opensearch http {}", resp.status()));
        }

        let body = resp.text().await?;
        let v: serde_json::Value = serde_json::from_str(&body)?;
        let title = v
            .get(1)
            .and_then(|x| x.get(0))
            .and_then(|x| x.as_str())
            .ok_or_else(|| anyhow!("opensearch produced no title"))?;

        Ok(title.to_string())
    }
}

#[derive(Deserialize)]
struct WikiSummary {
    title: String,
    extract: Option<String>,
    content_urls: Option<ContentUrls>,
}

#[derive(Deserialize)]
struct ContentUrls {
    desktop: Option<DesktopUrl>,
}

#[derive(Deserialize)]
struct DesktopUrl {
    page: String,
}

fn wiki_slug(s: &str) -> String {
    s.trim().replace(' ', "_")
}

fn candidates_from_query(q: &str) -> Vec<String> {
    let t = q.trim().trim_end_matches('?').trim();
    let l = t.to_lowercase();

    let prefixes = [
        "what is ",
        "what are ",
        "who is ",
        "define ",
        "explain ",
        "how does ",
        "how do ",
        "why is ",
        "why are ",
        "when did ",
        "where is ",
    ];

    for p in prefixes {
        if l.starts_with(p) {
            let rest = t[p.len()..].trim();
            if !rest.is_empty() {
                return vec![rest.to_string(), t.to_string()];
            }
        }
    }

    vec![t.to_string()]
}
