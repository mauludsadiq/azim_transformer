use retriever::Retriever;

#[tokio::main]
async fn main() {
    let r = Retriever::new();
    let q = "What is snow?";
    match r.retrieve(q).await {
        Ok(srcs) => {
            eprintln!("OK sources={}", srcs.len());
            for s in srcs {
                eprintln!("title={}", s.title);
                eprintln!("url={}", s.url);
                eprintln!(
                    "snippet_first_line={}",
                    s.snippet.lines().next().unwrap_or("")
                );
            }
        }
        Err(e) => {
            eprintln!("ERR {e}");
        }
    }
}
