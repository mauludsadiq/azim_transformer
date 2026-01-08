use axum::{
    routing::{get, post},
    Router,
};
use std::{future::IntoFuture, net::SocketAddr, sync::Arc};
use tokio::net::TcpListener;

mod chat;
mod types;
#[tokio::main]
async fn main() {
    let state = Arc::new(chat::AppState::new());

    let app = Router::new()
        .route("/chat", post(chat::chat))
        .route("/health", get(health))
        .with_state(state);

    let addr: SocketAddr = "127.0.0.1:9409".parse().unwrap();
    let listener = TcpListener::bind(addr).await.unwrap();

    axum::serve(listener, app).into_future().await.unwrap();
}

async fn health() -> &'static str {
    "ok"
}
