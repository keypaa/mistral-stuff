//! okringd: crash-proof org.freedesktop.secrets daemon.

mod dbus;
mod errors;
mod state;
mod types;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use clap::Parser;

use okring_core::db::VaultStore;

use crate::dbus::collection::{CollectionIface, CollectionKey};
use crate::dbus::item::ItemIface;
use crate::dbus::service::ServiceIface;
use crate::state::{alias_path, collection_path, item_path, AppState};

#[derive(Parser, Debug)]
#[command(name = "okringd", about = "Crash-proof org.freedesktop.secrets daemon")]
struct Args {
    #[arg(long, help = "Path to vault database (default ~/.local/share/okring/vault.db)")]
    vault: Option<PathBuf>,
}

fn default_vault_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".local/share/okring/vault.db")
}

async fn register_initial_objects(state: &Arc<AppState>) -> anyhow::Result<()> {
    let server = state.object_server();
    server
        .at(state::SERVICE_PATH.to_string(), ServiceIface { state: state.clone() })
        .await?;

    let (collections, aliases, items) = {
        let vault = state.vault_lock();
        (
            vault.list_collections()?,
            vault.list_aliases()?,
            vault.list_all_items()?,
        )
    };

    for c in &collections {
        server
            .at(
                collection_path(&c.slug),
                CollectionIface {
                    state: state.clone(),
                    key: CollectionKey::Slug(c.slug.clone()),
                },
            )
            .await?;
    }
    for (name, _cid) in &aliases {
        server
            .at(
                alias_path(name),
                CollectionIface {
                    state: state.clone(),
                    key: CollectionKey::Alias(name.clone()),
                },
            )
            .await?;
    }
    let slug_by_id: HashMap<u64, String> = collections.iter().map(|c| (c.id, c.slug.clone())).collect();
    for item in &items {
        if let Some(slug) = slug_by_id.get(&item.collection_id) {
            server
                .at(item_path(slug, item.id), ItemIface { state: state.clone(), item_id: item.id })
                .await?;
        }
    }
    Ok(())
}

async fn run_session_reaper(state: Arc<AppState>) -> anyhow::Result<()> {
    let dbus_proxy = zbus::fdo::DBusProxy::new(&state.conn).await?;
    let mut stream = dbus_proxy.receive_name_owner_changed().await?;
    use futures_lite::StreamExt;
    while let Some(signal) = stream.next().await {
        let args = match signal.args() {
            Ok(a) => a,
            Err(_) => continue,
        };
        let new_owner = args.new_owner().as_ref().map(|n| n.as_str()).unwrap_or("");
        if new_owner.is_empty() {
            let gone = args.name().to_string();
            if gone.starts_with(':') {
                dbus::session::close_sessions_of_owner(&state, &gone).await;
            }
        }
    }
    Ok(())
}

async fn wait_for_shutdown_signal() {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = signal(SignalKind::terminate()).expect("install SIGTERM handler");
    let mut int = signal(SignalKind::interrupt()).expect("install SIGINT handler");
    tokio::select! {
        _ = term.recv() => {},
        _ = int.recv() => {},
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let vault_path = args.vault.unwrap_or_else(default_vault_path);

    let vault = VaultStore::open(Some(&vault_path))?;
    vault.wipe_ephemeral()?;
    vault.ensure_first_boot_defaults()?;

    let conn = zbus::connection::Builder::session()?
        .name("org.freedesktop.secrets")?
        .build()
        .await?;

    let state = Arc::new(AppState {
        conn,
        vault: Mutex::new(vault),
        sessions: Mutex::new(HashMap::new()),
        locked: Mutex::new(std::collections::HashSet::new()),
        session_counter: AtomicU64::new(0),
        object_server_lock: std::sync::OnceLock::new(),
        runtime: tokio::runtime::Handle::current(),
    });

    register_initial_objects(&state).await?;
    tracing::info!(vault = %vault_path.display(), "okringd started");

    let reaper_state = state.clone();
    let reaper = tokio::spawn(async move {
        if let Err(e) = run_session_reaper(reaper_state).await {
            tracing::error!("session reaper stopped: {e}");
        }
    });

    wait_for_shutdown_signal().await;
    tracing::info!("shutdown signal received");
    reaper.abort();
    Ok(())
}
