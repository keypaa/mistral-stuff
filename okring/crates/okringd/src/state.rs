//! Shared daemon state: vault, sessions, lock state, and object-path helpers.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use okring_core::crypto::SessionCrypto;
use okring_core::db::VaultStore;
use zbus::object_server::ObjectServer;
use zbus::Connection;

pub const SERVICE_PATH: &str = "/org/freedesktop/secrets";
const PREFIX: &str = "/org/freedesktop/secrets";

pub fn collection_path(slug: &str) -> String {
    format!("{PREFIX}/collection/{slug}")
}

pub fn alias_path(name: &str) -> String {
    format!("{PREFIX}/aliases/{name}")
}

pub fn item_path(slug: &str, item_id: u64) -> String {
    format!("{PREFIX}/collection/{slug}/{item_id}")
}

pub fn session_path(id: u64) -> String {
    format!("{PREFIX}/session/s{id}")
}

pub fn prompt_none() -> zbus::zvariant::OwnedObjectPath {
    zbus::zvariant::OwnedObjectPath::try_from("/").expect("static valid object path")
}

pub fn own_path(path: &str) -> zbus::fdo::Result<zbus::zvariant::OwnedObjectPath> {
    zbus::zvariant::OwnedObjectPath::try_from(path.to_string())
        .map_err(|e| zbus::fdo::Error::Failed(format!("invalid object path {path:?}: {e}")))
}

pub fn valid_path_element(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Debug, Clone)]
pub struct LiveSession {
    pub owner: String,
    pub crypto: SessionCrypto,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedObject {
    Collection(u64),
    Item(u64),
}

pub struct AppState {
    pub conn: Connection,
    pub vault: Mutex<VaultStore>,
    pub sessions: Mutex<HashMap<String, LiveSession>>,
    pub locked: Mutex<HashSet<u64>>,
    pub session_counter: AtomicU64,
    pub object_server_lock: OnceLock<()>,
    pub runtime: tokio::runtime::Handle,
}

impl AppState {
    pub fn vault_lock(&self) -> MutexGuard<'_, VaultStore> {
        match self.vault.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }

    pub fn sessions_lock(&self) -> MutexGuard<'_, HashMap<String, LiveSession>> {
        match self.sessions.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }

    pub fn locked_lock(&self) -> MutexGuard<'_, HashSet<u64>> {
        match self.locked.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }

    pub fn next_session_id(&self) -> u64 {
        self.session_counter.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn object_server(&self) -> &ObjectServer {
        self.conn.object_server()
    }

    pub fn resolve_path(&self, path: &str) -> Option<ResolvedObject> {
        let rest = path.strip_prefix(PREFIX)?;
        let rest = rest.strip_prefix('/')?;
        if let Some(sub) = rest.strip_prefix("collection/") {
            let (slug, item) = match sub.split_once('/') {
                Some((slug, id)) => (slug, Some(id)),
                None => (sub, None),
            };
            if !valid_path_element(slug) {
                return None;
            }
            let vault = self.vault_lock();
            let cid = vault.collection_id_by_slug(slug).ok().flatten()?;
            match item {
                Some(id) => {
                    let item_id: u64 = id.parse().ok()?;
                    let item = vault.item_by_id(item_id).ok().flatten()?;
                    if item.collection_id != cid {
                        return None;
                    }
                    Some(ResolvedObject::Item(item_id))
                }
                None => Some(ResolvedObject::Collection(cid)),
            }
        } else if let Some(name) = rest.strip_prefix("aliases/") {
            if !valid_path_element(name) {
                return None;
            }
            let vault = self.vault_lock();
            let cid = vault.get_alias(name).ok().flatten()?;
            Some(ResolvedObject::Collection(cid))
        } else {
            None
        }
    }

    pub fn sender_or_error(header: &zbus::message::Header<'_>) -> Option<String> {
        header.sender().map(|s| s.as_str().to_string())
    }

}
