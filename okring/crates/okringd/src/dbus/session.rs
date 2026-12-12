//! org.freedesktop.Secret.Session interface and session management.

use std::sync::Arc;

use crate::errors::DbusError;
use crate::state::{session_path, AppState};

pub struct SessionIface {
    pub state: Arc<AppState>,
    pub path: String,
}

impl SessionIface {
    pub async fn close_and_unregister(&self) -> Result<(), DbusError> {
        self.state.sessions_lock().remove(&self.path);
        self.state
            .object_server()
            .remove::<SessionIface, _>(self.path.as_str())
            .await
            .map_err(DbusError::ZBus)?;
        Ok(())
    }
}

#[zbus::interface(name = "org.freedesktop.Secret.Session")]
impl SessionIface {
    async fn close(&self) -> Result<(), DbusError> {
        self.state.sessions_lock().remove(&self.path);
        let state = self.state.clone();
        let path = self.path.clone();
        let runtime = state.runtime.clone();
        runtime.spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            let _ = state.object_server().remove::<SessionIface, _>(path.as_str()).await;
        });
        Ok(())
    }
}

pub async fn create_session(
    state: &Arc<AppState>,
    owner: &str,
    crypto: okring_core::crypto::SessionCrypto,
) -> Result<zbus::zvariant::OwnedObjectPath, DbusError> {
    let id = state.next_session_id();
    let path = session_path(id);
    let iface = SessionIface { state: state.clone(), path: path.clone() };
    state
        .object_server()
        .at(path.clone(), iface)
        .await
        .map_err(DbusError::ZBus)?;
    state.sessions_lock().insert(
        path.clone(),
        crate::state::LiveSession { owner: owner.to_string(), crypto },
    );
    Ok(crate::state::own_path(&path)?)
}

pub async fn close_sessions_of_owner(state: &Arc<AppState>, owner: &str) {
    let paths: Vec<String> = {
        let sessions = state.sessions_lock();
        sessions
            .iter()
            .filter(|(_, s)| s.owner == owner)
            .map(|(p, _)| p.clone())
            .collect()
    };
    for path in paths {
        state.sessions_lock().remove(&path);
        let _ = state.object_server().remove::<SessionIface, _>(path.as_str()).await;
    }
}

