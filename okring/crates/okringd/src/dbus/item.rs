//! org.freedesktop.Secret.Item interface.

use std::collections::HashMap;
use std::sync::Arc;

use zbus::zvariant::{ObjectPath, OwnedObjectPath};

use crate::dbus::collection::{CollectionIface, CollectionIfaceSignals};
use crate::errors::DbusError;
use crate::state::{prompt_none, AppState};
use crate::types::Secret;

pub struct ItemIface {
    pub state: Arc<AppState>,
    pub item_id: u64,
}

impl ItemIface {
    fn item(&self) -> Result<okring_core::model::ItemMeta, DbusError> {
        let vault = self.state.vault_lock();
        vault
            .item_by_id(self.item_id)?
            .ok_or(DbusError::NoSuchObject)
    }

    fn collection_slug(&self, collection_id: u64) -> Result<String, DbusError> {
        let vault = self.state.vault_lock();
        Ok(vault
            .collection_by_id(collection_id)?
            .map(|c| c.slug)
            .ok_or(DbusError::NoSuchObject)?)
    }

    fn item_path(&self) -> Result<String, DbusError> {
        let meta = self.item()?;
        let slug = self.collection_slug(meta.collection_id)?;
        Ok(crate::state::item_path(&slug, self.item_id))
    }

    fn collection_path(&self) -> Result<String, DbusError> {
        let meta = self.item()?;
        let slug = self.collection_slug(meta.collection_id)?;
        Ok(crate::state::collection_path(&slug))
    }

    fn paths_of(&self, meta: &okring_core::model::ItemMeta) -> Result<(String, String), DbusError> {
        let slug = self.collection_slug(meta.collection_id)?;
        Ok((
            crate::state::item_path(&slug, meta.id),
            crate::state::collection_path(&slug),
        ))
    }

    fn ensure_unlocked(&self, collection_id: u64) -> Result<(), DbusError> {
        if self.state.locked_lock().contains(&collection_id) {
            return Err(DbusError::IsLocked);
        }
        Ok(())
    }

    async fn emit_item_signal_at(&self, cpath: &str, ipath: String, kind: ItemSignal) -> Result<(), DbusError> {
        let iface_ref = self
            .state
            .object_server()
            .interface::<_, CollectionIface>(cpath)
            .await
            .map_err(DbusError::ZBus)?;
        let p = ObjectPath::try_from(ipath).map_err(|e| DbusError::Failed(e.to_string()))?;
        match kind {
            ItemSignal::Changed => iface_ref.item_changed(p).await,
            ItemSignal::Deleted => iface_ref.item_deleted(p).await,
        }
        .map_err(DbusError::ZBus)
    }

    fn check_session(&self, session: &OwnedObjectPath, sender: &str) -> Result<okring_core::crypto::SessionCrypto, DbusError> {
        let sessions = self.state.sessions_lock();
        match sessions.get(session.as_str()) {
            Some(s) if s.owner == sender => Ok(s.crypto.clone()),
            _ => Err(DbusError::NoSession),
        }
    }
}

enum ItemSignal {
    Changed,
    Deleted,
}

#[zbus::interface(name = "org.freedesktop.Secret.Item")]
impl ItemIface {
    #[allow(clippy::unused_async)]
    async fn locked_inner(&self) -> Result<bool, DbusError> {

        let meta = self.item()?;
        Ok(self.state.locked_lock().contains(&meta.collection_id))
    }

    #[zbus(property)]
    async fn locked(&self) -> zbus::fdo::Result<bool> {
        Self::locked_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn attributes_inner(&self) -> Result<HashMap<String, String>, DbusError> {

        let meta = self.item()?;
        let vault = self.state.vault_lock();
        Ok(vault.get_attributes(meta.id)?)
    }

    #[zbus(property)]
    async fn attributes(&self) -> zbus::fdo::Result<HashMap<String, String>> {
        Self::attributes_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn set_attributes_inner(&mut self, attributes: HashMap<String, String>) -> Result<(), DbusError> {

        let meta = self.item()?;
        self.ensure_unlocked(meta.collection_id)?;
        {
            let vault = self.state.vault_lock();
            vault.set_item_attributes(meta.id, &attributes)?;
        }
        {
            let (_, cpath) = self.paths_of(&meta)?;
            self.emit_item_signal_at(&cpath, self.item_path()?, ItemSignal::Changed).await?;
        }
        Ok(())
    }

    #[zbus(property)]
    async fn set_attributes(&mut self, attributes: HashMap<String, String>) -> zbus::fdo::Result<()> {
        Self::set_attributes_inner(self, attributes).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn label_inner(&self) -> Result<String, DbusError> {

        Ok(self.item()?.label)
    }

    #[zbus(property)]
    async fn label(&self) -> zbus::fdo::Result<String> {
        Self::label_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn set_label_inner(&mut self, label: String) -> Result<(), DbusError> {

        let meta = self.item()?;
        self.ensure_unlocked(meta.collection_id)?;
        {
            let vault = self.state.vault_lock();
            vault.set_item_label(meta.id, &label)?;
        }
        {
            let (_, cpath) = self.paths_of(&meta)?;
            self.emit_item_signal_at(&cpath, self.item_path()?, ItemSignal::Changed).await?;
        }
        Ok(())
    }

    #[zbus(property)]
    async fn set_label(&mut self, label: String) -> zbus::fdo::Result<()> {
        Self::set_label_inner(self, label).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn item_type_inner(&self) -> Result<String, DbusError> {

        Ok(self.item()?.item_type)
    }

    #[zbus(property)]
    async fn item_type(&self) -> zbus::fdo::Result<String> {
        Self::item_type_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn set_item_type_inner(&mut self, item_type: String) -> Result<(), DbusError> {

        let meta = self.item()?;
        self.ensure_unlocked(meta.collection_id)?;
        {
            let vault = self.state.vault_lock();
            vault.set_item_type(meta.id, &item_type)?;
        }
        {
            let (_, cpath) = self.paths_of(&meta)?;
            self.emit_item_signal_at(&cpath, self.item_path()?, ItemSignal::Changed).await?;
        }
        Ok(())
    }

    #[zbus(property)]
    async fn set_item_type(&mut self, item_type: String) -> zbus::fdo::Result<()> {
        Self::set_item_type_inner(self, item_type).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn created_inner(&self) -> Result<u64, DbusError> {

        Ok(self.item()?.created_at)
    }

    #[zbus(property)]
    async fn created(&self) -> zbus::fdo::Result<u64> {
        Self::created_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn modified_inner(&self) -> Result<u64, DbusError> {

        Ok(self.item()?.modified_at)
    }

    #[zbus(property)]
    async fn modified(&self) -> zbus::fdo::Result<u64> {
        Self::modified_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    async fn delete(&self) -> Result<OwnedObjectPath, DbusError> {
        let meta = self.item()?;
        self.ensure_unlocked(meta.collection_id)?;
        let (ipath, cpath) = self.paths_of(&meta)?;
        {
            let vault = self.state.vault_lock();
            vault.delete_item(meta.id)?;
        }
        let state = self.state.clone();
        let ipath_deferred = ipath.clone();
        let runtime = state.runtime.clone();
        runtime.spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            let _ = state.object_server().remove::<ItemIface, _>(ipath_deferred.as_str()).await;
        });
        self.emit_item_signal_at(&cpath, ipath, ItemSignal::Deleted).await?;
        Ok(prompt_none())
    }

    async fn get_secret(
        &self,
        session: OwnedObjectPath,
        #[zbus(header)] header: zbus::message::Header<'_>,
    ) -> Result<(Secret,), DbusError> {
        let sender = AppState::sender_or_error(&header)
            .ok_or_else(|| DbusError::Failed("missing D-Bus sender".into()))?;
        let meta = self.item()?;
        self.ensure_unlocked(meta.collection_id)?;
        let crypto = self.check_session(&session, &sender)?;
        let plain = {
            let vault = self.state.vault_lock();
            vault.get_secret(meta.id)?
        };
        let (parameters, value) = crypto.encrypt(&plain);
        let secret = Secret {
            session: session.clone(),
            parameters,
            value,
            content_type: meta.content_type,
        };
        Ok((secret,))
    }

    async fn set_secret(
        &self,
        secret: Secret,
        #[zbus(header)] header: zbus::message::Header<'_>,
    ) -> Result<(), DbusError> {
        let sender = AppState::sender_or_error(&header)
            .ok_or_else(|| DbusError::Failed("missing D-Bus sender".into()))?;
        let meta = self.item()?;
        self.ensure_unlocked(meta.collection_id)?;
        let crypto = self.check_session(&secret.session, &sender)?;
        let plain = crypto
            .decrypt(&secret.parameters, &secret.value)
            .map_err(|e| DbusError::InvalidArgs(format!("cannot decrypt secret: {e}")))?;
        {
            let vault = self.state.vault_lock();
            vault.set_item_secret(meta.id, &secret.content_type, &plain)?;
        }
        {
            let (_, cpath) = self.paths_of(&meta)?;
            self.emit_item_signal_at(&cpath, self.item_path()?, ItemSignal::Changed).await?;
        }
        Ok(())
    }
}
