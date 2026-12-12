//! org.freedesktop.Secret.Collection interface (canonical and alias paths).

use std::collections::HashMap;
use std::sync::Arc;

use zbus::object_server::SignalEmitter;
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue};

use okring_core::model::{Attributes, ITEM_TYPE_GENERIC};

use crate::dbus::item::ItemIface;
use crate::errors::DbusError;
use crate::state::{alias_path, collection_path, own_path, prompt_none, AppState};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectionKey {
    Slug(String),
    Alias(String),
}

#[allow(dead_code)]
impl CollectionKey {
    pub fn path(&self) -> String {
        match self {
            CollectionKey::Slug(s) => collection_path(s),
            CollectionKey::Alias(a) => alias_path(a),
        }
    }
}

pub struct CollectionIface {
    pub state: Arc<AppState>,
    pub key: CollectionKey,
}

impl CollectionIface {
    pub fn collection_id(&self) -> Result<Option<u64>, DbusError> {
        let vault = self.state.vault_lock();
        let id = match &self.key {
            CollectionKey::Slug(slug) => vault.collection_id_by_slug(slug)?,
            CollectionKey::Alias(name) => vault.get_alias(name)?,
        };
        Ok(id)
    }

    pub fn require_collection_id(&self) -> Result<u64, DbusError> {
        self.collection_id()?.ok_or(DbusError::NoSuchObject)
    }

    fn canonical_path(&self) -> Result<String, DbusError> {
        let id = self.require_collection_id()?;
        let vault = self.state.vault_lock();
        let meta = vault
            .collection_by_id(id)?
            .ok_or(DbusError::NoSuchObject)?;
        Ok(collection_path(&meta.slug))
    }

    async fn iface_ref_at(&self, path: &str) -> Result<zbus::object_server::InterfaceRef<CollectionIface>, DbusError> {
        self.state
            .object_server()
            .interface::<_, CollectionIface>(path)
            .await
            .map_err(DbusError::ZBus)
    }

    pub async fn emit_item_created(&self, collection_path: &str, item_path: &str) -> Result<(), DbusError> {
        let iface_ref = self.iface_ref_at(collection_path).await?;
        let p = ObjectPath::try_from(item_path.to_string()).map_err(|e| DbusError::Failed(e.to_string()))?;
        iface_ref.item_created(p).await.map_err(DbusError::ZBus)
    }

    pub async fn emit_item_changed(&self, collection_path: &str, item_path: &str) -> Result<(), DbusError> {
        let iface_ref = self.iface_ref_at(collection_path).await?;
        let p = ObjectPath::try_from(item_path.to_string()).map_err(|e| DbusError::Failed(e.to_string()))?;
        iface_ref.item_changed(p).await.map_err(DbusError::ZBus)
    }

    pub async fn emit_item_deleted(&self, collection_path: &str, item_path: &str) -> Result<(), DbusError> {
        let iface_ref = self.iface_ref_at(collection_path).await?;
        let p = ObjectPath::try_from(item_path.to_string()).map_err(|e| DbusError::Failed(e.to_string()))?;
        iface_ref.item_deleted(p).await.map_err(DbusError::ZBus)
    }

    pub async fn emit_collection_signal(
        state: &Arc<AppState>,
        collection_path: &str,
        kind: CollectionSignal,
    ) -> Result<(), DbusError> {
        let iface_ref = state
            .object_server()
            .interface::<_, CollectionIface>(collection_path)
            .await
            .map_err(DbusError::ZBus)?;
        let p = ObjectPath::try_from(collection_path.to_string()).map_err(|e| DbusError::Failed(e.to_string()))?;
        let r = match kind {
            CollectionSignal::Created => iface_ref.collection_created(p).await,
            CollectionSignal::Changed => iface_ref.collection_changed(p).await,
            CollectionSignal::Deleted => iface_ref.collection_deleted(p).await,
        };
        r.map_err(DbusError::ZBus)
    }

    pub async fn emit_service_collections_changed(state: &Arc<AppState>) -> Result<(), DbusError> {
        let iface_ref = state
            .object_server()
            .interface::<_, crate::dbus::service::ServiceIface>(crate::state::SERVICE_PATH)
            .await
            .map_err(DbusError::ZBus)?;
        let emitter = iface_ref.signal_emitter();
        let collections = {
            let vault = state.vault_lock();
            let mut paths: Vec<OwnedObjectPath> = Vec::new();
            for c in vault.list_collections().map_err(|e| DbusError::Failed(e.to_string()))? {
                paths.push(own_path(&collection_path(&c.slug))?);
            }
            paths
        };
        let mut changed: HashMap<&str, zbus::zvariant::Value> = HashMap::new();
        changed.insert("Collections", zbus::zvariant::Value::from(collections));
        let iface = iface_ref.get().await;
        iface
            .collections_changed(emitter)
            .await
            .map_err(DbusError::ZBus)
    }

    pub async fn unregister_collection_objects(state: &Arc<AppState>, slug: &str, id: u64) -> Result<(), DbusError> {
        let (item_ids, aliases) = {
            let vault = state.vault_lock();
            let item_ids: Vec<u64> = vault
                .list_items_of_collection(id)
                .map_err(|e| DbusError::Failed(e.to_string()))?
                .iter()
                .map(|i| i.id)
                .collect();
            let aliases: Vec<String> = vault
                .list_aliases()
                .map_err(|e| DbusError::Failed(e.to_string()))?
                .into_iter()
                .filter(|(_, cid)| *cid == id)
                .map(|(name, _)| name)
                .collect();
            (item_ids, aliases)
        };

        for item_id in item_ids {
            let p = collection_path(slug) + "/" + &item_id.to_string();
            let _ = state.object_server().remove::<ItemIface, _>(p.as_str()).await;
        }
        let _ = state
            .object_server()
            .remove::<CollectionIface, _>(collection_path(slug).as_str())
            .await;
        for name in aliases {
            let _ = state
                .object_server()
                .remove::<CollectionIface, _>(alias_path(&name).as_str())
                .await;
        }
        Ok(())
    }

    fn parse_properties(properties: &HashMap<String, OwnedValue>) -> (String, Attributes, String) {
        let mut label = String::new();
        let mut attributes = Attributes::new();
        let mut item_type = ITEM_TYPE_GENERIC.to_string();
        for (k, v) in properties {
            match k.as_str() {
                "org.freedesktop.Secret.Item.Label" => {
                    if let Ok(s) = <&str>::try_from(v) {
                        label = s.to_string();
                    }
                }
                "org.freedesktop.Secret.Item.Attributes" => {
                    if let zbus::zvariant::Value::Dict(dict) = &**v {
                        for (k, val) in dict.iter() {
                            if let (Ok(ks), Ok(vs)) = (<&str>::try_from(k), <&str>::try_from(val)) {
                                attributes.insert(ks.to_string(), vs.to_string());
                            }
                        }
                    }
                }
                "org.freedesktop.Secret.Item.Type" => {
                    if let Ok(s) = <&str>::try_from(v) {
                        item_type = s.to_string();
                    }
                }
                _ => {}
            }
        }
        (label, attributes, item_type)
    }

    async fn create_item_inner(
        &self,
        properties: HashMap<String, OwnedValue>,
        secret: crate::types::Secret,
        replace: bool,
        sender: &str,
    ) -> Result<(OwnedObjectPath, OwnedObjectPath), DbusError> {
        let cid = self.require_collection_id()?;
        {
            let locked = self.state.locked_lock();
            if locked.contains(&cid) {
                return Err(DbusError::IsLocked);
            }
        }
        let session_path_str = secret.session.as_str();
        let crypto = {
            let sessions = self.state.sessions_lock();
            match sessions.get(session_path_str) {
                Some(s) if s.owner == sender => s.crypto.clone(),
                _ => return Err(DbusError::NoSession),
            }
        };
        let plain = crypto
            .decrypt(&secret.parameters, &secret.value)
            .map_err(|e| DbusError::InvalidArgs(format!("cannot decrypt secret: {e}")))?;
        let content_type = if secret.content_type.is_empty() {
            "text/plain".to_string()
        } else {
            secret.content_type.clone()
        };
        let (label, attributes, item_type) = Self::parse_properties(&properties);

        let canonical = self.canonical_path()?;
        let (item_id, created_new) = {
            let vault = self.state.vault_lock();
            if replace {
                let existing = vault.find_item_by_attributes(cid, &attributes)?;
                if let Some(existing_id) = existing {
                    vault.set_item_label(existing_id, &label)?;
                    vault.set_item_type(existing_id, &item_type)?;
                    vault.set_item_secret(existing_id, &content_type, &plain)?;
                    vault.set_item_attributes(existing_id, &attributes)?;
                    (existing_id, false)
                } else {
                    let new_id = vault.create_item(cid, &label, &item_type, &content_type, &plain, &attributes)?;
                    (new_id, true)
                }
            } else {
                let new_id = vault.create_item(cid, &label, &item_type, &content_type, &plain, &attributes)?;
                (new_id, true)
            }
        };
        {
            let vault = self.state.vault_lock();
            vault.touch_collection(cid)?;
        }
        let slug = {
            let vault = self.state.vault_lock();
            vault
                .collection_by_id(cid)?
                .map(|c| c.slug)
                .ok_or(DbusError::NoSuchObject)?
        };
        let ipath = crate::state::item_path(&slug, item_id);
        if created_new {
            self.state
                .object_server()
                .at(
                    ipath.clone(),
                    ItemIface { state: self.state.clone(), item_id },
                )
                .await
                .map_err(DbusError::ZBus)?;
            self.emit_item_created(&canonical, &ipath).await?;
            Self::emit_collection_signal(&self.state, &canonical, CollectionSignal::Changed).await?;
        } else {
            self.emit_item_changed(&canonical, &ipath).await?;
        }
        Ok((own_path(&ipath)?, prompt_none()))
    }
}

#[derive(Debug, Clone, Copy)]
pub enum CollectionSignal {
    Created,
    Changed,
    Deleted,
}

#[zbus::interface(name = "org.freedesktop.Secret.Collection")]
impl CollectionIface {
    #[allow(clippy::unused_async)]
    async fn items_inner(&self) -> Result<Vec<OwnedObjectPath>, DbusError> {

        let id = self.require_collection_id()?;
        let vault = self.state.vault_lock();
        let slug = vault
            .collection_by_id(id)?
            .map(|c| c.slug)
            .ok_or(DbusError::NoSuchObject)?;
        let mut out = Vec::new();
        for item in vault.list_items_of_collection(id)? {
            out.push(own_path(&crate::state::item_path(&slug, item.id))?);
        }
        Ok(out)
    }

    #[zbus(property)]
    async fn items(&self) -> zbus::fdo::Result<Vec<OwnedObjectPath>> {
        Self::items_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn label_inner(&self) -> Result<String, DbusError> {

        let id = self.require_collection_id()?;
        let vault = self.state.vault_lock();
        Ok(vault
            .collection_by_id(id)?
            .map(|c| c.label)
            .ok_or(DbusError::NoSuchObject)?)
    }

    #[zbus(property)]
    async fn label(&self) -> zbus::fdo::Result<String> {
        Self::label_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn set_label_inner(&mut self, label: String) -> Result<(), DbusError> {

        let id = self.require_collection_id()?;
        let canonical = self.canonical_path()?;
        {
            let vault = self.state.vault_lock();
            vault.set_collection_label(id, &label)?;
        }
        Self::emit_collection_signal(&self.state, &canonical, CollectionSignal::Changed).await?;
        Ok(())
    }

    #[zbus(property)]
    async fn set_label(&mut self, label: String) -> zbus::fdo::Result<()> {
        Self::set_label_inner(self, label).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn locked_inner(&self) -> Result<bool, DbusError> {

        let id = self.require_collection_id()?;
        Ok(self.state.locked_lock().contains(&id))
    }

    #[zbus(property)]
    async fn locked(&self) -> zbus::fdo::Result<bool> {
        Self::locked_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn created_inner(&self) -> Result<u64, DbusError> {

        let id = self.require_collection_id()?;
        let vault = self.state.vault_lock();
        Ok(vault
            .collection_by_id(id)?
            .map(|c| c.created_at)
            .ok_or(DbusError::NoSuchObject)?)
    }

    #[zbus(property)]
    async fn created(&self) -> zbus::fdo::Result<u64> {
        Self::created_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    #[allow(clippy::unused_async)]
    async fn modified_inner(&self) -> Result<u64, DbusError> {

        let id = self.require_collection_id()?;
        let vault = self.state.vault_lock();
        Ok(vault
            .collection_by_id(id)?
            .map(|c| c.modified_at)
            .ok_or(DbusError::NoSuchObject)?)
    }

    #[zbus(property)]
    async fn modified(&self) -> zbus::fdo::Result<u64> {
        Self::modified_inner(self).await.map_err(zbus::fdo::Error::from)
    }



    async fn delete(&self) -> Result<OwnedObjectPath, DbusError> {
        let id = self.require_collection_id()?;
        let (canonical, slug, is_session) = {
            let vault = self.state.vault_lock();
            let meta = vault.collection_by_id(id)?.ok_or(DbusError::NoSuchObject)?;
            (collection_path(&meta.slug), meta.slug.clone(), meta.slug == okring_core::db::SESSION_COLLECTION_SLUG)
        };
        if is_session {
            let items = {
                let vault = self.state.vault_lock();
                vault.list_items_of_collection(id)?
            };
            for item in items {
                let ipath = crate::state::item_path(&slug, item.id);
                {
                    let vault = self.state.vault_lock();
                    vault.delete_item(item.id)?;
                }
                let _ = self.state.object_server().remove::<ItemIface, _>(ipath.as_str()).await;
                self.emit_item_deleted(&canonical, &ipath).await?;
            }
            return Ok(prompt_none());
        }
        {
            let vault = self.state.vault_lock();
            vault.delete_collection(id)?;
        }
        let state = self.state.clone();
        let slug_deferred = slug.clone();
        let runtime = state.runtime.clone();
        runtime.spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            let _ = CollectionIface::unregister_collection_objects(&state, &slug_deferred, id).await;
        });
        Self::emit_collection_signal(&self.state, &canonical, CollectionSignal::Deleted).await?;
        Self::emit_service_collections_changed(&self.state).await?;
        Ok(prompt_none())
    }

    async fn search_items(&self, attributes: HashMap<String, String>) -> Result<Vec<OwnedObjectPath>, DbusError> {
        let id = self.require_collection_id()?;
        let vault = self.state.vault_lock();
        let slug = vault
            .collection_by_id(id)?
            .map(|c| c.slug)
            .ok_or(DbusError::NoSuchObject)?;
        let mut out = Vec::new();
        for item in vault.search_items(&attributes, Some(id))? {
            out.push(own_path(&crate::state::item_path(&slug, item.id))?);
        }
        Ok(out)
    }

    async fn create_item(
        &self,
        properties: HashMap<String, OwnedValue>,
        secret: crate::types::Secret,
        replace: bool,
        #[zbus(header)] header: zbus::message::Header<'_>,
    ) -> Result<(OwnedObjectPath, OwnedObjectPath), DbusError> {
        let sender = AppState::sender_or_error(&header)
            .ok_or_else(|| DbusError::Failed("missing D-Bus sender".into()))?;
        self.create_item_inner(properties, secret, replace, &sender).await
    }

    #[zbus(signal)]
    async fn item_created(signal_emitter: &SignalEmitter<'_>, item: ObjectPath<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn item_deleted(signal_emitter: &SignalEmitter<'_>, item: ObjectPath<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn item_changed(signal_emitter: &SignalEmitter<'_>, item: ObjectPath<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn collection_created(signal_emitter: &SignalEmitter<'_>, collection: ObjectPath<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn collection_deleted(signal_emitter: &SignalEmitter<'_>, collection: ObjectPath<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn collection_changed(signal_emitter: &SignalEmitter<'_>, collection: ObjectPath<'_>) -> zbus::Result<()>;

}
