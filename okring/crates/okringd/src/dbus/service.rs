//! org.freedesktop.Secret.Service interface.

use std::collections::HashMap;
use std::sync::Arc;

use zbus::object_server::SignalEmitter;
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue, Value};

use okring_core::crypto::{Algorithm, DhServer, SessionCrypto, DH_ALGORITHM};

use crate::dbus::collection::{CollectionIface, CollectionKey, CollectionSignal};
use crate::dbus::session;
use crate::errors::DbusError;
use crate::state::{
    alias_path, collection_path, own_path, prompt_none, valid_path_element, AppState, ResolvedObject,
};
use crate::types::Secret;

pub struct ServiceIface {
    pub state: Arc<AppState>,
}

impl ServiceIface {
    pub async fn emit_collection_signal(
        state: &Arc<AppState>,
        path: &str,
        kind: CollectionSignal,
    ) -> Result<(), DbusError> {
        CollectionIface::emit_collection_signal(state, path, kind).await
    }

    fn extract_dh_public(input: &OwnedValue) -> Result<Vec<u8>, DbusError> {
        let err = || DbusError::InvalidArgs(format!("algorithm {DH_ALGORITHM} requires an 'ay' client public key"));
        match &**input {
            Value::Array(arr) if arr.element_signature() == "y" => {
                let mut bytes = Vec::with_capacity(arr.len());
                for e in arr.iter() {
                    match e {
                        Value::U8(b) => bytes.push(*b),
                        _ => return Err(err()),
                    }
                }
                Ok(bytes)
            }
            _ => Err(err()),
        }
    }

    async fn open_session_inner(
        &self,
        algorithm: &str,
        input: OwnedValue,
        sender: &str,
    ) -> Result<(OwnedValue, OwnedObjectPath), DbusError> {
        let algo = Algorithm::from_name(algorithm).ok_or_else(|| {
            DbusError::NotSupported(format!("unsupported session algorithm {algorithm:?}"))
        })?;
        let crypto = match algo {
            Algorithm::Plain => SessionCrypto::Plain,
            Algorithm::DhAes128CbcPkcs7 => {
                let client_public = Self::extract_dh_public(&input)?;
                let dh = DhServer::new();
                let key = dh
                    .shared_key(&client_public)
                    .map_err(|e| DbusError::InvalidArgs(format!("invalid DH public key: {e}")))?;
                let public_bytes = dh.public_key().to_vec();
                let spath = session::create_session(&self.state, sender, SessionCrypto::DhAes { key }).await?;
                return Ok((
                    OwnedValue::try_from(Value::from(public_bytes)).map_err(|e| DbusError::Failed(e.to_string()))?,
                    spath,
                ));
            }
        };
        let spath = session::create_session(&self.state, sender, crypto).await?;
        let output = OwnedValue::try_from(Value::from(""))
            .map_err(|e| DbusError::Failed(e.to_string()))?;
        Ok((output, spath))
    }

    async fn create_collection_inner(
        &self,
        properties: HashMap<String, OwnedValue>,
        alias: &str,
    ) -> Result<(OwnedObjectPath, OwnedObjectPath), DbusError> {
        let mut label = String::new();
        for (k, v) in &properties {
            if k == "org.freedesktop.Secret.Collection.Label" {
                if let Ok(s) = <&str>::try_from(v) {
                    label = s.to_string();
                }
            }
        }

        if !alias.is_empty() {
            if !valid_path_element(alias) {
                return Err(DbusError::InvalidArgs(format!("invalid alias name {alias:?}")));
            }
            let existing = {
                let vault = self.state.vault_lock();
                vault.get_alias(alias)?
            };
            if let Some(id) = existing {
                let slug = {
                    let vault = self.state.vault_lock();
                    vault
                        .collection_by_id(id)?
                        .map(|c| c.slug)
                        .ok_or(DbusError::NoSuchObject)?
                };
                return Ok((own_path(&collection_path(&slug))?, prompt_none()));
            }
        }

        let (id, slug) = {
            let vault = self.state.vault_lock();
            let base = okring_core::model::slugify(if label.is_empty() { "collection" } else { &label });
            let slug = vault.unique_slug(&base)?;
            let id = vault.create_collection(&slug, if label.is_empty() { &base } else { &label })?;
            (id, slug)
        };
        if !alias.is_empty() {
            let vault = self.state.vault_lock();
            vault.set_alias(alias, id)?;
        }

        let cpath = collection_path(&slug);
        self.state
            .object_server()
            .at(
                cpath.clone(),
                CollectionIface {
                    state: self.state.clone(),
                    key: CollectionKey::Slug(slug.clone()),
                },
            )
            .await
            .map_err(DbusError::ZBus)?;
        if !alias.is_empty() {
            self.state
                .object_server()
                .at(
                    alias_path(alias),
                    CollectionIface {
                        state: self.state.clone(),
                        key: CollectionKey::Alias(alias.to_string()),
                    },
                )
                .await
                .map_err(DbusError::ZBus)?;
        }
        Self::emit_collection_signal(&self.state, &cpath, CollectionSignal::Created).await?;
        CollectionIface::emit_service_collections_changed(&self.state).await?;
        Ok((own_path(&cpath)?, prompt_none()))
    }
}

#[zbus::interface(name = "org.freedesktop.Secret.Service")]
impl ServiceIface {
    #[zbus(property)]
    async fn collections(&self) -> zbus::fdo::Result<Vec<OwnedObjectPath>> {
        Self::collections_inner(self).await.map_err(zbus::fdo::Error::from)
    }

    #[allow(clippy::unused_async)]
    async fn collections_inner(&self) -> Result<Vec<OwnedObjectPath>, DbusError> {
        let vault = self.state.vault_lock();
        let mut out = Vec::new();
        for c in vault.list_collections()? {
            out.push(own_path(&collection_path(&c.slug))?);
        }
        Ok(out)
    }

    async fn open_session(
        &self,
        algorithm: String,
        input: OwnedValue,
        #[zbus(header)] header: zbus::message::Header<'_>,
    ) -> Result<(OwnedValue, OwnedObjectPath), DbusError> {
        let sender = AppState::sender_or_error(&header)
            .ok_or_else(|| DbusError::Failed("missing D-Bus sender".into()))?;
        self.open_session_inner(&algorithm, input, &sender).await
    }

    async fn create_collection(
        &self,
        properties: HashMap<String, OwnedValue>,
        alias: String,
        #[zbus(header)] header: zbus::message::Header<'_>,
    ) -> Result<(OwnedObjectPath, OwnedObjectPath), DbusError> {
        let _ = header;
        self.create_collection_inner(properties, &alias).await
    }

    async fn search_items(
        &self,
        attributes: HashMap<String, String>,
    ) -> Result<(Vec<OwnedObjectPath>, Vec<OwnedObjectPath>), DbusError> {
        let vault = self.state.vault_lock();
        let locked = self.state.locked_lock();
        let mut unlocked = Vec::new();
        let mut locked_out = Vec::new();
        for item in vault.search_items(&attributes, None)? {
            let meta = vault
                .collection_by_id(item.collection_id)?
                .ok_or(DbusError::NoSuchObject)?;
            let p = own_path(&crate::state::item_path(&meta.slug, item.id))?;
            if locked.contains(&item.collection_id) {
                locked_out.push(p);
            } else {
                unlocked.push(p);
            }
        }
        Ok((unlocked, locked_out))
    }

    async fn unlock(
        &self,
        objects: Vec<OwnedObjectPath>,
    ) -> Result<(Vec<OwnedObjectPath>, OwnedObjectPath), DbusError> {
        let mut unlocked = Vec::new();
        for obj in &objects {
            match self.state.resolve_path(obj.as_str()) {
                Some(ResolvedObject::Collection(cid)) => {
                    self.state.locked_lock().remove(&cid);
                    unlocked.push(self.canonical_collection_path(cid)?);
                }
                Some(ResolvedObject::Item(item_id)) => {
                    let meta = {
                        let vault = self.state.vault_lock();
                        vault.item_by_id(item_id)?.ok_or(DbusError::NoSuchObject)?
                    };
                    self.state.locked_lock().remove(&meta.collection_id);
                    unlocked.push(self.canonical_item_path(item_id)?);
                }
                None => {}
            }
        }
        Ok((unlocked, prompt_none()))
    }

    async fn lock(
        &self,
        objects: Vec<OwnedObjectPath>,
    ) -> Result<(Vec<OwnedObjectPath>, OwnedObjectPath), DbusError> {
        let mut locked = Vec::new();
        for obj in &objects {
            match self.state.resolve_path(obj.as_str()) {
                Some(ResolvedObject::Collection(cid)) => {
                    self.state.locked_lock().insert(cid);
                    locked.push(self.canonical_collection_path(cid)?);
                }
                Some(ResolvedObject::Item(item_id)) => {
                    let meta = {
                        let vault = self.state.vault_lock();
                        vault.item_by_id(item_id)?.ok_or(DbusError::NoSuchObject)?
                    };
                    self.state.locked_lock().insert(meta.collection_id);
                    locked.push(self.canonical_item_path(item_id)?);
                }
                None => {}
            }
        }
        Ok((locked, prompt_none()))
    }

    async fn get_secrets(
        &self,
        items: Vec<OwnedObjectPath>,
        session: OwnedObjectPath,
        #[zbus(header)] header: zbus::message::Header<'_>,
    ) -> Result<HashMap<OwnedObjectPath, Secret>, DbusError> {
        let sender = AppState::sender_or_error(&header)
            .ok_or_else(|| DbusError::Failed("missing D-Bus sender".into()))?;
        let crypto = {
            let sessions = self.state.sessions_lock();
            match sessions.get(session.as_str()) {
                Some(s) if s.owner == sender => s.crypto.clone(),
                _ => return Err(DbusError::NoSession),
            }
        };
        let mut out = HashMap::new();
        for item_path in items {
            let item_id = match self.state.resolve_path(item_path.as_str()) {
                Some(ResolvedObject::Item(id)) => id,
                _ => continue,
            };
            let meta = {
                let vault = self.state.vault_lock();
                match vault.item_by_id(item_id)? {
                    Some(m) => m,
                    None => continue,
                }
            };
            if self.state.locked_lock().contains(&meta.collection_id) {
                continue;
            }
            let plain = {
                let vault = self.state.vault_lock();
                vault.get_secret(meta.id)?
            };
            let (parameters, value) = crypto.encrypt(&plain);
            out.insert(
                item_path.clone(),
                Secret {
                    session: session.clone(),
                    parameters,
                    value,
                    content_type: meta.content_type,
                },
            );
        }
        Ok(out)
    }

    async fn read_alias(&self, name: String) -> Result<OwnedObjectPath, DbusError> {
        if !valid_path_element(&name) {
            return Ok(prompt_none());
        }
        let id = {
            let vault = self.state.vault_lock();
            vault.get_alias(&name)?
        };
        match id {
            Some(id) => {
                let slug = {
                    let vault = self.state.vault_lock();
                    vault
                        .collection_by_id(id)?
                        .map(|c| c.slug)
                        .ok_or(DbusError::NoSuchObject)?
                };
                Ok(own_path(&collection_path(&slug))?)
            }
            None => Ok(prompt_none()),
        }
    }

    async fn set_alias(&self, name: String, collection: OwnedObjectPath) -> Result<(), DbusError> {
        if collection.as_str() == "/" {
            if valid_path_element(&name) {
                let vault = self.state.vault_lock();
                vault.remove_alias(&name)?;
            }
            let _ = self
                .state
                .object_server()
                .remove::<CollectionIface, _>(alias_path(&name).as_str())
                .await;
            return Ok(());
        }
        if !valid_path_element(&name) {
            return Err(DbusError::InvalidArgs(format!("invalid alias name {name:?}")));
        }
        let cid = match self.state.resolve_path(collection.as_str()) {
            Some(ResolvedObject::Collection(cid)) => cid,
            Some(ResolvedObject::Item(_)) | None => {
                return Err(DbusError::NoSuchObject);
            }
        };
        {
            let vault = self.state.vault_lock();
            vault.set_alias(&name, cid)?;
        }
        self.state
            .object_server()
            .at(
                alias_path(&name),
                CollectionIface {
                    state: self.state.clone(),
                    key: CollectionKey::Alias(name.clone()),
                },
            )
            .await
            .map_err(DbusError::ZBus)?;
        let slug = {
            let vault = self.state.vault_lock();
            vault
                .collection_by_id(cid)?
                .map(|c| c.slug)
                .ok_or(DbusError::NoSuchObject)?
        };
        Self::emit_collection_signal(&self.state, &collection_path(&slug), CollectionSignal::Changed).await?;
        Ok(())
    }

    #[zbus(signal)]
    async fn collection_created(signal_emitter: &SignalEmitter<'_>, collection: ObjectPath<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn collection_deleted(signal_emitter: &SignalEmitter<'_>, collection: ObjectPath<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn collection_changed(signal_emitter: &SignalEmitter<'_>, collection: ObjectPath<'_>) -> zbus::Result<()>;
}

impl ServiceIface {
    fn canonical_collection_path(&self, cid: u64) -> Result<OwnedObjectPath, DbusError> {
        let slug = {
            let vault = self.state.vault_lock();
            vault
                .collection_by_id(cid)?
                .map(|c| c.slug)
                .ok_or(DbusError::NoSuchObject)?
        };
        Ok(own_path(&collection_path(&slug))?)
    }

    fn canonical_item_path(&self, item_id: u64) -> Result<OwnedObjectPath, DbusError> {
        let vault = self.state.vault_lock();
        let meta = vault.item_by_id(item_id)?.ok_or(DbusError::NoSuchObject)?;
        let slug = vault
            .collection_by_id(meta.collection_id)?
            .map(|c| c.slug)
            .ok_or(DbusError::NoSuchObject)?;
        Ok(own_path(&crate::state::item_path(&slug, meta.id))?)
    }
}
