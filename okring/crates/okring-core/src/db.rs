use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rusqlite::{params, Connection, OptionalExtension};

use crate::error::{CoreError, Result};
use crate::model::{Attributes, CollectionMeta, ItemMeta, CONTENT_TYPE_DEFAULT, ITEM_TYPE_GENERIC};

pub const SCHEMA_VERSION: &str = "1";
pub const SESSION_COLLECTION_SLUG: &str = "session";

pub struct VaultStore {
    conn: Connection,
    #[allow(dead_code)]
    path: Option<PathBuf>,
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl VaultStore {
    pub fn open(path: Option<&Path>) -> Result<VaultStore> {
        let conn = match path {
            Some(p) => {
                if let Some(dir) = p.parent() {
                    std::fs::create_dir_all(dir)?;
                    let _ = std::fs::set_permissions(dir, std::os::unix::fs::PermissionsExt::from_mode(0o700));
                }
                Connection::open(p)?
            }
            None => Connection::open_in_memory()?,
        };
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "secure_delete", "ON")?;
        let store = VaultStore { conn, path: path.map(Path::to_path_buf) };
        store.init_schema()?;
        if let Some(p) = path {
            let _ = std::fs::set_permissions(p, std::os::unix::fs::PermissionsExt::from_mode(0o600));
            for suffix in ["-wal", "-shm"] {
                let side = PathBuf::from(format!("{}{}", p.display(), suffix));
                if side.exists() {
                    let _ = std::fs::set_permissions(side, std::os::unix::fs::PermissionsExt::from_mode(0o600));
                }
            }
        }
        Ok(store)
    }

    pub fn connection(&mut self) -> &mut Connection {
        &mut self.conn
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS collections (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                slug        TEXT NOT NULL UNIQUE,
                label       TEXT NOT NULL,
                created_at  INTEGER NOT NULL,
                modified_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS aliases (
                name          TEXT PRIMARY KEY,
                collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS items (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                label         TEXT NOT NULL,
                item_type     TEXT NOT NULL DEFAULT 'org.freedesktop.Secret.Generic',
                content_type  TEXT NOT NULL DEFAULT 'text/plain',
                secret        BLOB NOT NULL,
                created_at    INTEGER NOT NULL,
                modified_at   INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS item_attributes (
                item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
                key     TEXT NOT NULL,
                value   TEXT NOT NULL,
                PRIMARY KEY (item_id, key)
            );
            CREATE INDEX IF NOT EXISTS idx_attr_kv ON item_attributes(key, value);",
        )?;
        self.conn
            .execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('format_version', ?1)", [SCHEMA_VERSION])?;
        self.conn
            .execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('encryption_mode', 'none')", [])?;
        Ok(())
    }

    pub fn meta_get(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
            .optional()?)
    }

    pub fn meta_set(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [key, value],
        )?;
        Ok(())
    }

    pub fn wipe_ephemeral(&self) -> Result<()> {
        self.conn.execute("DELETE FROM collections WHERE slug = ?1", [SESSION_COLLECTION_SLUG])?;
        Ok(())
    }

    pub fn ensure_first_boot_defaults(&self) -> Result<()> {
        let has_default = self.collection_id_by_slug("default")?.is_some();
        if !has_default {
            let t = now();
            self.conn.execute(
                "INSERT INTO collections(slug, label, created_at, modified_at) VALUES ('default', 'Default keyring', ?1, ?1)",
                [t],
            )?;
            let id = self.conn.last_insert_rowid() as u64;
            self.conn
                .execute("INSERT OR IGNORE INTO aliases(name, collection_id) VALUES ('default', ?1)", [id as i64])?;
        }
        let default_id = self
            .collection_id_by_slug("default")?
            .ok_or_else(|| CoreError::Storage("default collection missing after ensure".into()))?;
        let has_session = self.collection_id_by_slug(SESSION_COLLECTION_SLUG)?.is_some();
        if !has_session {
            let t = now();
            self.conn.execute(
                "INSERT INTO collections(slug, label, created_at, modified_at) VALUES (?1, 'Session keyring', ?2, ?2)",
                params![SESSION_COLLECTION_SLUG, t],
            )?;
        }
        let has_login_alias = self
            .conn
            .query_row("SELECT 1 FROM aliases WHERE name = 'login'", [], |r| r.get::<_, i64>(0))
            .optional()?;
        if has_login_alias.is_none() {
            self.conn.execute(
                "INSERT OR IGNORE INTO aliases(name, collection_id) VALUES ('login', ?1)",
                [default_id as i64],
            )?;
        }
        Ok(())
    }

    pub fn create_collection(&self, slug: &str, label: &str) -> Result<u64> {
        let t = now();
        self.conn.execute(
            "INSERT INTO collections(slug, label, created_at, modified_at) VALUES (?1, ?2, ?3, ?3)",
            params![slug, label, t],
        )?;
        Ok(self.conn.last_insert_rowid() as u64)
    }

    pub fn collection_id_by_slug(&self, slug: &str) -> Result<Option<u64>> {
        Ok(self
            .conn
            .query_row("SELECT id FROM collections WHERE slug = ?1", [slug], |r| r.get::<_, i64>(0))
            .optional()?
            .map(|v| v as u64))
    }

    pub fn collection_by_id(&self, id: u64) -> Result<Option<CollectionMeta>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id, slug, label, created_at, modified_at FROM collections WHERE id = ?1",
                [id as i64],
                |r| {
                    Ok(CollectionMeta {
                        id: r.get::<_, i64>(0)? as u64,
                        slug: r.get(1)?,
                        label: r.get(2)?,
                        created_at: r.get::<_, i64>(3)? as u64,
                        modified_at: r.get::<_, i64>(4)? as u64,
                    })
                },
            )
            .optional()?)
    }

    pub fn list_collections(&self) -> Result<Vec<CollectionMeta>> {
        let mut stmt = self.conn.prepare("SELECT id, slug, label, created_at, modified_at FROM collections ORDER BY id")?;
        let rows = stmt.query_map([], |r| {
            Ok(CollectionMeta {
                id: r.get::<_, i64>(0)? as u64,
                slug: r.get(1)?,
                label: r.get(2)?,
                created_at: r.get::<_, i64>(3)? as u64,
                modified_at: r.get::<_, i64>(4)? as u64,
            })
        })?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn set_collection_label(&self, id: u64, label: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE collections SET label = ?1, modified_at = ?2 WHERE id = ?3",
            params![label, now(), id as i64],
        )?;
        Ok(())
    }

    pub fn unique_slug(&self, base: &str) -> Result<String> {
        let mut candidate = base.to_string();
        let mut n = 2;
        loop {
            if self.collection_id_by_slug(&candidate)?.is_none() {
                return Ok(candidate);
            }
            candidate = format!("{base}-{n}");
            n += 1;
        }
    }

    pub fn delete_collection(&self, id: u64) -> Result<()> {
        self.conn.execute("DELETE FROM collections WHERE id = ?1", [id as i64])?;
        Ok(())
    }

    pub fn touch_collection(&self, id: u64) -> Result<()> {
        self.conn
            .execute("UPDATE collections SET modified_at = ?1 WHERE id = ?2", params![now(), id as i64])?;
        Ok(())
    }

    pub fn get_alias(&self, name: &str) -> Result<Option<u64>> {
        Ok(self
            .conn
            .query_row("SELECT collection_id FROM aliases WHERE name = ?1", [name], |r| {
                r.get::<_, i64>(0)
            })
            .optional()?
            .map(|v| v as u64))
    }

    pub fn set_alias(&self, name: &str, collection_id: u64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO aliases(name, collection_id) VALUES (?1, ?2)
             ON CONFLICT(name) DO UPDATE SET collection_id = excluded.collection_id",
            params![name, collection_id as i64],
        )?;
        Ok(())
    }

    pub fn remove_alias(&self, name: &str) -> Result<()> {
        self.conn.execute("DELETE FROM aliases WHERE name = ?1", [name])?;
        Ok(())
    }

    pub fn list_aliases(&self) -> Result<Vec<(String, u64)>> {
        let mut stmt = self.conn.prepare("SELECT name, collection_id FROM aliases ORDER BY name")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64)))?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn create_item(
        &self,
        collection_id: u64,
        label: &str,
        item_type: &str,
        content_type: &str,
        secret: &[u8],
        attributes: &Attributes,
    ) -> Result<u64> {
        let t = now();
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO items(collection_id, label, item_type, content_type, secret, created_at, modified_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)",
            params![collection_id as i64, label, item_type, content_type, secret, t],
        )?;
        let item_id = tx.last_insert_rowid() as u64;
        for (k, v) in attributes {
            tx.execute(
                "INSERT OR REPLACE INTO item_attributes(item_id, key, value) VALUES (?1, ?2, ?3)",
                params![item_id as i64, k, v],
            )?;
        }
        tx.commit()?;
        Ok(item_id)
    }

    pub fn item_by_id(&self, id: u64) -> Result<Option<ItemMeta>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id, collection_id, label, item_type, content_type, created_at, modified_at
                 FROM items WHERE id = ?1",
                [id as i64],
                |r| {
                    Ok(ItemMeta {
                        id: r.get::<_, i64>(0)? as u64,
                        collection_id: r.get::<_, i64>(1)? as u64,
                        label: r.get(2)?,
                        item_type: r.get(3)?,
                        content_type: r.get(4)?,
                        created_at: r.get::<_, i64>(5)? as u64,
                        modified_at: r.get::<_, i64>(6)? as u64,
                    })
                },
            )
            .optional()?)
    }

    pub fn list_items_of_collection(&self, collection_id: u64) -> Result<Vec<ItemMeta>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, collection_id, label, item_type, content_type, created_at, modified_at
             FROM items WHERE collection_id = ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map([collection_id as i64], row_to_item)?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn list_all_items(&self) -> Result<Vec<ItemMeta>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, collection_id, label, item_type, content_type, created_at, modified_at
             FROM items ORDER BY id",
        )?;
        let rows = stmt.query_map([], row_to_item)?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn get_secret(&self, item_id: u64) -> Result<Vec<u8>> {
        let secret: Vec<u8> = self
            .conn
            .query_row("SELECT secret FROM items WHERE id = ?1", [item_id as i64], |r| r.get(0))
            .map_err(|_| CoreError::NotFound(format!("item {item_id}")))?;
        Ok(secret)
    }

    pub fn get_attributes(&self, item_id: u64) -> Result<Attributes> {
        let mut stmt = self
            .conn
            .prepare("SELECT key, value FROM item_attributes WHERE item_id = ?1")?;
        let rows = stmt.query_map([item_id as i64], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        Ok(rows.collect::<std::result::Result<HashMap<_, _>, _>>()?)
    }

    pub fn set_item_label(&self, item_id: u64, label: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE items SET label = ?1, modified_at = ?2 WHERE id = ?3",
            params![label, now(), item_id as i64],
        )?;
        Ok(())
    }

    pub fn set_item_type(&self, item_id: u64, item_type: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE items SET item_type = ?1, modified_at = ?2 WHERE id = ?3",
            params![item_type, now(), item_id as i64],
        )?;
        Ok(())
    }

    pub fn set_item_secret(&self, item_id: u64, content_type: &str, secret: &[u8]) -> Result<()> {
        let ct = if content_type.is_empty() { CONTENT_TYPE_DEFAULT } else { content_type };
        self.conn.execute(
            "UPDATE items SET secret = ?1, content_type = ?2, modified_at = ?3 WHERE id = ?4",
            params![secret, ct, now(), item_id as i64],
        )?;
        Ok(())
    }

    pub fn set_item_attributes(&self, item_id: u64, attributes: &Attributes) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM item_attributes WHERE item_id = ?1", [item_id as i64])?;
        for (k, v) in attributes {
            tx.execute(
                "INSERT OR REPLACE INTO item_attributes(item_id, key, value) VALUES (?1, ?2, ?3)",
                params![item_id as i64, k, v],
            )?;
        }
        tx.execute("UPDATE items SET modified_at = ?1 WHERE id = ?2", params![now(), item_id as i64])?;
        tx.commit()?;
        Ok(())
    }

    pub fn delete_item(&self, item_id: u64) -> Result<()> {
        self.conn.execute("DELETE FROM items WHERE id = ?1", [item_id as i64])?;
        Ok(())
    }

    pub fn find_item_by_attributes(&self, collection_id: u64, attributes: &Attributes) -> Result<Option<u64>> {
        if attributes.is_empty() {
            return Ok(None);
        }
        let mut sql = String::from(
            "SELECT i.id FROM items i JOIN item_attributes a ON a.item_id = i.id
             WHERE i.collection_id = ?1 AND (",
        );
        sql.push_str(
            &attributes
                .keys()
                .enumerate()
                .map(|(i, _)| format!("(a.key = ?{} AND a.value = ?{})", i * 2 + 2, i * 2 + 3))
                .collect::<Vec<_>>()
                .join(" OR "),
        );
        sql.push_str(") GROUP BY i.id HAVING COUNT(DISTINCT a.key) = ");
        sql.push_str(&attributes.len().to_string());
        let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(collection_id as i64)];
        for (k, val) in attributes {
            params_vec.push(Box::new(k.clone()));
            params_vec.push(Box::new(val.clone()));
        }
        let found = self
            .conn
            .query_row(&sql, rusqlite::params_from_iter(params_vec.iter().map(|p| p.as_ref())), |r| {
                r.get::<_, i64>(0)
            })
            .optional()?;
        Ok(found.map(|v| v as u64))
    }

    pub fn search_items(&self, attributes: &Attributes, collection_id: Option<u64>) -> Result<Vec<ItemMeta>> {
        let all = match collection_id {
            Some(cid) => self.list_items_of_collection(cid)?,
            None => self.list_all_items()?,
        };
        if attributes.is_empty() {
            return Ok(all);
        }
        let mut result = Vec::new();
        for item in all {
            let attrs = self.get_attributes(item.id)?;
            if attributes.iter().all(|(k, v)| attrs.get(k) == Some(v)) {
                result.push(item);
            }
        }
        Ok(result)
    }

    pub fn default_item_type() -> &'static str {
        ITEM_TYPE_GENERIC
    }
}

fn row_to_item(r: &rusqlite::Row<'_>) -> rusqlite::Result<ItemMeta> {
    Ok(ItemMeta {
        id: r.get::<_, i64>(0)? as u64,
        collection_id: r.get::<_, i64>(1)? as u64,
        label: r.get(2)?,
        item_type: r.get(3)?,
        content_type: r.get(4)?,
        created_at: r.get::<_, i64>(5)? as u64,
        modified_at: r.get::<_, i64>(6)? as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> VaultStore {
        let s = VaultStore::open(None).unwrap();
        s.ensure_first_boot_defaults().unwrap();
        s
    }

    fn attrs(pairs: &[(&str, &str)]) -> Attributes {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn first_boot_creates_default_and_aliases() {
        let s = store();
        let default_id = s.collection_id_by_slug("default").unwrap().unwrap();
        assert_eq!(s.get_alias("default").unwrap(), Some(default_id));
        assert_eq!(s.get_alias("login").unwrap(), Some(default_id));
        let session_id = s.collection_id_by_slug("session").unwrap().unwrap();
        assert_ne!(default_id, session_id);
    }

    #[test]
    fn wipe_ephemeral_removes_only_session() {
        let s = store();
        s.wipe_ephemeral().unwrap();
        assert!(s.collection_id_by_slug("session").unwrap().is_none());
        assert!(s.collection_id_by_slug("default").unwrap().is_some());
    }

    #[test]
    fn item_crud_and_binary_blobs() {
        let s = store();
        let cid = s.collection_id_by_slug("default").unwrap().unwrap();
        let secret: Vec<u8> = (0..=255u8).chain([0, b'\n', b'\r', b'\n']).collect();
        let id = s
            .create_item(cid, "bin", "org.freedesktop.Secret.Generic", "application/octet-stream", &secret, &attrs(&[("k", "v")]))
            .unwrap();
        assert_eq!(s.get_secret(id).unwrap(), secret);
        assert_eq!(s.get_attributes(id).unwrap(), attrs(&[("k", "v")]));
        let meta = s.item_by_id(id).unwrap().unwrap();
        assert_eq!(meta.content_type, "application/octet-stream");
        s.delete_item(id).unwrap();
        assert!(s.item_by_id(id).unwrap().is_none());
    }

    #[test]
    fn multiline_and_large_secret_roundtrip() {
        let s = store();
        let cid = s.collection_id_by_slug("default").unwrap().unwrap();
        let secret = "line1\nline2\r\nline3\n\0line4".as_bytes().to_vec();
        let id = s.create_item(cid, "ml", ITEM_TYPE_GENERIC, "text/plain", &secret, &attrs(&[])).unwrap();
        assert_eq!(s.get_secret(id).unwrap(), secret);
        let big: Vec<u8> = (0..1_000_000u32).map(|i| (i % 251) as u8).collect();
        let id2 = s.create_item(cid, "big", ITEM_TYPE_GENERIC, "application/json", &big, &attrs(&[])).unwrap();
        assert_eq!(s.get_secret(id2).unwrap().len(), 1_000_000);
    }

    #[test]
    fn replace_semantics_find_by_attributes() {
        let s = store();
        let cid = s.collection_id_by_slug("default").unwrap().unwrap();
        let a = attrs(&[("xdg:schema", "chrome_libsecret_os_crypt_password_v2")]);
        let id1 = s.create_item(cid, "Chromium Safe Storage", ITEM_TYPE_GENERIC, "text/plain", b"k1", &a).unwrap();
        let found = s.find_item_by_attributes(cid, &a).unwrap();
        assert_eq!(found, Some(id1));
        let id2 = s
            .create_item(cid, "Chromium Safe Storage", ITEM_TYPE_GENERIC, "text/plain", b"k2", &a)
            .unwrap();
        assert_ne!(id1, id2);
        assert_eq!(s.find_item_by_attributes(cid, &a).unwrap(), Some(id1));
        let b = attrs(&[("xdg:schema", "_chrome_dummy_schema_for_unlocking")]);
        assert_eq!(s.find_item_by_attributes(cid, &b).unwrap(), None);
        assert_eq!(s.find_item_by_attributes(cid, &attrs(&[])).unwrap(), None);

        let multi = attrs(&[("application", "okringtest"), ("xdg:schema", "org.okring.Test")]);
        let mid = s.create_item(cid, "multi", ITEM_TYPE_GENERIC, "text/plain", b"m1", &multi).unwrap();
        assert_eq!(s.find_item_by_attributes(cid, &multi).unwrap(), Some(mid));
        let partial = attrs(&[("application", "okringtest")]);
        assert_eq!(s.find_item_by_attributes(cid, &partial).unwrap(), Some(mid));
        let id3 = s.create_item(cid, "multi2", ITEM_TYPE_GENERIC, "text/plain", b"m2", &multi).unwrap();
        assert_ne!(mid, id3);
        assert_eq!(s.find_item_by_attributes(cid, &multi).unwrap(), Some(mid));
    }

    #[test]
    fn search_matches_all_pairs() {
        let s = store();
        let cid = s.collection_id_by_slug("default").unwrap().unwrap();
        s.create_item(cid, "i1", ITEM_TYPE_GENERIC, "text/plain", b"s", &attrs(&[("server", "ex.com"), ("protocol", "https")])).unwrap();
        s.create_item(cid, "i2", ITEM_TYPE_GENERIC, "text/plain", b"s", &attrs(&[("server", "ex.com")])).unwrap();
        let hits = s.search_items(&attrs(&[("server", "ex.com"), ("protocol", "https")]), None).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].label, "i1");
        assert_eq!(s.search_items(&attrs(&[]), None).unwrap().len(), 2);
    }

    #[test]
    fn aliases_set_get_remove() {
        let s = store();
        let cid = s.collection_id_by_slug("default").unwrap().unwrap();
        s.set_alias("work", cid).unwrap();
        assert_eq!(s.get_alias("work").unwrap(), Some(cid));
        s.remove_alias("work").unwrap();
        assert_eq!(s.get_alias("work").unwrap(), None);
    }

    #[test]
    fn unique_slug_avoids_collision() {
        let s = store();
        assert_eq!(s.unique_slug("default").unwrap(), "default-2");
        assert_eq!(s.unique_slug("fresh").unwrap(), "fresh");
    }
}
