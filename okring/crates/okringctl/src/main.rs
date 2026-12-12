//! okringctl: inspection, migration and diagnostics CLI for okringd.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use okring_core::db::{VaultStore, SESSION_COLLECTION_SLUG};
use okring_core::gnome_keyring;
use okring_core::model::slugify;
use serde::Serialize;
use zbus::zvariant;
use zbus::zvariant::{OwnedObjectPath, OwnedValue, Type};

#[derive(Parser)]
#[command(name = "okringctl", about = "Manage and inspect the okring vault")]
struct Cli {
    #[arg(long, global = true)]
    vault: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Status,
    List {
        #[arg(long)]
        collection: Option<String>,
    },
    Get {
        #[arg(long)]
        collection: Option<String>,
        #[arg(value_name = "KEY=VALUE")]
        attrs: Vec<String>,
    },
    Delete {
        #[arg(value_name = "COLLECTION/ITEM_ID")]
        item: String,
    },
    ImportGnomeKeyring {
        #[arg(long, default_value_os_t = default_keyrings_dir())]
        dir: PathBuf,
        #[arg(long)]
        dry_run: bool,
    },
    ImportDbus,
    Doctor,
}

#[derive(Serialize)]
struct StatusReport {
    vault: String,
    exists: bool,
    encryption_mode: String,
    format_version: String,
    collections: Vec<CollectionReport>,
    aliases: Vec<(String, String)>,
}

#[derive(Serialize)]
struct CollectionReport {
    slug: String,
    label: String,
    items: usize,
    created: u64,
    modified: u64,
}

fn default_vault_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("okring/vault.db");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".local/share/okring/vault.db")
}

fn default_keyrings_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("keyrings");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".local/share/keyrings")
}

fn parse_attr(s: &str) -> Result<(String, String)> {
    let (k, v) = s
        .split_once('=')
        .context("attributes must be given as KEY=VALUE")?;
    Ok((k.to_string(), v.to_string()))
}

fn open_vault(cli: &Cli) -> Result<VaultStore> {
    let path = cli.vault.clone().unwrap_or_else(default_vault_path);
    if !path.exists() {
        bail!(
            "vault not found at {} (start okringd once or pass --vault)",
            path.display()
        );
    }
    VaultStore::open(Some(&path)).context("opening vault")
}

fn cmd_status(cli: &Cli) -> Result<()> {
    let path = cli.vault.clone().unwrap_or_else(default_vault_path);
    let mut report = StatusReport {
        vault: path.display().to_string(),
        exists: path.exists(),
        encryption_mode: "none (LUKS + filesystem permissions)".into(),
        format_version: "1".into(),
        collections: Vec::new(),
        aliases: Vec::new(),
    };
    if report.exists {
        let vault = open_vault(cli)?;
        for c in vault.list_collections()? {
            let items = if c.slug == SESSION_COLLECTION_SLUG {
                vault.list_items_of_collection(c.id)?.len()
            } else {
                vault.list_items_of_collection(c.id)?.len()
            };
            report.collections.push(CollectionReport {
                slug: c.slug.clone(),
                label: c.label.clone(),
                items,
                created: c.created_at,
                modified: c.modified_at,
            });
        }
        for (name, cid) in vault.list_aliases()? {
            let slug = vault
                .collection_by_id(cid)?
                .map(|c| c.slug)
                .unwrap_or_else(|| "<deleted>".into());
            report.aliases.push((name, slug));
        }
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn cmd_list(cli: &Cli, collection: Option<&str>) -> Result<()> {
    let vault = open_vault(cli)?;
    match collection {
        Some(slug) => {
            let cid = vault
                .collection_id_by_slug(slug)?
                .with_context(|| format!("no collection {slug:?}"))?;
            for item in vault.list_items_of_collection(cid)? {
                println!("/{}/{}  [{}]", slug, item.id, item.label);
                println!("  type: {}", item.item_type);
                println!("  content-type: {}", item.content_type);
                for (k, v) in vault.get_attributes(item.id)? {
                    println!("  {k} = {v}");
                }
            }
        }
        None => {
            for c in vault.list_collections()? {
                let count = vault.list_items_of_collection(c.id)?.len();
                println!("{:<24} {:<30} {} items", c.slug, c.label, count);
            }
            for (name, cid) in vault.list_aliases()? {
                if let Some(c) = vault.collection_by_id(cid)? {
                    println!("alias {name} -> {}", c.slug);
                }
            }
        }
    }
    Ok(())
}

fn parse_attr_args(args: &[String]) -> Result<HashMap<String, String>> {
    if args.is_empty() {
        bail!("provide at least one attribute (KEY=VALUE or KEY VALUE ...)");
    }
    let mut map = HashMap::new();
    if args[0].contains('=') {
        for a in args {
            let (k, v) = parse_attr(a)?;
            map.insert(k, v);
        }
    } else {
        if args.len() % 2 != 0 {
            bail!("positional attributes must come in KEY VALUE pairs");
        }
        for pair in args.chunks(2) {
            map.insert(pair[0].clone(), pair[1].clone());
        }
    }
    Ok(map)
}

fn cmd_get(cli: &Cli, collection: Option<&str>, attrs: &[String]) -> Result<()> {
    let map = parse_attr_args(attrs)?;
    let vault = open_vault(cli)?;
    let cid = match collection {
        Some(slug) => Some(
            vault
                .collection_id_by_slug(slug)?
                .with_context(|| format!("no collection {slug:?}"))?,
        ),
        None => None,
    };
    let hits = vault.search_items(&map, cid)?;
    match hits.first() {
        Some(item) => {
            let secret = vault.get_secret(item.id)?;
            std::io::stdout()
                .write_all(&secret)
                .context("writing secret to stdout")?;
        }
        None => bail!("no item matches the given attributes"),
    }
    Ok(())
}

fn cmd_delete(cli: &Cli, item: &str) -> Result<()> {
    let (slug, id) = item
        .trim_start_matches('/')
        .split_once('/')
        .context("item must be given as COLLECTION/ITEM_ID (e.g. default/3)")?;
    let vault = open_vault(cli)?;
    let cid = vault
        .collection_id_by_slug(slug)?
        .with_context(|| format!("no collection {slug:?}"))?;
    let id: u64 = id.parse().context("item id must be numeric")?;
    vault.delete_item(id).with_context(|| format!("deleting {slug}/{id}"))?;
    let _ = cid;
    Ok(())
}

struct ImportOutcome {
    imported: usize,
    skipped_files: usize,
    recovered_multiline: usize,
}

fn import_keyring_file(vault: &VaultStore, path: &Path, cid: u64, dry_run: bool) -> Result<(usize, usize)> {
    let file = gnome_keyring::import_keyring_file(path)
        .with_context(|| format!("parsing {}", path.display()))?;
    let meta_key = format!("imported_file:{}", path.display());
    let sig = format!(
        "{}:{}",
        std::fs::metadata(path)?.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_secs(),
        std::fs::metadata(path)?.len()
    );
    if !dry_run {
        if let Some(prev) = vault.meta_get(&meta_key)? {
            if prev == sig {
                return Ok((0, 1));
            }
            if let Some(ids_json) = vault.meta_get(&format!("imported_items:{}", path.display()))? {
                if let Ok(ids) = serde_json::from_str::<Vec<u64>>(&ids_json) {
                    for id in ids {
                        let _ = vault.delete_item(id);
                    }
                }
            }
        }
    }
    let mut imported_ids: Vec<u64> = Vec::new();
    let mut count = 0usize;
    for item in &file.items {
        let mut attrs: HashMap<String, String> = HashMap::new();
        for a in &item.attributes {
            attrs.insert(a.name.clone(), a.value.clone());
        }
        if !item.id.is_empty() {
            attrs.entry("xdg:schema".into()).or_insert_with(|| {
                item.item_type
                    .clone()
                    .unwrap_or_else(|| "org.gnome.keyring.NetworkPassword".into())
            });
        }
        let secret = item.secret.as_bytes().to_vec();
        if dry_run {
            println!(
                "would import [{}] {} ({} attribute(s){})",
                item.id,
                item.display_name,
                attrs.len(),
                if item.recovered_multiline { ", recovered multiline secret" } else { "" }
            );
            continue;
        }
        let existing = vault.find_item_by_attributes(cid, &attrs)?;
        let id = match existing {
            Some(id) => {
                vault.set_item_label(id, &item.display_name)?;
                vault.set_item_secret(id, "text/plain", &secret)?;
                vault.set_item_attributes(id, &attrs)?;
                id
            }
            None => vault.create_item(
                cid,
                &item.display_name,
                "org.freedesktop.Secret.Generic",
                "text/plain",
                &secret,
                &attrs,
            )?,
        };
        imported_ids.push(id);
        count += 1;
    }
    if !dry_run {
        vault.meta_set(&meta_key, &sig)?;
        vault.meta_set(
            &format!("imported_items:{}", path.display()),
            &serde_json::to_string(&imported_ids)?,
        )?;
    }
    Ok((count, 0))
}

fn cmd_import_gnome_keyring(cli: &Cli, dir: &Path, dry_run: bool) -> Result<()> {
    if !dir.is_dir() {
        bail!("keyrings directory not found: {}", dir.display());
    }
    let vault_path = cli.vault.clone().unwrap_or_else(default_vault_path);
    let vault = VaultStore::open(Some(&vault_path)).context("opening/creating vault")?;
    let default_target = gnome_keyring::read_default_pointer(dir);
    let mut outcome = ImportOutcome {
        imported: 0,
        skipped_files: 0,
        recovered_multiline: 0,
    };
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "keyring").unwrap_or(false))
        .collect();
    entries.sort();
    for path in &entries {
        let slug_source = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("keyring file name")?;
        let slug = slugify(slug_source);
        let is_default = default_target.as_deref() == Some(slug_source);
        let cid = match vault.collection_id_by_slug(&slug)? {
            Some(cid) => cid,
            None => {
                if dry_run {
                    println!("would create collection {slug:?}");
                    continue;
                }
                vault.create_collection(&slug, slug_source)?
            }
        };
        if is_default && !dry_run {
            vault.set_alias("default", cid)?;
        }
        let (n, skipped) = import_keyring_file(&vault, path, cid, dry_run)?;
        outcome.imported += n;
        outcome.skipped_files += skipped;
        let file = gnome_keyring::import_keyring_file(path)?;
        outcome.recovered_multiline += file.items.iter().filter(|i| i.recovered_multiline).count();
        println!(
            "{}: {} item(s) imported, {} recovered multiline secret(s)",
            path.display(),
            n,
            file.items.iter().filter(|i| i.recovered_multiline).count()
        );
    }
    if dry_run {
        println!("dry run: no changes written");
    } else {
        println!(
            "done: {} item(s) imported, {} file(s) skipped (unchanged), {} recovered multiline secret(s) total",
            outcome.imported, outcome.skipped_files, outcome.recovered_multiline
        );
    }
    Ok(())
}

#[derive(Type, serde::Deserialize)]
struct DbusSecret {
    #[allow(dead_code)]
    session: OwnedObjectPath,
    #[allow(dead_code)]
    parameters: Vec<u8>,
    value: Vec<u8>,
    #[allow(dead_code)]
    content_type: String,
}

#[zbus::proxy(
    interface = "org.freedesktop.Secret.Service",
    default_service = "org.freedesktop.secrets",
    default_path = "/org/freedesktop/secrets"
)]
trait SecretService {
    fn open_session(
        &self,
        algorithm: &str,
        input: &zvariant::Value<'_>,
    ) -> zbus::Result<(OwnedValue, OwnedObjectPath)>;
    fn read_alias(&self, name: &str) -> zbus::Result<OwnedObjectPath>;
    #[zbus(property)]
    fn collections(&self) -> zbus::fdo::Result<Vec<OwnedObjectPath>>;
}

#[zbus::proxy(
    interface = "org.freedesktop.Secret.Collection",
    default_service = "org.freedesktop.secrets"
)]
trait SecretCollection {
    #[zbus(property)]
    fn label(&self) -> zbus::fdo::Result<String>;
    #[zbus(property)]
    fn items(&self) -> zbus::fdo::Result<Vec<OwnedObjectPath>>;
}

#[zbus::proxy(
    interface = "org.freedesktop.Secret.Item",
    default_service = "org.freedesktop.secrets"
)]
trait SecretItem {
    fn get_secret(&self, session: OwnedObjectPath) -> zbus::Result<DbusSecret>;
    #[zbus(property)]
    fn label(&self) -> zbus::fdo::Result<String>;
    #[zbus(property)]
    fn attributes(&self) -> zbus::fdo::Result<HashMap<String, String>>;
    #[zbus(property)]
    fn type_(&self) -> zbus::fdo::Result<String>;
}

fn cmd_import_dbus(cli: &Cli) -> Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(import_dbus_inner(cli))
}

async fn import_dbus_inner(cli: &Cli) -> Result<()> {
    let conn = zbus::Connection::session()
        .await
        .context("connecting to the session bus (is okringd running?)")?;
    let service = SecretServiceProxy::new(&conn)
        .await
        .context("talking to org.freedesktop.secrets")?;
    let (_out, session_path) = service
        .open_session("plain", &zvariant::Value::from(""))
        .await
        .context("opening a plain session")?;

    let mut collection_paths: Vec<OwnedObjectPath> = Vec::new();
    let default = service.read_alias("default").await?;
    if default.as_str() != "/" {
        collection_paths.push(default.clone());
    }
    for p in service.collections().await? {
        if p.as_str() != default.as_str() && !collection_paths.contains(&p) {
            collection_paths.push(p);
        }
    }

    let vault_path = cli.vault.clone().unwrap_or_else(default_vault_path);
    let vault = VaultStore::open(Some(&vault_path)).context("opening/creating vault")?;
    let mut total = 0usize;
    for cpath in &collection_paths {
        if cpath.as_str().ends_with("/collection/session") {
            continue;
        }
        let coll = SecretCollectionProxy::builder(&conn)
            .path(cpath)?
            .build()
            .await?;
        let label = coll.label().await?;
        let slug = cpath
            .as_str()
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| slugify(&label));
        let cid = match vault.collection_id_by_slug(&slug)? {
            Some(cid) => cid,
            None => vault.create_collection(&slug, &label)?,
        };
        for ipath in coll.items().await? {
            let item = SecretItemProxy::builder(&conn).path(&ipath)?.build().await?;
            let ilabel = item.label().await?;
            let attrs = item.attributes().await?;
            let item_type = item.type_().await.unwrap_or_default();
            let secret = match item.get_secret(session_path.clone()).await {
                Ok(s) => s.value,
                Err(e) => {
                    eprintln!("skipping {ipath} ({e})");
                    continue;
                }
            };
            let existing = vault.find_item_by_attributes(cid, &attrs)?;
            let id = match existing {
                Some(id) => {
                    vault.set_item_label(id, &ilabel)?;
                    vault.set_item_secret(id, "text/plain", &secret)?;
                    vault.set_item_attributes(id, &attrs)?;
                    id
                }
                None => vault.create_item(
                    cid,
                    &ilabel,
                    if item_type.is_empty() {
                        "org.freedesktop.Secret.Generic"
                    } else {
                        &item_type
                    },
                    "text/plain",
                    &secret,
                    &attrs,
                )?,
            };
            let _ = id;
            total += 1;
        }
        println!("imported collection {label:?} -> {slug:?}");
    }
    println!("done: {total} item(s) imported from the running daemon");
    Ok(())
}

fn check(cond: bool, ok: &str, warn: &str) {
    if cond {
        println!("[ ok ] {ok}");
    } else {
        println!("[WARN] {warn}");
    }
}

fn cmd_doctor(cli: &Cli) -> Result<()> {
    let vault_path = cli.vault.clone().unwrap_or_else(default_vault_path);
    println!("okring doctor");
    println!("vault: {}", vault_path.display());

    if let Some(dir) = vault_path.parent() {
        check(
            dir.exists(),
            &format!("vault directory exists: {}", dir.display()),
            &format!("vault directory missing: {} (daemon has not run yet)", dir.display()),
        );
        if dir.exists() {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir)?.permissions().mode() & 0o777;
            check(
                mode == 0o700,
                &format!("vault directory permissions are 0700 ({mode:o})"),
                &format!(
                    "vault directory permissions are {mode:o}, expected 0700 (chmod 700 {})",
                    dir.display()
                ),
            );
        }
    }
    if vault_path.exists() {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&vault_path)?.permissions().mode() & 0o777;
        check(
            mode == 0o600,
            &format!("vault database permissions are 0600 ({mode:o})"),
            &format!(
                "vault database permissions are {mode:o}, expected 0600 (chmod 600 {})",
                vault_path.display()
            ),
        );
    }

    let keyrings = default_keyrings_dir();
    if keyrings.is_dir() {
        println!("[ ok ] legacy gnome-keyring directory found: {} (import with import-gnome-keyring)", keyrings.display());
    } else {
        println!("[ ok ] no legacy gnome-keyring directory (nothing to import)");
    }

    let sock = std::env::var("SSH_AUTH_SOCK").unwrap_or_default();
    if sock.is_empty() {
        println!("[WARN] SSH_AUTH_SOCK is not set; enable an agent with: systemctl --user enable --now ssh-agent.service");
    } else if sock.contains("/keyring/") {
        println!(
            "[WARN] SSH_AUTH_SOCK points at a gnome-keyring socket ({sock}); \
             switch with: systemctl --user enable --now ssh-agent.service"
        );
    } else {
        println!("[ ok ] SSH_AUTH_SOCK points to {sock}");
    }

    let unit_dir = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let unit = PathBuf::from(unit_dir).join(".config/systemd/user/okringd.service");
    check(
        unit.exists(),
        &format!("systemd user unit installed: {}", unit.display()),
        &format!("systemd user unit not found at {} (see install.sh)", unit.display()),
    );

    let dbus_service = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join(".local/share/dbus-1/services/org.freedesktop.secrets.service");
    check(
        dbus_service.exists(),
        &format!("D-Bus activation file installed: {}", dbus_service.display()),
        &format!("D-Bus activation file not found at {}", dbus_service.display()),
    );

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let daemon_up = rt.block_on(async {
        match zbus::Connection::session().await {
            Ok(conn) => match zbus::fdo::DBusProxy::new(&conn).await {
                Ok(p) => p
                    .get_name_owner(zbus::names::BusName::try_from("org.freedesktop.secrets").expect("valid bus name"))
                    .await
                    .map(|o| !o.as_str().is_empty())
                    .unwrap_or(false),
                Err(_) => false,
            },
            Err(_) => false,
        }
    });
    check(
        daemon_up,
        "org.freedesktop.secrets is on the session bus",
        "no daemon currently owns org.freedesktop.secrets",
    );

    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Command::Status => cmd_status(&cli),
        Command::List { collection } => cmd_list(&cli, collection.as_deref()),
        Command::Get { collection, attrs } => cmd_get(&cli, collection.as_deref(), attrs),
        Command::Delete { item } => cmd_delete(&cli, item),
        Command::ImportGnomeKeyring { dir, dry_run } => {
            cmd_import_gnome_keyring(&cli, dir, *dry_run)
        }
        Command::ImportDbus => cmd_import_dbus(&cli),
        Command::Doctor => cmd_doctor(&cli),
    }
}
