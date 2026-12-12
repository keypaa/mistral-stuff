use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectionMeta {
    pub id: u64,
    pub slug: String,
    pub label: String,
    pub created_at: u64,
    pub modified_at: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItemMeta {
    pub id: u64,
    pub collection_id: u64,
    pub label: String,
    pub item_type: String,
    pub content_type: String,
    pub created_at: u64,
    pub modified_at: u64,
}

pub type Attributes = HashMap<String, String>;

pub const ITEM_TYPE_GENERIC: &str = "org.freedesktop.Secret.Generic";
pub const CONTENT_TYPE_DEFAULT: &str = "text/plain";

pub fn slugify(label: &str) -> String {
    let mut out = String::new();
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push_str(&format!("_{:02x}", ch as u32 & 0xff));
        }
    }
    if out.is_empty() {
        out = "collection".into();
    }
    out
}
