use std::collections::HashMap;
use std::path::Path;

use crate::error::{CoreError, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyringAttribute {
    pub name: String,
    pub attr_type: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyringItem {
    pub id: String,
    pub item_type: Option<String>,
    pub display_name: String,
    pub secret: String,
    pub ctime: Option<u64>,
    pub mtime: Option<u64>,
    pub attributes: Vec<KeyringAttribute>,
    pub recovered_multiline: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyringFile {
    pub display_name: String,
    pub items: Vec<KeyringItem>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAttributeSection {
    pub item_id: String,
    pub name: String,
    pub attr_type: String,
    pub value: String,
}

fn is_known_item_key(line: &str) -> bool {
    match line.split_once('=') {
        Some((key, _)) => {
            matches!(key.trim(), "display-name" | "mtime" | "ctime" | "item-type" | "secret")
        }
        None => false,
    }
}

fn key_value<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let (k, v) = line.split_once('=')?;
    if k.trim() == key {
        Some(v.trim_start())
    } else {
        None
    }
}

fn parse_timestamp(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok()
}

pub fn parse_keyring(text: &str) -> Result<KeyringFile> {
    let mut display_name = String::new();
    let mut items: Vec<KeyringItem> = Vec::new();
    let mut attrs: Vec<ParsedAttributeSection> = Vec::new();

    let mut current_section: Option<String> = None;
    let mut in_secret = false;
    let mut recovered = false;

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix('[') {
            if let Some(section) = rest.strip_suffix(']') {
                in_secret = false;
                let section = section.to_string();
                if section == "keyring" {
                    current_section = Some(section);
                } else if let Some((item_id, _idx)) = section.split_once(':') {
                    attrs.push(ParsedAttributeSection {
                        item_id: item_id.to_string(),
                        name: String::new(),
                        attr_type: "string".into(),
                        value: String::new(),
                    });
                    current_section = Some(section);
                } else {
                    items.push(KeyringItem {
                        id: section.clone(),
                        item_type: None,
                        display_name: String::new(),
                        secret: String::new(),
                        ctime: None,
                        mtime: None,
                        attributes: Vec::new(),
                        recovered_multiline: false,
                    });
                    current_section = Some(section);
                }
                continue;
            }
        }

        match current_section.as_deref() {
            Some("keyring") => {
                if let Some(v) = key_value(line, "display-name") {
                    display_name = unescape_gkey(v);
                }
            }
            Some(section) => {
                let is_attr_section = section.contains(':');
                if is_attr_section {
                    let last = attrs
                        .last_mut()
                        .ok_or_else(|| CoreError::Parse("attribute section without entry".into()))?;
                    if let Some(v) = key_value(line, "name") {
                        last.name = unescape_gkey(v);
                    } else if let Some(v) = key_value(line, "type") {
                        last.attr_type = v.trim().to_string();
                    } else if let Some(v) = key_value(line, "value") {
                        last.value = unescape_gkey(v);
                    }
                } else if let Some(item) = items.last_mut() {
                    if in_secret {
                        if line.is_empty() || is_known_item_key(line) {
                            in_secret = false;
                        } else {
                            item.secret.push('\n');
                            item.secret.push_str(&unescape_continuation(line));
                            recovered = true;
                            item.recovered_multiline = true;
                            continue;
                        }
                    }
                    if let Some(v) = key_value(line, "display-name") {
                        item.display_name = unescape_gkey(v);
                    } else if let Some(v) = key_value(line, "secret") {
                        item.secret = unescape_gkey(v);
                        in_secret = true;
                    } else if let Some(v) = key_value(line, "item-type") {
                        item.item_type = Some(v.trim().to_string());
                    } else if let Some(v) = key_value(line, "ctime") {
                        item.ctime = parse_timestamp(v);
                    } else if let Some(v) = key_value(line, "mtime") {
                        item.mtime = parse_timestamp(v);
                    }
                }
            }
            None => {}
        }
    }
    let _ = recovered;

    let attr_map: HashMap<&str, Vec<&ParsedAttributeSection>> =
        attrs.iter().fold(HashMap::new(), |mut acc, a| {
            acc.entry(a.item_id.as_str()).or_default().push(a);
            acc
        });

    for item in &mut items {
        if let Some(list) = attr_map.get(item.id.as_str()) {
            item.attributes = list
                .iter()
                .map(|a| KeyringAttribute {
                    name: a.name.clone(),
                    attr_type: a.attr_type.clone(),
                    value: a.value.clone(),
                })
                .collect();
        }
    }

    Ok(KeyringFile { display_name, items })
}

fn unescape_gkey(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut chars = value.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('s') => out.push(' '),
                Some('\\') => out.push('\\'),
                Some('=') => out.push('='),
                Some('u') | Some('x') => {
                    let width = if c == 'u' { 4 } else { 2 };
                    let hex: String = chars.clone().take(width).collect();
                    if hex.len() == width {
                        for _ in 0..width {
                            chars.next();
                        }
                        if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                                continue;
                            }
                        }
                    }
                    out.push(c);
                }
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn unescape_continuation(value: &str) -> String {
    value.to_string()
}

pub fn import_keyring_file(path: &Path) -> Result<KeyringFile> {
    let text = std::fs::read_to_string(path)?;
    let mut parsed = parse_keyring(&text)?;
    if parsed.display_name.is_empty() {
        parsed.display_name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "keyring".into());
    }
    Ok(parsed)
}

pub fn read_default_pointer(dir: &Path) -> Option<String> {
    let content = std::fs::read_to_string(dir.join("default")).ok()?;
    let name = content.trim().to_string();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_wellformed_keyring() {
        let text = "[keyring]\ndisplay-name=Default keyring\nctime=1700000000\n\
                    [1]\nitem-type=0\ndisplay-name=GitHub\nsecret=ghp_abc123\nmtime=1700000001\nctime=1700000001\n\
                    [1:attribute0]\nname=xdg:schema\ntype=string\nvalue=org.gnome.keyring.NetworkPassword\n";
        let kr = parse_keyring(text).unwrap();
        assert_eq!(kr.display_name, "Default keyring");
        assert_eq!(kr.items.len(), 1);
        let item = &kr.items[0];
        assert_eq!(item.display_name, "GitHub");
        assert_eq!(item.secret, "ghp_abc123");
        assert_eq!(item.attributes.len(), 1);
        assert_eq!(item.attributes[0].name, "xdg:schema");
        assert!(!item.recovered_multiline);
    }

    #[test]
    fn recovers_corrupted_multiline_json_pem_secret() {
        let text = "[keyring]\ndisplay-name=Default_keyring\n\
                    [1]\nitem-type=0\ndisplay-name=Proton VPN\n\
                    secret={\n  \"username\": \"user\",\n  \"cert\": \"-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\"\n}\nmtime=1700000001\nctime=1700000001\n\
                    [2]\nitem-type=0\ndisplay-name=Ente\nsecret=plainsecret\n";
        let kr = parse_keyring(text).unwrap();
        assert_eq!(kr.items.len(), 2);
        let item = &kr.items[0];
        assert!(item.recovered_multiline);
        assert_eq!(
            item.secret,
            "{\n  \"username\": \"user\",\n  \"cert\": \"-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\"\n}"
        );
        assert_eq!(kr.items[1].secret, "plainsecret");
        assert!(!kr.items[1].recovered_multiline);
    }

    #[test]
    fn escaped_newlines_still_unescaped() {
        let text = "[1]\ndisplay-name=x\nsecret=line1\\nline2\\n";
        let kr = parse_keyring(text).unwrap();
        assert_eq!(kr.items[0].secret, "line1\nline2\n");
    }

    #[test]
    fn attributes_mapped_to_items() {
        let text = "[1]\ndisplay-name=a\nsecret=s1\n\
                    [1:attribute0]\nname=server\ntype=string\nvalue=example.com\n\
                    [1:attribute1]\nname=port\ntype=uint32\nvalue=443\n";
        let kr = parse_keyring(text).unwrap();
        let item = &kr.items[0];
        assert_eq!(item.attributes.len(), 2);
        assert_eq!(item.attributes[1].attr_type, "uint32");
        assert_eq!(item.attributes[1].value, "443");
    }
}
