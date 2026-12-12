//! Wire types shared by the D-Bus interfaces.

use serde::{Deserialize, Serialize};
use zbus::zvariant::{OwnedObjectPath, Type};

#[derive(Debug, Clone, Type, Serialize, Deserialize)]
#[zvariant(signature = "(oayays)")]
pub struct Secret {
    pub session: OwnedObjectPath,
    pub parameters: Vec<u8>,
    pub value: Vec<u8>,
    pub content_type: String,
}
