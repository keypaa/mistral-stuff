//! okring-core: storage, crypto and migration logic for the okring Secret Service daemon.

pub mod crypto;
pub mod db;
pub mod error;
pub mod gnome_keyring;
pub mod model;

pub use error::{CoreError, Result};
