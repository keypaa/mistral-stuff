//! D-Bus error types for the Secret Service daemon.

#[derive(Debug, zbus::DBusError)]
#[zbus(prefix = "org.freedesktop")]
pub enum DbusError {
    #[zbus(name = "Secret.Error.IsLocked")]
    IsLocked,
    #[zbus(name = "Secret.Error.NoSession")]
    NoSession,
    #[zbus(name = "Secret.Error.NoSuchObject")]
    NoSuchObject,
    #[zbus(name = "DBus.Error.NotSupported")]
    NotSupported(String),
    #[zbus(name = "DBus.Error.InvalidArgs")]
    InvalidArgs(String),
    #[zbus(name = "DBus.Error.Failed")]
    Failed(String),
    #[zbus(error)]
    ZBus(zbus::Error),
}


impl From<zbus::fdo::Error> for DbusError {
    fn from(e: zbus::fdo::Error) -> Self {
        DbusError::Failed(e.to_string())
    }
}

impl From<okring_core::CoreError> for DbusError {
    fn from(e: okring_core::CoreError) -> Self {
        DbusError::Failed(e.to_string())
    }
}

impl From<DbusError> for zbus::fdo::Error {
    fn from(e: DbusError) -> Self {
        match e {
            DbusError::NoSuchObject => {
                zbus::fdo::Error::UnknownObject("org.freedesktop.Secret.Error.NoSuchObject".into())
            }
            DbusError::IsLocked => {
                zbus::fdo::Error::AccessDenied("org.freedesktop.Secret.Error.IsLocked".into())
            }
            DbusError::NoSession => {
                zbus::fdo::Error::AccessDenied("org.freedesktop.Secret.Error.NoSession".into())
            }
            DbusError::NotSupported(m) => zbus::fdo::Error::NotSupported(m),
            DbusError::InvalidArgs(m) => zbus::fdo::Error::InvalidArgs(m),
            DbusError::Failed(m) => zbus::fdo::Error::Failed(m),
            DbusError::ZBus(z) => zbus::fdo::Error::from(z),
        }
    }
}
