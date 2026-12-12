#!/usr/bin/env python3
"""secretstorage (jeepney) compliance tests for okringd."""
import os
import sys

from jeepney import DBusAddress, new_method_call
from jeepney.io.blocking import open_dbus_connection

import secretstorage
from jeepney import DBusErrorResponse
from secretstorage.util import BUS_NAME, SERVICE_IFACE, SS_PATH
from secretstorage.util import DBusAddressWrapper

COLLECTION_IFACE = "org.freedesktop.Secret.Collection"
ITEM_IFACE = "org.freedesktop.Secret.Item"
SESSION_IFACE = "org.freedesktop.Secret.Session"
PROPS_IFACE = "org.freedesktop.DBus.Properties"

failures = []


def _err_name(e):
    if isinstance(e, DBusErrorResponse):
        return e.name
    return str(e)


def check(name, cond, extra=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {extra}" if extra and not cond else ""))
    if not cond:
        failures.append(name)


def service_call(conn, method, signature="", *args):
    service = DBusAddressWrapper(SS_PATH, SERVICE_IFACE, conn)
    return service.call(method, signature, *args)


def get_prop(conn, obj, iface, prop):
    obj_addr = DBusAddressWrapper(obj, iface, conn)
    return obj_addr.get_property(prop)


def main():
    conn = open_dbus_connection(bus="SESSION")

    # ReadAlias("default") must resolve (first boot default collection).
    default_path = str(service_call(conn, "ReadAlias", "s", "default")[0])
    check("ReadAlias default", default_path != "/")

    # Collections property non-empty and includes the session collection.
    collections = [str(p) for p in get_prop(conn, SS_PATH, SERVICE_IFACE, "Collections")]
    check("Collections non-empty", len(collections) >= 1)
    check("session collection present", any(c.endswith("/collection/session") for c in collections))

    # CreateCollection with existing alias returns the existing collection.
    coll, prompt = service_call(conn, "CreateCollection", "a{sv}s",
                                {"org.freedesktop.Secret.Collection.Label": ("s", "Default keyring")}, "default")
    check("CreateCollection alias idempotent", str(coll) == default_path, f"{coll} != {default_path}")

    # Default collection via secretstorage helper.
    collection = secretstorage.get_default_collection(conn)
    check("get_default_collection", collection is not None)
    check("collection label", collection.get_label() == "Default keyring")
    check("collection locked false", not collection.is_locked())

    # CreateItem with replace=True deduplicates (secretstorage handles DH crypto).
    attributes = {"application": "okringtest", "xdg:schema": "org.okring.Test"}
    secret = b"my secret\nwith lines\nand\x00nul"
    item = collection.create_item("Test Item", attributes, secret, replace=True)
    item2 = collection.create_item("Test Item", attributes, secret, replace=True)
    check("replace=true dedup", str(item.item_path) == str(item2.item_path),
          f"{item.item_path} != {item2.item_path}")

    check("secret roundtrip", item.get_secret() == secret)
    check("label", item.get_label() == "Test Item")
    check("attributes", dict(item.get_attributes()) == attributes)
    check("locked false", not item.is_locked())

    # Search across the service.
    found = {str(i.item_path) for i in secretstorage.search_items(conn, attributes)}
    check("SearchItems finds item", str(item.item_path) in found)
    check("SearchItems miss", len(list(secretstorage.search_items(conn, {"nonexistent-attr": "nope"}))) == 0)

    # Search within the collection.
    results = list(collection.search_items(attributes))
    check("Collection.search_items", len(results) >= 1)

    # Update via secretstorage set_secret and properties.
    item.set_secret(b"updated \x00\x01 secret")
    check("set_secret", item.get_secret() == b"updated \x00\x01 secret")
    item.set_label("Renamed Item")
    check("set_label", item.get_label() == "Renamed Item")
    new_attrs = dict(attributes, extra="1")
    item.set_attributes(new_attrs)
    check("set_attributes", dict(item.get_attributes()) == new_attrs)

    # Item timestamps are u64.
    created = get_prop(conn, item.item_path, ITEM_IFACE, "Created")
    modified = get_prop(conn, item.item_path, ITEM_IFACE, "Modified")
    check("Created/Modified types", isinstance(created, int) and isinstance(modified, int) and created > 0)

    # Lock / Unlock cycle via secretstorage.unlock_objects + raw Lock.
    service_call(conn, "Lock", "ao", [default_path])
    check("Locked after Lock", bool(get_prop(conn, default_path, COLLECTION_IFACE, "Locked")))
    check("Item Locked property", bool(get_prop(conn, item.item_path, ITEM_IFACE, "Locked")))
    unlocked, locked = service_call(conn, "SearchItems", "a{ss}", new_attrs)
    check("locked item reported locked", str(item.item_path) in {str(p) for p in locked})
    check("locked item not unlocked", str(item.item_path) not in {str(p) for p in unlocked})
    try:
        item.get_secret()
        check("GetSecret on locked raises", False)
    except secretstorage.exceptions.LockedException:
        check("GetSecret on locked raises", True)

    service_call(conn, "Unlock", "ao", [default_path])
    check("Unlocked after Unlock", not bool(get_prop(conn, default_path, COLLECTION_IFACE, "Locked")))
    check("secret readable after unlock", item.get_secret() == b"updated \x00\x01 secret")

    # Unlock with alias path transparently.
    service_call(conn, "Lock", "ao", [default_path])
    service_call(conn, "Unlock", "ao", ["/org/freedesktop/secrets/aliases/default"])
    check("Unlock via alias path", not bool(get_prop(conn, default_path, COLLECTION_IFACE, "Locked")))

    # Unknown paths in Lock/Unlock tolerated.
    service_call(conn, "Unlock", "ao", ["/org/freedesktop/secrets/collection/no_such"])
    service_call(conn, "Lock", "ao", ["/org/freedesktop/secrets/collection/no_such"])
    check("Unlock/Lock unknown path tolerated", True)

    # SetAlias / ReadAlias round trip and alias-embedded Collection interface.
    service_call(conn, "SetAlias", "so", "okring_test_alias", default_path)
    check("SetAlias/ReadAlias", str(service_call(conn, "ReadAlias", "s", "okring_test_alias")[0]) == default_path)
    alias_label = get_prop(conn, "/org/freedesktop/secrets/aliases/okring_test_alias", COLLECTION_IFACE, "Label")
    check("alias path serves Collection properties", str(alias_label) == "Default keyring")
    service_call(conn, "SetAlias", "so", "okring_test_alias", "/")
    check("SetAlias / removes alias", service_call(conn, "ReadAlias", "s", "okring_test_alias")[0] == "/")

    # Plain session + a fresh collection + raw CreateItem/GetSecret.
    out, spath = service_call(conn, "OpenSession", "sv", "plain", ("s", ""))
    check("plain session output", out == ("s", ""))
    spath = str(spath)
    check("plain session path", spath.startswith("/org/freedesktop/secrets/session/"))
    coll2, prompt = service_call(conn, "CreateCollection", "a{sv}s",
                                 {"org.freedesktop.Secret.Collection.Label": ("s", "Test Vault")}, "")
    coll2 = str(coll2)
    check("CreateCollection new", coll2.startswith("/org/freedesktop/secrets/collection/"))
    coll_addr2 = DBusAddressWrapper(coll2, COLLECTION_IFACE, conn)
    item3, prompt = coll_addr2.call(
        "CreateItem", "a{sv}(oayays)b",
        {
            "org.freedesktop.Secret.Item.Label": ("s", "X"),
            "org.freedesktop.Secret.Item.Attributes": ("a{ss}", attributes),
        },
        (spath, b"", b"plain-secret-value", "text/plain"),
        True,
    )
    item3 = str(item3)
    item_addr = DBusAddressWrapper(item3, ITEM_IFACE, conn)
    got = item_addr.call("GetSecret", "o", spath)[0]
    check("GetSecret returns 4-tuple struct", len(got) == 4)
    check("plain secret value", bytes(got[2]) == b"plain-secret-value")
    check("content type preserved", str(got[3]) == "text/plain")

    # GetSecrets on the service (with the plain session).
    secrets = service_call(conn, "GetSecrets", "aoo", [item3], spath)[0]
    check("GetSecrets returns entry", item3 in {str(k) for k in secrets})
    check("GetSecrets value", bytes(secrets[item3][2]) == b"plain-secret-value")

    # Session close; use of the closed session must fail cleanly.
    session_addr = DBusAddressWrapper(spath, SESSION_IFACE, conn)
    session_addr.call("Close", "")
    try:
        item_addr.call("GetSecret", "o", spath)
        check("closed session rejected", False)
    except Exception as e:
        check("closed session rejected", "NoSession" in str(e))

    # Delete the test collection.
    coll_addr = DBusAddressWrapper(coll2, COLLECTION_IFACE, conn)
    coll_addr.call("Delete", "")
    collections = [str(p) for p in get_prop(conn, SS_PATH, SERVICE_IFACE, "Collections")]
    check("collection deleted", coll2 not in collections)

    # Item delete.
    item.delete()
    try:
        item.get_secret()
        check("deleted item raises", False)
    except secretstorage.exceptions.ItemNotFoundException:
        check("deleted item raises", True)
    except Exception as e:
        check("deleted item raises", _err_name(e) == "org.freedesktop.DBus.Error.UnknownObject", f"{type(e).__name__}: {e}")

    # Unsupported algorithm must be NotSupported (libsecret fallback relies on this).
    try:
        service_call(conn, "OpenSession", "sv", "definitely-unsupported", ("s", ""))
        check("unsupported algorithm -> NotSupported", False)
    except Exception as e:
        check("unsupported algorithm -> NotSupported", _err_name(e) == "org.freedesktop.DBus.Error.NotSupported", f"{type(e).__name__}: {e}")

    # Invalid DH public key -> InvalidArgs, no crash.
    try:
        service_call(conn, "OpenSession", "sv",
                     "dh-ietf1024-sha256-aes128-cbc-pkcs7", ("ay", b"\x00\x01"))
        check("invalid DH key -> InvalidArgs", False)
    except Exception as e:
        check("invalid DH key -> InvalidArgs", _err_name(e) == "org.freedesktop.DBus.Error.InvalidArgs", f"{type(e).__name__}: {e}")

    # secretstorage high-level create_collection with alias (non-existent) works.
    coll3 = secretstorage.create_collection(conn, "Second Vault", "second_vault_alias")
    check("create_collection helper", str(coll3.collection_path).startswith("/org/freedesktop/secrets/collection/"))
    check("create_collection alias", str(service_call(conn, "ReadAlias", "s", "second_vault_alias")[0]) == str(coll3.collection_path))
    coll3.delete()
    check("alias removed on collection delete",
          service_call(conn, "ReadAlias", "s", "second_vault_alias")[0] == "/")

    print()
    if failures:
        print(f"{len(failures)} FAILURES: {failures}")
        sys.exit(1)
    print("ALL secretstorage COMPLIANCE TESTS PASSED")


if __name__ == "__main__":
    main()
