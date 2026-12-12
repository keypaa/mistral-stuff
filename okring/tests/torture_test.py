#!/usr/bin/env python3
"""Crash-torture test: concurrent clients, abrupt disconnects, malformed queries.

Reproduces the gnome-keyring killer patterns:
- 50 concurrent tasks doing OpenSession + CreateItem + GetSecret
- abrupt client disconnects mid-flight (sessions must be reaped, daemon must survive)
- Properties.Get/GetAll on service, alias and nonexistent item paths without a session
"""
import os
import sys
import threading

import dbus
import hashlib
import hmac

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

BUS_NAME = "org.freedesktop.secrets"
SERVICE_IFACE = "org.freedesktop.Secret.Service"
COLLECTION_IFACE = "org.freedesktop.Secret.Collection"
SERVICE_PATH = "/org/freedesktop/secrets"
DH_ALGO = "dh-ietf1024-sha256-aes128-cbc-pkcs7"

errors = []



DH_PRIME = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E3404DD"
    "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE65381FFFFFFFFFFFFFFFF", 16)


def pad7(data):
    n = 16 - (len(data) % 16)
    return data + bytes([n]) * n


def unpad7(data):
    n = data[-1]
    if n < 1 or n > 16 or data[-n:] != bytes([n]) * n:
        raise ValueError("bad padding")
    return data[:-n]


def aes_cbc(key, iv, data, encrypt):
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    op = cipher.encryptor() if encrypt else cipher.decryptor()
    return op.update(data) + op.finalize()


def dh_open_session(service):
    priv = int.from_bytes(os.urandom(32), "big")
    pub = pow(2, priv, DH_PRIME)
    out, spath = service.OpenSession(DH_ALGO, dbus.types.ByteArray(pub.to_bytes(128, "big")))
    server_pub = int.from_bytes(bytes(out), "big")
    shared = pow(server_pub, priv, DH_PRIME)
    ikm = shared.to_bytes(128, "big")
    prk = hmac.new(b"\x00" * 32, ikm, hashlib.sha256).digest()
    key = hmac.new(prk, b"\x01", hashlib.sha256).digest()[:16]
    return str(spath), key


def encrypt_for(session_key, plain):
    iv = os.urandom(16)
    return iv, aes_cbc(session_key, iv, pad7(plain), True)


def decrypt_from(session_key, params, value):
    return unpad7(aes_cbc(session_key, bytes(params), bytes(value), False))


def note_err(msg):
    with threading.Lock():
        errors.append(msg)


def worker(idx, rounds):
    try:
        for r in range(rounds):
            bus = dbus.bus.BusConnection(os.environ["DBUS_SESSION_BUS_ADDRESS"])
            service = dbus.Interface(
                bus.get_object(BUS_NAME, SERVICE_PATH), dbus_interface=SERVICE_IFACE
            )
            algo = DH_ALGO if (idx + r) % 2 == 0 else "plain"
            if algo == DH_ALGO:
                spath, sess_key = dh_open_session(service)
            else:
                out, spath = service.OpenSession("plain", "")
                sess_key = None

            default = service.ReadAlias("default")
            coll = dbus.Interface(
                bus.get_object(BUS_NAME, str(default)), dbus_interface=COLLECTION_IFACE
            )
            attrs = {"torture": "1", "worker": str(idx), "round": str(r)}
            payload = f"payload-{idx}-{r}".encode()
            if sess_key is not None:
                iv, enc = encrypt_for(sess_key, payload)
            else:
                iv, enc = b"", payload
            item_path, _ = coll.CreateItem(
                {
                    "org.freedesktop.Secret.Item.Label": f"T{idx}-{r}",
                    "org.freedesktop.Secret.Item.Attributes": attrs,
                },
                (spath, iv, enc, "text/plain"),
                True,
            )
            item = dbus.Interface(
                bus.get_object(BUS_NAME, str(item_path)), "org.freedesktop.Secret.Item"
            )
            got = item.GetSecret(spath)
            plain = decrypt_from(sess_key, got[1], got[2]) if sess_key is not None else bytes(got[2])
            if plain != payload:
                note_err(f"worker {idx} round {r}: payload mismatch")
            service.SearchItems({"worker": str(idx)})
            if r % 3 == 0:
                item.Delete()
            bus.close()
    except Exception as e:
        import traceback
        note_err(f"worker {idx}: {type(e).__name__}: {e}\n{traceback.format_exc()}")


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    threads = []
    for i in range(50):
        t = threading.Thread(target=worker, args=(i, rounds))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()

    # Malformed / sessionless queries.
    bus = dbus.SessionBus()
    svc_props = dbus.Interface(
        bus.get_object(BUS_NAME, SERVICE_PATH), dbus_interface=dbus.PROPERTIES_IFACE
    )
    try:
        svc_props.Get(SERVICE_IFACE, "Collections")
        ok1 = True
    except dbus.exceptions.DBusException as e:
        ok1 = False
        errors.append(f"Properties.Get on service failed: {e}")
    try:
        svc_props.Get(SERVICE_IFACE, "NoSuchProperty")
        errors.append("GetProperty on bogus property did not fail")
    except dbus.exceptions.DBusException:
        pass
    try:
        svc_props.Get(SERVICE_IFACE, "Label")
    except dbus.exceptions.DBusException as e:
        pass
    try:
        svc_props.Get(SERVICE_IFACE, "Locked")
    except dbus.exceptions.DBusException as e:
        pass
    for path in [
        "/org/freedesktop/secrets/aliases/default",
        "/org/freedesktop/secrets/collection/session",
        "/org/freedesktop/secrets/collection/default/999999",
        "/org/freedesktop/secrets/collection/nonexistent",
        "/org/freedesktop/secrets/session/s999999",
    ]:
        try:
            props = dbus.Interface(
                bus.get_object(BUS_NAME, path), dbus_interface=dbus.PROPERTIES_IFACE
            )
            props.Get("org.freedesktop.Secret.Item", "Label")
            props.Get("org.freedesktop.Secret.Collection", "Items")
            props.Get("org.freedesktop.Secret.Session", "Bogus")
        except dbus.exceptions.DBusException:
            pass
        except Exception as e:
            errors.append(f"unexpected exception for {path}: {e}")

    # Daemon must still be fully functional.
    service = dbus.Interface(
        bus.get_object(BUS_NAME, SERVICE_PATH), dbus_interface=SERVICE_IFACE
    )
    default = service.ReadAlias("default")
    if str(default) == "/":
        errors.append("daemon unhealthy: ReadAlias default returned /")
    out, spath = service.OpenSession("plain", "")
    coll = dbus.Interface(
        bus.get_object(BUS_NAME, str(default)), dbus_interface=COLLECTION_IFACE
    )
    item_path, _ = coll.CreateItem(
        {
            "org.freedesktop.Secret.Item.Label": "post-torture",
            "org.freedesktop.Secret.Item.Attributes": {"torture": "final"},
        },
        (spath, b"", b"still-alive", "text/plain"),
        True,
    )
    item = dbus.Interface(
        bus.get_object(BUS_NAME, str(item_path)), "org.freedesktop.Secret.Item"
    )
    if bytes(item.GetSecret(spath)[2]) != b"still-alive":
        errors.append("post-torture secret mismatch")
    item.Delete()

    print(f"workers completed, {len(errors)} errors")
    if errors:
        for e in errors[:20]:
            print("  ERROR:", e)
        sys.exit(1)
    print("TORTURE TEST PASSED")


if __name__ == "__main__":
    main()
