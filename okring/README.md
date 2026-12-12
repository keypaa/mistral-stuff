# okring (`okringd`)

A crash-proof, memory-safe `org.freedesktop.secrets` daemon in Rust for Omarchy
(Arch Linux + Hyprland + uwsm + greetd autologin + LUKS full-disk encryption).

It replaces `gnome-keyring-daemon`'s Secret Service component with a Tokio +
`zbus` daemon that never aborts on malformed or concurrent D-Bus traffic, and
stores secrets as binary-safe SQLite BLOBs instead of the GLib INI keyfile
format that silently corrupts on multi-line secrets.

## Why

- `gnome-keyring-daemon` aborts on GLib/PKCS#11 assertion failures when
  concurrent or fast-closing clients (Electron/Chromium apps) disconnect.
  Chromium's `os_crypt` caches the failure for the process lifetime, so apps
  permanently lose keyring access until they are restarted.
- The GLib keyfile (`~/.local/share/keyrings/*.keyring`) is cleartext INI.
  Multi-line secrets (Proton VPN JSON+PEM, Ente Auth) write raw newlines into
  `secret=`, making the whole file unparseable on next boot.
- okring keeps the Omarchy security model: LUKS + `0700`/`0600` UNIX
  permissions, always-unlocked, zero login prompts. No password dialogs.

## Components

- `okringd` — the daemon (`Type=dbus`, `BusName=org.freedesktop.secrets`).
- `okringctl` — CLI: `status`, `list`, `get`, `delete`, `import-gnome-keyring`,
  `import-dbus`, `doctor`.
- `~/.local/share/okring/vault.db` — SQLite (WAL) vault, `0600`, dir `0700`.

## Compatibility

Serves every major Secret Service client ecosystem:

| Client | Notes |
|---|---|
| `libsecret` / `secret-tool` / `git-credential-libsecret` | Uses `/org/freedesktop/secrets/aliases/default` directly, DH-AES128-CBC sessions, `replace=true` dedup |
| Chromium/Electron `os_crypt` (Claude Desktop, Chrome, VS Code) | `dh-ietf1024-sha256-aes128-cbc-pkcs7`, dummy-unlock entries |
| `secret-service` / `keyring-rs` (Rust, Zed) | Fresh connection + DH session per operation, 1-tuple `GetSecret` |
| `oo7` (Rust, GNOME/COSMIC) | Strict `t` timestamps, `Item.Type` property |
| `go-keyring` (Go, `gh`) | `ReadAlias("default")`, `CreateItem`, `Unlock` |
| `secretstorage` / Python `keyring` | Lock/Unlock, alias idempotency, properties |

Session hygiene: every `Session` is bound to its creator's unique bus name and
is closed automatically when the client disconnects (`NameOwnerChanged` reaper).

## Build

```bash
cargo build --release
# binaries: target/release/okringd, target/release/okringctl
```

## Install (Omarchy cutover)

Zero pacman conflicts: `gnome-keyring` stays installed; okring overrides it at
the user level (user D-Bus service files take precedence over
`/usr/share/dbus-1/services/`, and the user unit masks the daemon).

```bash
./packaging/install.sh --dry-run   # inspect what will happen
./packaging/install.sh             # backup + build + import + mask + enable
```

The script:

1. Backs up `~/.local/share/keyrings/` to `keyrings.backup-<timestamp>`.
2. Installs `okringd`/`okringctl` to `/usr/local/bin`.
3. Installs `~/.config/systemd/user/okringd.service` and
   `~/.local/share/dbus-1/services/org.freedesktop.secrets.service`.
4. Imports existing `*.keyring` files into `vault.db`, including recovering
   multi-line secrets that GLib's keyfile parser cannot read.
5. Masks `gnome-keyring-daemon.service`/`.socket`, enables `okringd.service`.

Manual equivalent:

```bash
cargo build --release
sudo install -Dm755 target/release/okringd target/release/okringctl /usr/local/bin/
install -Dm644 packaging/okringd.service ~/.config/systemd/user/okringd.service
install -Dm644 packaging/org.freedesktop.secrets.service \
    ~/.local/share/dbus-1/services/org.freedesktop.secrets.service
okringctl import-gnome-keyring
systemctl --user mask gnome-keyring-daemon.service gnome-keyring-daemon.socket
systemctl --user daemon-reload
systemctl --user enable --now okringd.service
```

## Rollback

```bash
./packaging/uninstall.sh
```

equivalent to:

```bash
systemctl --user disable --now okringd.service
rm -f ~/.local/share/dbus-1/services/org.freedesktop.secrets.service
systemctl --user unmask gnome-keyring-daemon.service gnome-keyring-daemon.socket
systemctl --user daemon-reload
systemctl --user start gnome-keyring-daemon.service
```

Vault data at `~/.local/share/okring/` is left in place; remove it manually if
you do not plan to return.

## SSH agent

okring does not provide an SSH agent (a deliberate non-goal). If you relied on
gnome-keyring's agent, enable OpenSSH's:

```bash
systemctl --user enable --now ssh-agent.service   # or gcr-ssh-agent.socket
okringctl doctor                                  # warns about stale SSH_AUTH_SOCK
```

## CLI examples

```bash
okringctl status
okringctl list
okringctl list --collection default
okringctl get xdg:schema=chrome_libsecret_os_crypt_password_v2
okringctl get application proton value x        # positional key/value pairs
okringctl delete default/3
okringctl import-gnome-keyring --dry-run
okringctl import-dbus                            # snapshot a running daemon
okringctl doctor
```

## Architecture

- `okring-core`: SQLite vault, DH-AES session crypto (RFC 2409 group 2,
  128-byte zero-padded shared secret, HKDF-SHA256, AES-128-CBC PKCS#7),
  gnome-keyring INI parser with multi-line recovery. Pure logic, fully unit
  tested, zero daemon globals.
- `okringd`: `zbus` object tree (`Service`, `Collection`, `Item`, `Session`,
  alias mirroring), session reaper, exact `org.freedesktop.Secret.Error.*` and
  `NotSupported` error replies, no `unwrap`/`expect`/`assert` on any D-Bus
  input path.

## Testing

```bash
cargo test --workspace                 # unit tests
bash tests/integration.sh              # dbus-run-session + secret-tool +
                                       # secretstorage compliance + torture
```

The torture suite spawns dozens of concurrent clients doing DH handshakes,
create/get/delete bursts, and abrupt disconnects, then verifies zero panics,
zero leaked sessions and SQLite integrity.

## Packaging

- `packaging/PKGBUILD` — Arch package (`/usr/bin`, system user unit + D-Bus
  service; still overridden per-user by the files above when present).
- `packaging/install.sh` / `packaging/uninstall.sh` — user-level cutover.
