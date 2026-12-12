#!/usr/bin/env bash
# Install okringd for the current user and cut over from gnome-keyring.
# Usage: ./install.sh [--dry-run] [--skip-import]
set -euo pipefail

DRY_RUN=0
SKIP_IMPORT=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --skip-import) SKIP_IMPORT=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${BIN_DIR:-/usr/local/bin}"
KEYRINGS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/keyrings"
VAULT_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/okring"
BACKUP="$KEYRINGS_DIR.backup-$(date +%Y%m%d-%H%M%S)"

run() {
    echo "+ $*"
    [ "$DRY_RUN" -eq 1 ] || "$@"
}

if [ "$(id -u)" -eq 0 ]; then
    echo "refusing to run as root: this is a per-user install" >&2
    exit 1
fi

if [ ! -x "$REPO_ROOT/target/release/okringd" ]; then
    echo "building release binaries..."
    run cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml"
fi

echo "== backup =="
if [ -d "$KEYRINGS_DIR" ]; then
    run cp -a "$KEYRINGS_DIR" "$BACKUP"
    echo "backed up $KEYRINGS_DIR -> $BACKUP"
else
    echo "no existing $KEYRINGS_DIR; nothing to back up"
fi

echo "== install binaries =="
run install -Dm755 "$REPO_ROOT/target/release/okringd"  "$BIN_DIR/okringd"
run install -Dm755 "$REPO_ROOT/target/release/okringctl" "$BIN_DIR/okringctl"

echo "== systemd user unit =="
run install -Dm644 "$REPO_ROOT/packaging/okringd.service" \
    "$HOME/.config/systemd/user/okringd.service"

echo "== D-Bus activation file (user overrides system) =="
run install -Dm644 "$REPO_ROOT/packaging/org.freedesktop.secrets.service" \
    "$HOME/.local/share/dbus-1/services/org.freedesktop.secrets.service"

if [ "$SKIP_IMPORT" -eq 0 ] && [ -d "$KEYRINGS_DIR" ] && [ ! -f "$VAULT_DIR/vault.db" ]; then
    echo "== import existing gnome-keyring data (with multiline recovery) =="
    run "$BIN_DIR/okringctl" import-gnome-keyring --dir "$KEYRINGS_DIR" \
        --vault "$VAULT_DIR/vault.db"
fi

echo "== mask gnome-keyring =="
run systemctl --user mask gnome-keyring-daemon.service gnome-keyring-daemon.socket

echo "== enable okringd =="
run systemctl --user daemon-reload
run systemctl --user enable --now okringd.service

echo
echo "cutover complete. verify with:"
echo "  systemctl --user status okringd.service"
echo "  $BIN_DIR/okringctl doctor"
echo "  echo -n test | secret-tool store --label=t app ok value x && secret-tool lookup app ok value x"
echo
echo "rollback: $REPO_ROOT/packaging/uninstall.sh"
