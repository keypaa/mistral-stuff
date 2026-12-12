#!/usr/bin/env bash
# Roll back to gnome-keyring: stop okringd, remove overrides, restore keyrings.
set -euo pipefail

BIN_DIR="${BIN_DIR:-/usr/local/bin}"
KEYRINGS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/keyrings"

echo "== stop and disable okringd =="
systemctl --user disable --now okringd.service 2>/dev/null || true

echo "== remove D-Bus activation override =="
rm -f "$HOME/.local/share/dbus-1/services/org.freedesktop.secrets.service"

echo "== unmask gnome-keyring =="
systemctl --user unmask gnome-keyring-daemon.service gnome-keyring-daemon.socket 2>/dev/null || true
systemctl --user daemon-reload

if [ -d "$KEYRINGS_DIR" ]; then
    echo "note: vault data is preserved at ${XDG_DATA_HOME:-$HOME/.local/share}/okring/"
    echo "note: pre-cutover backups are at $KEYRINGS_DIR.backup-*"
fi

echo "== start gnome-keyring =="
systemctl --user start gnome-keyring-daemon.service 2>/dev/null \
    || echo "gnome-keyring-daemon.service not found (it will start on next login)"

echo "rollback complete. remove binaries with: rm -f $BIN_DIR/okringd $BIN_DIR/okringctl"
echo "(optional) remove vault data with: rm -rf ${XDG_DATA_HOME:-$HOME/.local/share}/okring"
