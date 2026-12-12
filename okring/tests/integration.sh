#!/usr/bin/env bash
# Full integration test: runs okringd inside dbus-run-session and exercises
# secret-tool (libsecret), python-secretstorage, and the crash-torture suite.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$REPO_ROOT/target/debug/okringd"
TEST_HOME="$(mktemp -d /tmp/okring-it-XXXXXX)"
trap 'rm -rf "$TEST_HOME"' EXIT

export HOME="$TEST_HOME"
FAILURES=0

fail() {
    echo "FAIL: $1"
    FAILURES=$((FAILURES + 1))
}

inside_session() {
    FAILURES=0
    "$BIN" --vault "$TEST_HOME/vault.db" 2>"$TEST_HOME/daemon.log" &
    DAEMON_PID=$!
    for _ in $(seq 1 50); do
        busctl --user status org.freedesktop.secrets >/dev/null 2>&1 && break
        sleep 0.1
    done

    echo "== secret-tool: store/lookup/search/clear =="
    echo -n "single-line" | secret-tool store --label="L1" app test value a || fail "secret-tool store"
    [ "$(secret-tool lookup app test value a)" = "single-line" ] || fail "secret-tool lookup single-line"

    printf 'line1\nline2\r\nline3\x00end' | secret-tool store --label="L2" app test value multi || fail "secret-tool store multiline"
    [ "$(secret-tool lookup app test value multi)" = "$(printf 'line1\nline2\r\nline3end')" ] || fail "secret-tool lookup multiline"
    secret-tool search --all app test >/dev/null || fail "secret-tool search"
    secret-tool clear app test value a || fail "secret-tool clear"
    [ -z "$(secret-tool lookup app test value a)" ] || fail "cleared item still found"

    echo "== python secretstorage compliance =="
    /usr/bin/python3 "$REPO_ROOT/tests/secretstorage_test.py" || fail "secretstorage compliance"

    echo "== crash-torture =="
    for i in 1 2 3; do
        echo "--- torture round $i"
        /usr/bin/python3 "$REPO_ROOT/tests/torture_test.py" 4 || fail "torture round $i"
    done

    echo "== daemon still alive? =="
    if kill -0 "$DAEMON_PID" 2>/dev/null; then
        echo "daemon survived (pid $DAEMON_PID)"
    else
        fail "daemon died during test run"
    fi

    if grep -qiE "panicked|ERROR okringd" "$TEST_HOME/daemon.log"; then
        fail "daemon log contains panics/errors:"
        cat "$TEST_HOME/daemon.log"
    fi

    kill "$DAEMON_PID" 2>/dev/null || true
    wait "$DAEMON_PID" 2>/dev/null || true

    echo "== vault integrity =="
    sqlite3 "$TEST_HOME/vault.db" "PRAGMA integrity_check;" | grep -q "^ok$" || fail "sqlite integrity check"

    if [ "$FAILURES" -eq 0 ]; then
        echo "INTEGRATION SUITE PASSED"
    else
        echo "$FAILURES FAILURES"
        exit 1
    fi
}

dbus-run-session -- env REPO_ROOT="$REPO_ROOT" BIN="$BIN" TEST_HOME="$TEST_HOME" HOME="$TEST_HOME" bash -c "$(declare -f fail inside_session); inside_session"
