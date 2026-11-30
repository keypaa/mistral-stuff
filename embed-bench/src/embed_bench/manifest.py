from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit(cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_dir(runs_root: Path, run_id: str) -> Path:
    run_dir = runs_root / run_id
    if run_dir.exists():
        raise FileExistsError(f"run folder {run_dir} already exists; runs are immutable, use a new run_id")
    (run_dir / "raw").mkdir(parents=True)
    return run_dir


def write_manifest(run_dir: Path, payload: dict[str, Any]) -> Path:
    target = run_dir / "manifest.json"
    if target.exists():
        raise FileExistsError("manifest.json already exists; runs are immutable")
    body = dict(payload)
    body["written_at"] = utc_now()
    body["git_commit"] = git_commit()
    target.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def quarantine_failed_run(run_dir: Path) -> Path:
    if (run_dir / "metrics.json").exists():
        return run_dir
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return run_dir.rename(run_dir.with_name(f"{run_dir.name}-failed-{stamp}"))
