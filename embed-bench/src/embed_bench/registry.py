from __future__ import annotations

from pathlib import Path

from embed_bench.config import DatasetSpec, ModelSpec, load_dataset_spec, load_model_spec


def _load_dir(path: Path, loader) -> dict:
    entries: dict = {}
    for config_path in sorted(path.glob("*.yaml")):
        entry = loader(config_path)
        if entry.id in entries:
            raise ValueError(f"duplicate id {entry.id!r} in {path}")
        entries[entry.id] = entry
    if not entries:
        raise ValueError(f"no configs found in {path}")
    return entries


def load_models_dir(path: Path) -> dict[str, ModelSpec]:
    return _load_dir(path, load_model_spec)


def load_datasets_dir(path: Path) -> dict[str, DatasetSpec]:
    return _load_dir(path, load_dataset_spec)
