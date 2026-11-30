from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

REVISION_PENDING = "TODO_PIN_SHA"
_HEX40 = set("0123456789abcdef")


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EngineSpec(FrozenModel):
    name: str
    args: list[str] = []


class PromptSpec(FrozenModel):
    source: Literal["from_st_config", "explicit"] = "from_st_config"
    query: str | None = None
    document: str | None = None


class ModelSpec(FrozenModel):
    id: str
    repo: str
    revision: str = REVISION_PENDING
    license_expected: str
    license_class: Literal["permissive", "non_commercial"]
    tier: Literal["A", "B"]
    dim_native: int
    mrl_dims: list[int] = []
    max_len: int
    pooling: str
    normalize: bool = True
    prompts: PromptSpec = PromptSpec()
    st_encode_kwargs: dict[str, str] = {}
    precision: Literal["bfloat16", "float16", "fp8"] = "bfloat16"
    engine: EngineSpec

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, value: str) -> str:
        if value == REVISION_PENDING:
            return value
        if len(value) != 40 or not set(value.lower()) <= _HEX40:
            raise ValueError("revision must be a 40-char hex SHA or TODO_PIN_SHA")
        return value

    @property
    def revision_pinned(self) -> bool:
        return self.revision != REVISION_PENDING


class DatasetSpec(FrozenModel):
    id: str
    repo: str
    corpus_repo: str | None = None
    revision: str = REVISION_PENDING
    corpus_revision: str | None = None
    languages: list[str] = []
    role: str = ""


class BootstrapSpec(FrozenModel):
    resamples: int = 1000
    ci: float = 0.95
    seed: int = 20261129


class QualityRunSpec(FrozenModel):
    run_id: str
    seed: int
    models: list[str]
    datasets: list[str]
    languages_priority: list[str]
    languages_secondary: Literal["report_only"] = "report_only"
    metrics: list[str]
    search: Literal["exact_cosine_fp32"] = "exact_cosine_fp32"
    bootstrap: BootstrapSpec = BootstrapSpec()


class ThroughputDataSpec(FrozenModel):
    synthetic: Literal["random"] = "random"
    replay: str | None = None


class ThroughputRunSpec(FrozenModel):
    run_id: str
    input_tokens: list[int]
    concurrency: list[int]
    warmup: int = 3
    repeats: int = 5
    seed: int = 20261129
    data: ThroughputDataSpec = ThroughputDataSpec()
    record: list[str] = []


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_model_spec(path: str | Path) -> ModelSpec:
    return ModelSpec.model_validate(_load_yaml(Path(path)))


def load_dataset_spec(path: str | Path) -> DatasetSpec:
    return DatasetSpec.model_validate(_load_yaml(Path(path)))


def load_quality_run(path: str | Path) -> QualityRunSpec:
    return QualityRunSpec.model_validate(_load_yaml(Path(path)))


def load_throughput_run(path: str | Path) -> ThroughputRunSpec:
    return ThroughputRunSpec.model_validate(_load_yaml(Path(path)))
