import pytest
from pydantic import ValidationError

from embed_bench.config import ModelSpec, REVISION_PENDING


def _spec_dict(**overrides):
    base = {
        "id": "test-model",
        "repo": "org/model",
        "license_expected": "mit",
        "license_class": "permissive",
        "tier": "A",
        "dim_native": 1024,
        "max_len": 8192,
        "pooling": "cls",
        "engine": {"name": "vllm"},
    }
    base.update(overrides)
    return base


def test_frozen_spec_rejects_mutation():
    spec = ModelSpec.model_validate(_spec_dict())
    with pytest.raises(ValidationError):
        spec.dim_native = 512


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        ModelSpec.model_validate(_spec_dict(unexpected=1))


def test_revision_sentinel_and_hex():
    spec = ModelSpec.model_validate(_spec_dict(revision=REVISION_PENDING))
    assert not spec.revision_pinned
    spec = ModelSpec.model_validate(_spec_dict(revision="a" * 40))
    assert spec.revision_pinned


def test_revision_rejects_bad_sha():
    with pytest.raises(ValidationError):
        ModelSpec.model_validate(_spec_dict(revision="xyz"))
    with pytest.raises(ValidationError):
        ModelSpec.model_validate(_spec_dict(revision="a" * 41))


def test_load_throughput_run(tmp_path):
    from embed_bench.config import load_throughput_run

    path = tmp_path / "run.yaml"
    path.write_text(
        "run_id: t\n"
        "input_tokens: [32, 128]\n"
        "concurrency: [1, 8]\n"
    )
    run = load_throughput_run(path)
    assert run.run_id == "t"
    assert run.warmup == 3
    assert run.repeats == 5
    assert run.seed == 20261129
    assert run.data.synthetic == "random"
