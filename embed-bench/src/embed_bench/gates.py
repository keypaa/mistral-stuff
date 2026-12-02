from __future__ import annotations

import subprocess

import numpy as np

from embed_bench.config import ModelSpec
from embed_bench.embed.mrl import l2_normalize

GATE1_MIN_COSINE = 0.998
GATE1_MEAN_COSINE = 0.9995
GATE1_BATCH_TOLERANCE = 1e-3
EXPECTED_COMPUTE_CAPABILITY = (12, 0)


def torch_gpu_report() -> dict:
    try:
        import torch
    except ImportError:
        return {
            "cuda_available": False,
            "compute_capability": None,
            "device": None,
        }

    available = torch.cuda.is_available()
    capability = torch.cuda.get_device_capability(0) if available else None
    return {
        "cuda_available": available,
        "compute_capability": list(capability) if capability else None,
        "device": torch.cuda.get_device_name(0) if available else None,
    }


def _vllm_available() -> bool:
    try:
        subprocess.run(["vllm", "--version"], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def run_gate0(spec: ModelSpec, expected_cc: tuple[int, int] = EXPECTED_COMPUTE_CAPABILITY) -> dict:
    gpu = torch_gpu_report()
    capability = gpu["compute_capability"]
    checks = {
        "revision_pinned": spec.revision_pinned,
        "license_class_recorded": spec.license_class in ("permissive", "non_commercial"),
        "cuda_available": gpu["cuda_available"],
        "compute_capability_matches": bool(capability) and tuple(capability) == expected_cc,
        "engine_available": True if spec.engine.name != "vllm" else _vllm_available(),
    }
    return {"model": spec.id, "gpu": gpu, "checks": checks, "passed": all(checks.values())}


def rowwise_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(l2_normalize(a) * l2_normalize(b), axis=1)


def gate1_check(
    candidate: np.ndarray,
    reference: np.ndarray,
    batch_probe: np.ndarray | None = None,
) -> dict:
    cosine = rowwise_cosine(candidate, reference)
    report = {
        "min_cosine": float(cosine.min()),
        "mean_cosine": float(cosine.mean()),
        "min_threshold": GATE1_MIN_COSINE,
        "mean_threshold": GATE1_MEAN_COSINE,
        "below_min_count": int((cosine < GATE1_MIN_COSINE).sum()),
        "n_rows": int(cosine.shape[0]),
        "passed": bool(cosine.min() >= GATE1_MIN_COSINE and cosine.mean() >= GATE1_MEAN_COSINE),
    }
    if batch_probe is not None:
        batch_cosine = rowwise_cosine(batch_probe, reference[: batch_probe.shape[0]])
        report["batch_min_cosine"] = float(batch_cosine.min())
        report["batch_mean_cosine"] = float(batch_cosine.mean())
        report["batch_tolerance"] = GATE1_BATCH_TOLERANCE
    return report


def gate1_batch_invariance(a: np.ndarray, b: np.ndarray, tolerance: float = GATE1_BATCH_TOLERANCE) -> dict:
    max_diff = float(np.max(np.abs(l2_normalize(a) - l2_normalize(b))))
    return {"max_abs_diff": max_diff, "tolerance": tolerance, "passed": max_diff <= tolerance}
