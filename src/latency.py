"""Warmed-up GPU/CPU inference latency profiler (p50, p95, Tier-2 throughput)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.data_splits import SafeCategoricalEncoder
from src.models import BaseThreatModel, detect_cuda_available


def _sync_cuda_if_needed(use_cuda: bool) -> None:
    if use_cuda:
        import torch

        torch.cuda.synchronize()


def profile_model_latency(
    model: BaseThreatModel,
    sample_df: pd.DataFrame,
    encoder: SafeCategoricalEncoder,
    active_classes: list[int],
    tier1_forward_fraction: float = 0.15,
    n_warmup: int = 2,
    n_batches: int = 10,
    seed: int = 11,
) -> dict[str, Any]:
    """Measure warmed-up inference latency (ms/1k txns, p50, p95, Tier-2 effective TPS)."""
    use_cuda = detect_cuda_available()
    batch_size = 1000 if use_cuda else 250
    rng = np.random.default_rng(seed)

    # Pre-sample and pre-encode batches so DataFrame/categorical encoding is excluded for ALL models
    batches = [
        sample_df.iloc[rng.integers(0, len(sample_df), size=batch_size)].reset_index(drop=True)
        for _ in range(n_warmup + n_batches)
    ]
    X_batches = [encoder.transform_numpy(b) for b in batches]
    lgb_batches = [encoder.numpy_to_lightgbm(xb) for xb in X_batches]
    cb_batches = [encoder.transform_catboost(b) for b in batches]

    for i in range(n_warmup):
        _sync_cuda_if_needed(use_cuda)
        _ = model.predict_proba(
            batches[i],
            encoder,
            active_classes,
            X_test_np=X_batches[i],
            X_test_lgb=lgb_batches[i],
            X_test_cb=cb_batches[i],
        )
        _sync_cuda_if_needed(use_cuda)

    times_ms_per_1k: list[float] = []
    for i in range(n_warmup, n_warmup + n_batches):
        _sync_cuda_if_needed(use_cuda)
        t0 = time.perf_counter()
        _ = model.predict_proba(
            batches[i],
            encoder,
            active_classes,
            X_test_np=X_batches[i],
            X_test_lgb=lgb_batches[i],
            X_test_cb=cb_batches[i],
        )
        _sync_cuda_if_needed(use_cuda)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms_per_1k.append(elapsed_ms * (1000.0 / float(batch_size)))

    arr = np.asarray(times_ms_per_1k, dtype=np.float64)
    p50_1k = float(np.median(arr))
    p95_1k = float(np.quantile(arr, 0.95))
    ms_per_txn = p50_1k / 1000.0
    raw_tps = 1000.0 / max(ms_per_txn, 1e-6)
    tier2_effective_tps = raw_tps / max(float(tier1_forward_fraction), 1e-6)

    return {
        "model": model.name,
        "hardware": "T4_GPU" if use_cuda else "CPU",
        "batch_size": int(batch_size),
        "n_batches": int(n_batches),
        "median_ms_per_1k": round(p50_1k, 2),
        "p95_ms_per_1k": round(p95_1k, 2),
        "ms_per_txn": round(ms_per_txn, 4),
        "raw_tps": round(raw_tps, 1),
        "tier2_effective_tps": round(tier2_effective_tps, 1),
    }
