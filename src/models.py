"""Unified threat model wrappers: TabPFN-3.5, TabPFN-3.5-Fast, XGB, LGBM, CatBoost."""

from __future__ import annotations

import gc
import inspect
from typing import Any

import numpy as np
import pandas as pd

from src.data_splits import CAT_FEATURE_INDICES, CATEGORICAL_FEATURES, SafeCategoricalEncoder


def compute_dampened_sample_weights(y: np.ndarray, power: float = 0.5) -> np.ndarray:
    """Dampened inverse-frequency class weights w_c ~ n_c^(-power) normalized to mean 1."""
    y = np.asarray(y, dtype=int)
    classes, counts = np.unique(y, return_counts=True)
    w_map = {int(c): float(cnt) ** (-power) for c, cnt in zip(classes, counts)}
    w = np.array([w_map[int(v)] for v in y], dtype=np.float64)
    w /= np.mean(w)
    return w


def align_proba_matrix(
    raw_proba: np.ndarray,
    fitted_classes: list[int],
    active_classes: list[int],
) -> np.ndarray:
    """Align model probabilities to the exact column order of `active_classes`."""
    raw_proba = np.asarray(raw_proba, dtype=np.float64)
    if raw_proba.ndim == 1:
        raw_proba = np.column_stack([1.0 - raw_proba, raw_proba])
    out = np.full((len(raw_proba), len(active_classes)), 1e-12, dtype=np.float64)
    pos = {int(c): idx for idx, c in enumerate(active_classes)}
    for j, c in enumerate(fitted_classes):
        if int(c) in pos and j < raw_proba.shape[1]:
            out[:, pos[int(c)]] = np.clip(raw_proba[:, j], 1e-12, 1.0)
    out /= np.sum(out, axis=1, keepdims=True)
    return out


def detect_cuda_count() -> int:
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        return 0


def detect_cuda_available() -> bool:
    return detect_cuda_count() > 0


def release_gpu_memory() -> None:
    """Aggressively free VRAM & host memory between TabPFN episodes on T4 16GB."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def prewarm_tabpfn_checkpoints(device: str = "cuda:0") -> None:
    """Download/verify TabPFN-3.5 and TabPFN-3.5-Fast weights once before spawning GPU workers."""
    import numpy as _np

    rng = _np.random.default_rng(0)
    X_tiny = rng.normal(size=(24, 6)).astype(_np.float32)
    y_tiny = _np.array([0, 1] * 12, dtype=int)
    for variant in ("v3.5", "v3.5-fast"):
        m = TabPFNThreatModel(variant=variant, seed=0, device=device, n_estimators=1)
        est = m._build_estimator()
        est.fit(X_tiny, y_tiny)
        _ = est.predict_proba(X_tiny[:4])
        del est, m
    release_gpu_memory()


class BaseThreatModel:
    """Common interface for TabPFN and GBDT baselines."""

    name: str = "base"
    uses_context_window: bool = False

    def __init__(
        self,
        seed: int = 11,
        early_stopping: int = 35,
        device: str | None = None,
        fast_smoke: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.early_stopping = int(early_stopping)
        self.device = device or ("cuda:0" if detect_cuda_available() else "cpu")
        self.fast_smoke = bool(fast_smoke)
        self.fitted_classes_: list[int] = []
        self.cls_to_idx_: dict[int, int] = {}

    def _prepare_labels(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=int)
        self.fitted_classes_ = [int(c) for c in np.sort(np.unique(y))]
        self.cls_to_idx_ = {c: i for i, c in enumerate(self.fitted_classes_)}
        return np.array([self.cls_to_idx_[int(v)] for v in y], dtype=int)

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        X_train_np: np.ndarray | None = None,
        X_val_np: np.ndarray | None = None,
    ) -> "BaseThreatModel":
        raise NotImplementedError

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
        X_test_np: np.ndarray | None = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def cleanup(self) -> None:
        if hasattr(self, "model_"):
            self.model_ = None


class TabPFNThreatModel(BaseThreatModel):
    """Wrapper for TabPFN-3.5 and TabPFN-3.5-Fast with FP16 autocast, KV-cache & GPU pinning."""

    uses_context_window = True

    def __init__(
        self,
        variant: str = "v3.5",
        seed: int = 11,
        early_stopping: int = 35,
        device: str | None = None,
        fast_smoke: bool = False,
        n_estimators: int | None = None,
    ) -> None:
        super().__init__(
            seed=seed, early_stopping=early_stopping, device=device, fast_smoke=fast_smoke
        )
        self.variant = variant
        self.name = "TabPFN-3.5-Fast" if variant == "v3.5-fast" else "TabPFN-3.5"
        if n_estimators is not None:
            self.n_estimators = int(n_estimators)
        elif variant == "v3.5-fast":
            self.n_estimators = 1 if self.fast_smoke else 2
        else:
            self.n_estimators = 2 if self.fast_smoke else 4
        self.model_: Any = None

    def _build_estimator(self) -> Any:
        from tabpfn import TabPFNClassifier

        common_kwargs: dict[str, Any] = {
            "device": self.device,
            "random_state": self.seed,
            "categorical_features_indices": CAT_FEATURE_INDICES,
            "n_estimators": self.n_estimators,
            "fit_mode": "fit_with_cache",
            "memory_saving_mode": "auto",
            "ignore_pretraining_limits": True,
        }
        if self.device.startswith("cuda"):
            # Unlocks Nvidia T4 FP16 Tensor Cores (~2x-3x faster inference vs FP32)
            common_kwargs["inference_precision"] = "autocast"

        sig = inspect.signature(TabPFNClassifier.__init__)
        valid_kwargs = {k: v for k, v in common_kwargs.items() if k in sig.parameters}

        if self.variant == "v3.5-fast":
            try:
                from tabpfn.constants import ModelVersion

                if hasattr(TabPFNClassifier, "create_default_for_version") and hasattr(
                    ModelVersion, "V3_5_FAST"
                ):
                    return TabPFNClassifier.create_default_for_version(
                        ModelVersion.V3_5_FAST, **valid_kwargs
                    )
            except Exception:
                pass
            if "model_path" in sig.parameters:
                valid_kwargs["model_path"] = "tabpfn-v3.5-fast-20260909.safetensors"
            return TabPFNClassifier(**valid_kwargs)

        return TabPFNClassifier(**valid_kwargs)

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        X_train_np: np.ndarray | None = None,
        X_val_np: np.ndarray | None = None,
    ) -> "TabPFNThreatModel":
        y_enc = self._prepare_labels(y_train)
        X_tr = X_train_np if X_train_np is not None else encoder.transform_numpy(train_df)
        self.model_ = self._build_estimator()
        self.model_.fit(X_tr, y_enc)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
        X_test_np: np.ndarray | None = None,
    ) -> np.ndarray:
        X_te = X_test_np if X_test_np is not None else encoder.transform_numpy(test_df)
        chunk_size = 8192 if self.device.startswith("cuda") else 1024
        if len(X_te) <= chunk_size:
            raw = self.model_.predict_proba(X_te)
        else:
            parts = [
                self.model_.predict_proba(X_te[i : i + chunk_size])
                for i in range(0, len(X_te), chunk_size)
            ]
            raw = np.vstack(parts)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)

    def cleanup(self) -> None:
        self.model_ = None
        release_gpu_memory()


class XGBoostThreatModel(BaseThreatModel):
    name = "XGBoost"
    uses_context_window = False

    def __init__(
        self,
        seed: int = 11,
        early_stopping: int = 35,
        device: str | None = None,
        fast_smoke: bool = False,
    ) -> None:
        super().__init__(
            seed=seed, early_stopping=early_stopping, device=device, fast_smoke=fast_smoke
        )
        self.model_: Any = None

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        X_train_np: np.ndarray | None = None,
        X_val_np: np.ndarray | None = None,
    ) -> "XGBoostThreatModel":
        from xgboost import XGBClassifier

        y_enc = self._prepare_labels(y_train)
        X_tr = X_train_np if X_train_np is not None else encoder.transform_numpy(train_df)
        sample_w = compute_dampened_sample_weights(y_enc, power=0.5)
        n_cls = len(self.fitted_classes_)

        params: dict[str, Any] = {
            "n_estimators": 250 if self.fast_smoke else 400,
            "max_depth": 6,
            "learning_rate": 0.06 if self.fast_smoke else 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "multi:softprob",
            "num_class": n_cls,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "device": self.device,
            "random_state": self.seed,
            "n_jobs": 2,
        }
        fit_kwargs: dict[str, Any] = {"sample_weight": sample_w, "verbose": False}
        if val_df is not None and y_val is not None:
            mask = np.isin(y_val, self.fitted_classes_)
            if np.any(mask):
                idx = np.flatnonzero(mask)
                X_v = (
                    X_val_np[idx]
                    if X_val_np is not None
                    else encoder.transform_numpy(val_df.iloc[idx])
                )
                y_v = np.array([self.cls_to_idx_[int(v)] for v in y_val[mask]], dtype=int)
                params["early_stopping_rounds"] = 25 if self.fast_smoke else self.early_stopping
                fit_kwargs["eval_set"] = [(X_v, y_v)]

        self.model_ = XGBClassifier(**params)
        self.model_.fit(X_tr, y_enc, **fit_kwargs)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
        X_test_np: np.ndarray | None = None,
    ) -> np.ndarray:
        X_te = X_test_np if X_test_np is not None else encoder.transform_numpy(test_df)
        raw = self.model_.predict_proba(X_te)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class LightGBMThreatModel(BaseThreatModel):
    name = "LightGBM"
    uses_context_window = False

    def __init__(
        self,
        seed: int = 11,
        early_stopping: int = 35,
        device: str | None = None,
        fast_smoke: bool = False,
    ) -> None:
        super().__init__(
            seed=seed, early_stopping=early_stopping, device=device, fast_smoke=fast_smoke
        )
        self.model_: Any = None

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        X_train_np: np.ndarray | None = None,
        X_val_np: np.ndarray | None = None,
    ) -> "LightGBMThreatModel":
        import lightgbm as lgb

        y_enc = self._prepare_labels(y_train)
        X_tr = encoder.transform_dataframe(train_df)
        sample_w = compute_dampened_sample_weights(y_enc, power=0.5)
        n_cls = len(self.fitted_classes_)

        self.model_ = lgb.LGBMClassifier(
            n_estimators=250 if self.fast_smoke else 400,
            max_depth=6,
            learning_rate=0.06 if self.fast_smoke else 0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            objective="multiclass",
            num_class=n_cls,
            random_state=self.seed,
            n_jobs=2,
            verbose=-1,
        )
        fit_kwargs: dict[str, Any] = {
            "sample_weight": sample_w,
            "categorical_feature": CATEGORICAL_FEATURES,
        }
        if val_df is not None and y_val is not None:
            mask = np.isin(y_val, self.fitted_classes_)
            if np.any(mask):
                X_v = encoder.transform_dataframe(val_df.iloc[np.flatnonzero(mask)])
                y_v = np.array([self.cls_to_idx_[int(v)] for v in y_val[mask]], dtype=int)
                fit_kwargs["eval_set"] = [(X_v, y_v)]
                es_rounds = 25 if self.fast_smoke else self.early_stopping
                fit_kwargs["callbacks"] = [lgb.early_stopping(es_rounds, verbose=False)]

        self.model_.fit(X_tr, y_enc, **fit_kwargs)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
        X_test_np: np.ndarray | None = None,
    ) -> np.ndarray:
        X_te = encoder.transform_dataframe(test_df)
        raw = self.model_.predict_proba(X_te)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class CatBoostThreatModel(BaseThreatModel):
    name = "CatBoost"
    uses_context_window = False

    def __init__(
        self,
        seed: int = 11,
        early_stopping: int = 35,
        device: str | None = None,
        fast_smoke: bool = False,
    ) -> None:
        super().__init__(
            seed=seed, early_stopping=early_stopping, device=device, fast_smoke=fast_smoke
        )
        self.model_: Any = None

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        X_train_np: np.ndarray | None = None,
        X_val_np: np.ndarray | None = None,
    ) -> "CatBoostThreatModel":
        from catboost import CatBoostClassifier, Pool

        y_enc = self._prepare_labels(y_train)
        X_tr = train_df[encoder.transform_dataframe(train_df.iloc[:1]).columns].copy()
        for col in CATEGORICAL_FEATURES:
            X_tr[col] = X_tr[col].astype(str)
        sample_w = compute_dampened_sample_weights(y_enc, power=0.5)
        train_pool = Pool(X_tr, y_enc, cat_features=CATEGORICAL_FEATURES, weight=sample_w)

        eval_pool = None
        if val_df is not None and y_val is not None:
            mask = np.isin(y_val, self.fitted_classes_)
            if np.any(mask):
                X_v = val_df.iloc[np.flatnonzero(mask)][X_tr.columns].copy()
                for col in CATEGORICAL_FEATURES:
                    X_v[col] = X_v[col].astype(str)
                y_v = np.array([self.cls_to_idx_[int(v)] for v in y_val[mask]], dtype=int)
                eval_pool = Pool(X_v, y_v, cat_features=CATEGORICAL_FEATURES)

        n_iters = 200 if self.fast_smoke else 350
        es_rounds = 25 if self.fast_smoke else self.early_stopping
        lr = 0.08 if self.fast_smoke else 0.06

        # Use GPU on T4 (~8x faster than 2-core CPU), with automatic CPU fallback
        fit_done = False
        if self.device.startswith("cuda"):
            try:
                self.model_ = CatBoostClassifier(
                    iterations=n_iters,
                    depth=6,
                    learning_rate=lr,
                    loss_function="MultiClass",
                    random_seed=self.seed,
                    task_type="GPU",
                    devices="0",
                    verbose=False,
                )
                if eval_pool is not None:
                    self.model_.fit(
                        train_pool, eval_set=eval_pool, early_stopping_rounds=es_rounds
                    )
                else:
                    self.model_.fit(train_pool)
                fit_done = True
            except Exception:
                fit_done = False

        if not fit_done:
            self.model_ = CatBoostClassifier(
                iterations=n_iters,
                depth=6,
                learning_rate=lr,
                loss_function="MultiClass",
                random_seed=self.seed,
                task_type="CPU",
                thread_count=2,
                verbose=False,
            )
            if eval_pool is not None:
                self.model_.fit(train_pool, eval_set=eval_pool, early_stopping_rounds=es_rounds)
            else:
                self.model_.fit(train_pool)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
        X_test_np: np.ndarray | None = None,
    ) -> np.ndarray:
        cols = encoder.transform_dataframe(test_df.iloc[:1]).columns
        X_te = test_df[cols].copy()
        for col in CATEGORICAL_FEATURES:
            X_te[col] = X_te[col].astype(str)
        raw = self.model_.predict_proba(X_te)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class MockCentroidThreatModel(BaseThreatModel):
    """Lightweight pure-NumPy centroid classifier strictly for --mock-models local CI tests."""

    def __init__(self, name: str, uses_ctx: bool = False, seed: int = 11) -> None:
        super().__init__(seed=seed, device="cpu")
        self.name = name
        self.uses_context_window = uses_ctx
        self.mu_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        X_train_np: np.ndarray | None = None,
        X_val_np: np.ndarray | None = None,
    ) -> "MockCentroidThreatModel":
        y_enc = self._prepare_labels(y_train)
        X = (X_train_np if X_train_np is not None else encoder.transform_numpy(train_df)).astype(
            np.float64
        )
        self.mu_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0) + 1e-6
        Xs = (X - self.mu_) / self.std_
        n_cls = len(self.fitted_classes_)
        self.centroids_ = np.vstack([np.mean(Xs[y_enc == c], axis=0) for c in range(n_cls)])
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
        X_test_np: np.ndarray | None = None,
    ) -> np.ndarray:
        X = (X_test_np if X_test_np is not None else encoder.transform_numpy(test_df)).astype(
            np.float64
        )
        Xs = (X - self.mu_) / self.std_
        dists = np.linalg.norm(Xs[:, None, :] - self.centroids_[None, :, :], axis=2)
        logits = -0.35 * dists
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        raw = exps / np.sum(exps, axis=1, keepdims=True)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class Tier1PreFilter:
    """Lightweight depth-4 LightGBM binary anomaly/risk scorer forwarding top-q% to Tier-2."""

    def __init__(self, seed: int = 11, mock: bool = False) -> None:
        self.seed = int(seed)
        self.mock = bool(mock)
        self.model_: Any = None
        self.mu_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.w_diff_: np.ndarray | None = None

    def fit(self, base_train_df: pd.DataFrame, encoder: SafeCategoricalEncoder) -> "Tier1PreFilter":
        y_bin = (base_train_df["label_class"].to_numpy(dtype=int) > 0).astype(int)
        if self.mock:
            X = encoder.transform_numpy(base_train_df).astype(np.float64)
            self.mu_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0) + 1e-6
            Xs = (X - self.mu_) / self.std_
            self.w_diff_ = np.mean(Xs[y_bin == 1], axis=0) - np.mean(Xs[y_bin == 0], axis=0)
            return self

        import lightgbm as lgb

        X_tr = encoder.transform_dataframe(base_train_df)
        self.model_ = lgb.LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.model_.fit(X_tr, y_bin, categorical_feature=CATEGORICAL_FEATURES)
        return self

    def score(self, df: pd.DataFrame, encoder: SafeCategoricalEncoder) -> np.ndarray:
        if self.mock:
            X = encoder.transform_numpy(df).astype(np.float64)
            Xs = (X - self.mu_) / self.std_
            z = Xs @ self.w_diff_
            return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        X_te = encoder.transform_dataframe(df)
        return np.asarray(self.model_.predict_proba(X_te)[:, 1], dtype=np.float64)


def create_model(
    model_name: str,
    seed: int = 11,
    early_stopping: int = 35,
    mock: bool = False,
    device: str | None = None,
    fast_smoke: bool = False,
    tabpfn_n_estimators: int | None = None,
) -> BaseThreatModel:
    if mock:
        return MockCentroidThreatModel(
            name=model_name,
            uses_ctx=model_name.startswith("TabPFN"),
            seed=seed,
        )
    if model_name == "TabPFN-3.5":
        return TabPFNThreatModel(
            variant="v3.5",
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            n_estimators=tabpfn_n_estimators,
        )
    if model_name == "TabPFN-3.5-Fast":
        return TabPFNThreatModel(
            variant="v3.5-fast",
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            n_estimators=tabpfn_n_estimators,
        )
    if model_name == "XGBoost":
        return XGBoostThreatModel(
            seed=seed, early_stopping=early_stopping, device=device, fast_smoke=fast_smoke
        )
    if model_name == "LightGBM":
        return LightGBMThreatModel(
            seed=seed, early_stopping=early_stopping, device=device, fast_smoke=fast_smoke
        )
    if model_name == "CatBoost":
        return CatBoostThreatModel(
            seed=seed, early_stopping=early_stopping, device=device, fast_smoke=fast_smoke
        )
    raise ValueError(f"Unknown model name: {model_name}")
