"""Unified threat model wrappers: TabPFN-3.5, TabPFN-3.5-Fast, XGB, LGBM, CatBoost."""

from __future__ import annotations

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


def detect_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class BaseThreatModel:
    """Common interface for TabPFN and GBDT baselines."""

    name: str = "base"
    uses_context_window: bool = False

    def __init__(self, seed: int = 11, early_stopping: int = 40) -> None:
        self.seed = int(seed)
        self.early_stopping = int(early_stopping)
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
    ) -> "BaseThreatModel":
        raise NotImplementedError

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
    ) -> np.ndarray:
        raise NotImplementedError


class TabPFNThreatModel(BaseThreatModel):
    """Wrapper for TabPFN-3.5 and TabPFN-3.5-Fast with KV-cache and GPU auto-detect."""

    uses_context_window = True

    def __init__(
        self,
        variant: str = "v3.5",
        seed: int = 11,
        early_stopping: int = 40,
    ) -> None:
        super().__init__(seed=seed, early_stopping=early_stopping)
        self.variant = variant
        self.name = "TabPFN-3.5-Fast" if variant == "v3.5-fast" else "TabPFN-3.5"
        self.device = "cuda" if detect_cuda_available() else "cpu"
        self.model_: Any = None

    def _build_estimator(self) -> Any:
        from tabpfn import TabPFNClassifier

        common_kwargs: dict[str, Any] = {
            "device": self.device,
            "random_state": self.seed,
            "categorical_features_indices": CAT_FEATURE_INDICES,
            "fit_mode": "fit_with_cache",
            "memory_saving_mode": "auto",
            "ignore_pretraining_limits": True,
        }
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
    ) -> "TabPFNThreatModel":
        y_enc = self._prepare_labels(y_train)
        X_tr = encoder.transform_numpy(train_df)
        self.model_ = self._build_estimator()
        self.model_.fit(X_tr, y_enc)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
    ) -> np.ndarray:
        X_te = encoder.transform_numpy(test_df)
        # Chunk very large evaluation splits to keep T4 VRAM safely below 16GB
        chunk_size = 4096 if self.device == "cuda" else 1024
        if len(X_te) <= chunk_size:
            raw = self.model_.predict_proba(X_te)
        else:
            parts = [
                self.model_.predict_proba(X_te[i : i + chunk_size])
                for i in range(0, len(X_te), chunk_size)
            ]
            raw = np.vstack(parts)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class XGBoostThreatModel(BaseThreatModel):
    name = "XGBoost"
    uses_context_window = False

    def __init__(self, seed: int = 11, early_stopping: int = 40) -> None:
        super().__init__(seed=seed, early_stopping=early_stopping)
        self.model_: Any = None

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> "XGBoostThreatModel":
        from xgboost import XGBClassifier

        y_enc = self._prepare_labels(y_train)
        X_tr = encoder.transform_numpy(train_df)
        sample_w = compute_dampened_sample_weights(y_enc, power=0.5)
        n_cls = len(self.fitted_classes_)
        device = "cuda" if detect_cuda_available() else "cpu"

        params: dict[str, Any] = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "multi:softprob",
            "num_class": n_cls,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "device": device,
            "random_state": self.seed,
            "n_jobs": -1,
        }
        fit_kwargs: dict[str, Any] = {"sample_weight": sample_w, "verbose": False}
        if val_df is not None and y_val is not None:
            mask = np.isin(y_val, self.fitted_classes_)
            if np.any(mask):
                X_v = encoder.transform_numpy(val_df.iloc[np.flatnonzero(mask)])
                y_v = np.array([self.cls_to_idx_[int(v)] for v in y_val[mask]], dtype=int)
                params["early_stopping_rounds"] = self.early_stopping
                fit_kwargs["eval_set"] = [(X_v, y_v)]

        self.model_ = XGBClassifier(**params)
        self.model_.fit(X_tr, y_enc, **fit_kwargs)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
    ) -> np.ndarray:
        X_te = encoder.transform_numpy(test_df)
        raw = self.model_.predict_proba(X_te)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class LightGBMThreatModel(BaseThreatModel):
    name = "LightGBM"
    uses_context_window = False

    def __init__(self, seed: int = 11, early_stopping: int = 40) -> None:
        super().__init__(seed=seed, early_stopping=early_stopping)
        self.model_: Any = None

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LightGBMThreatModel":
        import lightgbm as lgb

        y_enc = self._prepare_labels(y_train)
        X_tr = encoder.transform_dataframe(train_df)
        sample_w = compute_dampened_sample_weights(y_enc, power=0.5)
        n_cls = len(self.fitted_classes_)

        self.model_ = lgb.LGBMClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            objective="multiclass",
            num_class=n_cls,
            random_state=self.seed,
            n_jobs=-1,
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
                fit_kwargs["callbacks"] = [lgb.early_stopping(self.early_stopping, verbose=False)]

        self.model_.fit(X_tr, y_enc, **fit_kwargs)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
    ) -> np.ndarray:
        X_te = encoder.transform_dataframe(test_df)
        raw = self.model_.predict_proba(X_te)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class CatBoostThreatModel(BaseThreatModel):
    name = "CatBoost"
    uses_context_window = False

    def __init__(self, seed: int = 11, early_stopping: int = 40) -> None:
        super().__init__(seed=seed, early_stopping=early_stopping)
        self.model_: Any = None

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> "CatBoostThreatModel":
        from catboost import CatBoostClassifier, Pool

        y_enc = self._prepare_labels(y_train)
        X_tr = train_df[encoder.transform_dataframe(train_df).columns].copy()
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

        # CPU CatBoost is fast and avoids T4 GPU MultiClass edge cases with tiny k=5 classes
        self.model_ = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            loss_function="MultiClass",
            random_seed=self.seed,
            task_type="CPU",
            thread_count=-1,
            verbose=False,
        )
        if eval_pool is not None:
            self.model_.fit(train_pool, eval_set=eval_pool, early_stopping_rounds=self.early_stopping)
        else:
            self.model_.fit(train_pool)
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
    ) -> np.ndarray:
        cols = encoder.transform_dataframe(test_df.iloc[:1]).columns
        X_te = test_df[cols].copy()
        for col in CATEGORICAL_FEATURES:
            X_te[col] = X_te[col].astype(str)
        raw = self.model_.predict_proba(X_te)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class MockCentroidThreatModel(BaseThreatModel):
    """Lightweight pure-NumPy Mahalanobis-like classifier strictly for --mock-models local CI tests."""

    def __init__(self, name: str, uses_ctx: bool = False, seed: int = 11) -> None:
        super().__init__(seed=seed)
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
    ) -> "MockCentroidThreatModel":
        y_enc = self._prepare_labels(y_train)
        X = encoder.transform_numpy(train_df).astype(np.float64)
        self.mu_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0) + 1e-6
        Xs = (X - self.mu_) / self.std_
        n_cls = len(self.fitted_classes_)
        self.centroids_ = np.vstack(
            [np.mean(Xs[y_enc == c], axis=0) for c in range(n_cls)]
        )
        return self

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
    ) -> np.ndarray:
        X = encoder.transform_numpy(test_df).astype(np.float64)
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
    early_stopping: int = 40,
    mock: bool = False,
) -> BaseThreatModel:
    if mock:
        return MockCentroidThreatModel(
            name=model_name,
            uses_ctx=model_name.startswith("TabPFN"),
            seed=seed,
        )
    if model_name == "TabPFN-3.5":
        return TabPFNThreatModel(variant="v3.5", seed=seed, early_stopping=early_stopping)
    if model_name == "TabPFN-3.5-Fast":
        return TabPFNThreatModel(variant="v3.5-fast", seed=seed, early_stopping=early_stopping)
    if model_name == "XGBoost":
        return XGBoostThreatModel(seed=seed, early_stopping=early_stopping)
    if model_name == "LightGBM":
        return LightGBMThreatModel(seed=seed, early_stopping=early_stopping)
    if model_name == "CatBoost":
        return CatBoostThreatModel(seed=seed, early_stopping=early_stopping)
    raise ValueError(f"Unknown model name: {model_name}")
