"""Unified threat model wrappers: TabPFN-3.5, TabPFN-3.5-Fast, XGB, LGBM, CatBoost."""

from __future__ import annotations

import gc
import inspect
import warnings
from typing import Any

import numpy as np
import pandas as pd

from src.data_splits import CAT_FEATURE_INDICES, CATEGORICAL_FEATURES, SafeCategoricalEncoder

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names.*",
    category=UserWarning,
)


def compute_dampened_sample_weights(
    y: np.ndarray, power: float = 0.75
) -> tuple[np.ndarray, dict[int, float]]:
    """
    Dampened inverse-frequency class weights w_c ~ n_c^(-power) normalized to mean 1.
    Also returns the effective training class priors `sum(w[y==c]) / sum(w)` so output
    probabilities can be Bayes-recalibrated back to true banking prevalence.
    """
    y = np.asarray(y, dtype=int)
    classes, counts = np.unique(y, return_counts=True)
    w_map = {int(c): float(cnt) ** (-power) for c, cnt in zip(classes, counts)}
    w = np.array([w_map[int(v)] for v in y], dtype=np.float64)
    w /= np.mean(w)
    total_w = float(np.sum(w))
    eff_priors = {
        int(c): float(np.sum(w[y == c]) / total_w) for c in classes
    }
    return w, eff_priors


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
        weight_power: float = 0.75,
        n_jobs: int = 2,
    ) -> None:
        self.seed = int(seed)
        self.early_stopping = int(early_stopping)
        self.device = device or ("cuda:0" if detect_cuda_available() else "cpu")
        self.fast_smoke = bool(fast_smoke)
        self.weight_power = float(weight_power)
        self.n_jobs = max(1, int(n_jobs))
        self.fitted_classes_: list[int] = []
        self.cls_to_idx_: dict[int, int] = {}
        self.effective_priors_: dict[int, float] | None = None

    def _prepare_labels(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=int)
        self.fitted_classes_ = [int(c) for c in np.sort(np.unique(y))]
        self.cls_to_idx_ = {c: i for i, c in enumerate(self.fitted_classes_)}
        return np.array([self.cls_to_idx_[int(v)] for v in y], dtype=int)

    def _can_early_stop(self, y_val: np.ndarray | None) -> bool:
        """Only early-stop on val_df if every fitted class is actually present in y_val."""
        if y_val is None or len(y_val) == 0:
            return False
        val_classes = set(int(c) for c in np.unique(y_val))
        return set(self.fitted_classes_).issubset(val_classes)

    def _compute_weights(self, y_enc: np.ndarray) -> np.ndarray:
        sample_w, eff_enc = compute_dampened_sample_weights(y_enc, power=self.weight_power)
        self.effective_priors_ = {
            self.fitted_classes_[idx]: prob for idx, prob in eff_enc.items()
        }
        return sample_w

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        encoder: SafeCategoricalEncoder,
        val_df: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        X_train_np: np.ndarray | None = None,
        X_val_np: np.ndarray | None = None,
        X_train_lgb: np.ndarray | None = None,
        X_val_lgb: np.ndarray | None = None,
        X_train_cb: pd.DataFrame | None = None,
        X_val_cb: pd.DataFrame | None = None,
    ) -> "BaseThreatModel":
        raise NotImplementedError

    def predict_proba(
        self,
        test_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        active_classes: list[int],
        X_test_np: np.ndarray | None = None,
        X_test_lgb: np.ndarray | None = None,
        X_test_cb: pd.DataFrame | None = None,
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
        chunk_size_cuda: int = 4096,
        weight_power: float = 0.75,
        n_jobs: int = 2,
    ) -> None:
        super().__init__(
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
        self.variant = variant
        self.name = "TabPFN-3.5-Fast" if variant == "v3.5-fast" else "TabPFN-3.5"
        self.chunk_size_cuda = max(512, int(chunk_size_cuda))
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
            except Exception as exc:
                print(
                    f"[WARN] ModelVersion.V3_5_FAST lookup failed ({type(exc).__name__}: {exc}); "
                    "trying fallback model_path.",
                    flush=True,
                )
            if "model_path" in sig.parameters:
                valid_kwargs["model_path"] = "tabpfn-v3.5-fast-20260909.safetensors"
            else:
                print(
                    "[WARN] TabPFNClassifier has no model_path parameter; TabPFN-3.5-Fast may load default weights.",
                    flush=True,
                )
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
        X_train_lgb: np.ndarray | None = None,
        X_val_lgb: np.ndarray | None = None,
        X_train_cb: pd.DataFrame | None = None,
        X_val_cb: pd.DataFrame | None = None,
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
        X_test_lgb: np.ndarray | None = None,
        X_test_cb: pd.DataFrame | None = None,
    ) -> np.ndarray:
        X_te = X_test_np if X_test_np is not None else encoder.transform_numpy(test_df)
        chunk_size = self.chunk_size_cuda if self.device.startswith("cuda") else 1024

        def _predict_chunked() -> np.ndarray:
            if len(X_te) <= chunk_size:
                return self.model_.predict_proba(X_te)
            parts = [
                self.model_.predict_proba(X_te[i : i + chunk_size])
                for i in range(0, len(X_te), chunk_size)
            ]
            return np.vstack(parts)

        if self.device.startswith("cuda"):
            import torch

            with torch.inference_mode():
                raw = _predict_chunked()
        else:
            raw = _predict_chunked()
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
        weight_power: float = 0.75,
        n_jobs: int = 2,
    ) -> None:
        super().__init__(
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            weight_power=weight_power,
            n_jobs=n_jobs,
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
        X_train_lgb: np.ndarray | None = None,
        X_val_lgb: np.ndarray | None = None,
        X_train_cb: pd.DataFrame | None = None,
        X_val_cb: pd.DataFrame | None = None,
    ) -> "XGBoostThreatModel":
        from xgboost import XGBClassifier

        y_enc = self._prepare_labels(y_train)
        X_tr = X_train_np if X_train_np is not None else encoder.transform_numpy(train_df)
        sample_w = self._compute_weights(y_enc)
        n_cls = len(self.fitted_classes_)

        params: dict[str, Any] = {
            "n_estimators": 220 if self.fast_smoke else 320,
            "max_depth": 6,
            "learning_rate": 0.06 if self.fast_smoke else 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1.0,
            "objective": "multi:softprob",
            "num_class": n_cls,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "device": self.device,
            "random_state": self.seed,
            "n_jobs": self.n_jobs,
        }
        fit_kwargs: dict[str, Any] = {"sample_weight": sample_w, "verbose": False}
        # Only early-stop when validation actually contains all fitted classes (avoids suppressing new waves)
        if self._can_early_stop(y_val) and (X_val_np is not None or val_df is not None):
            assert y_val is not None
            X_v = X_val_np if X_val_np is not None else encoder.transform_numpy(val_df)  # type: ignore[arg-type]
            y_v = np.array([self.cls_to_idx_[int(v)] for v in y_val], dtype=int)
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
        X_test_lgb: np.ndarray | None = None,
        X_test_cb: pd.DataFrame | None = None,
    ) -> np.ndarray:
        import xgboost as xgb

        X_te = X_test_np if X_test_np is not None else encoder.transform_numpy(test_df)
        dmat = xgb.DMatrix(X_te)
        raw = self.model_.get_booster().predict(dmat)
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
        weight_power: float = 0.75,
        n_jobs: int = 2,
    ) -> None:
        super().__init__(
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            weight_power=weight_power,
            n_jobs=n_jobs,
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
        X_train_lgb: np.ndarray | None = None,
        X_val_lgb: np.ndarray | None = None,
        X_train_cb: pd.DataFrame | None = None,
        X_val_cb: pd.DataFrame | None = None,
    ) -> "LightGBMThreatModel":
        import lightgbm as lgb

        y_enc = self._prepare_labels(y_train)
        if X_train_lgb is not None:
            X_tr = X_train_lgb
        elif X_train_np is not None:
            X_tr = encoder.numpy_to_lightgbm(X_train_np)
        else:
            X_tr = encoder.numpy_to_lightgbm(encoder.transform_numpy(train_df))

        sample_w = self._compute_weights(y_enc)
        n_cls = len(self.fitted_classes_)
        _, counts = np.unique(y_enc, return_counts=True)
        # Ensure few-shot wave classes (k=5, 10) can actually form leaves (default min_child_samples=20 blocks them!)
        min_child = max(2, min(20, int(np.min(counts)) // 2))

        self.model_ = lgb.LGBMClassifier(
            n_estimators=220 if self.fast_smoke else 320,
            max_depth=6,
            learning_rate=0.06 if self.fast_smoke else 0.05,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            force_col_wise=True,
            objective="multiclass",
            num_class=n_cls,
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        fit_kwargs: dict[str, Any] = {
            "sample_weight": sample_w,
            "categorical_feature": CAT_FEATURE_INDICES,
        }
        if self._can_early_stop(y_val) and (
            X_val_lgb is not None or X_val_np is not None or val_df is not None
        ):
            assert y_val is not None
            if X_val_lgb is not None:
                X_v = X_val_lgb
            elif X_val_np is not None:
                X_v = encoder.numpy_to_lightgbm(X_val_np)
            else:
                X_v = encoder.numpy_to_lightgbm(encoder.transform_numpy(val_df))  # type: ignore[arg-type]
            y_v = np.array([self.cls_to_idx_[int(v)] for v in y_val], dtype=int)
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
        X_test_lgb: np.ndarray | None = None,
        X_test_cb: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if X_test_lgb is not None:
            X_te = X_test_lgb
        elif X_test_np is not None:
            X_te = encoder.numpy_to_lightgbm(X_test_np)
        else:
            X_te = encoder.numpy_to_lightgbm(encoder.transform_numpy(test_df))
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
        weight_power: float = 0.75,
        n_jobs: int = 2,
    ) -> None:
        super().__init__(
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            weight_power=weight_power,
            n_jobs=n_jobs,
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
        X_train_lgb: np.ndarray | None = None,
        X_val_lgb: np.ndarray | None = None,
        X_train_cb: pd.DataFrame | None = None,
        X_val_cb: pd.DataFrame | None = None,
    ) -> "CatBoostThreatModel":
        from catboost import CatBoostClassifier, Pool

        y_enc = self._prepare_labels(y_train)
        X_tr = X_train_cb if X_train_cb is not None else encoder.transform_catboost(train_df)
        sample_w = self._compute_weights(y_enc)
        train_pool = Pool(X_tr, y_enc, cat_features=CATEGORICAL_FEATURES, weight=sample_w)

        eval_pool = None
        if self._can_early_stop(y_val) and (X_val_cb is not None or val_df is not None):
            assert y_val is not None
            X_v = X_val_cb if X_val_cb is not None else encoder.transform_catboost(val_df)  # type: ignore[arg-type]
            y_v = np.array([self.cls_to_idx_[int(v)] for v in y_val], dtype=int)
            eval_pool = Pool(X_v, y_v, cat_features=CATEGORICAL_FEATURES)

        n_iters = 200 if self.fast_smoke else 320
        es_rounds = 25 if self.fast_smoke else self.early_stopping
        lr = 0.08 if self.fast_smoke else 0.06

        # Use GPU on T4 (~8x faster than CPU), with logged CPU fallback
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
                    allow_writing_files=False,
                    verbose=False,
                )
                if eval_pool is not None:
                    self.model_.fit(
                        train_pool, eval_set=eval_pool, early_stopping_rounds=es_rounds
                    )
                else:
                    self.model_.fit(train_pool)
                fit_done = True
            except Exception as exc:
                print(
                    f"[WARN] CatBoost GPU fit failed ({type(exc).__name__}: {exc}); falling back to CPU.",
                    flush=True,
                )
                fit_done = False

        if not fit_done:
            self.model_ = CatBoostClassifier(
                iterations=n_iters,
                depth=6,
                learning_rate=lr,
                loss_function="MultiClass",
                random_seed=self.seed,
                task_type="CPU",
                thread_count=self.n_jobs,
                allow_writing_files=False,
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
        X_test_lgb: np.ndarray | None = None,
        X_test_cb: pd.DataFrame | None = None,
    ) -> np.ndarray:
        X_te = X_test_cb if X_test_cb is not None else encoder.transform_catboost(test_df)
        raw = self.model_.predict_proba(X_te)
        return align_proba_matrix(raw, self.fitted_classes_, active_classes)


class MockCentroidThreatModel(BaseThreatModel):
    """Lightweight pure-NumPy centroid classifier strictly for --mock-models local CI tests."""

    def __init__(
        self,
        name: str,
        uses_ctx: bool = False,
        seed: int = 11,
        weight_power: float = 0.75,
        n_jobs: int = 1,
    ) -> None:
        super().__init__(seed=seed, device="cpu", weight_power=weight_power, n_jobs=n_jobs)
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
        X_train_lgb: np.ndarray | None = None,
        X_val_lgb: np.ndarray | None = None,
        X_train_cb: pd.DataFrame | None = None,
        X_val_cb: pd.DataFrame | None = None,
    ) -> "MockCentroidThreatModel":
        y_enc = self._prepare_labels(y_train)
        if not self.uses_context_window:
            _ = self._compute_weights(y_enc)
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
        X_test_lgb: np.ndarray | None = None,
        X_test_cb: pd.DataFrame | None = None,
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

    def __init__(self, seed: int = 11, mock: bool = False, n_jobs: int = 2) -> None:
        self.seed = int(seed)
        self.mock = bool(mock)
        self.n_jobs = max(1, int(n_jobs))
        self.model_: Any = None
        self.mu_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.w_diff_: np.ndarray | None = None

    def fit(
        self,
        base_train_df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        X_train_np: np.ndarray | None = None,
        X_train_lgb: np.ndarray | None = None,
    ) -> "Tier1PreFilter":
        y_bin = (base_train_df["label_class"].to_numpy(dtype=int) > 0).astype(int)
        if self.mock:
            X = (X_train_np if X_train_np is not None else encoder.transform_numpy(base_train_df)).astype(
                np.float64
            )
            self.mu_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0) + 1e-6
            Xs = (X - self.mu_) / self.std_
            self.w_diff_ = np.mean(Xs[y_bin == 1], axis=0) - np.mean(Xs[y_bin == 0], axis=0)
            return self

        import lightgbm as lgb

        if X_train_lgb is not None:
            X_tr = X_train_lgb
        elif X_train_np is not None:
            X_tr = encoder.numpy_to_lightgbm(X_train_np)
        else:
            X_tr = encoder.numpy_to_lightgbm(encoder.transform_numpy(base_train_df))

        self.model_ = lgb.LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            force_col_wise=True,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        self.model_.fit(X_tr, y_bin, categorical_feature=CAT_FEATURE_INDICES)
        return self

    def score(
        self,
        df: pd.DataFrame,
        encoder: SafeCategoricalEncoder,
        X_np: np.ndarray | None = None,
        X_lgb: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.mock:
            X = (X_np if X_np is not None else encoder.transform_numpy(df)).astype(np.float64)
            Xs = (X - self.mu_) / self.std_
            z = Xs @ self.w_diff_
            return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        if X_lgb is not None:
            X_te = X_lgb
        elif X_np is not None:
            X_te = encoder.numpy_to_lightgbm(X_np)
        else:
            X_te = encoder.numpy_to_lightgbm(encoder.transform_numpy(df))
        return np.asarray(self.model_.predict_proba(X_te)[:, 1], dtype=np.float64)


def create_model(
    model_name: str,
    seed: int = 11,
    early_stopping: int = 35,
    mock: bool = False,
    device: str | None = None,
    fast_smoke: bool = False,
    tabpfn_n_estimators: int | None = None,
    tabpfn_chunk_size_cuda: int = 4096,
    weight_power: float = 0.75,
    n_jobs: int = 2,
) -> BaseThreatModel:
    if mock:
        return MockCentroidThreatModel(
            name=model_name,
            uses_ctx=model_name.startswith("TabPFN"),
            seed=seed,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
    if model_name == "TabPFN-3.5":
        return TabPFNThreatModel(
            variant="v3.5",
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            n_estimators=tabpfn_n_estimators,
            chunk_size_cuda=tabpfn_chunk_size_cuda,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
    if model_name == "TabPFN-3.5-Fast":
        return TabPFNThreatModel(
            variant="v3.5-fast",
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            n_estimators=tabpfn_n_estimators,
            chunk_size_cuda=tabpfn_chunk_size_cuda,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
    if model_name == "XGBoost":
        return XGBoostThreatModel(
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
    if model_name == "LightGBM":
        return LightGBMThreatModel(
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
    if model_name == "CatBoost":
        return CatBoostThreatModel(
            seed=seed,
            early_stopping=early_stopping,
            device=device,
            fast_smoke=fast_smoke,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
    raise ValueError(f"Unknown model name: {model_name}")
