"""Chronological splits, leakage-free k-shot sampling & TabPFN context builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

NUMERIC_FEATURES: list[str] = [
    "amount_bdt",
    "log_amount",
    "amount_to_balance_ratio",
    "amount_zscore_user_30d",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_salary_window",
    "is_new_device",
    "device_age_days",
    "is_new_ip_subnet",
    "geo_distance_km",
    "failed_logins_1h",
    "otp_retries",
    "session_duration_sec",
    "login_to_txn_sec",
    "account_age_days",
    "days_since_last_txn",
    "txn_count_1h",
    "txn_count_24h",
    "txn_sum_24h",
    "small_txn_count_1h",
    "distinct_channels_24h",
    "amount_step_ratio",
    "is_new_beneficiary",
    "beneficiary_in_degree_24h",
    "pass_through_ratio_1h",
    "inflow_to_outflow_delay_min",
]

CATEGORICAL_FEATURES: list[str] = [
    "channel",
    "txn_type",
    "user_persona",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CAT_FEATURE_INDICES: list[int] = list(
    range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
)

EXCLUDED_METADATA_COLS: set[str] = {
    "txn_id",
    "account_id",
    "timestamp",
    "day_index",
    "label_class",
    "label_name",
    "is_attack",
    "is_benign_edge_case",
    "sequence_id",
}


class SafeCategoricalEncoder:
    """Leakage-free ordinal encoder fitted strictly on Base Train (Days 1-75)."""

    def __init__(self, cat_cols: list[str] | None = None) -> None:
        self.cat_cols = cat_cols or list(CATEGORICAL_FEATURES)
        self.mappings_: dict[str, dict[str, int]] = {}

    def fit(self, df: pd.DataFrame) -> "SafeCategoricalEncoder":
        for col in self.cat_cols:
            uniques = sorted(df[col].astype(str).unique().tolist())
            self.mappings_[col] = {val: idx for idx, val in enumerate(uniques)}
        return self

    def transform_numpy(self, df: pd.DataFrame) -> np.ndarray:
        """Return float32 matrix of shape (N, 31) with ordinal-encoded categoricals at the end."""
        num = df[NUMERIC_FEATURES].to_numpy(dtype=np.float32, copy=True)
        cat_arrays = []
        for col in self.cat_cols:
            mp = self.mappings_[col]
            encoded = df[col].astype(str).map(mp).fillna(-1).to_numpy(dtype=np.float32)
            cat_arrays.append(encoded[:, None])
        return np.hstack([num] + cat_arrays)

    def numpy_to_lightgbm(self, X_np: np.ndarray) -> np.ndarray:
        """Convert encoder float32 NumPy matrix for LightGBM native categoricals (-1 -> NaN)."""
        X_lgb = np.array(X_np, dtype=np.float32, copy=True)
        for idx in CAT_FEATURE_INDICES:
            col = X_lgb[:, idx]
            col[col < 0] = np.nan
        return X_lgb

    def transform_catboost(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with float32 numerics and string categoricals for CatBoost."""
        out = df[NUMERIC_FEATURES].astype(np.float32).copy()
        for col in self.cat_cols:
            out[col] = df[col].astype(str)
        return out

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with numeric float32 cols and pandas category dtype for cat_cols."""
        out = df[NUMERIC_FEATURES].astype(np.float32).copy()
        for col in self.cat_cols:
            cats = list(self.mappings_[col].keys())
            out[col] = pd.Categorical(df[col].astype(str), categories=cats)
        return out


@dataclass
class WaveEpisode:
    wave_class_id: int
    wave_name: str
    k: int
    seed: int
    support_wave_df: pd.DataFrame
    eval_full_df: pd.DataFrame
    eval_72h_df: pd.DataFrame
    cutoff_ts: pd.Timestamp


def load_ledger(data_path: str) -> pd.DataFrame:
    """Load synthetic banking ledger and enforce deterministic chronological sorting."""
    df = pd.read_parquet(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    sort_cols = ["timestamp"] + [c for c in ("account_id", "txn_id") if c in df.columns]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    missing = [c for c in ALL_FEATURES + ["label_class", "day_index", "sequence_id"] if c not in df.columns]
    if missing:
        raise ValueError(f"Ledger missing required columns: {missing}")
    return df


def split_chronological(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, pd.DataFrame]]:
    """Split into Base Train (Days 1-75), Validation (Days 76-90), and Wave windows."""
    sp = cfg["splits"]
    base_end = int(sp["base_train_end_day"])
    val_end = int(sp["val_end_day"])

    base_train = df[(df["day_index"] <= base_end) & (df["label_class"].isin([0, 1, 2, 3]))].copy()
    val_df = df[
        (df["day_index"] > base_end)
        & (df["day_index"] <= val_end)
        & (df["label_class"].isin([0, 1, 2, 3]))
    ].copy()

    wave_dfs: dict[int, pd.DataFrame] = {}
    for w in sp["waves"]:
        cid = int(w["class_id"])
        sday = int(w["start_day"])
        eday = int(w["end_day"])
        wave_dfs[cid] = df[(df["day_index"] >= sday) & (df["day_index"] <= eday)].copy()

    return base_train, val_df, wave_dfs


def build_prior_wave_pool(
    df: pd.DataFrame,
    current_wave_start_day: int,
    prior_wave_ids: list[int],
    cap_per_wave: int = 50,
    seed: int = 11,
) -> pd.DataFrame:
    """Collect up to `cap_per_wave` confirmed examples from earlier waves strictly before current onset."""
    if not prior_wave_ids:
        return df.iloc[0:0].copy()
    rng = np.random.default_rng(seed)
    chunks: list[pd.DataFrame] = []
    for pid in prior_wave_ids:
        cand = df[(df["day_index"] < current_wave_start_day) & (df["label_class"] == pid)]
        if len(cand) == 0:
            continue
        if len(cand) <= cap_per_wave:
            chunks.append(cand)
        else:
            # Seeded subsample without replacement from the prior wave's confirmed history
            idx = rng.choice(len(cand), size=cap_per_wave, replace=False)
            chunks.append(cand.iloc[np.sort(idx)])
    return pd.concat(chunks, ignore_index=True) if chunks else df.iloc[0:0].copy()


def sample_k_shot_wave(
    wave_df: pd.DataFrame,
    wave_class_id: int,
    wave_name: str,
    k: int,
    seed: int,
    horizon_hours: int = 72,
) -> WaveEpisode:
    """Leakage-free k-shot sampling with strict chronological cutoff and sequence disjointness."""
    wave_df = wave_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    wave_rows = wave_df[wave_df["label_class"] == wave_class_id]
    if len(wave_rows) == 0:
        raise ValueError(f"No rows found for wave class {wave_class_id} ({wave_name}).")

    t_start = wave_rows["timestamp"].iloc[0]

    if k == 0:
        support_df = wave_df.iloc[0:0].copy()
        eval_full = wave_df[wave_df["timestamp"] >= t_start].copy()
        eval_72h = eval_full[
            eval_full["timestamp"] < t_start + pd.Timedelta(hours=horizon_hours)
        ].copy()
        return WaveEpisode(
            wave_class_id=wave_class_id,
            wave_name=wave_name,
            k=0,
            seed=seed,
            support_wave_df=support_df,
            eval_full_df=eval_full,
            eval_72h_df=eval_72h,
            cutoff_ts=t_start,
        )

    # Earliest onboarding candidate pool: first M = max(40, 2*k) chronological wave rows
    m_pool = min(len(wave_rows), max(40, 2 * k))
    cand_pool = wave_rows.iloc[:m_pool].copy()
    rng = np.random.default_rng(seed * 1009 + wave_class_id * 37 + k)

    # Sample k rows grouping by sequence_id so no attack sequence is split across support & test
    seq_ids = cand_pool["sequence_id"].astype(str).unique().tolist()
    non_empty_seqs = [s for s in seq_ids if s != ""]
    if len(non_empty_seqs) >= 2:
        rng.shuffle(non_empty_seqs)
        selected_indices: list[int] = []
        used_seqs: set[str] = set()
        for s_id in non_empty_seqs:
            seq_idx = cand_pool.index[cand_pool["sequence_id"].astype(str) == s_id].tolist()
            if len(selected_indices) + len(seq_idx) <= k:
                selected_indices.extend(seq_idx)
                used_seqs.add(s_id)
            elif len(selected_indices) < k:
                need = k - len(selected_indices)
                selected_indices.extend(seq_idx[:need])
                used_seqs.add(s_id)
                break
            if len(selected_indices) >= k:
                break
        if len(selected_indices) < k:
            rem = [i for i in cand_pool.index.tolist() if i not in set(selected_indices)]
            take = rng.choice(rem, size=min(len(rem), k - len(selected_indices)), replace=False)
            selected_indices.extend(take.tolist())
        support_df = wave_df.loc[sorted(selected_indices)].copy()
    else:
        chosen = rng.choice(cand_pool.index.to_numpy(), size=min(k, len(cand_pool)), replace=False)
        support_df = wave_df.loc[np.sort(chosen)].copy()

    t_cut = support_df["timestamp"].max()
    support_seqs = set(support_df["sequence_id"].astype(str)) - {""}

    # Hard leakage-free filter: strictly after t_cut AND sequence_id disjoint from support
    eval_mask = wave_df["timestamp"] > t_cut
    if support_seqs:
        eval_mask &= ~wave_df["sequence_id"].astype(str).isin(support_seqs)
    eval_full = wave_df[eval_mask].copy()
    eval_72h = eval_full[
        eval_full["timestamp"] <= t_cut + pd.Timedelta(hours=horizon_hours)
    ].copy()

    # Hard runtime leakage assertions
    if len(eval_full) > 0:
        assert eval_full["timestamp"].min() > t_cut, "Temporal leakage detected in eval_full!"
        if support_seqs:
            overlap = set(eval_full["sequence_id"].astype(str)) & support_seqs
            assert len(overlap) == 0, f"Sequence leakage detected: {overlap}"

    return WaveEpisode(
        wave_class_id=wave_class_id,
        wave_name=wave_name,
        k=k,
        seed=seed,
        support_wave_df=support_df,
        eval_full_df=eval_full,
        eval_72h_df=eval_72h,
        cutoff_ts=t_cut,
    )


def build_tabpfn_context(
    base_train_df: pd.DataFrame,
    prior_wave_df: pd.DataFrame,
    support_wave_df: pd.DataFrame,
    max_ctx: int = 4000,
    known_cap_per_class: int = 400,
    seed: int = 11,
    prior_wave_prevalence: dict[int, float] | None = None,
) -> tuple[pd.DataFrame, dict[int, float], dict[int, float]]:
    """
    Build stratified TabPFN context window with:
    - 100% retention of k-shot emerging wave rows
    - Up to `known_cap_per_class` most-recent rows per known attack class
    - Time-weighted legitimate sampling (60% recent 30 days, 40% earlier) preserving benign edge-case ratio
    Returns (context_df, pi_true, pi_ctx) for exact Bayes prior-odds recalibration.
    """
    rng = np.random.default_rng(seed * 733 + max_ctx)
    full_hist = pd.concat([base_train_df, prior_wave_df], ignore_index=True)

    # Estimate true banking class priors strictly causally from base_train + prior active windows
    base_counts = base_train_df["label_class"].value_counts().to_dict()
    total_base = float(len(base_train_df))
    pi_true: dict[int, float] = {
        int(c): float(cnt) / total_base for c, cnt in base_counts.items()
    }
    if len(prior_wave_df) > 0:
        for pid in sorted(int(c) for c in prior_wave_df["label_class"].unique() if c > 0):
            if prior_wave_prevalence and pid in prior_wave_prevalence:
                pi_true[pid] = float(prior_wave_prevalence[pid])
            else:
                pi_true[pid] = 0.004

    selected_parts: list[pd.DataFrame] = []

    # 1. 100% of emerging wave support rows
    if len(support_wave_df) > 0:
        selected_parts.append(support_wave_df)
        w_cid = int(support_wave_df["label_class"].iloc[0])
        # Conservative small prior for newly onboarded emerging threat (~0.4%)
        pi_true[w_cid] = 0.004

    # Renormalize pi_true cleanly to sum to 1.0
    s_pi = sum(pi_true.values())
    pi_true = {c: v / s_pi for c, v in pi_true.items()}

    # 2. Known attack classes (1, 2, 3 + prior onboarded waves)
    known_attack_classes = sorted([c for c in full_hist["label_class"].unique() if c > 0])
    for cid in known_attack_classes:
        cls_df = full_hist[full_hist["label_class"] == cid].sort_values("timestamp")
        if len(cls_df) > known_cap_per_class:
            cls_df = cls_df.iloc[-known_cap_per_class:]
        selected_parts.append(cls_df)

    used_rows = sum(len(p) for p in selected_parts)
    legit_budget = max(500, max_ctx - used_rows)

    # 3. Time-weighted legitimate sampling (60% most recent 30 days, 40% earlier)
    legit_df = full_hist[full_hist["label_class"] == 0]
    if len(legit_df) <= legit_budget:
        selected_parts.append(legit_df)
    else:
        max_day = int(legit_df["day_index"].max())
        recent_mask = legit_df["day_index"] > (max_day - 30)
        recent_legit = legit_df[recent_mask]
        older_legit = legit_df[~recent_mask]

        n_recent = min(len(recent_legit), int(round(0.60 * legit_budget)))
        n_older = min(len(older_legit), legit_budget - n_recent)
        if n_recent + n_older < legit_budget:
            rem = legit_budget - (n_recent + n_older)
            if len(recent_legit) > n_recent:
                n_recent = min(len(recent_legit), n_recent + rem)
            elif len(older_legit) > n_older:
                n_older = min(len(older_legit), n_older + rem)

        if n_recent > 0:
            idx_r = rng.choice(len(recent_legit), size=n_recent, replace=False)
            selected_parts.append(recent_legit.iloc[idx_r])
        if n_older > 0:
            idx_o = rng.choice(len(older_legit), size=n_older, replace=False)
            selected_parts.append(older_legit.iloc[idx_o])

    ctx_df = (
        pd.concat(selected_parts, ignore_index=True)
        .sort_values("timestamp", kind="mergesort")
        .reset_index(drop=True)
    )
    ctx_counts = ctx_df["label_class"].value_counts().to_dict()
    total_ctx = float(len(ctx_df))
    pi_ctx: dict[int, float] = {
        int(c): float(cnt) / total_ctx for c, cnt in ctx_counts.items()
    }
    return ctx_df, pi_true, pi_ctx
