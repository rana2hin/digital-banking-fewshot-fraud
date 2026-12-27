"""Layer 4: Strictly causal rolling feature engineering (zero future leakage)."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from personas import AccountUniverse


def compute_causal_features(
    df: pd.DataFrame,
    accounts: AccountUniverse,
    rng_noise: np.random.Generator,
) -> pd.DataFrame:
    """Compute all 28 numeric + 3 categorical causal features strictly over history < t."""
    df = df.sort_values(["timestamp", "account_id"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    df["txn_id"] = np.arange(1, n + 1, dtype=np.int64)

    ts_sec = df["timestamp"].astype("int64").to_numpy() / 1e9
    acct_arr = df["account_id"].to_numpy(dtype=np.int64)
    amt_arr = df["amount_bdt"].to_numpy(dtype=float)
    pre_bal_arr = df["pre_txn_balance"].to_numpy(dtype=float)
    ch_arr = df["channel"].to_numpy()
    dev_arr = df["device_id"].to_numpy()
    ip_arr = df["ip_subnet"].to_numpy()
    bene_arr = df["beneficiary_id"].to_numpy()
    inflow_ev_arr = df["is_inflow_event"].to_numpy(dtype=np.int8)
    inflow_sender_arr = df["inflow_sender_id"].to_numpy()
    day_idx_arr = df["day_index"].to_numpy(dtype=np.int32)

    # Preallocate causal output arrays
    amount_zscore_30d = np.zeros(n, dtype=float)
    is_new_device = np.zeros(n, dtype=np.int8)
    device_age_days = np.zeros(n, dtype=float)
    is_new_ip_subnet = np.zeros(n, dtype=np.int8)
    account_age_days = np.zeros(n, dtype=float)
    days_since_last_txn = np.zeros(n, dtype=float)
    txn_count_1h = np.zeros(n, dtype=np.int32)
    txn_count_24h = np.zeros(n, dtype=np.int32)
    txn_sum_24h = np.zeros(n, dtype=float)
    small_txn_count_1h = np.zeros(n, dtype=np.int32)
    distinct_channels_24h = np.zeros(n, dtype=np.int32)
    amount_step_ratio = np.ones(n, dtype=float)
    is_new_beneficiary = np.zeros(n, dtype=np.int8)
    beneficiary_in_degree_24h = np.zeros(n, dtype=np.int32)
    pass_through_ratio_1h = np.zeros(n, dtype=float)
    inflow_to_outflow_delay_min = np.full(n, 1440.0, dtype=float)

    # Per-account causal state initialized from Layer 1 static history
    n_acct = len(accounts.account_ids)
    dev_first_seen: list[dict[str, float]] = [
        {str(accounts.primary_device[u]): -float(accounts.primary_device_age[u]) * 86400.0}
        for u in range(n_acct)
    ]
    seen_ips: list[set[str]] = [{str(accounts.home_subnet[u])} for u in range(n_acct)]
    seen_benes: list[set[str]] = [
        set(str(b) for b in accounts.habitual_beneficiaries[u]) for u in range(n_acct)
    ]

    last_ts = np.full(n_acct, np.nan, dtype=float)
    last_amt = np.full(n_acct, np.nan, dtype=float)
    last_inflow_ts = np.full(n_acct, np.nan, dtype=float)

    # Rolling deques per account
    q_30d: list[deque[tuple[float, float]]] = [deque() for _ in range(n_acct)]
    q_24h: list[deque[tuple[float, float, str]]] = [deque() for _ in range(n_acct)]
    q_1h: list[deque[tuple[float, float]]] = [deque() for _ in range(n_acct)]
    q_inflow_1h: list[deque[tuple[float, float]]] = [deque() for _ in range(n_acct)]
    q_inflow_24h_senders: list[deque[tuple[float, str]]] = [deque() for _ in range(n_acct)]

    sum_30d = np.zeros(n_acct, dtype=float)
    sumsq_30d = np.zeros(n_acct, dtype=float)
    sum_24h = np.zeros(n_acct, dtype=float)
    sum_inflow_1h = np.zeros(n_acct, dtype=float)

    t0 = ts_sec[0] if n > 0 else 0.0

    for i in range(n):
        u = int(acct_arr[i])
        t = ts_sec[i]
        amt = amt_arr[i]
        ch = str(ch_arr[i])
        dev = str(dev_arr[i])
        ip = str(ip_arr[i])
        bene = str(bene_arr[i])

        # Evict expired entries strictly < window
        cutoff_30d = t - 30.0 * 86400.0
        dq30 = q_30d[u]
        while dq30 and dq30[0][0] < cutoff_30d:
            _, old_a = dq30.popleft()
            sum_30d[u] -= old_a
            sumsq_30d[u] -= old_a * old_a

        cutoff_24h = t - 86400.0
        dq24 = q_24h[u]
        while dq24 and dq24[0][0] < cutoff_24h:
            _, old_a, _ = dq24.popleft()
            sum_24h[u] -= old_a

        cutoff_1h = t - 3600.0
        dq1 = q_1h[u]
        while dq1 and dq1[0][0] < cutoff_1h:
            dq1.popleft()

        dq_in1 = q_inflow_1h[u]
        while dq_in1 and dq_in1[0][0] < cutoff_1h:
            _, old_in = dq_in1.popleft()
            sum_inflow_1h[u] -= old_in

        dq_in24 = q_inflow_24h_senders[u]
        while dq_in24 and dq_in24[0][0] < cutoff_24h:
            dq_in24.popleft()

        # 1. Read strictly causal features (before updating state with row i)
        cnt30 = len(dq30)
        if cnt30 >= 2:
            mean30 = sum_30d[u] / cnt30
            var30 = max(0.0, (sumsq_30d[u] / cnt30) - mean30 * mean30)
            std30 = max(np.sqrt(var30), 500.0)
            amount_zscore_30d[i] = np.clip((amt - mean30) / std30, -5.0, 15.0)
        else:
            amount_zscore_30d[i] = 0.0

        dmap = dev_first_seen[u]
        if dev in dmap:
            is_new_device[i] = 0
            device_age_days[i] = max(0.0, (t - dmap[dev]) / 86400.0)
        else:
            is_new_device[i] = 1
            device_age_days[i] = 0.0

        is_new_ip_subnet[i] = 0 if ip in seen_ips[u] else 1
        account_age_days[i] = float(accounts.account_age_days[u]) + float(day_idx_arr[i])

        if np.isnan(last_ts[u]):
            days_since_last_txn[i] = float(rng_noise.uniform(1.0, 8.0))
        else:
            days_since_last_txn[i] = max(0.0, (t - last_ts[u]) / 86400.0)

        txn_count_1h[i] = len(dq1)
        txn_count_24h[i] = len(dq24)
        txn_sum_24h[i] = max(0.0, sum_24h[u])
        small_txn_count_1h[i] = sum(1 for _, a in dq1 if a <= 1000.0)
        distinct_channels_24h[i] = len({c for _, _, c in dq24} | {ch})

        if not np.isnan(last_ts[u]) and (t - last_ts[u]) <= 7200.0 and last_amt[u] > 0.0:
            amount_step_ratio[i] = np.clip(amt / max(last_amt[u], 1.0), 0.05, 25.0)
        else:
            amount_step_ratio[i] = 1.0

        is_new_beneficiary[i] = 0 if bene in seen_benes[u] else 1
        beneficiary_in_degree_24h[i] = len({s for _, s in dq_in24})

        if sum_inflow_1h[u] > 1.0:
            pass_through_ratio_1h[i] = np.clip(amt / sum_inflow_1h[u], 0.0, 2.0)
        else:
            pass_through_ratio_1h[i] = 0.0

        if not np.isnan(last_inflow_ts[u]):
            inflow_to_outflow_delay_min[i] = min(1440.0, max(0.0, (t - last_inflow_ts[u]) / 60.0))

        # 2. Update causal state with row i for strictly future rows > t
        if dev not in dmap:
            dmap[dev] = t
        seen_ips[u].add(ip)
        seen_benes[u].add(bene)

        dq30.append((t, amt))
        sum_30d[u] += amt
        sumsq_30d[u] += amt * amt

        dq24.append((t, amt, ch))
        sum_24h[u] += amt
        dq1.append((t, amt))

        if inflow_ev_arr[i] == 1:
            dq_in1.append((t, amt))
            sum_inflow_1h[u] += amt
            snd = str(inflow_sender_arr[i]) or f"SND_{i}"
            dq_in24.append((t, snd))
            last_inflow_ts[u] = t

        last_ts[u] = t
        last_amt[u] = amt

    # Assemble clean final DataFrame
    dt = df["timestamp"].dt
    hours_f = dt.hour.to_numpy(dtype=float) + dt.minute.to_numpy(dtype=float) / 60.0
    dow = dt.dayofweek.to_numpy()
    dom = dt.day.to_numpy()

    out = pd.DataFrame({
        # Metadata
        "txn_id": df["txn_id"].to_numpy(dtype=np.int64),
        "account_id": acct_arr,
        "timestamp": df["timestamp"],
        "day_index": day_idx_arr,
        # 28 Numeric Features
        "amount_bdt": amt_arr,
        "log_amount": np.log1p(amt_arr),
        "amount_to_balance_ratio": np.clip(amt_arr / np.maximum(pre_bal_arr, 1.0), 0.0, 1.02),
        "amount_zscore_user_30d": np.round(amount_zscore_30d, 4),
        "hour_sin": np.round(np.sin(2.0 * np.pi * hours_f / 24.0), 5),
        "hour_cos": np.round(np.cos(2.0 * np.pi * hours_f / 24.0), 5),
        "is_weekend": ((dow == 4) | (dow == 5)).astype(np.int8),
        "is_salary_window": ((dom >= 28) | (dom <= 5)).astype(np.int8),
        "is_new_device": is_new_device,
        "device_age_days": np.round(device_age_days, 2),
        "is_new_ip_subnet": is_new_ip_subnet,
        "geo_distance_km": df["geo_distance_km"].to_numpy(dtype=float),
        "failed_logins_1h": df["failed_logins_1h"].to_numpy(dtype=np.int32),
        "otp_retries": df["otp_retries"].to_numpy(dtype=np.int32),
        "session_duration_sec": df["session_duration_sec"].to_numpy(dtype=float),
        "login_to_txn_sec": df["login_to_txn_sec"].to_numpy(dtype=float),
        "account_age_days": np.round(account_age_days, 1),
        "days_since_last_txn": np.round(days_since_last_txn, 3),
        "txn_count_1h": txn_count_1h,
        "txn_count_24h": txn_count_24h,
        "txn_sum_24h": np.round(txn_sum_24h, 2),
        "small_txn_count_1h": small_txn_count_1h,
        "distinct_channels_24h": distinct_channels_24h,
        "amount_step_ratio": np.round(amount_step_ratio, 4),
        "is_new_beneficiary": is_new_beneficiary,
        "beneficiary_in_degree_24h": beneficiary_in_degree_24h,
        "pass_through_ratio_1h": np.round(pass_through_ratio_1h, 4),
        "inflow_to_outflow_delay_min": np.round(inflow_to_outflow_delay_min, 2),
        # 3 Categorical Features
        "channel": df["channel"].astype("category"),
        "txn_type": df["txn_type"].astype("category"),
        "user_persona": df["user_persona"].astype("category"),
        # Labels & Tracking Metadata
        "label_class": df["label_class"].to_numpy(dtype=np.int8),
        "label_name": df["label_name"].astype(str),
        "is_attack": df["is_attack"].to_numpy(dtype=np.int8),
        "is_benign_edge_case": df["is_benign_edge_case"].to_numpy(dtype=np.int8),
        "sequence_id": df["sequence_id"].astype(str),
    })

    # Mild sensor jitter on continuous timing telemetry (preserves realism)
    out["session_duration_sec"] = np.round(
        np.maximum(3.0, out["session_duration_sec"] * rng_noise.normal(1.0, 0.03, size=n)), 1
    )
    out["login_to_txn_sec"] = np.round(
        np.maximum(1.5, out["login_to_txn_sec"] * rng_noise.normal(1.0, 0.03, size=n)), 1
    )
    return out
