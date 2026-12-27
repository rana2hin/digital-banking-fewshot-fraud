"""Layer 1: Synthetic account population, personas, devices, and beneficiary graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class AccountUniverse:
    """Container for synthetic digital banking accounts and static attributes."""

    account_ids: np.ndarray
    personas: np.ndarray
    monthly_inflow: np.ndarray
    initial_balance: np.ndarray
    weekly_txn_rate: np.ndarray
    account_age_days: np.ndarray
    home_lat: np.ndarray
    home_lon: np.ndarray
    home_subnet: np.ndarray
    primary_device: np.ndarray
    primary_device_age: np.ndarray
    is_dormant_profile: np.ndarray
    dormant_start_day: np.ndarray
    dormant_end_day: np.ndarray
    habitual_beneficiaries: list[np.ndarray]
    habitual_weights: list[np.ndarray]
    channel_probs: np.ndarray
    channel_names: list[str]


def generate_accounts(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    fast_smoke: bool = False,
) -> AccountUniverse:
    """Generate stratified digital banking accounts matching data/config.yaml."""
    pop_cfg = cfg["population"]
    n_accounts = int(
        pop_cfg["smoke_n_accounts"] if fast_smoke else pop_cfg["n_accounts"]
    )
    total_days = int(cfg["timeline"]["days"])
    channels = list(cfg["channels"])

    persona_cfg = cfg["personas"]
    persona_names = list(persona_cfg.keys())
    persona_shares = np.array([persona_cfg[p]["share"] for p in persona_names], dtype=float)
    persona_shares /= persona_shares.sum()

    # Exact stratified allocation to keep proportions tight
    counts = np.floor(persona_shares * n_accounts).astype(int)
    counts[0] += n_accounts - int(counts.sum())
    persona_arr = np.concatenate([
        np.full(c, name, dtype=object) for name, c in zip(persona_names, counts)
    ])
    rng.shuffle(persona_arr)

    monthly_inflow = np.empty(n_accounts, dtype=float)
    initial_balance = np.empty(n_accounts, dtype=float)
    weekly_txn_rate = np.empty(n_accounts, dtype=float)
    channel_probs = np.empty((n_accounts, len(channels)), dtype=float)

    for pname in persona_names:
        mask = persona_arr == pname
        k = int(mask.sum())
        pc = persona_cfg[pname]
        monthly_inflow[mask] = np.clip(
            rng.lognormal(pc["inflow_lognormal_mu"], pc["inflow_lognormal_sigma"], size=k),
            3_000.0,
            5_000_000.0,
        )
        initial_balance[mask] = np.clip(
            rng.lognormal(pc["balance_lognormal_mu"], pc["balance_lognormal_sigma"], size=k),
            2_500.0,
            8_000_000.0,
        )
        weekly_txn_rate[mask] = np.clip(
            rng.gamma(pc["txn_rate_gamma_shape"], pc["txn_rate_gamma_scale"], size=k),
            0.35,
            8.0,
        )
        cmix = np.array([pc["channel_mix"][c] for c in channels], dtype=float)
        cmix /= cmix.sum()
        channel_probs[mask] = cmix

    account_age_days = np.clip(rng.gamma(2.5, 180.0, size=n_accounts), 15.0, 2500.0)

    # Home divisions & geographic coordinates (~4 km Gaussian jitter)
    divs = cfg["divisions"]
    div_shares = np.array([d["share"] for d in divs], dtype=float)
    div_shares /= div_shares.sum()
    div_idx = rng.choice(len(divs), size=n_accounts, p=div_shares)
    base_lat = np.array([divs[i]["lat"] for i in div_idx], dtype=float)
    base_lon = np.array([divs[i]["lon"] for i in div_idx], dtype=float)
    # 1 deg lat ~ 111 km -> 4 km ~ 0.036 deg
    home_lat = base_lat + rng.normal(0.0, 0.036, size=n_accounts)
    home_lon = base_lon + rng.normal(0.0, 0.036, size=n_accounts)
    home_subnet = np.array([
        f"103.{div_idx[i] + 10}.{int(rng.integers(1, 250))}" for i in range(n_accounts)
    ], dtype=object)

    primary_device = np.array([f"DEV_{i:05d}_0" for i in range(n_accounts)], dtype=object)
    primary_device_age = np.minimum(
        account_age_days,
        np.clip(rng.gamma(2.0, 120.0, size=n_accounts), 7.0, 1200.0),
    )

    # Dormant-account profiles (natural 45-120 day quiet stretches)
    dormant_share = float(pop_cfg["dormant_account_share"])
    min_dorm = int(pop_cfg["min_dormant_days"])
    max_dorm = int(pop_cfg["max_dormant_days"])
    n_dorm = int(round(dormant_share * n_accounts))
    is_dormant_profile = np.zeros(n_accounts, dtype=bool)
    dorm_indices = rng.choice(n_accounts, size=n_dorm, replace=False)
    is_dormant_profile[dorm_indices] = True

    dormant_start_day = np.full(n_accounts, -1, dtype=int)
    dormant_end_day = np.full(n_accounts, -1, dtype=int)
    for idx in dorm_indices:
        dur = int(rng.integers(min_dorm, max_dorm + 1))
        # Ensure many dormant windows extend past Day 151 for Wave 3 & benign returns
        if rng.random() < 0.65:
            low = max(10, 151 - dur)
            high = max(low + 1, min(145, total_days - min_dorm + 1))
            start_d = int(rng.integers(low, high))
        else:
            start_d = int(rng.integers(10, max(12, total_days - dur)))
        dormant_start_day[idx] = start_d
        dormant_end_day[idx] = min(total_days + 5, start_d + dur)

    # Habitual beneficiary pools (3-12 recurring payees per account, Zipf-weighted)
    habitual_beneficiaries: list[np.ndarray] = []
    habitual_weights: list[np.ndarray] = []
    for i in range(n_accounts):
        m = int(rng.integers(3, 13))
        benes = np.array([f"BEN_H_{i:05d}_{j:02d}" for j in range(m)], dtype=object)
        ranks = np.arange(1, m + 1, dtype=float)
        w = 1.0 / (ranks ** 1.3)
        w /= w.sum()
        habitual_beneficiaries.append(benes)
        habitual_weights.append(w)

    return AccountUniverse(
        account_ids=np.arange(n_accounts, dtype=int),
        personas=persona_arr,
        monthly_inflow=monthly_inflow,
        initial_balance=initial_balance,
        weekly_txn_rate=weekly_txn_rate,
        account_age_days=account_age_days,
        home_lat=home_lat,
        home_lon=home_lon,
        home_subnet=home_subnet,
        primary_device=primary_device,
        primary_device_age=primary_device_age,
        is_dormant_profile=is_dormant_profile,
        dormant_start_day=dormant_start_day,
        dormant_end_day=dormant_end_day,
        habitual_beneficiaries=habitual_beneficiaries,
        habitual_weights=habitual_weights,
        channel_probs=channel_probs,
        channel_names=channels,
    )
