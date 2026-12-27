"""Layer 2: Non-homogeneous Poisson legitimate traffic and benign edge cases."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from personas import AccountUniverse

CHANNEL_AMOUNT_PARAMS = {
    "mobile_app": (7.9, 0.78),
    "internet_banking": (9.2, 0.82),
    "card_ecom_pos": (7.4, 0.72),
    "instant_transfer_rail": (9.0, 0.85),
}

PERSONA_AMOUNT_SHIFT = {
    "salaried": 0.0,
    "sme_merchant": 0.75,
    "student": -0.65,
    "retail_general": -0.15,
}

CHANNEL_TXN_TYPES = {
    "mobile_app": (["transfer", "bill_pay", "cash_out"], [0.55, 0.30, 0.15]),
    "internet_banking": (["transfer", "bill_pay"], [0.75, 0.25]),
    "card_ecom_pos": (["ecom_purchase", "bill_pay"], [0.85, 0.15]),
    "instant_transfer_rail": (["transfer", "cash_out", "inflow"], [0.65, 0.20, 0.15]),
}


def _sample_diurnal_hours(rng: np.random.Generator, size: int) -> np.ndarray:
    """Sample realistic local hours from a 4-component diurnal mixture."""
    comp = rng.choice(4, size=size, p=[0.30, 0.35, 0.30, 0.05])
    hours = np.empty(size, dtype=float)
    m0 = comp == 0
    m1 = comp == 1
    m2 = comp == 2
    m3 = comp == 3
    hours[m0] = rng.normal(10.5, 1.5, size=int(m0.sum()))
    hours[m1] = rng.normal(15.0, 1.8, size=int(m1.sum()))
    hours[m2] = rng.normal(20.5, 1.6, size=int(m2.sum()))
    hours[m3] = rng.uniform(0.0, 24.0, size=int(m3.sum()))
    return np.mod(hours, 24.0)


def generate_legitimate_transactions(
    accounts: AccountUniverse,
    cfg: dict[str, Any],
    rng_legit: np.random.Generator,
    rng_edge: np.random.Generator,
) -> pd.DataFrame:
    """Generate coherent legitimate traffic plus 5 overlapping benign edge cases."""
    total_days = int(cfg["timeline"]["days"])
    start_ts = pd.Timestamp(cfg["timeline"]["start_date"])
    n_accounts = len(accounts.account_ids)
    channels = accounts.channel_names

    # Precompute daily calendar multipliers (Bangladesh Fri=4, Sat=5)
    day_dates = pd.date_range(start_ts, periods=total_days, freq="D")
    dow = day_dates.dayofweek.to_numpy()
    dom = day_dates.day.to_numpy()
    is_bd_weekend = (dow == 4) | (dow == 5)
    is_salary_day = (dom >= 28) | (dom <= 5)

    # Target ~117k legitimate txns for 4000 accounts (~29.3 txns/acct over 180d)
    base_daily = accounts.weekly_txn_rate / 7.0
    rate_scale = 0.72

    rows: list[dict[str, Any]] = []
    edge_cfg = cfg["benign_edge_cases"]
    p_dev_up = float(edge_cfg["device_upgrade_share"])
    p_travel = float(edge_cfg["travel_share"])
    p_spike = float(edge_cfg["festival_salary_spike_share"])
    p_split = float(edge_cfg["split_bill_micro_share"])

    seq_counter = 1

    for u in range(n_accounts):
        persona = str(accounts.personas[u])
        bal = float(accounts.initial_balance[u])
        inflow = float(accounts.monthly_inflow[u])
        c_probs = accounts.channel_probs[u]
        p_shift = PERSONA_AMOUNT_SHIFT[persona]
        is_dorm = bool(accounts.is_dormant_profile[u])
        d_start = int(accounts.dormant_start_day[u])
        d_end = int(accounts.dormant_end_day[u])
        benes = accounts.habitual_beneficiaries[u]
        b_weights = accounts.habitual_weights[u]

        # Day-by-day rate vector for account u
        lam = np.full(total_days, base_daily[u] * rate_scale, dtype=float)
        if persona == "sme_merchant":
            lam[is_bd_weekend] *= 0.65
            lam[~is_bd_weekend] *= 1.25
        elif persona in ("student", "retail_general"):
            lam[is_bd_weekend] *= 1.15
        lam[is_salary_day] *= 1.30
        if is_dorm:
            d0 = max(0, d_start - 1)
            d1 = min(total_days, d_end - 1)
            lam[d0:d1] = 0.0

        daily_counts = rng_legit.poisson(lam)
        active_days = np.flatnonzero(daily_counts > 0)
        if len(active_days) == 0:
            continue

        # Track periodic balance replenishment by month
        last_month_credited = -1

        for d_idx in active_days:
            day_num = int(d_idx) + 1
            month_idx = day_num // 30
            if month_idx > last_month_credited:
                bal += inflow * float(rng_legit.uniform(0.85, 1.15))
                last_month_credited = month_idx

            n_tx = int(daily_counts[d_idx])
            hours = np.sort(_sample_diurnal_hours(rng_legit, n_tx))
            ch_indices = rng_legit.choice(len(channels), size=n_tx, p=c_probs)

            for k in range(n_tx):
                ch = channels[int(ch_indices[k])]
                ttypes, tprobs = CHANNEL_TXN_TYPES[ch]
                txn_type = str(rng_legit.choice(ttypes, p=tprobs))
                mu_c, sig_c = CHANNEL_AMOUNT_PARAMS[ch]
                sal_mult = 1.25 if is_salary_day[d_idx] else 1.0
                amt = float(rng_legit.lognormal(mu_c + p_shift, sig_c)) * sal_mult

                # Base normal telemetry
                dev_id = str(accounts.primary_device[u])
                ip_sub = str(accounts.home_subnet[u])
                geo_dist = float(np.abs(rng_legit.normal(2.5, 3.0)))
                failed_logins = int(rng_legit.poisson(1.1)) if rng_legit.random() > 0.96 else 0
                otp_retries = int(rng_legit.poisson(1.0)) if rng_legit.random() > 0.95 else 0
                sess_dur = float(np.clip(rng_legit.lognormal(4.2, 0.55), 10.0, 900.0))
                login_to_txn = float(np.clip(rng_legit.lognormal(3.5, 0.60), 4.0, 400.0))

                if rng_legit.random() < 0.12:
                    bene_id = f"BEN_O_{int(rng_legit.integers(1, 50000)):05d}"
                else:
                    bene_id = str(rng_legit.choice(benes, p=b_weights))

                is_edge = 0
                edge_roll = rng_edge.random()
                ts_sec = float(hours[k] * 3600.0)
                ts = day_dates[d_idx] + pd.Timedelta(seconds=ts_sec)

                # Apply overlapping benign edge cases
                if edge_roll < p_dev_up:
                    is_edge = 1
                    dev_id = f"DEV_NEW_{u:05d}_{day_num}"
                    failed_logins = int(rng_edge.choice([0, 1], p=[0.65, 0.35]))
                elif edge_roll < p_dev_up + p_travel:
                    is_edge = 1
                    ip_sub = f"185.{int(rng_edge.integers(10, 240))}.{int(rng_edge.integers(1, 250))}"
                    geo_dist = float(rng_edge.uniform(120.0, 1800.0))
                    amt *= float(rng_edge.uniform(1.1, 1.8))
                elif edge_roll < p_dev_up + p_travel + p_spike:
                    is_edge = 1
                    amt *= float(rng_edge.uniform(2.5, 5.0))
                    if rng_edge.random() < 0.60:
                        bene_id = f"BEN_FEST_{int(rng_edge.integers(1, 20000)):05d}"
                elif edge_roll < p_dev_up + p_travel + p_spike + p_split:
                    # Emit 2-4 rapid small legitimate split/merchant payments
                    is_edge = 1
                    n_micro = int(rng_edge.integers(2, 5))
                    cur_seq = f"LEG_SPLIT_{seq_counter}"
                    seq_counter += 1
                    for m_i in range(n_micro):
                        m_amt = float(rng_edge.uniform(120.0, 950.0))
                        m_amt = min(m_amt, max(50.0, 0.90 * bal))
                        pre_b = max(bal, m_amt / 0.95)
                        rows.append({
                            "account_id": u,
                            "timestamp": ts + pd.Timedelta(minutes=int(m_i * rng_edge.integers(2, 6))),
                            "day_index": day_num,
                            "amount_bdt": round(m_amt, 2),
                            "pre_txn_balance": round(pre_b, 2),
                            "channel": ch,
                            "txn_type": txn_type,
                            "user_persona": persona,
                            "device_id": dev_id,
                            "ip_subnet": ip_sub,
                            "geo_distance_km": round(geo_dist, 2),
                            "failed_logins_1h": failed_logins,
                            "otp_retries": otp_retries,
                            "session_duration_sec": round(sess_dur, 1),
                            "login_to_txn_sec": round(login_to_txn, 1),
                            "beneficiary_id": bene_id,
                            "label_class": 0,
                            "label_name": "legitimate",
                            "is_attack": 0,
                            "is_benign_edge_case": 1,
                            "sequence_id": cur_seq,
                            "is_inflow_event": 0,
                            "inflow_sender_id": "",
                        })
                        bal = max(500.0, pre_b - m_amt)
                    continue

                if txn_type == "inflow":
                    amt = float(np.clip(amt, 500.0, inflow * 0.8))
                    pre_b = max(bal, 1000.0)
                    bal = pre_b + amt
                    is_inflow_ev = 1
                    inflow_sender = f"EXT_SND_{int(rng_legit.integers(1, 30000)):05d}"
                else:
                    amt = float(np.clip(amt, 50.0, max(100.0, 0.95 * bal)))
                    pre_b = max(bal, amt / 0.95)
                    bal = max(500.0, pre_b - amt)
                    is_inflow_ev = 0
                    inflow_sender = ""

                rows.append({
                    "account_id": u,
                    "timestamp": ts,
                    "day_index": day_num,
                    "amount_bdt": round(amt, 2),
                    "pre_txn_balance": round(pre_b, 2),
                    "channel": ch,
                    "txn_type": txn_type,
                    "user_persona": persona,
                    "device_id": dev_id,
                    "ip_subnet": ip_sub,
                    "geo_distance_km": round(geo_dist, 2),
                    "failed_logins_1h": failed_logins,
                    "otp_retries": otp_retries,
                    "session_duration_sec": round(sess_dur, 1),
                    "login_to_txn_sec": round(login_to_txn, 1),
                    "beneficiary_id": bene_id,
                    "label_class": 0,
                    "label_name": "legitimate",
                    "is_attack": 0,
                    "is_benign_edge_case": is_edge,
                    "sequence_id": "",
                    "is_inflow_event": is_inflow_ev,
                    "inflow_sender_id": inflow_sender,
                })

        # Benign dormant return event for dormant accounts whose quiet window ends inside 180d
        if is_dorm and d_end <= total_days and rng_edge.random() < 0.70:
            ret_day = min(total_days, d_end + int(rng_edge.integers(0, 4)))
            ts = day_dates[ret_day - 1] + pd.Timedelta(hours=float(rng_edge.uniform(9.0, 21.0)))
            ret_amt = float(np.clip(rng_edge.lognormal(8.4 + p_shift, 0.6), 300.0, 0.35 * max(bal, 3000.0)))
            pre_b = max(bal, ret_amt / 0.5)
            rows.append({
                "account_id": u,
                "timestamp": ts,
                "day_index": ret_day,
                "amount_bdt": round(ret_amt, 2),
                "pre_txn_balance": round(pre_b, 2),
                "channel": str(rng_edge.choice(channels, p=c_probs)),
                "txn_type": "bill_pay",
                "user_persona": persona,
                "device_id": str(accounts.primary_device[u]),
                "ip_subnet": str(accounts.home_subnet[u]),
                "geo_distance_km": round(float(np.abs(rng_edge.normal(3.0, 3.0))), 2),
                "failed_logins_1h": int(rng_edge.choice([0, 1], p=[0.8, 0.2])),
                "otp_retries": 0,
                "session_duration_sec": round(float(rng_edge.lognormal(4.3, 0.4)), 1),
                "login_to_txn_sec": round(float(rng_edge.lognormal(3.6, 0.5)), 1),
                "beneficiary_id": str(rng_edge.choice(benes, p=b_weights)),
                "label_class": 0,
                "label_name": "legitimate",
                "is_attack": 0,
                "is_benign_edge_case": 1,
                "sequence_id": f"LEG_DORM_RET_{u}",
                "is_inflow_event": 0,
                "inflow_sender_id": "",
            })

    return pd.DataFrame(rows)
