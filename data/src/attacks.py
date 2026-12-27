"""Layer 3: Parametric multi-event attack generators (3 known + 3 unseen waves)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from personas import AccountUniverse


def _jitter(rng: np.random.Generator, val: float, std: float = 0.10) -> float:
    return float(val * np.clip(rng.normal(1.0, std), 0.70, 1.35))


def _sample_attack_day(
    rng: np.random.Generator,
    start_day: int,
    end_day: int,
    surge_first_72h: bool = False,
) -> int:
    """Sample an attack day, optionally concentrating ~25% in the first 72 hours."""
    if surge_first_72h and (end_day - start_day >= 3) and rng.random() < 0.34:
        return int(rng.integers(start_day, start_day + 3))
    return int(rng.integers(start_day, end_day + 1))


def generate_attacks(
    accounts: AccountUniverse,
    cfg: dict[str, Any],
    rng_known: np.random.Generator,
    rng_waves: np.random.Generator,
    fast_smoke: bool = False,
) -> pd.DataFrame:
    """Generate 3 known attack classes (Days 1-180) and 3 unseen emerging waves."""
    start_ts = pd.Timestamp(cfg["timeline"]["start_date"])
    total_days = int(cfg["timeline"]["days"])
    day_dates = pd.date_range(start_ts, periods=total_days, freq="D")

    n_accounts = len(accounts.account_ids)
    scale = (
        float(cfg["population"]["smoke_n_accounts"]) / float(cfg["population"]["n_accounts"])
        if fast_smoke
        else 1.0
    )
    jitter_std = float(cfg["attacks"]["jitter_std"])

    rows: list[dict[str, Any]] = []
    seq_id = 1

    # ------------------------------------------------------------------
    # KNOWN CLASS 1: known_cred_ato (Days 1-180)
    # ------------------------------------------------------------------
    c1 = cfg["attacks"]["known"]["known_cred_ato"]
    target_c1 = max(25, int(round(c1["target_txns"] * scale)))
    emitted = 0
    while emitted < target_c1:
        u = int(rng_known.integers(0, n_accounts))
        day_num = _sample_attack_day(rng_known, c1["start_day"], c1["end_day"])
        base_t = day_dates[day_num - 1] + pd.Timedelta(hours=float(rng_known.uniform(0.0, 23.5)))
        bal = float(max(accounts.initial_balance[u], 15_000.0))
        ch = str(rng_known.choice(["internet_banking", "mobile_app"], p=[0.55, 0.45]))
        dev_id = f"DEV_ATO_{seq_id}" if rng_known.random() < 0.88 else str(accounts.primary_device[u])
        ip_sub = f"194.{int(rng_known.integers(10, 240))}.{int(rng_known.integers(1, 250))}"
        geo_dist = float(np.clip(rng_known.lognormal(5.5, 0.8), 40.0, 4500.0))
        n_ev = int(rng_known.choice([1, 2], p=[0.65, 0.35]))
        cur_seq = f"ATK_ATO_{seq_id}"
        seq_id += 1
        for e in range(n_ev):
            frac = float(rng_known.uniform(0.38, 0.78)) if n_ev == 1 else float(rng_known.uniform(0.28, 0.45))
            amt = _jitter(rng_known, bal * frac, jitter_std)
            amt = float(np.clip(amt, 1500.0, 0.92 * bal))
            rows.append({
                "account_id": u,
                "timestamp": base_t + pd.Timedelta(minutes=int(e * rng_known.integers(2, 8))),
                "day_index": day_num,
                "amount_bdt": round(amt, 2),
                "pre_txn_balance": round(bal, 2),
                "channel": ch,
                "txn_type": "transfer",
                "user_persona": str(accounts.personas[u]),
                "device_id": dev_id,
                "ip_subnet": ip_sub,
                "geo_distance_km": round(geo_dist, 2),
                "failed_logins_1h": int(rng_known.poisson(2.2) + 1) if e == 0 else int(rng_known.poisson(0.8)),
                "otp_retries": int(rng_known.choice([0, 1, 2], p=[0.4, 0.4, 0.2])),
                "session_duration_sec": round(float(np.clip(rng_known.lognormal(3.4, 0.45), 8.0, 180.0)), 1),
                "login_to_txn_sec": round(float(np.clip(rng_known.lognormal(2.2, 0.45), 3.0, 45.0)), 1),
                "beneficiary_id": f"BEN_ATO_{seq_id}_{e}",
                "label_class": 1,
                "label_name": "known_cred_ato",
                "is_attack": 1,
                "is_benign_edge_case": 0,
                "sequence_id": cur_seq,
                "is_inflow_event": 0,
                "inflow_sender_id": "",
            })
            bal = max(1000.0, bal - amt)
            emitted += 1
            if emitted >= target_c1:
                break

    # ------------------------------------------------------------------
    # KNOWN CLASS 2: known_card_bin (Days 1-180)
    # ------------------------------------------------------------------
    c2 = cfg["attacks"]["known"]["known_card_bin"]
    target_c2 = max(25, int(round(c2["target_txns"] * scale)))
    emitted = 0
    while emitted < target_c2:
        u = int(rng_known.integers(0, n_accounts))
        day_num = _sample_attack_day(rng_known, c2["start_day"], c2["end_day"])
        base_t = day_dates[day_num - 1] + pd.Timedelta(hours=float(rng_known.uniform(0.0, 23.0)))
        bal = float(max(accounts.initial_balance[u], 25_000.0))
        n_probes = int(rng_known.integers(3, 6))
        ip_sub = f"172.{int(rng_known.integers(16, 220))}.{int(rng_known.integers(1, 250))}"
        cur_seq = f"ATK_BIN_{seq_id}"
        seq_id += 1
        t_cur = base_t
        for p_i in range(n_probes + 1):
            is_cashout = p_i == n_probes
            if is_cashout:
                amt = _jitter(rng_known, float(rng_known.lognormal(9.7, 0.5)), jitter_std)
                amt = float(np.clip(amt, 6_000.0, 0.85 * bal))
            else:
                amt = float(rng_known.uniform(60.0, 380.0))
            rows.append({
                "account_id": u,
                "timestamp": t_cur,
                "day_index": day_num,
                "amount_bdt": round(amt, 2),
                "pre_txn_balance": round(bal, 2),
                "channel": "card_ecom_pos",
                "txn_type": "ecom_purchase",
                "user_persona": str(accounts.personas[u]),
                "device_id": f"DEV_BIN_{seq_id}" if rng_known.random() < 0.70 else str(accounts.primary_device[u]),
                "ip_subnet": ip_sub,
                "geo_distance_km": round(float(rng_known.uniform(15.0, 900.0)), 2),
                "failed_logins_1h": int(rng_known.choice([0, 1], p=[0.75, 0.25])),
                "otp_retries": int(rng_known.choice([0, 1, 2], p=[0.6, 0.3, 0.1])),
                "session_duration_sec": round(float(np.clip(rng_known.lognormal(3.1, 0.4), 6.0, 120.0)), 1),
                "login_to_txn_sec": round(float(np.clip(rng_known.lognormal(2.4, 0.4), 3.0, 40.0)), 1),
                "beneficiary_id": f"MERCH_BIN_{seq_id}_{p_i}",
                "label_class": 2,
                "label_name": "known_card_bin",
                "is_attack": 1,
                "is_benign_edge_case": 0,
                "sequence_id": cur_seq,
                "is_inflow_event": 0,
                "inflow_sender_id": "",
            })
            bal = max(1000.0, bal - amt)
            t_cur += pd.Timedelta(minutes=int(rng_known.integers(1, 5)))
            emitted += 1
            if emitted >= target_c2:
                break

    # ------------------------------------------------------------------
    # KNOWN CLASS 3: known_app_scam (Days 1-180) — clean device & IP!
    # ------------------------------------------------------------------
    c3 = cfg["attacks"]["known"]["known_app_scam"]
    target_c3 = max(25, int(round(c3["target_txns"] * scale)))
    emitted = 0
    while emitted < target_c3:
        u = int(rng_known.integers(0, n_accounts))
        day_num = _sample_attack_day(rng_known, c3["start_day"], c3["end_day"])
        base_t = day_dates[day_num - 1] + pd.Timedelta(hours=float(rng_known.uniform(8.5, 22.0)))
        bal = float(max(accounts.initial_balance[u], 18_000.0))
        ch = str(rng_known.choice(["mobile_app", "instant_transfer_rail"], p=[0.60, 0.40]))
        cur_seq = f"ATK_APP_{seq_id}"
        seq_id += 1
        frac = float(rng_known.uniform(0.32, 0.76))
        amt = _jitter(rng_known, bal * frac, jitter_std)
        amt = float(np.clip(amt, 3_000.0, 0.90 * bal))
        rows.append({
            "account_id": u,
            "timestamp": base_t,
            "day_index": day_num,
            "amount_bdt": round(amt, 2),
            "pre_txn_balance": round(bal, 2),
            "channel": ch,
            "txn_type": "transfer",
            "user_persona": str(accounts.personas[u]),
            "device_id": str(accounts.primary_device[u]),
            "ip_subnet": str(accounts.home_subnet[u]),
            "geo_distance_km": round(float(np.abs(rng_known.normal(3.0, 3.5))), 2),
            "failed_logins_1h": 0,
            "otp_retries": int(rng_known.choice([1, 2, 3], p=[0.50, 0.35, 0.15])),
            "session_duration_sec": round(float(np.clip(rng_known.lognormal(5.55, 0.45), 110.0, 950.0)), 1),
            "login_to_txn_sec": round(float(np.clip(rng_known.lognormal(4.85, 0.45), 60.0, 600.0)), 1),
            "beneficiary_id": f"BEN_SCAM_{seq_id}",
            "label_class": 3,
            "label_name": "known_app_scam",
            "is_attack": 1,
            "is_benign_edge_case": 0,
            "sequence_id": cur_seq,
            "is_inflow_event": 0,
            "inflow_sender_id": "",
        })
        emitted += 1

    # ------------------------------------------------------------------
    # UNSEEN WAVE 1: wave1_mfs_layering (Class 4, Day 91+)
    # ------------------------------------------------------------------
    w1 = cfg["attacks"]["waves"]["wave1_mfs_layering"]
    target_w1 = max(45, int(round(w1["target_txns"] * scale)))
    emitted = 0
    while emitted < target_w1:
        u = int(rng_waves.integers(0, n_accounts))
        day_num = _sample_attack_day(rng_waves, w1["start_day"], w1["end_day"], surge_first_72h=True)
        base_t = day_dates[day_num - 1] + pd.Timedelta(hours=float(rng_waves.uniform(8.0, 23.0)))
        bal = float(max(accounts.initial_balance[u], 10_000.0))
        cur_seq = f"WAVE1_MFS_{seq_id}"
        seq_id += 1

        # 1-4 pooled inflows from unrelated senders spaced across 15-90 minutes
        n_in = int(rng_waves.choice([1, 2, 3, 4], p=[0.22, 0.33, 0.30, 0.15]))
        t_cur = base_t
        pooled = 0.0
        for j in range(n_in):
            in_amt = _jitter(rng_waves, float(rng_waves.uniform(4_000.0, 18_000.0)), jitter_std)
            in_day = min(total_days, int((t_cur - start_ts).days) + 1)
            rows.append({
                "account_id": u,
                "timestamp": t_cur,
                "day_index": in_day,
                "amount_bdt": round(in_amt, 2),
                "pre_txn_balance": round(bal, 2),
                "channel": "instant_transfer_rail",
                "txn_type": "inflow",
                "user_persona": str(accounts.personas[u]),
                "device_id": str(accounts.primary_device[u]),
                "ip_subnet": str(accounts.home_subnet[u]),
                "geo_distance_km": round(float(np.abs(rng_waves.normal(4.0, 5.0))), 2),
                "failed_logins_1h": 0,
                "otp_retries": 0,
                "session_duration_sec": round(float(np.clip(rng_waves.lognormal(4.0, 0.5), 15.0, 220.0)), 1),
                "login_to_txn_sec": round(float(np.clip(rng_waves.lognormal(3.2, 0.5), 8.0, 120.0)), 1),
                "beneficiary_id": f"ACCT_{u:05d}",
                "label_class": 0,  # Incoming victim transfers look normal until mule cashes out
                "label_name": "legitimate",
                "is_attack": 0,
                "is_benign_edge_case": 0,
                "sequence_id": cur_seq,
                "is_inflow_event": 1,
                "inflow_sender_id": f"MULE_SRC_{seq_id}_{j}",
            })
            bal += in_amt
            pooled += in_amt
            t_cur += pd.Timedelta(minutes=int(rng_waves.integers(18, 55)))

        # 1-2 pass-through cash-out/layering transfers (Class 4 attacks)
        n_out = int(rng_waves.choice([1, 2], p=[0.65, 0.35]))
        pass_ratio = float(rng_waves.uniform(0.76, 0.98))
        out_total = pooled * pass_ratio
        r_del = rng_waves.random()
        if r_del < 0.45:
            delay_min = int(rng_waves.integers(5, 25))
        elif r_del < 0.72:
            delay_min = int(rng_waves.integers(25, 90))
        else:
            # Cooled mule cash-out (25-36h later) so 24h in-degree alone cannot trivially separate Wave 1
            delay_min = int(rng_waves.integers(1500, 2160))
        t_out = t_cur + pd.Timedelta(minutes=delay_min)
        for o_i in range(n_out):
            o_amt = out_total / n_out
            o_amt = float(np.clip(o_amt, 2_000.0, 0.94 * bal))
            ch = str(rng_waves.choice(["instant_transfer_rail", "mobile_app"], p=[0.70, 0.30]))
            dev_id = str(accounts.primary_device[u]) if rng_waves.random() < 0.72 else f"DEV_W1_{seq_id}"
            rows.append({
                "account_id": u,
                "timestamp": t_out + pd.Timedelta(minutes=int(o_i * rng_waves.integers(8, 25))),
                "day_index": min(total_days, int((t_out - start_ts).days) + 1),
                "amount_bdt": round(o_amt, 2),
                "pre_txn_balance": round(bal, 2),
                "channel": ch,
                "txn_type": str(rng_waves.choice(["cash_out", "transfer"], p=[0.6, 0.4])),
                "user_persona": str(accounts.personas[u]),
                "device_id": dev_id,
                "ip_subnet": str(accounts.home_subnet[u]) if rng_waves.random() < 0.75 else f"103.99.{int(rng_waves.integers(1, 250))}",
                "geo_distance_km": round(float(np.abs(rng_waves.normal(8.0, 12.0))), 2),
                "failed_logins_1h": 0,
                "otp_retries": int(rng_waves.choice([0, 1], p=[0.8, 0.2])),
                "session_duration_sec": round(float(np.clip(rng_waves.lognormal(3.9, 0.45), 15.0, 200.0)), 1),
                "login_to_txn_sec": round(float(np.clip(rng_waves.lognormal(3.0, 0.45), 6.0, 90.0)), 1),
                "beneficiary_id": f"BEN_MULE_{seq_id}_{o_i}",
                "label_class": 4,
                "label_name": "wave1_mfs_layering",
                "is_attack": 1,
                "is_benign_edge_case": 0,
                "sequence_id": cur_seq,
                "is_inflow_event": 0,
                "inflow_sender_id": "",
            })
            bal = max(1000.0, bal - o_amt)
            emitted += 1
            if emitted >= target_w1:
                break

    # ------------------------------------------------------------------
    # UNSEEN WAVE 2: wave2_threshold_probe (Class 5, Day 121+)
    # ------------------------------------------------------------------
    w2 = cfg["attacks"]["waves"]["wave2_threshold_probe"]
    target_w2 = max(45, int(round(w2["target_txns"] * scale)))
    emitted = 0
    while emitted < target_w2:
        u = int(rng_waves.integers(0, n_accounts))
        day_num = _sample_attack_day(rng_waves, w2["start_day"], w2["end_day"], surge_first_72h=True)
        base_t = day_dates[day_num - 1] + pd.Timedelta(hours=float(rng_waves.uniform(6.0, 20.0)))
        bal = float(max(accounts.initial_balance[u], 85_000.0))
        n_steps = int(rng_waves.integers(3, 6))
        cur_seq = f"WAVE2_PROBE_{seq_id}"
        seq_id += 1
        t_cur = base_t
        cur_amt = float(rng_waves.uniform(700.0, 1_800.0))
        ch_pair = ["internet_banking", "card_ecom_pos"]
        for s_i in range(n_steps):
            if s_i > 0:
                cur_amt = min(cur_amt * float(rng_waves.uniform(1.65, 2.55)), 48_000.0, 0.45 * bal)
            ch = ch_pair[s_i % 2]
            day_i = min(total_days, int((t_cur - start_ts).days) + 1)
            rows.append({
                "account_id": u,
                "timestamp": t_cur,
                "day_index": day_i,
                "amount_bdt": round(cur_amt, 2),
                "pre_txn_balance": round(bal, 2),
                "channel": ch,
                "txn_type": "transfer" if ch == "internet_banking" else "ecom_purchase",
                "user_persona": str(accounts.personas[u]),
                "device_id": str(accounts.primary_device[u]) if rng_waves.random() < 0.60 else f"DEV_W2_{seq_id}",
                "ip_subnet": (w2_ip := str(accounts.home_subnet[u]) if rng_waves.random() < 0.60 else f"103.88.{int(rng_waves.integers(1, 250))}"),
                "geo_distance_km": round(float(np.abs(rng_waves.normal(2.2, 3.0)) if w2_ip == str(accounts.home_subnet[u]) else np.abs(rng_waves.normal(25.0, 35.0))), 2),
                "failed_logins_1h": 0,
                "otp_retries": int(rng_waves.choice([0, 1], p=[0.85, 0.15])),
                "session_duration_sec": round(float(np.clip(rng_waves.lognormal(4.1, 0.45), 20.0, 240.0)), 1),
                "login_to_txn_sec": round(float(np.clip(rng_waves.lognormal(3.3, 0.45), 8.0, 110.0)), 1),
                "beneficiary_id": f"BEN_PRB_{seq_id}_{s_i // 2}",
                "label_class": 5,
                "label_name": "wave2_threshold_probe",
                "is_attack": 1,
                "is_benign_edge_case": 0,
                "sequence_id": cur_seq,
                "is_inflow_event": 0,
                "inflow_sender_id": "",
            })
            bal = max(2_000.0, bal - cur_amt)
            t_cur += pd.Timedelta(minutes=int(rng_waves.integers(16, 42)))
            emitted += 1
            if emitted >= target_w2:
                break

    # ------------------------------------------------------------------
    # UNSEEN WAVE 3: wave3_dormant_drain (Class 6, Day 151+)
    # ------------------------------------------------------------------
    w3 = cfg["attacks"]["waves"]["wave3_dormant_drain"]
    target_w3 = max(45, int(round(w3["target_txns"] * scale)))
    dorm_pool = np.flatnonzero(
        accounts.is_dormant_profile & (accounts.dormant_start_day <= 105)
    )
    if len(dorm_pool) < 10:
        dorm_pool = np.flatnonzero(accounts.is_dormant_profile)
    emitted = 0
    while emitted < target_w3:
        u = int(rng_waves.choice(dorm_pool))
        day_num = _sample_attack_day(rng_waves, w3["start_day"], w3["end_day"], surge_first_72h=True)
        # Off-peak hour 00:00-05:00 with 65% probability
        if rng_waves.random() < 0.65:
            hr = float(rng_waves.uniform(0.2, 5.0))
        else:
            hr = float(rng_waves.uniform(5.0, 23.0))
        base_t = day_dates[day_num - 1] + pd.Timedelta(hours=hr)
        bal = float(max(accounts.initial_balance[u], 45_000.0))
        n_stages = int(rng_waves.integers(2, 5))
        cur_seq = f"WAVE3_DORM_{seq_id}"
        seq_id += 1
        t_cur = base_t
        dev_id = f"DEV_W3_{seq_id}" if rng_waves.random() < 0.50 else str(accounts.primary_device[u])
        ip_sub = f"103.77.{int(rng_waves.integers(1, 250))}" if rng_waves.random() < 0.55 else str(accounts.home_subnet[u])
        for st_i in range(n_stages):
            frac = float(rng_waves.uniform(0.24, 0.36))
            amt = _jitter(rng_waves, bal * frac, jitter_std)
            amt = float(np.clip(amt, 3_000.0, 0.45 * bal))
            ch = str(rng_waves.choice(["internet_banking", "mobile_app"], p=[0.50, 0.50]))
            day_i = min(total_days, int((t_cur - start_ts).days) + 1)
            rows.append({
                "account_id": u,
                "timestamp": t_cur,
                "day_index": day_i,
                "amount_bdt": round(amt, 2),
                "pre_txn_balance": round(bal, 2),
                "channel": ch,
                "txn_type": "transfer",
                "user_persona": str(accounts.personas[u]),
                "device_id": dev_id,
                "ip_subnet": ip_sub,
                "geo_distance_km": round(float(np.abs(rng_waves.normal(2.5, 3.5)) if ip_sub == str(accounts.home_subnet[u]) else rng_waves.uniform(12.0, 180.0)), 2),
                "failed_logins_1h": int(rng_waves.choice([0, 1], p=[0.70, 0.30])),
                "otp_retries": int(rng_waves.choice([0, 1], p=[0.75, 0.25])),
                "session_duration_sec": round(float(np.clip(rng_waves.lognormal(3.8, 0.45), 14.0, 210.0)), 1),
                "login_to_txn_sec": round(float(np.clip(rng_waves.lognormal(2.9, 0.45), 6.0, 95.0)), 1),
                "beneficiary_id": f"BEN_W3_{seq_id}_{st_i % 2}",
                "label_class": 6,
                "label_name": "wave3_dormant_drain",
                "is_attack": 1,
                "is_benign_edge_case": 0,
                "sequence_id": cur_seq,
                "is_inflow_event": 0,
                "inflow_sender_id": "",
            })
            bal = max(1_500.0, bal - amt)
            t_cur += pd.Timedelta(minutes=int(rng_waves.integers(10, 32)))
            emitted += 1
            if emitted >= target_w3:
                break

    return pd.DataFrame(rows)
