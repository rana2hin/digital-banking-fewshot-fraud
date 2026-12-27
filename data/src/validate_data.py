"""Layer 5: Automated statistical, zero-leakage & non-triviality validation gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC via Mann-Whitney U / average ranks (no sklearn required)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(y_score).rank(method="average").to_numpy(dtype=np.float64)
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

NUMERIC_FEATURES = [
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


def validate_dataset(config_path: Path, data_path: Path, fast_smoke: bool = False) -> None:
    with config_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    val_cfg = cfg["validation"]
    df = pd.read_parquet(data_path)
    errors: list[str] = []

    # 1. Schema, NaN/Inf, and monotonic timestamp checks
    missing_cols = [c for c in NUMERIC_FEATURES if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing numeric feature columns: {missing_cols}")

    num_mat = df[NUMERIC_FEATURES].to_numpy(dtype=float)
    if np.isnan(num_mat).any() or np.isinf(num_mat).any():
        errors.append("NaN or Inf detected in numeric features.")

    if not df["timestamp"].is_monotonic_increasing:
        errors.append("Timestamps are not monotonically non-decreasing.")

    # 2. Physical & financial coherence
    if (df["amount_bdt"] <= 0).any():
        errors.append("Non-positive amount_bdt values detected.")
    if (df["amount_to_balance_ratio"] > 1.05).any():
        errors.append("amount_to_balance_ratio exceeds 1.05.")

    # Persona share check (account-level)
    tol = float(val_cfg["proportion_tolerance"])
    acct_personas = df.groupby("account_id")["user_persona"].first().value_counts(normalize=True)
    for pname, pcfg in cfg["personas"].items():
        actual = float(acct_personas.get(pname, 0.0))
        expected = float(pcfg["share"])
        if abs(actual - expected) > tol:
            errors.append(
                f"Persona '{pname}' share {actual:.3f} deviates from {expected:.3f} (> {tol})."
            )

    # 3. Zero temporal leakage on emerging wave onset days + volume adequacy
    min_total = int(
        val_cfg["smoke_min_wave_total"] if fast_smoke else val_cfg["min_wave_total"]
    )
    min_72h = int(
        val_cfg["smoke_min_wave_first_72h"] if fast_smoke else val_cfg["min_wave_first_72h"]
    )
    max_single_auc = float(val_cfg["max_single_feature_auc"])

    wave_auc_summary: dict[str, dict[str, Any]] = {}
    legit_df = df[df["label_class"] == 0]

    for wname, wcfg in cfg["attacks"]["waves"].items():
        cid = int(wcfg["class_id"])
        sday = int(wcfg["start_day"])
        wdf = df[df["label_class"] == cid]

        if len(wdf) == 0:
            errors.append(f"Wave '{wname}' (class {cid}) has 0 rows.")
            continue

        actual_min_day = int(wdf["day_index"].min())
        if actual_min_day < sday:
            errors.append(
                f"TEMPORAL LEAKAGE: Wave '{wname}' appeared on day {actual_min_day} (< {sday})."
            )

        if len(wdf) < min_total:
            errors.append(f"Wave '{wname}' has only {len(wdf)} rows (< {min_total}).")

        n_72h = int((wdf["day_index"] < sday + 3).sum())
        if n_72h < min_72h:
            errors.append(
                f"Wave '{wname}' has only {n_72h} rows in first 72h (< {min_72h})."
            )

        # 4. Non-triviality gate: no single feature may exceed max_single_feature_auc
        legit_win = legit_df[legit_df["day_index"] >= sday]
        y_bin = np.concatenate([np.zeros(len(legit_win)), np.ones(len(wdf))])
        top_feat = ""
        top_auc = 0.0
        for col in NUMERIC_FEATURES:
            vals = np.concatenate([
                legit_win[col].to_numpy(dtype=float),
                wdf[col].to_numpy(dtype=float),
            ])
            auc = float(roc_auc_score(y_bin, vals))
            auc_sym = max(auc, 1.0 - auc)
            if auc_sym > top_auc:
                top_auc = auc_sym
                top_feat = col

        wave_auc_summary[wname] = {
            "count": int(len(wdf)),
            "first_72h_count": n_72h,
            "top_single_feature": top_feat,
            "top_single_feature_auc": round(top_auc, 4),
        }
        if top_auc >= max_single_auc:
            errors.append(
                f"NON-TRIVIALITY FAIL: Wave '{wname}' single feature '{top_feat}' "
                f"achieved AUC={top_auc:.4f} (>= {max_single_auc})."
            )

    # Overall attack rate check
    atk_rate = float(df["is_attack"].mean())
    if not (0.010 <= atk_rate <= 0.035):
        errors.append(f"Overall attack rate {atk_rate:.4f} outside [0.010, 0.035].")

    # Update manifest with validation summary
    manifest_path = data_path.parent / cfg["output"]["manifest_filename"]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["validation_passed"] = len(errors) == 0
        manifest["wave_diagnostics"] = wave_auc_summary
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Validation diagnostics:", json.dumps(wave_auc_summary, indent=2))
    if errors:
        print("VALIDATION FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    print(f"[PASS] All statistical, zero-leakage & non-triviality gates passed ({len(df):,} rows).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate synthetic digital banking ledger.")
    parser.add_argument("--config", type=Path, default=Path("data/config.yaml"))
    parser.add_argument(
        "--data", type=Path, default=Path("data/output/digital_banking_ledger.parquet")
    )
    parser.add_argument("--fast-smoke", action="store_true")
    args = parser.parse_args()
    validate_dataset(args.config, args.data, fast_smoke=args.fast_smoke)


if __name__ == "__main__":
    main()
