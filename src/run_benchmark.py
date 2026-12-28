"""Main CLI orchestrator: 5-seed x 3-wave x 4-shot open-set & few-shot benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data_splits import (
    SafeCategoricalEncoder,
    build_prior_wave_pool,
    build_tabpfn_context,
    load_ledger,
    sample_k_shot_wave,
    split_chronological,
)
from src.latency import profile_model_latency
from src.metrics import evaluate_episode
from src.models import Tier1PreFilter, create_model, detect_cuda_available
from src.open_set import calibrate_open_set, recalibrate_prior_odds, route_open_set

PRIMARY_MODELS = ["TabPFN-3.5", "TabPFN-3.5-Fast", "XGBoost", "LightGBM", "CatBoost"]
GBDT_MODELS = ["XGBoost", "LightGBM", "CatBoost"]


def resolve_data_path(cli_path: str | None) -> Path:
    if cli_path:
        p = Path(cli_path)
        if p.exists():
            return p
    kaggle_p = Path(
        "/kaggle/input/digital-banking-fewshot-synthetic-ledger/digital_banking_ledger.parquet"
    )
    if kaggle_p.exists():
        return kaggle_p
    local_p = Path("data/output/digital_banking_ledger.parquet")
    if local_p.exists():
        return local_p
    raise FileNotFoundError(
        f"Could not locate digital_banking_ledger.parquet (checked CLI={cli_path}, Kaggle, local)."
    )


def run_benchmark(
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    fast_smoke: bool = False,
    mock_models: bool = False,
) -> None:
    t_start = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    metrics_dir = output_dir / "metrics"
    preds_dir = output_dir / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading ledger from {data_path} ...")
    df = load_ledger(str(data_path))
    base_train, val_df, wave_dfs = split_chronological(df, cfg)
    encoder = SafeCategoricalEncoder().fit(base_train)

    seeds = cfg["project"]["smoke_seeds"] if fast_smoke else cfg["project"]["seeds"]
    k_values = [0, 5, 20] if fast_smoke else list(cfg["few_shot"]["k_values"])
    waves_cfg = list(cfg["splits"]["waves"])
    horizon_h = int(cfg["few_shot"]["eval_horizon_hours"])
    prior_cap = int(cfg["few_shot"]["prior_wave_retention_cap"])
    max_ctx = int(
        cfg["models"]["tabpfn_smoke_ctx"] if fast_smoke else cfg["models"]["tabpfn_max_ctx"]
    )
    early_stop = int(cfg["models"]["gbdt_early_stopping"])
    run_ctx_ablation = bool(cfg["models"].get("run_context_matched_gbdt_ablation", True)) and (
        not fast_smoke
    )
    q_conf = float(cfg["calibration"]["openset_known_quantile_conf"])
    q_ent = float(cfg["calibration"]["openset_known_quantile_entropy"])
    tier1_frac = float(cfg["calibration"]["tier1_forward_fraction"])

    # Fit Tier-1 pre-filter strictly on Base Train (Days 1-75) and calibrate top-q% threshold on Val
    print("[2/5] Fitting Tier-1 LightGBM pre-filter on Base Train ...")
    tier1 = Tier1PreFilter(seed=seeds[0], mock=mock_models).fit(base_train, encoder)
    tier1_val_scores = tier1.score(val_df, encoder)
    tier1_thresh = float(np.quantile(tier1_val_scores, 1.0 - tier1_frac))

    y_val = val_df["label_class"].to_numpy(dtype=int)

    all_rows: list[dict[str, Any]] = []
    tier2_rows: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    # Artifacts for Fig 3 (k=0 vs k=20 confusion) and Fig 4 (k=0 entropy KDE)
    conf_dump: dict[str, np.ndarray] = {}
    ent_dump: dict[str, np.ndarray] = {}

    print(
        f"[3/5] Running benchmark (seeds={seeds}, waves={len(waves_cfg)}, "
        f"k_values={k_values}, cuda={detect_cuda_available()}, mock={mock_models}) ..."
    )

    for w_idx, w_cfg in enumerate(waves_cfg):
        w_cid = int(w_cfg["class_id"])
        w_name = str(w_cfg["name"])
        w_sday = int(w_cfg["start_day"])
        prior_wave_ids = [int(waves_cfg[j]["class_id"]) for j in range(w_idx)]
        known_attack_classes = [1, 2, 3] + prior_wave_ids

        for seed in seeds:
            prior_wave_df = build_prior_wave_pool(
                df,
                current_wave_start_day=w_sday,
                prior_wave_ids=prior_wave_ids,
                cap_per_wave=prior_cap,
                seed=seed,
            )

            # Track k=0 known_macro_f1 per (model, regime) to compute known_retention_delta_f1
            baseline_known_f1: dict[tuple[str, str], float] = {}

            for k in k_values:
                ep = sample_k_shot_wave(
                    wave_df=wave_dfs[w_cid],
                    wave_class_id=w_cid,
                    wave_name=w_name,
                    k=k,
                    seed=seed,
                    horizon_hours=horizon_h,
                )
                active_classes = [0] + known_attack_classes + ([w_cid] if k > 0 else [])

                # Build TabPFN context window & full-history GBDT training table
                ctx_df, pi_true, pi_ctx = build_tabpfn_context(
                    base_train_df=base_train,
                    prior_wave_df=prior_wave_df,
                    support_wave_df=ep.support_wave_df,
                    max_ctx=max_ctx,
                    seed=seed,
                )
                full_train_df = pd.concat(
                    [base_train, prior_wave_df, ep.support_wave_df], ignore_index=True
                )

                y_eval_full = ep.eval_full_df["label_class"].to_numpy(dtype=int)
                amt_full = ep.eval_full_df["amount_bdt"].to_numpy(dtype=np.float64)
                mask_72h = ep.eval_full_df["timestamp"] <= (
                    ep.cutoff_ts + pd.Timedelta(hours=horizon_h)
                )
                mask_72h_arr = mask_72h.to_numpy(dtype=bool)

                # Tier-1 pre-filter mask on eval_full_df
                t1_scores_eval = tier1.score(ep.eval_full_df, encoder)
                t1_pass_mask = t1_scores_eval >= tier1_thresh

                # Build list of (model_name, regime) pairs to evaluate
                eval_jobs: list[tuple[str, str]] = [
                    (m, "context_8k" if m.startswith("TabPFN") else "full_history")
                    for m in PRIMARY_MODELS
                ]
                if run_ctx_ablation:
                    eval_jobs.extend([(m, "context_matched") for m in GBDT_MODELS])

                for model_name, regime in eval_jobs:
                    use_ctx = regime in ("context_8k", "context_matched")
                    tr_df = ctx_df if use_ctx else full_train_df
                    y_tr = tr_df["label_class"].to_numpy(dtype=int)

                    model = create_model(
                        model_name=model_name,
                        seed=seed,
                        early_stopping=early_stop,
                        mock=mock_models,
                    )
                    t_fit0 = time.perf_counter()
                    model.fit(tr_df, y_tr, encoder, val_df=val_df, y_val=y_val)
                    fit_sec = time.perf_counter() - t_fit0

                    val_proba = model.predict_proba(val_df, encoder, active_classes)
                    eval_proba = model.predict_proba(ep.eval_full_df, encoder, active_classes)

                    if use_ctx:
                        val_proba = recalibrate_prior_odds(
                            val_proba, active_classes, pi_true, pi_ctx
                        )
                        eval_proba = recalibrate_prior_odds(
                            eval_proba, active_classes, pi_true, pi_ctx
                        )

                    calib = calibrate_open_set(
                        val_proba,
                        y_val,
                        active_classes,
                        q_conf=q_conf,
                        q_entropy=q_ent,
                    )
                    y_pred_05, s_atk, norm_ent = route_open_set(eval_proba, calib, fpr_level="0.5")
                    y_pred_10, _, _ = route_open_set(eval_proba, calib, fpr_level="1.0")

                    res = evaluate_episode(
                        y_true_full=y_eval_full,
                        amounts_full=amt_full,
                        s_attack_full=s_atk,
                        y_pred_05_full=y_pred_05,
                        y_pred_10_full=y_pred_10,
                        norm_ent_full=norm_ent,
                        mask_72h=mask_72h_arr,
                        wave_class_id=w_cid,
                        known_attack_classes=known_attack_classes,
                        k=k,
                        tau_05=calib.tau_05,
                        tau_10=calib.tau_10,
                    )

                    if k == 0:
                        baseline_known_f1[(model_name, regime)] = res["known_macro_f1_attacks"]
                        delta_f1 = 0.0
                    else:
                        base_f1 = baseline_known_f1.get((model_name, regime), float("nan"))
                        delta_f1 = (
                            res["known_macro_f1_attacks"] - base_f1
                            if not np.isnan(base_f1)
                            else float("nan")
                        )

                    row = {
                        "seed": int(seed),
                        "wave_class_id": w_cid,
                        "wave_name": w_name,
                        "k": int(k),
                        "model": model_name,
                        "regime": regime,
                        "fit_seconds": round(fit_sec, 3),
                        "tau_05": calib.tau_05,
                        "tau_10": calib.tau_10,
                        "gamma_conf": calib.gamma_conf,
                        "eta_entropy": calib.eta_entropy,
                        "known_retention_delta_f1": delta_f1,
                        **res,
                    }
                    all_rows.append(row)

                    # Two-stage Tier-1 -> Tier-2 simulation (primary regime only, k=10 or max k)
                    if regime in ("context_8k", "full_history") and k in (10, 20):
                        s_atk_t2 = np.where(t1_pass_mask, s_atk, 0.0)
                        y_pred_10_t2 = np.where(t1_pass_mask, y_pred_10, 0)
                        flag_t2 = s_atk_t2 >= calib.tau_10
                        flag_full = s_atk >= calib.tau_10
                        atk_mask = y_eval_full > 0
                        rec_full = float(np.mean(flag_full[atk_mask])) if np.any(atk_mask) else 0.0
                        rec_t2 = float(np.mean(flag_t2[atk_mask])) if np.any(atk_mask) else 0.0
                        tier2_rows.append({
                            "seed": int(seed),
                            "wave_name": w_name,
                            "k": int(k),
                            "model": model_name,
                            "tier1_pass_rate": float(np.mean(t1_pass_mask)),
                            "full_stream_recall_1.0_fpr": rec_full,
                            "tier2_recall_1.0_fpr": rec_t2,
                            "recall_retention_ratio": (rec_t2 / rec_full) if rec_full > 0 else 1.0,
                            "tier2_macro_f1_attacks": float(
                                evaluate_episode(
                                    y_eval_full,
                                    amt_full,
                                    s_atk_t2,
                                    np.where(t1_pass_mask, y_pred_05, 0),
                                    y_pred_10_t2,
                                    norm_ent,
                                    mask_72h_arr,
                                    w_cid,
                                    known_attack_classes,
                                    k,
                                    calib.tau_05,
                                    calib.tau_10,
                                )["macro_f1_attacks"]
                            ),
                        })

                    # Save Wave 1 seed[0] TabPFN-3.5 predictions for Fig 3 & Fig 4
                    if w_idx == 0 and seed == seeds[0] and model_name == "TabPFN-3.5":
                        if k == 0:
                            conf_dump["y_true_k0"] = y_eval_full
                            conf_dump["y_pred_k0"] = y_pred_10
                            ent_dump["y_true_k0"] = y_eval_full
                            ent_dump["norm_ent_k0"] = norm_ent
                            ent_dump["eta_entropy"] = np.array([calib.eta_entropy])
                            ent_dump["wave_class_id"] = np.array([w_cid])
                        elif k == max(k_values):
                            conf_dump["y_true_k20"] = y_eval_full
                            conf_dump["y_pred_k20"] = y_pred_10
                            conf_dump["wave_class_id"] = np.array([w_cid])

                    # Profile inference latency once per primary model (Wave 1, first seed, k=20)
                    if (
                        w_idx == 0
                        and seed == seeds[0]
                        and k == max(k_values)
                        and regime in ("context_8k", "full_history")
                    ):
                        lat = profile_model_latency(
                            model=model,
                            sample_df=ep.eval_full_df,
                            encoder=encoder,
                            active_classes=active_classes,
                            tier1_forward_fraction=tier1_frac,
                            n_warmup=1 if fast_smoke else 2,
                            n_batches=5 if fast_smoke else 20,
                            seed=seed,
                        )
                        latency_rows.append(lat)

        print(f"    Completed {w_name} ({len(all_rows)} runs logged so far)")

    print("[4/5] Exporting metrics, latency, Tier-2 simulation & plot caches ...")
    pd.DataFrame(all_rows).to_csv(metrics_dir / "benchmark_runs.csv", index=False)
    pd.DataFrame(latency_rows).to_csv(metrics_dir / "latency_results.csv", index=False)
    pd.DataFrame(tier2_rows).to_csv(metrics_dir / "tier2_simulation.csv", index=False)

    if conf_dump:
        np.savez_compressed(preds_dir / "confusion_k0_vs_k20.npz", **conf_dump)
    if ent_dump:
        np.savez_compressed(preds_dir / "openset_entropy_k0.npz", **ent_dump)

    elapsed = time.perf_counter() - t_start
    summary = {
        "project": cfg["project"]["name"],
        "fast_smoke": fast_smoke,
        "mock_models": mock_models,
        "cuda_available": detect_cuda_available(),
        "total_runs": len(all_rows),
        "elapsed_seconds": round(elapsed, 2),
        "data_path": str(data_path),
    }
    (metrics_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[5/5] Benchmark finished ({len(all_rows)} runs) in {elapsed:.1f}s -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open-set few-shot banking fraud benchmark.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--fast-smoke", action="store_true")
    parser.add_argument(
        "--mock-models",
        action="store_true",
        help="Use pure-NumPy centroid models for fast local CI testing without GPU/TabPFN.",
    )
    args = parser.parse_args()
    data_path = resolve_data_path(args.data_path)
    run_benchmark(
        config_path=args.config,
        data_path=data_path,
        output_dir=args.output_dir,
        fast_smoke=args.fast_smoke,
        mock_models=args.mock_models,
    )


if __name__ == "__main__":
    main()
