"""Main CLI orchestrator: Two-Stage Tier-1 -> Tier-2 GPU parallel, checkpointed benchmark."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from src.models import (
    Tier1PreFilter,
    create_model,
    detect_cuda_count,
    prewarm_tabpfn_checkpoints,
    release_gpu_memory,
)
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


def _export_ledger_timeline(df: pd.DataFrame, preds_dir: Path) -> None:
    """Export compact daily ledger & wave counts for Fig 5 without re-reading Parquet."""
    daily = (
        df.groupby("day_index")
        .agg(
            total_txns=("txn_id", "count"),
            legit_txns=("label_class", lambda s: int((s == 0).sum())),
            known_attacks=("label_class", lambda s: int(s.isin([1, 2, 3]).sum())),
            wave1_txns=("label_class", lambda s: int((s == 4).sum())),
            wave2_txns=("label_class", lambda s: int((s == 5).sum())),
            wave3_txns=("label_class", lambda s: int((s == 6).sum())),
        )
        .reset_index()
    )
    daily.to_csv(preds_dir / "ledger_timeline.csv", index=False)


def _predict_tier2_gated(
    model: Any,
    df: pd.DataFrame,
    X_np: np.ndarray,
    t1_mask: np.ndarray,
    encoder: SafeCategoricalEncoder,
    active_classes: list[int],
    pi_true: dict[int, float] | None = None,
    pi_ctx: dict[int, float] | None = None,
) -> np.ndarray:
    """
    True Two-Stage Tier-1 -> Tier-2 inference (Plan.md Section 3.1):
    Only forwards the elevated Tier-1 candidate slice (~15% of traffic) to TabPFN Tier-2;
    clearly routine legitimate traffic (t1_mask == False) is resolved as legitimate immediately
    with zero GPU cost (~6.7x faster inference).
    """
    n_rows = len(df)
    proba = np.zeros((n_rows, len(active_classes)), dtype=np.float64)
    legit_idx = active_classes.index(0)
    proba[:, legit_idx] = 1.0

    pass_idx = np.flatnonzero(t1_mask)
    if len(pass_idx) > 0:
        sub_proba = model.predict_proba(
            df.iloc[pass_idx],
            encoder,
            active_classes,
            X_test_np=X_np[pass_idx],
        )
        if pi_true is not None and pi_ctx is not None:
            sub_proba = recalibrate_prior_odds(sub_proba, active_classes, pi_true, pi_ctx)
        proba[pass_idx] = sub_proba
    return proba


def _run_wave_seed_task(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one independent (wave, seed) task pinned to a specific GPU worker."""
    gpu_id = task["gpu_id"]
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0" if gpu_id is not None else "cpu"
    gpu_tag = f"GPU:{gpu_id}" if gpu_id is not None else "CPU"

    ckpt_dir = Path(task["ckpt_dir"])
    preds_dir = Path(task["preds_dir"])
    w_cid = int(task["w_cid"])
    w_name = str(task["w_name"])
    w_sday = int(task["w_sday"])
    prior_wave_ids = list(task["prior_wave_ids"])
    known_attack_classes = [1, 2, 3] + prior_wave_ids
    seed = int(task["seed"])
    k_values = list(task["k_values"])
    fast_smoke = bool(task["fast_smoke"])
    mock_models = bool(task["mock_models"])
    is_primary_plot_task = bool(task["is_primary_plot_task"])
    cfg = task["cfg"]

    ckpt_file = ckpt_dir / f"wave{w_cid}_seed{seed}.csv"
    t2_ckpt_file = ckpt_dir / f"tier2_wave{w_cid}_seed{seed}.csv"
    lat_ckpt_file = ckpt_dir / f"latency_wave{w_cid}_seed{seed}.csv"

    if task["resume"] and ckpt_file.exists() and (not is_primary_plot_task or lat_ckpt_file.exists()):
        print(f"    [RESUME] Skipping already-completed {w_name} seed={seed}", flush=True)
        return {
            "w_name": w_name,
            "seed": seed,
            "gpu_id": gpu_id,
            "n_rows": len(pd.read_csv(ckpt_file)),
            "skipped": True,
        }

    t0 = time.perf_counter()
    df = load_ledger(task["data_path"])
    base_train, val_df, wave_dfs = split_chronological(df, cfg)
    encoder = SafeCategoricalEncoder().fit(base_train)

    horizon_h = int(cfg["few_shot"]["eval_horizon_hours"])
    prior_cap = int(cfg["few_shot"]["prior_wave_retention_cap"])
    models_cfg = cfg["models"]
    max_ctx = int(
        models_cfg["tabpfn_smoke_ctx"] if fast_smoke else models_cfg["tabpfn_max_ctx"]
    )
    tabpfn_n_est = int(
        models_cfg.get("tabpfn_n_estimators_smoke", 2)
        if fast_smoke
        else models_cfg.get("tabpfn_n_estimators_full", 4)
    )
    tabpfn_fast_n_est = int(
        models_cfg.get("tabpfn_fast_n_estimators_smoke", 1)
        if fast_smoke
        else models_cfg.get("tabpfn_fast_n_estimators_full", 2)
    )
    early_stop = int(models_cfg["gbdt_early_stopping"])
    run_ctx_ablation = bool(models_cfg.get("run_context_matched_gbdt_ablation", True)) and (
        not fast_smoke
    )
    q_conf = float(cfg["calibration"]["openset_known_quantile_conf"])
    q_ent = float(cfg["calibration"]["openset_known_quantile_entropy"])
    tier1_frac = float(cfg["calibration"]["tier1_forward_fraction"])

    # Fit Tier-1 fast LightGBM pre-filter strictly on Base Train (Days 1-75)
    tier1 = Tier1PreFilter(seed=seed, mock=mock_models).fit(base_train, encoder)
    t1_val_scores = tier1.score(val_df, encoder)
    tier1_thresh = float(np.quantile(t1_val_scores, 1.0 - tier1_frac))
    t1_val_mask = t1_val_scores >= tier1_thresh

    y_val = val_df["label_class"].to_numpy(dtype=int)
    X_val_np = encoder.transform_numpy(val_df)

    prior_wave_df = build_prior_wave_pool(
        df,
        current_wave_start_day=w_sday,
        prior_wave_ids=prior_wave_ids,
        cap_per_wave=prior_cap,
        seed=seed,
    )

    rows: list[dict[str, Any]] = []
    tier2_rows: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []
    baseline_known_f1: dict[tuple[str, str], float] = {}

    conf_dump: dict[str, np.ndarray] = {}
    ent_dump: dict[str, np.ndarray] = {}
    roc_dump: dict[str, np.ndarray] = {}
    k_roc_target = 10 if 10 in k_values else max(k_values)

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

        # Pre-encode feature matrices ONCE per (wave, seed, k) episode
        X_ctx_np = encoder.transform_numpy(ctx_df)
        X_full_np = encoder.transform_numpy(full_train_df)
        X_eval_np = encoder.transform_numpy(ep.eval_full_df)

        y_eval_full = ep.eval_full_df["label_class"].to_numpy(dtype=int)
        amt_full = ep.eval_full_df["amount_bdt"].to_numpy(dtype=np.float64)
        mask_72h_arr = (
            ep.eval_full_df["timestamp"] <= (ep.cutoff_ts + pd.Timedelta(hours=horizon_h))
        ).to_numpy(dtype=bool)

        t1_pass_mask = tier1.score(ep.eval_full_df, encoder) >= tier1_thresh

        eval_jobs: list[tuple[str, str]] = [
            (m, "context_8k" if m.startswith("TabPFN") else "full_history")
            for m in PRIMARY_MODELS
        ]
        if run_ctx_ablation:
            eval_jobs.extend([(m, "context_matched") for m in GBDT_MODELS])

        for model_name, regime in eval_jobs:
            use_ctx = regime in ("context_8k", "context_matched")
            use_tier1_gate = model_name.startswith("TabPFN")
            tr_df = ctx_df if use_ctx else full_train_df
            X_tr_np = X_ctx_np if use_ctx else X_full_np
            y_tr = tr_df["label_class"].to_numpy(dtype=int)

            n_est_override = None
            if model_name == "TabPFN-3.5":
                n_est_override = tabpfn_n_est
            elif model_name == "TabPFN-3.5-Fast":
                n_est_override = tabpfn_fast_n_est

            model = create_model(
                model_name=model_name,
                seed=seed,
                early_stopping=early_stop,
                mock=mock_models,
                device=device,
                fast_smoke=fast_smoke,
                tabpfn_n_estimators=n_est_override,
            )
            t_fit0 = time.perf_counter()
            model.fit(
                tr_df,
                y_tr,
                encoder,
                val_df=val_df,
                y_val=y_val,
                X_train_np=X_tr_np,
                X_val_np=X_val_np,
            )
            fit_sec = time.perf_counter() - t_fit0

            t_pred0 = time.perf_counter()
            if use_tier1_gate:
                # Two-Stage Tier-1 -> Tier-2: TabPFN only scores the top-15% elevated slice (~6.7x faster)
                val_proba = _predict_tier2_gated(
                    model=model,
                    df=val_df,
                    X_np=X_val_np,
                    t1_mask=t1_val_mask,
                    encoder=encoder,
                    active_classes=active_classes,
                    pi_true=pi_true if use_ctx else None,
                    pi_ctx=pi_ctx if use_ctx else None,
                )
                eval_proba = _predict_tier2_gated(
                    model=model,
                    df=ep.eval_full_df,
                    X_np=X_eval_np,
                    t1_mask=t1_pass_mask,
                    encoder=encoder,
                    active_classes=active_classes,
                    pi_true=pi_true if use_ctx else None,
                    pi_ctx=pi_ctx if use_ctx else None,
                )
            else:
                val_proba = model.predict_proba(val_df, encoder, active_classes, X_test_np=X_val_np)
                eval_proba = model.predict_proba(
                    ep.eval_full_df, encoder, active_classes, X_test_np=X_eval_np
                )
                if use_ctx:
                    val_proba = recalibrate_prior_odds(val_proba, active_classes, pi_true, pi_ctx)
                    eval_proba = recalibrate_prior_odds(eval_proba, active_classes, pi_true, pi_ctx)
            pred_sec = time.perf_counter() - t_pred0

            calib = calibrate_open_set(
                val_proba,
                y_val,
                active_classes,
                q_conf=q_conf,
                q_entropy=q_ent,
                tier1_mask=t1_val_mask if use_tier1_gate else None,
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

            stage_tag = "T1->T2" if use_tier1_gate else regime[:4]
            print(
                f"    [{gpu_tag} | {w_name} | s{seed} | k={k:2d} | {model_name:15s} ({stage_tag})] "
                f"fit={fit_sec:4.1f}s pred={pred_sec:4.1f}s | "
                f"Rec@1%={100.0 * res['recall_at_1.0_fpr']:5.1f}% | "
                f"F1={res['macro_f1_attacks']:.3f}",
                flush=True,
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

            rows.append({
                "seed": seed,
                "wave_class_id": w_cid,
                "wave_name": w_name,
                "k": int(k),
                "model": model_name,
                "regime": regime,
                "gpu_id": -1 if gpu_id is None else int(gpu_id),
                "fit_seconds": round(fit_sec, 3),
                "pred_seconds": round(pred_sec, 3),
                "tau_05": calib.tau_05,
                "tau_10": calib.tau_10,
                "gamma_conf": calib.gamma_conf,
                "eta_entropy": calib.eta_entropy,
                "known_retention_delta_f1": delta_f1,
                **res,
            })

            # Two-stage Tier-1 -> Tier-2 summary logging
            if regime in ("context_8k", "full_history") and k in (10, max(k_values)):
                s_atk_t2 = np.where(t1_pass_mask, s_atk, 0.0)
                y_pred_10_t2 = np.where(t1_pass_mask, y_pred_10, 0)
                flag_t2 = s_atk_t2 >= calib.tau_10
                flag_full = s_atk >= calib.tau_10
                atk_mask = y_eval_full > 0
                rec_full = float(np.mean(flag_full[atk_mask])) if np.any(atk_mask) else 0.0
                rec_t2 = float(np.mean(flag_t2[atk_mask])) if np.any(atk_mask) else 0.0
                tier2_rows.append({
                    "seed": seed,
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

            # Cache plot artifacts on primary task (Wave 1, first seed)
            if is_primary_plot_task and regime in ("context_8k", "full_history"):
                if model_name == "TabPFN-3.5":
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

                if k == k_roc_target:
                    roc_dump["y_bin"] = (y_eval_full > 0).astype(np.int8)
                    roc_dump["k_target"] = np.array([k_roc_target])
                    roc_dump[f"score__{model_name}"] = s_atk.astype(np.float32)

                if k == max(k_values):
                    lat = profile_model_latency(
                        model=model,
                        sample_df=ep.eval_full_df,
                        encoder=encoder,
                        active_classes=active_classes,
                        tier1_forward_fraction=tier1_frac,
                        n_warmup=1 if fast_smoke else 2,
                        n_batches=3 if fast_smoke else 10,
                        seed=seed,
                    )
                    latency_rows.append(lat)

            # Free VRAM immediately after each model fit/eval
            model.cleanup()

    pd.DataFrame(rows).to_csv(ckpt_file, index=False)
    if tier2_rows:
        pd.DataFrame(tier2_rows).to_csv(t2_ckpt_file, index=False)
    if latency_rows:
        pd.DataFrame(latency_rows).to_csv(lat_ckpt_file, index=False)
    if conf_dump:
        np.savez_compressed(preds_dir / "confusion_k0_vs_k20.npz", **conf_dump)
    if ent_dump:
        np.savez_compressed(preds_dir / "openset_entropy_k0.npz", **ent_dump)
    if roc_dump:
        np.savez_compressed(preds_dir / "roc_pr_k10.npz", **roc_dump)

    release_gpu_memory()
    dt = time.perf_counter() - t0
    print(
        f"    [{gpu_tag}] Completed {w_name} seed={seed} ({len(rows)} runs) in {dt:.1f}s",
        flush=True,
    )
    return {
        "w_name": w_name,
        "seed": seed,
        "gpu_id": gpu_id,
        "n_rows": len(rows),
        "skipped": False,
    }


def run_benchmark(
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    fast_smoke: bool = False,
    mock_models: bool = False,
    resume: bool = True,
) -> None:
    t_start = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    metrics_dir = output_dir / "metrics"
    ckpt_dir = metrics_dir / "checkpoints"
    preds_dir = output_dir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading ledger & exporting timeline summary from {data_path} ...", flush=True)
    df = load_ledger(str(data_path))
    _export_ledger_timeline(df, preds_dir)
    del df

    seeds = cfg["project"]["smoke_seeds"] if fast_smoke else cfg["project"]["seeds"]
    k_values = [0, 5, 20] if fast_smoke else list(cfg["few_shot"]["k_values"])
    waves_cfg = list(cfg["splits"]["waves"])

    n_gpus = 0 if mock_models else detect_cuda_count()
    n_workers = min(n_gpus, 2) if n_gpus >= 2 else 1

    if not mock_models and n_gpus >= 1:
        print(
            f"[2/5] Pre-warming TabPFN-3.5 / 3.5-Fast cache on GPU:0 (detected {n_gpus} GPU(s)) ...",
            flush=True,
        )
        prewarm_tabpfn_checkpoints(device="cuda:0")
    else:
        print(f"[2/5] Skipping GPU pre-warm (mock={mock_models}, gpus={n_gpus}).", flush=True)

    tasks: list[dict[str, Any]] = []
    task_idx = 0
    for w_idx, w_cfg in enumerate(waves_cfg):
        prior_wave_ids = [int(waves_cfg[j]["class_id"]) for j in range(w_idx)]
        for s_idx, seed in enumerate(seeds):
            gpu_id = (task_idx % n_gpus) if n_gpus >= 1 else None
            tasks.append({
                "w_idx": w_idx,
                "w_cid": int(w_cfg["class_id"]),
                "w_name": str(w_cfg["name"]),
                "w_sday": int(w_cfg["start_day"]),
                "prior_wave_ids": prior_wave_ids,
                "seed": int(seed),
                "k_values": k_values,
                "fast_smoke": fast_smoke,
                "mock_models": mock_models,
                "is_primary_plot_task": (w_idx == 0 and s_idx == 0),
                "gpu_id": gpu_id,
                "data_path": str(data_path),
                "ckpt_dir": str(ckpt_dir),
                "preds_dir": str(preds_dir),
                "resume": resume,
                "cfg": cfg,
            })
            task_idx += 1

    print(
        f"[3/5] Dispatching {len(tasks)} (wave, seed) tasks across {n_workers} worker(s) "
        f"(gpus={n_gpus}, k={k_values}, mock={mock_models}, TabPFN=Tier1->Tier2 top-{int(100*cfg['calibration']['tier1_forward_fraction'])}%) ...",
        flush=True,
    )

    if n_workers >= 2 and len(tasks) >= 2:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = [ex.submit(_run_wave_seed_task, t) for t in tasks]
            for fut in as_completed(futures):
                fut.result()
    else:
        for t in tasks:
            _run_wave_seed_task(t)

    print("[4/5] Merging checkpoint CSVs into final metrics tables ...", flush=True)
    bench_parts = [pd.read_csv(p) for p in sorted(ckpt_dir.glob("wave*_seed*.csv"))]
    bench_df = pd.concat(bench_parts, ignore_index=True) if bench_parts else pd.DataFrame()
    bench_df.to_csv(metrics_dir / "benchmark_runs.csv", index=False)

    t2_parts = [pd.read_csv(p) for p in sorted(ckpt_dir.glob("tier2_wave*_seed*.csv"))]
    t2_df = pd.concat(t2_parts, ignore_index=True) if t2_parts else pd.DataFrame()
    t2_df.to_csv(metrics_dir / "tier2_simulation.csv", index=False)

    lat_parts = [pd.read_csv(p) for p in sorted(ckpt_dir.glob("latency_wave*_seed*.csv"))]
    lat_df = pd.concat(lat_parts, ignore_index=True) if lat_parts else pd.DataFrame()
    lat_df.to_csv(metrics_dir / "latency_results.csv", index=False)

    elapsed = time.perf_counter() - t_start
    summary = {
        "project": cfg["project"]["name"],
        "fast_smoke": fast_smoke,
        "mock_models": mock_models,
        "tier1_gated_tabpfn": True,
        "tier1_forward_fraction": float(cfg["calibration"]["tier1_forward_fraction"]),
        "gpu_count": n_gpus,
        "parallel_workers": n_workers,
        "total_runs": int(len(bench_df)),
        "elapsed_seconds": round(elapsed, 2),
        "data_path": str(data_path),
    }
    (metrics_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[5/5] Benchmark finished ({len(bench_df)} runs, {n_workers} worker(s)) in {elapsed:.1f}s -> {output_dir}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open-set few-shot banking fraud benchmark.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--fast-smoke", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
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
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
