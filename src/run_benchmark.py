"""Main CLI orchestrator: symmetric, GPU-pinned, pre-encoded, checkpointed benchmark."""

from __future__ import annotations

import argparse
import hashlib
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

# Per-worker state initialized ONCE per spawned GPU process
_WORKER_STATE: dict[str, Any] = {}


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


def _compute_run_signature(
    cfg: dict[str, Any],
    data_path: Path,
    fast_smoke: bool,
    mock_models: bool,
    eval_mode: str,
    max_ctx: int,
    tabpfn_n_est: int,
    tabpfn_fast_n_est: int,
    weight_power: float,
    k_values: list[int],
    seeds: list[int],
) -> str:
    """Fingerprint config + mode + dataset so smoke checkpoints never mix into full runs."""
    st = data_path.stat()
    payload = {
        "fast_smoke": fast_smoke,
        "mock_models": mock_models,
        "eval_mode": eval_mode,
        "max_ctx": max_ctx,
        "tabpfn_n_est": tabpfn_n_est,
        "tabpfn_fast_n_est": tabpfn_fast_n_est,
        "weight_power": weight_power,
        "k_values": k_values,
        "seeds": seeds,
        "run_ctx_ablation": bool(cfg["models"].get("run_context_matched_gbdt_ablation", True))
        and (not fast_smoke),
        "tier1_forward_fraction": float(cfg["calibration"]["tier1_forward_fraction"]),
        "data_name": data_path.name,
        "data_size": int(st.st_size),
        "schema_version": 2,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _compute_causal_prior_prevalence(
    df: pd.DataFrame,
    waves_cfg: list[dict[str, Any]],
    current_wave_start_day: int,
    prior_wave_ids: list[int],
) -> dict[int, float]:
    """Estimate each prior onboarded wave's empirical prevalence strictly before current onset."""
    out: dict[int, float] = {}
    start_map = {int(w["class_id"]): int(w["start_day"]) for w in waves_cfg}
    for pid in prior_wave_ids:
        sday = start_map.get(pid, 1)
        win = df[(df["day_index"] >= sday) & (df["day_index"] < current_wave_start_day)]
        if len(win) > 0:
            rate = float((win["label_class"] == pid).mean())
            out[pid] = max(rate, 1e-4)
        else:
            out[pid] = 0.004
    return out


def _predict_tier2_gated(
    model: Any,
    df: pd.DataFrame,
    X_np: np.ndarray,
    X_lgb: np.ndarray,
    X_cb: pd.DataFrame,
    t1_mask: np.ndarray,
    encoder: SafeCategoricalEncoder,
    active_classes: list[int],
    pi_true: dict[int, float] | None = None,
    pi_src: dict[int, float] | None = None,
) -> np.ndarray:
    """
    Symmetric Two-Stage Tier-1 -> Tier-2 inference:
    Only forwards the elevated Tier-1 candidate slice (~15% of traffic) to Tier-2;
    routine legitimate traffic (t1_mask == False) is resolved as legitimate immediately.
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
            X_test_lgb=X_lgb[pass_idx],
            X_test_cb=X_cb.iloc[pass_idx],
        )
        if pi_true is not None and pi_src is not None:
            sub_proba = recalibrate_prior_odds(sub_proba, active_classes, pi_true, pi_src)
        proba[pass_idx] = sub_proba
    return proba


def _build_worker_state(
    data_path: str,
    cfg: dict[str, Any],
    gpu_id: int | None,
    n_cpu_threads: int,
) -> dict[str, Any]:
    """Load, split, and pre-encode static base/val datasets once per worker process."""
    df = load_ledger(data_path)
    base_train, val_df, wave_dfs = split_chronological(df, cfg)
    encoder = SafeCategoricalEncoder().fit(base_train)

    X_val_np = encoder.transform_numpy(val_df)
    X_val_lgb = encoder.numpy_to_lightgbm(X_val_np)
    X_val_cb = encoder.transform_catboost(val_df)

    # Pre-encode wave windows once per worker so episodes only slice by row index
    wave_encoded: dict[int, tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]] = {}
    for cid, wdf in wave_dfs.items():
        wdf_s = wdf.sort_values(
            ["timestamp"] + [c for c in ("account_id", "txn_id") if c in wdf.columns],
            kind="mergesort",
        ).reset_index(drop=True)
        w_np = encoder.transform_numpy(wdf_s)
        wave_encoded[cid] = (
            wdf_s,
            w_np,
            encoder.numpy_to_lightgbm(w_np),
            encoder.transform_catboost(wdf_s),
        )

    return {
        "gpu_id": gpu_id,
        "device": "cuda:0" if gpu_id is not None else "cpu",
        "gpu_tag": f"GPU:{gpu_id}" if gpu_id is not None else "CPU",
        "n_cpu_threads": n_cpu_threads,
        "df": df,
        "base_train": base_train,
        "val_df": val_df,
        "y_val": val_df["label_class"].to_numpy(dtype=int),
        "wave_dfs": wave_dfs,
        "wave_encoded": wave_encoded,
        "encoder": encoder,
        "X_val_np": X_val_np,
        "X_val_lgb": X_val_lgb,
        "X_val_cb": X_val_cb,
        "vram_logged": False,
    }


def _init_gpu_worker(
    gpu_queue: Any,
    data_path: str,
    cfg: dict[str, Any],
    n_cpu_threads: int,
) -> None:
    """Initializer executed ONCE per worker process BEFORE CUDA libraries are imported."""
    gpu_id = gpu_queue.get()
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(_build_worker_state(data_path, cfg, gpu_id, n_cpu_threads))
    print(
        f"  [WORKER INIT] Pinned PID={os.getpid()} -> {_WORKER_STATE['gpu_tag']} "
        f"(threads={n_cpu_threads}, ledger loaded once)",
        flush=True,
    )


def _precompute_tier1_cache(
    base_train: pd.DataFrame,
    val_df: pd.DataFrame,
    wave_dfs: dict[int, pd.DataFrame],
    encoder: SafeCategoricalEncoder,
    seeds: list[int],
    tier1_frac: float,
    mock_models: bool,
) -> dict[int, dict[str, Any]]:
    """Fit Tier-1 pre-filter once per seed in main process (zero worker CPU contention)."""
    n_jobs = max(1, os.cpu_count() or 2)
    X_base_np = encoder.transform_numpy(base_train)
    X_base_lgb = encoder.numpy_to_lightgbm(X_base_np)
    X_val_np = encoder.transform_numpy(val_df)
    X_val_lgb = encoder.numpy_to_lightgbm(X_val_np)

    wave_mats: dict[int, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for cid, wdf in wave_dfs.items():
        wdf_s = wdf.sort_values(
            ["timestamp"] + [c for c in ("account_id", "txn_id") if c in wdf.columns],
            kind="mergesort",
        ).reset_index(drop=True)
        w_np = encoder.transform_numpy(wdf_s)
        wave_mats[cid] = (wdf_s, w_np, encoder.numpy_to_lightgbm(w_np))

    cache: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        t1 = Tier1PreFilter(seed=seed, mock=mock_models, n_jobs=n_jobs).fit(
            base_train, encoder, X_train_np=X_base_np, X_train_lgb=X_base_lgb
        )
        t1_val_scores = t1.score(val_df, encoder, X_np=X_val_np, X_lgb=X_val_lgb)
        thresh = float(np.quantile(t1_val_scores, 1.0 - tier1_frac))
        wave_scores: dict[int, np.ndarray] = {}
        for cid, (wdf_s, w_np, w_lgb) in wave_mats.items():
            wave_scores[cid] = t1.score(wdf_s, encoder, X_np=w_np, X_lgb=w_lgb)
        cache[int(seed)] = {
            "thresh": thresh,
            "t1_val_mask": t1_val_scores >= thresh,
            "wave_scores": wave_scores,
        }
    return cache


def _run_wave_seed_task(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one independent (wave, seed) task inside its dedicated pinned worker."""
    st = _WORKER_STATE
    gpu_id = st["gpu_id"]
    device = st["device"]
    gpu_tag = st["gpu_tag"]
    n_cpu_threads = int(st["n_cpu_threads"])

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
    eval_mode = str(task["eval_mode"])
    cfg = task["cfg"]
    t1_info = task["t1_info"]

    ckpt_file = ckpt_dir / f"wave{w_cid}_seed{seed}.csv"
    t2_ckpt_file = ckpt_dir / f"tier2_wave{w_cid}_seed{seed}.csv"
    conf_file = preds_dir / "confusion_k0_vs_k20.npz"
    ent_file = preds_dir / "openset_entropy_k0.npz"
    roc_file = preds_dir / "roc_pr_k10.npz"

    plot_ok = (not is_primary_plot_task) or (conf_file.exists() and ent_file.exists() and roc_file.exists())
    if task["resume"] and ckpt_file.exists() and t2_ckpt_file.exists() and plot_ok:
        print(f"    [RESUME] Skipping already-completed {w_name} seed={seed}", flush=True)
        return {
            "w_name": w_name,
            "seed": seed,
            "gpu_id": gpu_id,
            "n_rows": len(pd.read_csv(ckpt_file)),
            "skipped": True,
        }

    t0 = time.perf_counter()
    df = st["df"]
    base_train = st["base_train"]
    val_df = st["val_df"]
    y_val = st["y_val"]
    encoder: SafeCategoricalEncoder = st["encoder"]
    X_val_np = st["X_val_np"]
    X_val_lgb = st["X_val_lgb"]
    X_val_cb = st["X_val_cb"]
    wdf_s, w_np_all, w_lgb_all, w_cb_all = st["wave_encoded"][w_cid]

    horizon_h = int(cfg["few_shot"]["eval_horizon_hours"])
    prior_cap = int(cfg["few_shot"]["prior_wave_retention_cap"])
    models_cfg = cfg["models"]
    max_ctx = int(models_cfg["tabpfn_smoke_ctx"] if fast_smoke else models_cfg["tabpfn_max_ctx"])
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
    tabpfn_chunk_cuda = int(models_cfg.get("tabpfn_chunk_size_cuda", 4096))
    weight_power = float(models_cfg.get("gbdt_weight_power", 0.75))
    early_stop = int(models_cfg["gbdt_early_stopping"])
    run_ctx_ablation = bool(models_cfg.get("run_context_matched_gbdt_ablation", True)) and (
        not fast_smoke
    )
    q_conf = float(cfg["calibration"]["openset_known_quantile_conf"])
    q_ent = float(cfg["calibration"]["openset_known_quantile_entropy"])

    t1_thresh = float(t1_info["thresh"])
    t1_val_mask = t1_info["t1_val_mask"]
    t1_wave_scores = t1_info["wave_scores"][w_cid]

    prior_wave_df = build_prior_wave_pool(
        df,
        current_wave_start_day=w_sday,
        prior_wave_ids=prior_wave_ids,
        cap_per_wave=prior_cap,
        seed=seed,
    )
    prior_wave_prev = _compute_causal_prior_prevalence(
        df, list(cfg["splits"]["waves"]), w_sday, prior_wave_ids
    )

    rows: list[dict[str, Any]] = []
    tier2_rows: list[dict[str, Any]] = []
    baseline_known_f1: dict[tuple[str, str], float] = {}

    conf_dump: dict[str, np.ndarray] = {}
    ent_dump: dict[str, np.ndarray] = {}
    roc_dump: dict[str, np.ndarray] = {}
    k_roc_target = 10 if 10 in k_values else max(k_values)

    # Precompute Tier-1 row alignment via txn_id positional mapping
    if "txn_id" in wdf_s.columns:
        id_to_pos = dict(zip(wdf_s["txn_id"].to_numpy(), np.arange(len(wdf_s), dtype=np.int64)))
        id_to_t1 = dict(zip(wdf_s["txn_id"].to_numpy(), t1_wave_scores))
    else:
        id_to_pos = {}
        id_to_t1 = {}

    ctx_tag = f"context_{max_ctx}"

    for k in k_values:
        ep = sample_k_shot_wave(
            wave_df=wdf_s,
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
            prior_wave_prevalence=prior_wave_prev,
        )
        full_train_df = pd.concat(
            [base_train, prior_wave_df, ep.support_wave_df], ignore_index=True
        )

        # Pre-encode feature matrices ONCE per (wave, seed, k) episode for ALL model types
        X_ctx_np = encoder.transform_numpy(ctx_df)
        X_ctx_lgb = encoder.numpy_to_lightgbm(X_ctx_np)
        X_ctx_cb = encoder.transform_catboost(ctx_df)

        X_full_np = encoder.transform_numpy(full_train_df)
        X_full_lgb = encoder.numpy_to_lightgbm(X_full_np)
        X_full_cb = encoder.transform_catboost(full_train_df)

        if "txn_id" in ep.eval_full_df.columns and id_to_pos:
            eval_txn_ids = ep.eval_full_df["txn_id"].to_numpy()
            eval_pos = np.array([id_to_pos[tid] for tid in eval_txn_ids], dtype=np.int64)
            X_eval_np = w_np_all[eval_pos]
            X_eval_lgb = w_lgb_all[eval_pos]
            X_eval_cb = w_cb_all.iloc[eval_pos].reset_index(drop=True)
            t1_pass_mask = np.array([id_to_t1[tid] for tid in eval_txn_ids], dtype=np.float64) >= t1_thresh
        else:
            X_eval_np = encoder.transform_numpy(ep.eval_full_df)
            X_eval_lgb = encoder.numpy_to_lightgbm(X_eval_np)
            X_eval_cb = encoder.transform_catboost(ep.eval_full_df)
            t1_pass_mask = np.ones(len(ep.eval_full_df), dtype=bool)

        y_eval_full = ep.eval_full_df["label_class"].to_numpy(dtype=int)
        amt_full = ep.eval_full_df["amount_bdt"].to_numpy(dtype=np.float64)
        mask_72h_arr = (
            ep.eval_full_df["timestamp"] <= (ep.cutoff_ts + pd.Timedelta(hours=horizon_h))
        ).to_numpy(dtype=bool)

        # Stack val + eval for a single TabPFN predict_proba dispatch in full_stream mode
        X_val_eval_np = np.vstack([X_val_np, X_eval_np]) if eval_mode == "full_stream" else None
        n_val = len(val_df)

        eval_jobs: list[tuple[str, str]] = [
            (m, ctx_tag if m.startswith("TabPFN") else "full_history")
            for m in PRIMARY_MODELS
        ]
        if run_ctx_ablation:
            eval_jobs.extend([(m, "context_matched") for m in GBDT_MODELS])

        use_tier1_gate = eval_mode == "tier2_gated"

        for model_name, regime in eval_jobs:
            use_ctx = regime in (ctx_tag, "context_matched")
            tr_df = ctx_df if use_ctx else full_train_df
            X_tr_np = X_ctx_np if use_ctx else X_full_np
            X_tr_lgb = X_ctx_lgb if use_ctx else X_full_lgb
            X_tr_cb = X_ctx_cb if use_ctx else X_full_cb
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
                tabpfn_chunk_size_cuda=tabpfn_chunk_cuda,
                weight_power=weight_power,
                n_jobs=n_cpu_threads,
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
                X_train_lgb=X_tr_lgb,
                X_val_lgb=X_val_lgb,
                X_train_cb=X_tr_cb,
                X_val_cb=X_val_cb,
            )
            fit_sec = time.perf_counter() - t_fit0

            # Determine exact source prior for Bayes recalibration back to pi_true
            if model_name.startswith("TabPFN"):
                pi_src = pi_ctx
            elif model.effective_priors_ is not None:
                pi_src = model.effective_priors_
            else:
                pi_src = pi_ctx if use_ctx else None

            t_pred0 = time.perf_counter()
            if use_tier1_gate:
                # Symmetric Tier-1 -> Tier-2 gating applied identically to ALL 5 models
                val_proba = _predict_tier2_gated(
                    model=model,
                    df=val_df,
                    X_np=X_val_np,
                    X_lgb=X_val_lgb,
                    X_cb=X_val_cb,
                    t1_mask=t1_val_mask,
                    encoder=encoder,
                    active_classes=active_classes,
                    pi_true=pi_true if pi_src is not None else None,
                    pi_src=pi_src,
                )
                eval_proba = _predict_tier2_gated(
                    model=model,
                    df=ep.eval_full_df,
                    X_np=X_eval_np,
                    X_lgb=X_eval_lgb,
                    X_cb=X_eval_cb,
                    t1_mask=t1_pass_mask,
                    encoder=encoder,
                    active_classes=active_classes,
                    pi_true=pi_true if pi_src is not None else None,
                    pi_src=pi_src,
                )
            elif model_name.startswith("TabPFN") and X_val_eval_np is not None:
                combined_df = pd.concat([val_df, ep.eval_full_df], ignore_index=True)
                comb_proba = model.predict_proba(
                    combined_df,
                    encoder,
                    active_classes,
                    X_test_np=X_val_eval_np,
                )
                if pi_src is not None:
                    comb_proba = recalibrate_prior_odds(comb_proba, active_classes, pi_true, pi_src)
                val_proba = comb_proba[:n_val]
                eval_proba = comb_proba[n_val:]
            else:
                val_proba = model.predict_proba(
                    val_df,
                    encoder,
                    active_classes,
                    X_test_np=X_val_np,
                    X_test_lgb=X_val_lgb,
                    X_test_cb=X_val_cb,
                )
                eval_proba = model.predict_proba(
                    ep.eval_full_df,
                    encoder,
                    active_classes,
                    X_test_np=X_eval_np,
                    X_test_lgb=X_eval_lgb,
                    X_test_cb=X_eval_cb,
                )
                if pi_src is not None:
                    val_proba = recalibrate_prior_odds(val_proba, active_classes, pi_true, pi_src)
                    eval_proba = recalibrate_prior_odds(eval_proba, active_classes, pi_true, pi_src)
            pred_sec = time.perf_counter() - t_pred0

            if (not st["vram_logged"]) and model_name == "TabPFN-3.5" and device.startswith("cuda"):
                try:
                    import torch

                    if torch.cuda.is_available():
                        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                        print(
                            f"    [{gpu_tag}] Peak VRAM after first TabPFN-3.5 episode: {peak_mb:.0f} MB "
                            f"(ctx={len(tr_df)}, chunk={tabpfn_chunk_cuda}, n_est={tabpfn_n_est})",
                            flush=True,
                        )
                        st["vram_logged"] = True
                except Exception:
                    pass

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

            stage_tag = "T1->T2" if use_tier1_gate else ("ctx " if regime == "context_matched" else "full")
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
                "eval_mode": eval_mode,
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

            # Non-circular Two-Stage Tier-1 -> Tier-2 retention logging
            if regime in (ctx_tag, "full_history") and k in (10, max(k_values)):
                atk_mask = y_eval_full > 0
                t1_capture = (
                    float(np.mean(t1_pass_mask[atk_mask])) if np.any(atk_mask) else float("nan")
                )
                if use_tier1_gate:
                    # Already gated by Tier-1: report Tier-1 attack capture rate directly (never fake 100%)
                    rec_full = float("nan")
                    rec_t2 = float(np.mean((s_atk >= calib.tau_10)[atk_mask])) if np.any(atk_mask) else 0.0
                    retention_ratio = t1_capture
                    t2_macro_f1 = float(res["macro_f1_attacks"])
                else:
                    s_atk_t2 = np.where(t1_pass_mask, s_atk, 0.0)
                    y_pred_10_t2 = np.where(t1_pass_mask, y_pred_10, 0)
                    flag_t2 = s_atk_t2 >= calib.tau_10
                    flag_full = s_atk >= calib.tau_10
                    rec_full = float(np.mean(flag_full[atk_mask])) if np.any(atk_mask) else 0.0
                    rec_t2 = float(np.mean(flag_t2[atk_mask])) if np.any(atk_mask) else 0.0
                    retention_ratio = (rec_t2 / rec_full) if rec_full > 0 else 1.0
                    t2_macro_f1 = float(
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
                    )
                tier2_rows.append({
                    "seed": seed,
                    "wave_name": w_name,
                    "k": int(k),
                    "model": model_name,
                    "eval_mode": eval_mode,
                    "tier1_pass_rate": float(np.mean(t1_pass_mask)),
                    "tier1_attack_capture_rate": t1_capture,
                    "full_stream_recall_1.0_fpr": rec_full,
                    "tier2_recall_1.0_fpr": rec_t2,
                    "recall_retention_ratio": retention_ratio,
                    "tier2_macro_f1_attacks": t2_macro_f1,
                })

            # Cache plot artifacts on primary task (Wave 1, first seed)
            if is_primary_plot_task and regime in (ctx_tag, "full_history"):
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

            # Free VRAM immediately after each model fit/eval
            model.cleanup()

    pd.DataFrame(rows).to_csv(ckpt_file, index=False)
    if tier2_rows:
        pd.DataFrame(tier2_rows).to_csv(t2_ckpt_file, index=False)
    if conf_dump:
        np.savez_compressed(conf_file, **conf_dump)
    if ent_dump:
        np.savez_compressed(ent_file, **ent_dump)
    if roc_dump:
        np.savez_compressed(roc_file, **roc_dump)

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


def _run_isolated_latency_benchmark(
    data_path: Path,
    cfg: dict[str, Any],
    metrics_dir: Path,
    fast_smoke: bool,
    mock_models: bool,
) -> None:
    """Measure isolated GPU/CPU inference latency with zero concurrent worker contention."""
    df = load_ledger(str(data_path))
    base_train, val_df, wave_dfs = split_chronological(df, cfg)
    encoder = SafeCategoricalEncoder().fit(base_train)

    waves_cfg = list(cfg["splits"]["waves"])
    w0 = waves_cfg[0]
    w_cid = int(w0["class_id"])
    w_name = str(w0["name"])
    seed = int((cfg["project"]["smoke_seeds"] if fast_smoke else cfg["project"]["seeds"])[0])
    k_values = [0, 5, 20] if fast_smoke else list(cfg["few_shot"]["k_values"])
    k_max = max(k_values)
    horizon_h = int(cfg["few_shot"]["eval_horizon_hours"])
    models_cfg = cfg["models"]
    max_ctx = int(models_cfg["tabpfn_smoke_ctx"] if fast_smoke else models_cfg["tabpfn_max_ctx"])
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
    tabpfn_chunk_cuda = int(models_cfg.get("tabpfn_chunk_size_cuda", 4096))
    weight_power = float(models_cfg.get("gbdt_weight_power", 0.75))
    early_stop = int(models_cfg["gbdt_early_stopping"])
    tier1_frac = float(cfg["calibration"]["tier1_forward_fraction"])
    n_jobs = max(1, os.cpu_count() or 2)
    device = "cpu" if mock_models else ("cuda:0" if detect_cuda_count() > 0 else "cpu")

    ep = sample_k_shot_wave(wave_dfs[w_cid], w_cid, w_name, k=k_max, seed=seed, horizon_hours=horizon_h)
    active_classes = [0, 1, 2, 3, w_cid]
    prior_empty = df.iloc[0:0].copy()
    ctx_df, _, _ = build_tabpfn_context(base_train, prior_empty, ep.support_wave_df, max_ctx=max_ctx, seed=seed)
    full_train_df = pd.concat([base_train, ep.support_wave_df], ignore_index=True)

    X_ctx_np = encoder.transform_numpy(ctx_df)
    X_full_np = encoder.transform_numpy(full_train_df)
    X_full_lgb = encoder.numpy_to_lightgbm(X_full_np)
    X_full_cb = encoder.transform_catboost(full_train_df)
    X_val_np = encoder.transform_numpy(val_df)
    X_val_lgb = encoder.numpy_to_lightgbm(X_val_np)
    X_val_cb = encoder.transform_catboost(val_df)
    y_val = val_df["label_class"].to_numpy(dtype=int)

    lat_rows: list[dict[str, Any]] = []
    for model_name in PRIMARY_MODELS:
        use_ctx = model_name.startswith("TabPFN")
        tr_df = ctx_df if use_ctx else full_train_df
        y_tr = tr_df["label_class"].to_numpy(dtype=int)
        n_est = tabpfn_n_est if model_name == "TabPFN-3.5" else (tabpfn_fast_n_est if model_name == "TabPFN-3.5-Fast" else None)
        model = create_model(
            model_name=model_name,
            seed=seed,
            early_stopping=early_stop,
            mock=mock_models,
            device=device,
            fast_smoke=fast_smoke,
            tabpfn_n_estimators=n_est,
            tabpfn_chunk_size_cuda=tabpfn_chunk_cuda,
            weight_power=weight_power,
            n_jobs=n_jobs,
        )
        model.fit(
            tr_df,
            y_tr,
            encoder,
            val_df=val_df,
            y_val=y_val,
            X_train_np=X_ctx_np if use_ctx else X_full_np,
            X_val_np=X_val_np,
            X_train_lgb=None if use_ctx else X_full_lgb,
            X_val_lgb=X_val_lgb,
            X_train_cb=None if use_ctx else X_full_cb,
            X_val_cb=X_val_cb,
        )
        lat = profile_model_latency(
            model=model,
            sample_df=ep.eval_full_df,
            encoder=encoder,
            active_classes=active_classes,
            tier1_forward_fraction=tier1_frac,
            n_warmup=1 if fast_smoke else 2,
            n_batches=5 if fast_smoke else 10,
            seed=seed,
        )
        lat_rows.append(lat)
        print(
            f"    [LATENCY] {model_name:15s} | {lat['hardware']} | "
            f"p50={lat['median_ms_per_1k']:6.1f} ms/1k | p95={lat['p95_ms_per_1k']:6.1f} ms/1k | "
            f"Eff. TPS={lat['tier2_effective_tps']:,.0f}",
            flush=True,
        )
        model.cleanup()

    pd.DataFrame(lat_rows).to_csv(metrics_dir / "latency_results.csv", index=False)


def run_benchmark(
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    fast_smoke: bool = False,
    mock_models: bool = False,
    resume: bool = True,
    eval_mode_override: str | None = None,
) -> None:
    t_start = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    eval_mode = eval_mode_override or str(cfg["calibration"].get("eval_mode", "full_stream"))
    if eval_mode not in ("full_stream", "tier2_gated"):
        raise ValueError(f"Unsupported eval_mode: {eval_mode}")

    metrics_dir = output_dir / "metrics"
    ckpt_dir = metrics_dir / "checkpoints"
    preds_dir = output_dir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in (cfg["project"]["smoke_seeds"] if fast_smoke else cfg["project"]["seeds"])]
    k_values = [0, 5, 20] if fast_smoke else [int(k) for k in cfg["few_shot"]["k_values"]]
    waves_cfg = list(cfg["splits"]["waves"])
    models_cfg = cfg["models"]
    max_ctx = int(models_cfg["tabpfn_smoke_ctx"] if fast_smoke else models_cfg["tabpfn_max_ctx"])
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
    weight_power = float(models_cfg.get("gbdt_weight_power", 0.75))
    tier1_frac = float(cfg["calibration"]["tier1_forward_fraction"])

    run_sig = _compute_run_signature(
        cfg, data_path, fast_smoke, mock_models, eval_mode, max_ctx,
        tabpfn_n_est, tabpfn_fast_n_est, weight_power, k_values, seeds,
    )
    sig_file = ckpt_dir / "run_signature.json"
    if sig_file.exists():
        old_sig = json.loads(sig_file.read_text(encoding="utf-8")).get("signature")
        if old_sig != run_sig:
            print(
                f"[RESUME GUARD] Config/mode changed ({old_sig} -> {run_sig}); clearing stale checkpoints.",
                flush=True,
            )
            for p in ckpt_dir.glob("*.csv"):
                p.unlink()
            for p in (preds_dir / "confusion_k0_vs_k20.npz", preds_dir / "openset_entropy_k0.npz", preds_dir / "roc_pr_k10.npz"):
                if p.exists():
                    p.unlink()
            resume = False
    elif any(ckpt_dir.glob("*.csv")):
        print("[RESUME GUARD] Legacy untagged checkpoints found; clearing to prevent mixing runs.", flush=True)
        for p in ckpt_dir.glob("*.csv"):
            p.unlink()
        resume = False
    sig_file.write_text(json.dumps({"signature": run_sig, "fast_smoke": fast_smoke, "eval_mode": eval_mode}, indent=2), encoding="utf-8")

    print(f"[1/5] Loading ledger, exporting timeline & fitting Tier-1 cache once/seed from {data_path} ...", flush=True)
    df = load_ledger(str(data_path))
    _export_ledger_timeline(df, preds_dir)
    base_train, val_df, wave_dfs = split_chronological(df, cfg)
    encoder = SafeCategoricalEncoder().fit(base_train)
    t1_cache = _precompute_tier1_cache(
        base_train, val_df, wave_dfs, encoder, seeds, tier1_frac, mock_models
    )
    del df, base_train, val_df, wave_dfs, encoder

    n_gpus = 0 if mock_models else detect_cuda_count()
    n_workers = min(n_gpus, 2) if n_gpus >= 2 else 1
    n_cpu_threads = max(1, (os.cpu_count() or 4) // n_workers)

    if not mock_models and n_gpus >= 1:
        print(
            f"[2/5] Pre-warming TabPFN-3.5 / 3.5-Fast cache on GPU:0 (detected {n_gpus} GPU(s)) ...",
            flush=True,
        )
        prewarm_tabpfn_checkpoints(device="cuda:0")
    else:
        print(f"[2/5] Skipping GPU pre-warm (mock={mock_models}, gpus={n_gpus}).", flush=True)

    tasks: list[dict[str, Any]] = []
    for w_idx, w_cfg in enumerate(waves_cfg):
        prior_wave_ids = [int(waves_cfg[j]["class_id"]) for j in range(w_idx)]
        for s_idx, seed in enumerate(seeds):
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
                "eval_mode": eval_mode,
                "t1_info": t1_cache[int(seed)],
                "data_path": str(data_path),
                "ckpt_dir": str(ckpt_dir),
                "preds_dir": str(preds_dir),
                "resume": resume,
                "cfg": cfg,
            })

    # Dispatch primary plot task first, then heaviest-looking waves to balance tail finish time
    tasks.sort(key=lambda t: (0 if t["is_primary_plot_task"] else 1, -len(t["prior_wave_ids"]), t["seed"]))

    print(
        f"[3/5] Dispatching {len(tasks)} (wave, seed) tasks across {n_workers} pinned worker(s) "
        f"(gpus={n_gpus}, threads/worker={n_cpu_threads}, eval_mode={eval_mode}, "
        f"ctx={max_ctx}, n_est={tabpfn_n_est}/{tabpfn_fast_n_est}, w_pow={weight_power}, "
        f"k={k_values}, mock={mock_models}) ...",
        flush=True,
    )

    if n_workers >= 2 and len(tasks) >= 2:
        mp_ctx = mp.get_context("spawn")
        with mp_ctx.Manager() as mgr:
            gpu_queue = mgr.Queue()
            for g in range(n_workers):
                gpu_queue.put(g)
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mp_ctx,
                initializer=_init_gpu_worker,
                initargs=(gpu_queue, str(data_path), cfg, n_cpu_threads),
            ) as ex:
                futures = [ex.submit(_run_wave_seed_task, t) for t in tasks]
                for fut in as_completed(futures):
                    fut.result()
    else:
        gpu_id = 0 if n_gpus >= 1 else None
        _WORKER_STATE.clear()
        _WORKER_STATE.update(_build_worker_state(str(data_path), cfg, gpu_id, n_cpu_threads))
        for t in tasks:
            _run_wave_seed_task(t)
        _WORKER_STATE.clear()

    print("[4/5] Running isolated inference latency profiling (zero worker contention) ...", flush=True)
    _run_isolated_latency_benchmark(data_path, cfg, metrics_dir, fast_smoke=fast_smoke, mock_models=mock_models)

    print("[5/5] Merging checkpoint CSVs into final metrics tables ...", flush=True)
    bench_parts = [pd.read_csv(p) for p in sorted(ckpt_dir.glob("wave*_seed*.csv"))]
    bench_df = pd.concat(bench_parts, ignore_index=True) if bench_parts else pd.DataFrame()
    bench_df.to_csv(metrics_dir / "benchmark_runs.csv", index=False)

    t2_parts = [pd.read_csv(p) for p in sorted(ckpt_dir.glob("tier2_wave*_seed*.csv"))]
    t2_df = pd.concat(t2_parts, ignore_index=True) if t2_parts else pd.DataFrame()
    t2_df.to_csv(metrics_dir / "tier2_simulation.csv", index=False)

    elapsed = time.perf_counter() - t_start
    summary = {
        "project": cfg["project"]["name"],
        "run_signature": run_sig,
        "fast_smoke": fast_smoke,
        "mock_models": mock_models,
        "eval_mode": eval_mode,
        "tier1_gated_tabpfn": (eval_mode == "tier2_gated"),
        "tier1_forward_fraction": tier1_frac,
        "tabpfn_max_ctx": max_ctx,
        "tabpfn_n_estimators": tabpfn_n_est,
        "tabpfn_fast_n_estimators": tabpfn_fast_n_est,
        "gbdt_weight_power": weight_power,
        "k_values": k_values,
        "seeds": seeds,
        "gpu_count": n_gpus,
        "parallel_workers": n_workers,
        "total_runs": int(len(bench_df)),
        "elapsed_seconds": round(elapsed, 2),
        "data_path": str(data_path),
    }
    (metrics_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Benchmark finished ({len(bench_df)} runs, {n_workers} worker(s), eval_mode={eval_mode}) "
        f"in {elapsed:.1f}s -> {output_dir}",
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
        "--eval-mode",
        type=str,
        choices=["full_stream", "tier2_gated"],
        default=None,
        help="Override eval_mode from config (full_stream or symmetric tier2_gated).",
    )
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
        eval_mode_override=args.eval_mode,
    )


if __name__ == "__main__":
    main()
