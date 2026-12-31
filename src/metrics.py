"""Binary interception, multi-class attribution, open-set discovery & statistical tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC via Mann-Whitney U / average ranks."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(y_score).rank(method="average").to_numpy(dtype=np.float64)
    sum_pos = float(np.sum(ranks[y_true == 1]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (PR-AUC) without sklearn dependency."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp / ranks
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def f1_for_class(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> float:
    tp = int(np.sum((y_true == cls) & (y_pred == cls)))
    fp = int(np.sum((y_true != cls) & (y_pred == cls)))
    fn = int(np.sum((y_true == cls) & (y_pred != cls)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def macro_f1_over_classes(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]
) -> float:
    present = [c for c in classes if np.any(y_true == c)]
    if not present:
        return float("nan")
    return float(np.mean([f1_for_class(y_true, y_pred, c) for c in present]))


def evaluate_episode(
    y_true_full: np.ndarray,
    amounts_full: np.ndarray,
    s_attack_full: np.ndarray,
    y_pred_05_full: np.ndarray,
    y_pred_10_full: np.ndarray,
    norm_ent_full: np.ndarray,
    mask_72h: np.ndarray,
    wave_class_id: int,
    known_attack_classes: list[int],
    k: int,
    tau_05: float,
    tau_10: float,
) -> dict[str, Any]:
    """Compute all binary, multi-class, 72h value, open-set & retention metrics."""
    y_bin = (y_true_full > 0).astype(np.int8)
    legit_mask = y_true_full == 0
    wave_mask = y_true_full == wave_class_id
    known_mask = np.isin(y_true_full, known_attack_classes)

    flag_05 = s_attack_full >= tau_05
    flag_10 = s_attack_full >= tau_10

    # Binary metrics (overall + wave-specific)
    rec_05_all = float(np.mean(flag_05[y_bin == 1])) if np.any(y_bin == 1) else float("nan")
    rec_10_all = float(np.mean(flag_10[y_bin == 1])) if np.any(y_bin == 1) else float("nan")
    rec_05_wave = float(np.mean(flag_05[wave_mask])) if np.any(wave_mask) else float("nan")
    rec_10_wave = float(np.mean(flag_10[wave_mask])) if np.any(wave_mask) else float("nan")
    fpr_05 = float(np.mean(flag_05[legit_mask])) if np.any(legit_mask) else float("nan")
    fpr_10 = float(np.mean(flag_10[legit_mask])) if np.any(legit_mask) else float("nan")
    pr_auc = pr_auc_binary(y_bin, s_attack_full)

    # 72-hour simulated fraud value intercepted (specifically on emerging wave attacks)
    w72_mask = mask_72h & wave_mask
    tot_72h_bdt = float(np.sum(amounts_full[w72_mask])) if np.any(w72_mask) else 0.0
    val_72h_05 = float(np.sum(amounts_full[w72_mask & flag_05])) if np.any(w72_mask) else 0.0
    val_72h_10 = float(np.sum(amounts_full[w72_mask & flag_10])) if np.any(w72_mask) else 0.0
    pct_72h_05 = (100.0 * val_72h_05 / tot_72h_bdt) if tot_72h_bdt > 0 else float("nan")
    pct_72h_10 = (100.0 * val_72h_10 / tot_72h_bdt) if tot_72h_bdt > 0 else float("nan")

    # Multi-class attribution (evaluated at 1.0% FPR operating point, attack classes only)
    active_attacks = list(known_attack_classes) + ([wave_class_id] if k > 0 else [])
    macro_f1_atk = macro_f1_over_classes(y_true_full, y_pred_10_full, active_attacks)
    known_macro_f1 = macro_f1_over_classes(y_true_full, y_pred_10_full, known_attack_classes)

    if k > 0 and np.any(wave_mask):
        wave_recall_mc = float(np.mean(y_pred_10_full[wave_mask] == wave_class_id))
    else:
        wave_recall_mc = 0.0

    # Open-set novelty discovery at k == 0
    if k == 0 and np.any(wave_mask):
        unknown_disc_rate = float(np.mean(y_pred_10_full[wave_mask] == -1))
        # Entropy AUROC separating unseen wave (1) vs known attacks (0)
        os_mask = wave_mask | known_mask
        os_y = (y_true_full[os_mask] == wave_class_id).astype(np.int8)
        os_ent_auroc = roc_auc_binary(os_y, norm_ent_full[os_mask])
        os_flagged_mask = os_mask & flag_10
        if np.any(os_flagged_mask & wave_mask) and np.any(os_flagged_mask & known_mask):
            os_y_f = (y_true_full[os_flagged_mask] == wave_class_id).astype(np.int8)
            os_ent_auroc_flagged = roc_auc_binary(os_y_f, norm_ent_full[os_flagged_mask])
        else:
            os_ent_auroc_flagged = float("nan")
    else:
        unknown_disc_rate = float("nan")
        os_ent_auroc = float("nan")
        os_ent_auroc_flagged = float("nan")

    return {
        "recall_at_0.5_fpr": rec_05_all,
        "recall_at_1.0_fpr": rec_10_all,
        "wave_recall_at_0.5_fpr": rec_05_wave,
        "wave_recall_at_1.0_fpr": rec_10_wave,
        "actual_test_fpr_0.5": fpr_05,
        "actual_test_fpr_1.0": fpr_10,
        "pr_auc_binary": pr_auc,
        "wave_72h_total_bdt": tot_72h_bdt,
        "value_intercepted_72h_bdt_0.5": val_72h_05,
        "value_intercepted_72h_pct_0.5": pct_72h_05,
        "value_intercepted_72h_bdt_1.0": val_72h_10,
        "value_intercepted_72h_pct_1.0": pct_72h_10,
        "macro_f1_attacks": macro_f1_atk,
        "known_macro_f1_attacks": known_macro_f1,
        "wave_recall_multiclass": wave_recall_mc,
        "unknown_discovery_rate": unknown_disc_rate,
        "openset_entropy_auroc": os_ent_auroc,
        "openset_entropy_auroc_flagged": os_ent_auroc_flagged,
        "n_eval_rows": int(len(y_true_full)),
        "n_wave_eval_rows": int(np.sum(wave_mask)),
        "n_wave_72h_rows": int(np.sum(w72_mask)),
    }


def paired_significance(
    a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap 95% CI and Wilcoxon signed-rank p-value for (a - b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    valid = ~(np.isnan(a) | np.isnan(b))
    diff = a[valid] - b[valid]
    if len(diff) == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "wilcoxon_p": float("nan")}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, len(diff), size=len(diff))
        boot_means[i] = float(np.mean(diff[idx]))

    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    if len(diff) >= 2 and np.any(diff != 0.0):
        try:
            _, p_val = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
        except Exception:
            p_val = float("nan")
    else:
        p_val = float("nan")

    return {
        "mean_diff": float(np.mean(diff)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "wilcoxon_p": p_val,
    }
