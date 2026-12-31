"""Fixed-FPR calibration, Bayes prior-odds recalibration, and open-set Unknown gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OpenSetCalibration:
    tau_05: float
    tau_10: float
    gamma_conf: float
    eta_entropy: float
    active_classes: list[int]


def recalibrate_prior_odds(
    proba: np.ndarray,
    active_classes: list[int],
    pi_true: dict[int, float],
    pi_ctx: dict[int, float],
) -> np.ndarray:
    """Exact Bayes prior-odds adjustment for class-subsampled context windows."""
    proba = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    ratios = np.array(
        [
            float(pi_true.get(c, 1e-4)) / max(float(pi_ctx.get(c, 1e-4)), 1e-9)
            for c in active_classes
        ],
        dtype=np.float64,
    )
    adj = proba * ratios[None, :]
    adj /= np.sum(adj, axis=1, keepdims=True)
    return adj


def compute_attack_score(proba: np.ndarray, active_classes: list[int]) -> np.ndarray:
    """Binary attack score s_attack = 1 - p(legitimate)."""
    legit_idx = active_classes.index(0)
    return 1.0 - np.clip(proba[:, legit_idx], 0.0, 1.0)


def compute_conditional_uncertainty(
    proba: np.ndarray, active_classes: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """
    Compute conditional probabilities over active attack classes c >= 1:
    Returns (cond_proba, peak_conf, norm_entropy, attack_classes).
    """
    atk_indices = [i for i, c in enumerate(active_classes) if c > 0]
    atk_classes = [active_classes[i] for i in atk_indices]
    p_atk = np.clip(proba[:, atk_indices], 0.0, 1.0)
    raw_sum = np.sum(p_atk, axis=1, keepdims=True)
    denom = raw_sum + 1e-12
    cond = p_atk / denom
    peak_conf = np.max(cond, axis=1)
    n_atk = len(atk_classes)
    if n_atk <= 1:
        norm_entropy = np.zeros(len(proba), dtype=np.float64)
    else:
        ent = -np.sum(cond * np.log(np.clip(cond, 1e-12, 1.0)), axis=1)
        norm_entropy = ent / np.log(float(n_atk))
        # Rows with zero attack mass (e.g., Tier-1 skipped) carry no class-attribution certainty
        zero_mass = raw_sum[:, 0] <= 1e-11
        if np.any(zero_mass):
            norm_entropy[zero_mass] = 1.0
    return cond, peak_conf, norm_entropy, atk_classes


def calibrate_open_set(
    val_proba: np.ndarray,
    y_val: np.ndarray,
    active_classes: list[int],
    q_conf: float = 0.10,
    q_entropy: float = 0.90,
    tier1_mask: np.ndarray | None = None,
) -> OpenSetCalibration:
    """Calibrate fixed-FPR thresholds on y_val==0 and open-set gates on Tier-2 y_val>0."""
    y_val = np.asarray(y_val, dtype=int)
    s_val = compute_attack_score(val_proba, active_classes)
    legit_scores = s_val[y_val == 0]
    if len(legit_scores) == 0:
        tau_05, tau_10 = 0.5, 0.5
    else:
        tau_05 = float(np.quantile(legit_scores, 0.995))
        tau_10 = float(np.quantile(legit_scores, 0.990))

    _, peak_conf, norm_ent, _ = compute_conditional_uncertainty(val_proba, active_classes)
    atk_mask = y_val > 0
    if tier1_mask is not None:
        t2_atk_mask = atk_mask & np.asarray(tier1_mask, dtype=bool)
        if np.any(t2_atk_mask):
            atk_mask = t2_atk_mask
    if np.any(atk_mask):
        gamma = float(np.quantile(peak_conf[atk_mask], q_conf))
        eta = float(np.quantile(norm_ent[atk_mask], q_entropy))
    else:
        gamma, eta = 0.45, 0.75

    return OpenSetCalibration(
        tau_05=tau_05,
        tau_10=tau_10,
        gamma_conf=gamma,
        eta_entropy=eta,
        active_classes=list(active_classes),
    )


def route_open_set(
    proba: np.ndarray,
    calib: OpenSetCalibration,
    fpr_level: str = "1.0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unified routing rule:
    - s_attack < tau -> 0 (legitimate)
    - else if peak_conf < gamma or norm_entropy > eta -> -1 (unknown_emerging)
    - else -> argmax_{c >= 1} cond_proba
    Returns (y_pred, s_attack, norm_entropy).
    """
    tau = calib.tau_05 if fpr_level == "0.5" else calib.tau_10
    s_attack = compute_attack_score(proba, calib.active_classes)
    cond, peak_conf, norm_ent, atk_classes = compute_conditional_uncertainty(
        proba, calib.active_classes
    )

    y_pred = np.zeros(len(proba), dtype=int)
    flagged = s_attack >= tau
    if np.any(flagged):
        is_unknown = flagged & ((peak_conf < calib.gamma_conf) | (norm_ent > calib.eta_entropy))
        is_known = flagged & (~is_unknown)
        y_pred[is_unknown] = -1
        if np.any(is_known):
            best_idx = np.argmax(cond[is_known], axis=1)
            atk_arr = np.asarray(atk_classes, dtype=int)
            y_pred[is_known] = atk_arr[best_idx]
    return y_pred, s_attack, norm_ent
