"""Generate 4 publication LaTeX/CSV tables and 8 300-DPI publication figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.metrics import paired_significance, pr_auc_binary, roc_auc_binary

MODEL_ORDER = ["TabPFN-3.5", "TabPFN-3.5-Fast", "XGBoost", "LightGBM", "CatBoost"]
PALETTE = {
    "TabPFN-3.5": "#1B4F72",
    "TabPFN-3.5-Fast": "#2E86C1",
    "XGBoost": "#C0392B",
    "LightGBM": "#D68910",
    "CatBoost": "#1E8449",
}
MARKERS = {
    "TabPFN-3.5": "o",
    "TabPFN-3.5-Fast": "s",
    "XGBoost": "^",
    "LightGBM": "D",
    "CatBoost": "v",
}


def _fmt_mean_std(vals: pd.Series, pct: bool = False, decimals: int = 3) -> str:
    clean = vals.dropna()
    if len(clean) == 0:
        return "--"
    mult = 100.0 if pct else 1.0
    m = float(clean.mean()) * mult
    s = float(clean.std(ddof=1)) * mult if len(clean) > 1 else 0.0
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def _write_csv_and_latex(df: pd.DataFrame, out_base: Path, caption: str, label: str) -> None:
    df.to_csv(out_base.with_suffix(".csv"), index=False)
    cols = list(df.columns)
    col_spec = "l" + "c" * (len(cols) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        cells = [
            str(row[c]).replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$")
            for c in cols
        ]
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    out_base.with_suffix(".tex").write_text("\n".join(lines), encoding="utf-8")


def _compute_roc_pr_curves(y_bin: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy exact ROC (fpr, tpr) and PR (recall, precision) curves."""
    order = np.argsort(-scores, kind="mergesort")
    y_s = y_bin[order]
    n_pos = max(int(np.sum(y_s == 1)), 1)
    n_neg = max(int(len(y_s) - n_pos), 1)
    tp = np.cumsum(y_s == 1)
    fp = np.cumsum(y_s == 0)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    prec = np.concatenate([[1.0], tp / np.maximum(tp + fp, 1)])
    rec = tpr
    return fpr, tpr, rec, prec


def _primary_mask(df: pd.DataFrame) -> pd.Series:
    return df["regime"] != "context_matched"


def _fmt_ctx_label(ctx_val: int | None) -> str:
    if not ctx_val:
        return "ctx"
    if ctx_val % 1000 == 0:
        return f"{ctx_val // 1000}k ctx"
    return f"{ctx_val} ctx"


def generate_tables(
    bench_df: pd.DataFrame,
    lat_df: pd.DataFrame,
    tier2_df: pd.DataFrame,
    tables_dir: Path,
    run_summary: dict | None = None,
) -> None:
    primary = bench_df[_primary_mask(bench_df)].copy()
    models_present = [m for m in MODEL_ORDER if m in primary["model"].unique()]
    k_vals = sorted(primary["k"].unique().tolist())
    eval_mode = str((run_summary or {}).get("eval_mode", "full_stream"))

    # Table 1: Binary Recall @ 0.5% / 1.0% FPR, PR-AUC, 72h Value Intercepted & Exposure
    t1_rows = []
    for k in k_vals:
        sub_k = primary[primary["k"] == k]
        for m in models_present:
            sub = sub_k[sub_k["model"] == m]
            row_t1 = {
                "Shots (k)": k,
                "Model": m,
                "Recall @ 0.5% FPR": _fmt_mean_std(sub["recall_at_0.5_fpr"], pct=True, decimals=1),
                "Recall @ 1.0% FPR": _fmt_mean_std(sub["recall_at_1.0_fpr"], pct=True, decimals=1),
                "PR-AUC": _fmt_mean_std(sub["pr_auc_binary"], pct=False, decimals=3),
                "72h Value Int. (%)": _fmt_mean_std(
                    sub["value_intercepted_72h_pct_1.0"], pct=False, decimals=1
                ),
                "72h Value Int. (BDT)": _fmt_mean_std(
                    sub["value_intercepted_72h_bdt_1.0"], pct=False, decimals=0
                ),
            }
            if "wave_72h_total_bdt" in sub.columns:
                row_t1["72h Exposure (BDT)"] = _fmt_mean_std(
                    sub["wave_72h_total_bdt"], pct=False, decimals=0
                )
            t1_rows.append(row_t1)
    _write_csv_and_latex(
        pd.DataFrame(t1_rows),
        tables_dir / "table1_binary_72h",
        f"Binary Threat Interception at Fixed 0.5\\% / 1.0\\% FPR and 72-Hour Value Intercepted ({eval_mode.replace('_', ' ')}, Mean $\\pm$ SD across seeds and waves).",
        "tab:binary_72h",
    )

    # Table 2: Multi-Class Attribution
    t2_rows = []
    k_pos = [k for k in k_vals if k > 0]
    waves = sorted(primary["wave_name"].unique().tolist())
    for k in k_pos:
        sub_k = primary[primary["k"] == k]
        for m in models_present:
            sub = sub_k[sub_k["model"] == m]
            row = {
                "Shots (k)": k,
                "Model": m,
                "Attack Macro-F1": _fmt_mean_std(sub["macro_f1_attacks"], pct=False, decimals=3),
            }
            for w in waves:
                w_short = w.split("_")[0].upper()
                sub_w = sub[sub["wave_name"] == w]
                row[f"{w_short} Recall (%)"] = _fmt_mean_std(
                    sub_w["wave_recall_multiclass"], pct=True, decimals=1
                )
            t2_rows.append(row)
    _write_csv_and_latex(
        pd.DataFrame(t2_rows),
        tables_dir / "table2_multiclass_attribution",
        "Multi-Class Attack Attribution: Attack-Only Macro-F1 and Per-Wave Attribution Recall at $k > 0$.",
        "tab:multiclass",
    )

    # Table 3: Open-Set Novelty at k=0 & Known-Attack Retention
    t3_rows = []
    sub_k0 = primary[primary["k"] == 0]
    sub_kmax = primary[primary["k"] == max(k_vals)]
    for m in models_present:
        m0 = sub_k0[sub_k0["model"] == m]
        mmax = sub_kmax[sub_kmax["model"] == m]
        row_t3 = {
            "Model": m,
            "Unknown Discovery Rate @ k=0 (%)": _fmt_mean_std(
                m0["unknown_discovery_rate"], pct=True, decimals=1
            ),
            "Open-Set Entropy AUROC @ k=0": _fmt_mean_std(
                m0["openset_entropy_auroc"], pct=False, decimals=3
            ),
        }
        if "openset_entropy_auroc_flagged" in m0.columns:
            row_t3["Entropy AUROC (Flagged)"] = _fmt_mean_std(
                m0["openset_entropy_auroc_flagged"], pct=False, decimals=3
            )
        row_t3[f"Known Retention Delta F1 (k={max(k_vals)})"] = _fmt_mean_std(
            mmax["known_retention_delta_f1"], pct=False, decimals=4
        )
        t3_rows.append(row_t3)
    _write_csv_and_latex(
        pd.DataFrame(t3_rows),
        tables_dir / "table3_openset_retention",
        "Open-Set Emerging Threat Discovery at $k=0$ and Known-Attack Retention ($\\Delta$ Macro-F1) After Onboarding.",
        "tab:openset_retention",
    )

    # Table 4: Inference Latency & Two-Stage Tier-1 -> Tier-2 Throughput
    ret_col_label = (
        "Tier-1 Attack Capture (%)"
        if eval_mode == "tier2_gated"
        else "Tier-2 Recall Retention (%)"
    )
    t4_rows = []
    for m in models_present:
        l_sub = lat_df[lat_df["model"] == m] if len(lat_df) > 0 else pd.DataFrame()
        t2_sub = tier2_df[tier2_df["model"] == m] if len(tier2_df) > 0 else pd.DataFrame()
        t4_rows.append({
            "Model": m,
            "Hardware": str(l_sub["hardware"].iloc[0]) if len(l_sub) else "--",
            "p50 (ms/1k)": f"{float(l_sub['median_ms_per_1k'].iloc[0]):.1f}" if len(l_sub) else "--",
            "p95 (ms/1k)": f"{float(l_sub['p95_ms_per_1k'].iloc[0]):.1f}" if len(l_sub) else "--",
            "Tier-2 Eff. TPS": f"{float(l_sub['tier2_effective_tps'].iloc[0]):,.0f}" if len(l_sub) else "--",
            ret_col_label: (
                _fmt_mean_std(t2_sub["recall_retention_ratio"], pct=True, decimals=1)
                if len(t2_sub)
                else "--"
            ),
        })
    _write_csv_and_latex(
        pd.DataFrame(t4_rows),
        tables_dir / "table4_latency_tier2",
        "Isolated Inference Latency (p50, p95 ms per 1,000 Transactions) and Two-Stage Tier-1 $\\to$ Tier-2 Throughput.",
        "tab:latency_tier2",
    )

    # Paired statistical significance summary: TabPFN-3.5 vs strongest GBDT per metric (k>0 for Macro-F1)
    sig_rows = []
    if "TabPFN-3.5" in models_present:
        gbdt_sub = primary[primary["model"].isin(["XGBoost", "LightGBM", "CatBoost"])]
        if len(gbdt_sub) > 0:
            for metric in ["recall_at_1.0_fpr", "macro_f1_attacks", "value_intercepted_72h_pct_1.0"]:
                ref_df = gbdt_sub[gbdt_sub["k"] > 0] if (metric == "macro_f1_attacks" and (gbdt_sub["k"] > 0).any()) else gbdt_sub
                means_by_model = ref_df.groupby("model")[metric].mean().dropna()
                if len(means_by_model) == 0:
                    continue
                best_gbdt = str(means_by_model.idxmax())
                for k in k_vals:
                    a_df = primary[(primary["model"] == "TabPFN-3.5") & (primary["k"] == k)].sort_values(
                        ["wave_class_id", "seed"]
                    )
                    b_df = primary[(primary["model"] == best_gbdt) & (primary["k"] == k)].sort_values(
                        ["wave_class_id", "seed"]
                    )
                    if len(a_df) == len(b_df) and len(a_df) > 0:
                        stat = paired_significance(a_df[metric].to_numpy(), b_df[metric].to_numpy())
                        sig_rows.append({
                            "k": k,
                            "metric": metric,
                            "comparator": f"TabPFN-3.5 vs {best_gbdt}",
                            **stat,
                        })
    if sig_rows:
        pd.DataFrame(sig_rows).to_csv(tables_dir / "statistical_significance.csv", index=False)


def generate_figures(
    bench_df: pd.DataFrame,
    lat_df: pd.DataFrame,
    preds_dir: Path,
    figures_dir: Path,
    run_summary: dict | None = None,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "grid.color": "#CCCCCC",
    })

    primary = bench_df[_primary_mask(bench_df)].copy()
    models_present = [m for m in MODEL_ORDER if m in primary["model"].unique()]
    k_vals = sorted(primary["k"].unique().tolist())
    ctx_label = _fmt_ctx_label((run_summary or {}).get("tabpfn_max_ctx"))

    # ------------------------------------------------------------------
    # Fig 1: 2-panel Few-Shot Curves (Binary Recall @ 1% FPR & Macro-F1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=300)
    for ax, col, ylabel, title in [
        (axes[0], "recall_at_1.0_fpr", "Binary Recall @ 1.0% FPR (%)", "A. Binary Interception vs. Shot Budget"),
        (axes[1], "macro_f1_attacks", "Attack-Only Macro-F1", "B. Multi-Class Attribution vs. Shot Budget"),
    ]:
        mult = 100.0 if col == "recall_at_1.0_fpr" else 1.0
        for m in models_present:
            sub = primary[primary["model"] == m]
            g = sub.groupby("k")[col]
            means = g.mean().reindex(k_vals) * mult
            stds = g.std().fillna(0.0).reindex(k_vals) * mult
            color = PALETTE.get(m, "#333333")
            lw = 2.6 if m.startswith("TabPFN") else 1.9
            ls = "-" if m != "TabPFN-3.5-Fast" else "--"
            ax.plot(
                k_vals,
                means,
                marker=MARKERS.get(m, "o"),
                linewidth=lw,
                linestyle=ls,
                markersize=6.5,
                label=m,
                color=color,
            )
            ax.fill_between(k_vals, means - stds, means + stds, alpha=0.13, color=color)
        ax.set_xticks(k_vals)
        ax.set_xlabel("Confirmed Emerging-Wave Labels (k)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_fewshot_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "fig1_fewshot_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: 72-Hour Value Intercepted Across Waves 1-3 (with value labels)
    # ------------------------------------------------------------------
    k_target = 10 if 10 in k_vals else max(k_vals)
    sub_f2 = primary[primary["k"] == k_target]
    waves = sorted(sub_f2["wave_name"].unique().tolist())
    x = np.arange(len(waves))
    width = 0.78 / max(len(models_present), 1)

    fig, ax = plt.subplots(figsize=(10.2, 4.7), dpi=300)
    for i, m in enumerate(models_present):
        vals = [
            float(sub_f2[(sub_f2["model"] == m) & (sub_f2["wave_name"] == w)]["value_intercepted_72h_pct_1.0"].mean())
            for w in waves
        ]
        offset = (i - (len(models_present) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.90,
            label=m,
            color=PALETTE.get(m, "#555555"),
            edgecolor="white",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.5,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#222222",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([w.replace("_", "\n").title() for w in waves])
    ax.set_ylabel("72h Fraud Value Intercepted (% of BDT Exposure)")
    ax.set_title(f"72-Hour Simulated Fraud Value Intercepted @ 1.0% FPR (k = {k_target})", fontweight="bold", pad=10)
    ax.set_ylim(0, 112)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, ncol=min(len(models_present), 5), loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_72h_value_intercepted.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "fig2_72h_value_intercepted.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Normalized Confusion Matrices (k=0 Open-Set vs k=20 Onboarded)
    # ------------------------------------------------------------------
    conf_path = preds_dir / "confusion_k0_vs_k20.npz"
    if conf_path.exists():
        c_data = np.load(conf_path)
        if "y_true_k0" in c_data and "y_true_k20" in c_data:
            w_cid = int(c_data["wave_class_id"][0])
            true_classes = [0, 1, 2, 3, w_cid]
            pred_classes = [0, 1, 2, 3, w_cid, -1]
            t_labels = ["Legit", "ATO", "Card BIN", "APP Scam", f"Wave {w_cid-3}"]
            p_labels = ["Legit", "ATO", "Card BIN", "APP Scam", f"Wave {w_cid-3}", "Unknown"]

            fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=300)
            for ax, yt, yp, title in [
                (axes[0], c_data["y_true_k0"], c_data["y_pred_k0"], "A. k = 0 (Open-Set Discovery)"),
                (axes[1], c_data["y_true_k20"], c_data["y_pred_k20"], f"B. k = {max(k_vals)} (Few-Shot Onboarded)"),
            ]:
                mat = np.zeros((len(true_classes), len(pred_classes)), dtype=float)
                for r_i, tc in enumerate(true_classes):
                    mask = yt == tc
                    denom = max(int(np.sum(mask)), 1)
                    for c_i, pc in enumerate(pred_classes):
                        mat[r_i, c_i] = float(np.sum(mask & (yp == pc))) / denom
                sns.heatmap(
                    mat,
                    annot=True,
                    fmt=".2f",
                    cmap="YlGnBu",
                    vmin=0.0,
                    vmax=1.0,
                    xticklabels=p_labels,
                    yticklabels=t_labels,
                    cbar=False,
                    linewidths=0.5,
                    linecolor="white",
                    ax=ax,
                )
                ax.set_xlabel("Predicted Class")
                ax.set_ylabel("True Class")
                ax.set_title(title, fontweight="bold", pad=8)
            fig.tight_layout()
            fig.savefig(figures_dir / "fig3_confusion_k0_vs_k20.png", dpi=300, bbox_inches="tight")
            fig.savefig(figures_dir / "fig3_confusion_k0_vs_k20.pdf", bbox_inches="tight")
            plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Open-Set Normalized Entropy KDE (Known Attacks vs Unseen Wave @ k=0)
    # ------------------------------------------------------------------
    ent_path = preds_dir / "openset_entropy_k0.npz"
    if ent_path.exists():
        e_data = np.load(ent_path)
        yt = e_data["y_true_k0"]
        ent = e_data["norm_ent_k0"]
        eta = float(e_data["eta_entropy"][0])
        w_cid = int(e_data["wave_class_id"][0])

        known_ent = ent[(yt > 0) & (yt != w_cid)]
        unseen_ent = ent[yt == w_cid]

        # Compute exact AUROC on raw entropy values before log transform
        os_mask = ((yt > 0) & (yt != w_cid)) | (yt == w_cid)
        os_auroc = (
            roc_auc_binary((yt[os_mask] == w_cid).astype(np.int8), ent[os_mask])
            if (len(known_ent) > 0 and len(unseen_ent) > 0)
            else float("nan")
        )

        # Log10 axis prevents razor-thin spike near H_norm=0 from squashing the unseen-wave curve
        eps = 1e-6
        known_log = np.log10(np.clip(known_ent, eps, 1.0))
        unseen_log = np.log10(np.clip(unseen_ent, eps, 1.0))
        eta_log = float(np.log10(np.clip(eta, eps, 1.0)))
        eta_str = f"{eta:.2e}" if eta < 0.01 else f"{eta:.3f}"

        fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=300)
        if len(known_log) > 1 and np.std(known_log) > 1e-6:
            sns.kdeplot(
                known_log,
                fill=True,
                alpha=0.34,
                linewidth=2.1,
                bw_adjust=0.9,
                clip=(-6.0, 0.0),
                label="Known Attacks (Classes 1–3)",
                color="#1B4F72",
                ax=ax,
            )
        elif len(known_log) > 0:
            ax.hist(known_log, bins=18, range=(-6.0, 0.0), density=True, alpha=0.45, label="Known Attacks (Classes 1–3)", color="#1B4F72")

        if len(unseen_log) > 1 and np.std(unseen_log) > 1e-6:
            sns.kdeplot(
                unseen_log,
                fill=True,
                alpha=0.34,
                linewidth=2.1,
                bw_adjust=0.9,
                clip=(-6.0, 0.0),
                label="Unseen Emerging Wave (k = 0)",
                color="#C0392B",
                ax=ax,
            )
        elif len(unseen_log) > 0:
            ax.hist(unseen_log, bins=18, range=(-6.0, 0.0), density=True, alpha=0.45, label="Unseen Emerging Wave (k = 0)", color="#C0392B")

        ax.axvspan(eta_log, 0.15, color="#C0392B", alpha=0.07, label="Routed to Unknown / Emerging")
        ax.axvline(eta_log, color="#222222", linestyle="--", linewidth=1.8, label=f"Calibrated Gate η = {eta_str}")
        ticks = [-6, -5, -4, -3, -2, -1, 0]
        tick_labels = [r"$10^{-6}$", r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$10^{0}$"]
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(-6.15, 0.15)
        ax.set_xlabel("Normalized Conditional Entropy, H_norm (log10 scale)")
        ax.set_ylabel("Density (log10-space)")
        auroc_tag = f" | AUROC = {os_auroc:.3f}" if not np.isnan(os_auroc) else ""
        ax.set_title(
            f"Open-Set Entropy Separation: Known Attacks vs. Unseen Wave (k = 0{auroc_tag})",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3, loc="upper left")
        fig.tight_layout()
        fig.savefig(figures_dir / "fig4_openset_entropy_dist.png", dpi=300, bbox_inches="tight")
        fig.savefig(figures_dir / "fig4_openset_entropy_dist.pdf", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 5 (NEW): 180-Day Synthetic Digital Banking Ledger & Wave Timeline
    # ------------------------------------------------------------------
    tl_path = preds_dir / "ledger_timeline.csv"
    if tl_path.exists():
        tl = pd.read_csv(tl_path)
        fig, axes = plt.subplots(2, 1, figsize=(11.5, 5.8), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.1, 1.0]})

        # Top panel: Daily transaction volume + regime shading
        ax0 = axes[0]
        ax0.plot(tl["day_index"], tl["total_txns"], color="#1B4F72", linewidth=1.5, label="Total Daily Transactions")
        ax0.fill_between(tl["day_index"], tl["total_txns"], color="#2E86C1", alpha=0.15)
        ax0.axvspan(1, 75, color="#D5DBDB", alpha=0.22, label="Base Train (Days 1–75)")
        ax0.axvspan(76, 90, color="#F9E79F", alpha=0.30, label="Val / Calib (Days 76–90)")
        for onset, lbl in [(91, "Wave 1 Onset (D91)"), (121, "Wave 2 Onset (D121)"), (151, "Wave 3 Onset (D151)")]:
            ax0.axvline(onset, color="#C0392B", linestyle="--", linewidth=1.2)
            ax0.text(onset + 1.2, ax0.get_ylim()[1] * 0.92, lbl, fontsize=8, color="#922B21", fontweight="bold")
        ax0.set_ylabel("Daily Transactions")
        ax0.set_title("180-Day Multi-Channel Digital Banking Ledger & Emerging Threat Waves", fontweight="bold", pad=8)
        ax0.grid(True, linestyle="--", alpha=0.35)
        ax0.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left", ncol=3, fontsize=8)

        # Bottom panel: Daily attack volume by known vs 3 emerging waves
        ax1 = axes[1]
        ax1.bar(tl["day_index"], tl["known_attacks"], color="#7F8C8D", alpha=0.55, label="Known Attacks (Classes 1–3)")
        b1 = tl["known_attacks"]
        ax1.bar(tl["day_index"], tl["wave1_txns"], bottom=b1, color="#C0392B", label="Wave 1: MFS Layering (Class 4)")
        b2 = b1 + tl["wave1_txns"]
        ax1.bar(tl["day_index"], tl["wave2_txns"], bottom=b2, color="#D68910", label="Wave 2: Threshold Probe (Class 5)")
        b3 = b2 + tl["wave2_txns"]
        ax1.bar(tl["day_index"], tl["wave3_txns"], bottom=b3, color="#6C3483", label="Wave 3: Dormant Drain (Class 6)")
        ax1.set_xlabel("Simulation Day Index (Days 1–180)")
        ax1.set_ylabel("Daily Attack Events")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax1.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper left", ncol=2, fontsize=8)

        fig.tight_layout()
        fig.savefig(figures_dir / "fig5_ledger_wave_timeline.png", dpi=300, bbox_inches="tight")
        fig.savefig(figures_dir / "fig5_ledger_wave_timeline.pdf", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 6 (NEW): Zoomed Low-FPR ROC (0%–2% FPR) & Precision-Recall Curves
    # ------------------------------------------------------------------
    roc_path = preds_dir / "roc_pr_k10.npz"
    if roc_path.exists():
        r_data = np.load(roc_path)
        y_bin = r_data["y_bin"]
        k_roc = int(r_data["k_target"][0])

        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=300)
        for m in models_present:
            key = f"score__{m}"
            if key not in r_data:
                continue
            sc = r_data[key]
            fpr, tpr, rec, prec = _compute_roc_pr_curves(y_bin, sc)
            ap = pr_auc_binary(y_bin, sc)
            color = PALETTE.get(m, "#333333")
            lw = 2.4 if m.startswith("TabPFN") else 1.7
            ls = "--" if m == "TabPFN-3.5-Fast" else "-"

            # Zoomed ROC 0% - 2.0% FPR
            axes[0].plot(fpr * 100.0, tpr * 100.0, color=color, linewidth=lw, linestyle=ls, label=m)
            # Precision-Recall
            axes[1].plot(rec * 100.0, prec * 100.0, color=color, linewidth=lw, linestyle=ls, label=f"{m} (AP={ap:.3f})")

        axes[0].axvline(0.5, color="#333333", linestyle=":", linewidth=1.3, label="0.5% FPR Target")
        axes[0].axvline(1.0, color="#777777", linestyle="--", linewidth=1.3, label="1.0% FPR Target")
        axes[0].set_xlim(0.0, 2.0)
        axes[0].set_ylim(0.0, 102.0)
        axes[0].set_xlabel("False Positive Rate (%) — Zoomed Banking Regime")
        axes[0].set_ylabel("True Positive Rate / Recall (%)")
        axes[0].set_title(f"A. Low-FPR Operating-Point ROC (Wave 1, k = {k_roc})", fontweight="bold", pad=8)
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right", fontsize=8)

        axes[1].set_xlim(0.0, 102.0)
        axes[1].set_ylim(0.0, 102.0)
        axes[1].set_xlabel("Recall (%)")
        axes[1].set_ylabel("Precision (%)")
        axes[1].set_title(f"B. Precision–Recall Trade-Off (Wave 1, k = {k_roc})", fontweight="bold", pad=8)
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left", fontsize=8)

        fig.tight_layout()
        fig.savefig(figures_dir / "fig6_low_fpr_roc_pr.png", dpi=300, bbox_inches="tight")
        fig.savefig(figures_dir / "fig6_low_fpr_roc_pr.pdf", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 7 (NEW): Context-Matched Ablation & Known-Attack Retention Strip
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=300)

    # Panel A: Full-History vs Context-Matched GBDT vs TabPFN-3.5 at k=max
    k_abl = 10 if 10 in k_vals else max(k_vals)
    sub_abl = bench_df[bench_df["k"] == k_abl]
    bar_labels, bar_vals, bar_colors = [], [], []
    if "TabPFN-3.5" in sub_abl["model"].unique():
        bar_labels.append(f"TabPFN-3.5\n({ctx_label})")
        bar_vals.append(float(sub_abl[sub_abl["model"] == "TabPFN-3.5"]["macro_f1_attacks"].mean()))
        bar_colors.append(PALETTE["TabPFN-3.5"])
    for m in ["XGBoost", "LightGBM", "CatBoost"]:
        fh = sub_abl[(sub_abl["model"] == m) & (sub_abl["regime"] == "full_history")]
        if len(fh) > 0:
            bar_labels.append(f"{m}\n(Full)")
            bar_vals.append(float(fh["macro_f1_attacks"].mean()))
            bar_colors.append(PALETTE[m])
        cm = sub_abl[(sub_abl["model"] == m) & (sub_abl["regime"] == "context_matched")]
        if len(cm) > 0:
            bar_labels.append(f"{m}\n({ctx_label})")
            bar_vals.append(float(cm["macro_f1_attacks"].mean()))
            bar_colors.append("#95A5A6")

    x_a = np.arange(len(bar_labels))
    bars_a = axes[0].bar(x_a, bar_vals, color=bar_colors, width=0.62, edgecolor="white")
    for b, v in zip(bars_a, bar_vals):
        if not np.isnan(v):
            axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(bar_labels, fontsize=8.5)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Attack-Only Macro-F1")
    axes[0].set_title(f"A. Architecture vs. Context-Size Ablation (k = {k_abl})", fontweight="bold", pad=8)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel B: Known-Attack Retention (Delta Macro-F1) at k=max
    sub_ret = primary[primary["k"] == max(k_vals)]
    ret_vals = [float(sub_ret[sub_ret["model"] == m]["known_retention_delta_f1"].mean()) for m in models_present]
    y_pos = np.arange(len(models_present))
    axes[1].barh(y_pos, ret_vals, color=[PALETTE.get(m, "#555555") for m in models_present], height=0.55)
    axes[1].axvline(0.0, color="#222222", linestyle="--", linewidth=1.4)
    valid_vals = [v for v in ret_vals if not np.isnan(v)]
    if valid_vals:
        lo = min(0.0, min(valid_vals))
        hi = max(0.0, max(valid_vals))
        span = max(hi - lo, 0.02)
        left_pad = 0.28 * span if lo < 0 else 0.06 * span
        right_pad = 0.26 * span if hi > 0 else 0.06 * span
        axes[1].set_xlim(lo - left_pad, hi + right_pad)
    for i, v in enumerate(ret_vals):
        if not np.isnan(v):
            ha = "left" if v >= 0 else "right"
            x_off = 5 if v >= 0 else -5
            axes[1].annotate(
                f"{v:+.4f}",
                xy=(v, i),
                xytext=(x_off, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=8.2,
            )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(models_present)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Known-Attack Retention (Δ Macro-F1 vs. k = 0)")
    axes[1].set_title(f"B. Zero-Forgetting Audit After Onboarding (k = {max(k_vals)})", fontweight="bold", pad=8)
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig7_ablation_and_retention.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "fig7_ablation_and_retention.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 8: Accuracy vs. T4 GPU Latency Pareto Frontier
    # ------------------------------------------------------------------
    if len(lat_df) > 0:
        sub_kmax = primary[primary["k"] == max(k_vals)]
        # Non-overlapping (dx, dy, ha, va) offsets tailored to latency-vs-F1 bubble layout
        label_layout = {
            "XGBoost": (0, -20, "center", "top"),
            "CatBoost": (14, 12, "left", "bottom"),
            "LightGBM": (13, 2, "left", "center"),
            "TabPFN-3.5-Fast": (-15, 0, "right", "center"),
            "TabPFN-3.5": (0, -19, "center", "top"),
        }
        pts_ms: list[float] = []
        pts_f1: list[float] = []
        fig, ax = plt.subplots(figsize=(9.2, 5.1), dpi=300)
        for m in models_present:
            l_row = lat_df[lat_df["model"] == m]
            m_row = sub_kmax[sub_kmax["model"] == m]
            if len(l_row) == 0 or len(m_row) == 0:
                continue
            lat_ms = float(l_row["median_ms_per_1k"].iloc[0])
            tps = float(l_row["tier2_effective_tps"].iloc[0])
            f1 = float(m_row["macro_f1_attacks"].mean())
            pts_ms.append(lat_ms)
            pts_f1.append(f1)
            color = PALETTE.get(m, "#333333")
            size = np.clip(np.sqrt(max(tps, 100.0)) * 3.5, 90.0, 520.0)
            ax.scatter(lat_ms, f1, s=size, color=color, alpha=0.88, edgecolors="white", linewidth=1.4, zorder=4)
            dx, dy, ha, va = label_layout.get(m, (10, 6, "left", "bottom"))
            ax.annotate(
                f"{m}\n({lat_ms:.1f} ms | {tps:,.0f} TPS)",
                xy=(lat_ms, f1),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.3,
                fontweight="bold" if m.startswith("TabPFN") else "normal",
                color=color,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.78),
                zorder=5,
            )
        ax.set_xscale("log")
        if pts_ms:
            ax.set_xlim(min(pts_ms) * 0.55, max(pts_ms) * 1.55)
        if pts_f1:
            span = max(max(pts_f1) - min(pts_f1), 0.06)
            ax.set_ylim(min(pts_f1) - 0.22 * span, max(pts_f1) + 0.18 * span)
        ax.set_xlabel("Median Inference Latency (ms per 1,000 Transactions, log scale)")
        ax.set_ylabel(f"Attack-Only Macro-F1 (k = {max(k_vals)})")
        ax.set_title("Speed–Accuracy Pareto Frontier & Tier-1→Tier-2 Effective Throughput", fontweight="bold", pad=10)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(figures_dir / "fig8_latency_pareto.png", dpi=300, bbox_inches="tight")
        fig.savefig(figures_dir / "fig8_latency_pareto.pdf", bbox_inches="tight")
        plt.close(fig)


def run_analysis(input_dir: Path, output_dir: Path) -> None:
    metrics_dir = input_dir / "metrics"
    preds_dir = input_dir / "predictions"
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    bench_df = pd.read_csv(metrics_dir / "benchmark_runs.csv")
    lat_path = metrics_dir / "latency_results.csv"
    lat_df = pd.read_csv(lat_path) if lat_path.exists() else pd.DataFrame()
    t2_path = metrics_dir / "tier2_simulation.csv"
    tier2_df = pd.read_csv(t2_path) if t2_path.exists() else pd.DataFrame()
    summary_path = metrics_dir / "run_summary.json"
    run_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None

    generate_tables(bench_df, lat_df, tier2_df, tables_dir, run_summary=run_summary)
    generate_figures(bench_df, lat_df, preds_dir, figures_dir, run_summary=run_summary)
    print(f"Exported 4 tables (.csv/.tex) to {tables_dir} and 8 figures (.png/.pdf) to {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper tables and 8 figures.")
    parser.add_argument("--input-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_analysis(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
