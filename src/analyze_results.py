"""Generate 4 publication LaTeX/CSV tables and 4 300-DPI figures from benchmark results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.metrics import paired_significance

MODEL_ORDER = ["TabPFN-3.5", "TabPFN-3.5-Fast", "XGBoost", "LightGBM", "CatBoost"]
PALETTE = {
    "TabPFN-3.5": "#1B4F72",
    "TabPFN-3.5-Fast": "#2E86C1",
    "XGBoost": "#C0392B",
    "LightGBM": "#D68910",
    "CatBoost": "#1E8449",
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
    # Build clean booktabs LaTeX table without requiring jinja2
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


def generate_tables(
    bench_df: pd.DataFrame,
    lat_df: pd.DataFrame,
    tier2_df: pd.DataFrame,
    tables_dir: Path,
) -> None:
    primary = bench_df[bench_df["regime"].isin(["context_8k", "full_history"])].copy()
    models_present = [m for m in MODEL_ORDER if m in primary["model"].unique()]
    k_vals = sorted(primary["k"].unique().tolist())

    # ------------------------------------------------------------------
    # Table 1: Binary Recall @ 0.5% / 1.0% FPR, PR-AUC, 72h Value Intercepted
    # ------------------------------------------------------------------
    t1_rows = []
    for k in k_vals:
        sub_k = primary[primary["k"] == k]
        for m in models_present:
            sub = sub_k[sub_k["model"] == m]
            t1_rows.append({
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
            })
    _write_csv_and_latex(
        pd.DataFrame(t1_rows),
        tables_dir / "table1_binary_72h",
        "Binary Threat Interception at Fixed 0.5\\% / 1.0\\% FPR and 72-Hour Value Intercepted (Mean $\\pm$ SD across seeds and waves).",
        "tab:binary_72h",
    )

    # ------------------------------------------------------------------
    # Table 2: Multi-Class Attribution (Attack-only Macro-F1 & Per-Wave Recall)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Table 3: Open-Set Novelty at k=0 & Known-Attack Retention Delta F1
    # ------------------------------------------------------------------
    t3_rows = []
    sub_k0 = primary[primary["k"] == 0]
    sub_kmax = primary[primary["k"] == max(k_vals)]
    for m in models_present:
        m0 = sub_k0[sub_k0["model"] == m]
        mmax = sub_kmax[sub_kmax["model"] == m]
        t3_rows.append({
            "Model": m,
            "Unknown Discovery Rate @ k=0 (%)": _fmt_mean_std(
                m0["unknown_discovery_rate"], pct=True, decimals=1
            ),
            "Open-Set Entropy AUROC @ k=0": _fmt_mean_std(
                m0["openset_entropy_auroc"], pct=False, decimals=3
            ),
            f"Known Retention Delta F1 (k={max(k_vals)})": _fmt_mean_std(
                mmax["known_retention_delta_f1"], pct=False, decimals=4
            ),
        })
    _write_csv_and_latex(
        pd.DataFrame(t3_rows),
        tables_dir / "table3_openset_retention",
        "Open-Set Emerging Threat Discovery at $k=0$ and Known-Attack Retention ($\\Delta$ Macro-F1) After Onboarding.",
        "tab:openset_retention",
    )

    # ------------------------------------------------------------------
    # Table 4: Inference Latency & Two-Stage Tier-1 -> Tier-2 Throughput
    # ------------------------------------------------------------------
    t4_rows = []
    for m in models_present:
        l_sub = lat_df[lat_df["model"] == m]
        t2_sub = tier2_df[tier2_df["model"] == m] if len(tier2_df) > 0 else pd.DataFrame()
        t4_rows.append({
            "Model": m,
            "Hardware": str(l_sub["hardware"].iloc[0]) if len(l_sub) else "--",
            "p50 (ms/1k)": f"{float(l_sub['median_ms_per_1k'].iloc[0]):.1f}" if len(l_sub) else "--",
            "p95 (ms/1k)": f"{float(l_sub['p95_ms_per_1k'].iloc[0]):.1f}" if len(l_sub) else "--",
            "Tier-2 Eff. TPS": f"{float(l_sub['tier2_effective_tps'].iloc[0]):,.0f}" if len(l_sub) else "--",
            "Tier-2 Recall Retention (%)": (
                _fmt_mean_std(t2_sub["recall_retention_ratio"], pct=True, decimals=1)
                if len(t2_sub)
                else "--"
            ),
        })
    _write_csv_and_latex(
        pd.DataFrame(t4_rows),
        tables_dir / "table4_latency_tier2",
        "Inference Latency (p50, p95 ms per 1,000 Transactions) and Two-Stage Tier-1 $\\to$ Tier-2 Throughput & Recall Retention.",
        "tab:latency_tier2",
    )

    # Paired statistical significance summary: TabPFN-3.5 vs strongest GBDT
    sig_rows = []
    if "TabPFN-3.5" in models_present:
        gbdt_sub = primary[primary["model"].isin(["XGBoost", "LightGBM", "CatBoost"])]
        if len(gbdt_sub) > 0:
            best_gbdt = (
                gbdt_sub.groupby("model")["macro_f1_attacks"].mean().idxmax()
            )
            for k in k_vals:
                a_df = primary[(primary["model"] == "TabPFN-3.5") & (primary["k"] == k)].sort_values(
                    ["wave_class_id", "seed"]
                )
                b_df = primary[(primary["model"] == best_gbdt) & (primary["k"] == k)].sort_values(
                    ["wave_class_id", "seed"]
                )
                if len(a_df) == len(b_df) and len(a_df) > 0:
                    for metric in ["recall_at_1.0_fpr", "macro_f1_attacks", "value_intercepted_72h_pct_1.0"]:
                        stat = paired_significance(
                            a_df[metric].to_numpy(), b_df[metric].to_numpy()
                        )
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
    preds_dir: Path,
    figures_dir: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    primary = bench_df[bench_df["regime"].isin(["context_8k", "full_history"])].copy()
    models_present = [m for m in MODEL_ORDER if m in primary["model"].unique()]
    k_vals = sorted(primary["k"].unique().tolist())

    # ------------------------------------------------------------------
    # Fig 1: 2-panel Few-Shot Curves (Binary Recall @ 1% FPR & Macro-F1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    for ax, col, ylabel, title in [
        (axes[0], "recall_at_1.0_fpr", "Binary Recall @ 1.0% FPR (%)", "Binary Interception vs. Shot Budget"),
        (axes[1], "macro_f1_attacks", "Attack-Only Macro-F1", "Multi-Class Attribution vs. Shot Budget"),
    ]:
        mult = 100.0 if col == "recall_at_1.0_fpr" else 1.0
        for m in models_present:
            sub = primary[primary["model"] == m]
            g = sub.groupby("k")[col]
            means = g.mean().reindex(k_vals) * mult
            stds = g.std().fillna(0.0).reindex(k_vals) * mult
            color = PALETTE.get(m, "#333333")
            ax.plot(k_vals, means, marker="o", linewidth=2.0, label=m, color=color)
            ax.fill_between(k_vals, means - stds, means + stds, alpha=0.14, color=color)
        ax.set_xticks(k_vals)
        ax.set_xlabel("Confirmed Emerging-Wave Labels (k)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_fewshot_curves.png", dpi=300)
    fig.savefig(figures_dir / "fig1_fewshot_curves.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: 72-Hour Value Intercepted Across Waves 1-3 (at k=10 or max k)
    # ------------------------------------------------------------------
    k_target = 10 if 10 in k_vals else max(k_vals)
    sub_f2 = primary[primary["k"] == k_target]
    waves = sorted(sub_f2["wave_name"].unique().tolist())
    x = np.arange(len(waves))
    width = 0.78 / max(len(models_present), 1)

    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=300)
    for i, m in enumerate(models_present):
        vals = [
            float(sub_f2[(sub_f2["model"] == m) & (sub_f2["wave_name"] == w)]["value_intercepted_72h_pct_1.0"].mean())
            for w in waves
        ]
        offset = (i - (len(models_present) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.92, label=m, color=PALETTE.get(m, "#555555"))
    ax.set_xticks(x)
    ax.set_xticklabels([w.replace("_", "\n") for w in waves])
    ax.set_ylabel("72h Fraud Value Intercepted (% of BDT Exposure)")
    ax.set_title(f"72-Hour Simulated Fraud Value Intercepted @ 1.0% FPR (k = {k_target})", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=min(len(models_present), 5), loc="upper center", bbox_to_anchor=(0.5, -0.18))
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

            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
            for ax, yt, yp, title in [
                (axes[0], c_data["y_true_k0"], c_data["y_pred_k0"], "k = 0 (Open-Set Discovery)"),
                (axes[1], c_data["y_true_k20"], c_data["y_pred_k20"], f"k = {max(k_vals)} (Few-Shot Onboarded)"),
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
                    cmap="Blues",
                    vmin=0.0,
                    vmax=1.0,
                    xticklabels=p_labels,
                    yticklabels=t_labels,
                    cbar=False,
                    ax=ax,
                )
                ax.set_xlabel("Predicted Class")
                ax.set_ylabel("True Class")
                ax.set_title(title, fontweight="bold")
            fig.tight_layout()
            fig.savefig(figures_dir / "fig3_confusion_k0_vs_k20.png", dpi=300)
            fig.savefig(figures_dir / "fig3_confusion_k0_vs_k20.pdf")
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

        fig, ax = plt.subplots(figsize=(7.5, 4.3), dpi=300)
        if len(known_ent) > 1 and np.std(known_ent) > 1e-6:
            sns.kdeplot(known_ent, fill=True, alpha=0.35, label="Known Attacks (Classes 1–3)", color="#1B4F72", ax=ax)
        elif len(known_ent) > 0:
            ax.hist(known_ent, bins=15, density=True, alpha=0.4, label="Known Attacks (Classes 1–3)", color="#1B4F72")
        if len(unseen_ent) > 1 and np.std(unseen_ent) > 1e-6:
            sns.kdeplot(unseen_ent, fill=True, alpha=0.35, label="Unseen Emerging Wave (k = 0)", color="#C0392B", ax=ax)
        elif len(unseen_ent) > 0:
            ax.hist(unseen_ent, bins=15, density=True, alpha=0.4, label="Unseen Emerging Wave (k = 0)", color="#C0392B")
        ax.axvline(eta, color="#222222", linestyle="--", linewidth=1.6, label=f"Calibrated Gate η = {eta:.2f}")
        ax.set_xlabel("Normalized Conditional Entropy (H_norm)")
        ax.set_ylabel("Density")
        ax.set_title("Open-Set Entropy Separation: Known Attacks vs. Unseen Wave (k = 0)", fontweight="bold")
        ax.set_xlim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figures_dir / "fig4_openset_entropy_dist.png", dpi=300)
        fig.savefig(figures_dir / "fig4_openset_entropy_dist.pdf")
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

    generate_tables(bench_df, lat_df, tier2_df, tables_dir)
    generate_figures(bench_df, preds_dir, figures_dir)
    print(f"Exported 4 tables (.csv/.tex) to {tables_dir} and 4 figures (.png/.pdf) to {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper tables and figures.")
    parser.add_argument("--input-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_analysis(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
