# Benchmark, Open-Set Engine & Paper Analysis Specification (`analysis_code.md`)

**Companion to:** `plan.md` and `generate_data.md`  
**Execution Environment:** Kaggle T4 GPU (triggered automatically via `.github/workflows/run-kaggle.yml`)  
**Mounted Input Dataset:** `/kaggle/input/digital-banking-fewshot-synthetic-ledger/digital_banking_ledger.parquet`  
**Persisted Output Directory:** `/kaggle/working/outputs/` (`tables/`, `figures/`, `metrics/`, `predictions/`)

---

## 1. Module Architecture & Data Flow

All analysis code lives under `src/` and is driven by a single config file (`configs/experiment.yaml`) plus the lightweight Kaggle runner (`kaggle/run_kaggle.py`):

```text
src/
├── data_splits.py        # Chronological splits, Tier-1 filter, leakage-free k-shot sampling
├── models.py             # Unified BaseThreatModel: TabPFN-3.5, TabPFN-3.5-Fast, XGB, LGBM, CatBoost
├── open_set.py           # Fixed-FPR calibration, Bayes prior adjustment, entropy/confidence gate
├── metrics.py            # Binary 72h value intercepted, Multi-class Macro-F1, Open-set & Retention
├── latency.py            # Warmed-up GPU/CPU inference latency profiler (p50, p95)
├── run_benchmark.py      # Orchestrates 5-seed × 3-wave × 4-shot sweep + ablations
└── analyze_results.py    # Generates 4 LaTeX/CSV paper tables + 4 publication 300-DPI figures
```

### Input Resolution Policy
Every entry script accepts `--data-path` with automatic fallback:
1. `/kaggle/input/digital-banking-fewshot-synthetic-ledger/digital_banking_ledger.parquet` (default on Kaggle)
2. `data/output/digital_banking_ledger.parquet` (default for local CPU smoke tests)

---

## 2. Feature Contract, Encoding & Leakage-Free Splits (`src/data_splits.py`)

### 2.1 Feature & Metadata Separation
- **Numeric Features (28):** `amount_bdt`, `log_amount`, `amount_to_balance_ratio`, `amount_zscore_user_30d`, `hour_sin`, `hour_cos`, `is_weekend`, `is_salary_window`, `is_new_device`, `device_age_days`, `is_new_ip_subnet`, `geo_distance_km`, `failed_logins_1h`, `otp_retries`, `session_duration_sec`, `login_to_txn_sec`, `account_age_days`, `days_since_last_txn`, `txn_count_1h`, `txn_count_24h`, `txn_sum_24h`, `small_txn_count_1h`, `distinct_channels_24h`, `amount_step_ratio`, `is_new_beneficiary`, `beneficiary_in_degree_24h`, `pass_through_ratio_1h`, `inflow_to_outflow_delay_min`.
- **Categorical Features (3):** `channel`, `txn_type`, `user_persona`.
- **Strictly Excluded Metadata Columns:** `txn_id`, `account_id`, `timestamp`, `day_index`, `label_class`, `label_name`, `is_attack`, `is_benign_edge_case`, `sequence_id`.
- **Encoding Rule:** Fit `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` strictly on **Base Train (Days 1–75)** for `XGBoost` (`enable_categorical=True` or integer-coded) and `TabPFN` (`categorical_features_indices`), while `LightGBM` and `CatBoost` use native categorical handling.

### 2.2 Strict Chronological Wave Protocol
| Split / Window | Day Range | Active Classes in Eval | Purpose |
| :--- | :---: | :--- | :--- |
| **Base Train** | Days 1–75 | `0, 1, 2, 3` | Initial training pool for all models. |
| **Validation / Calibration** | Days 76–90 | `0, 1, 2, 3` | Calibrate $\tau_{0.5\%\text{FPR}}$, $\tau_{1.0\%\text{FPR}}$, $\gamma$, $\eta$, and GBDT early stopping. |
| **Wave 1 Test** | Days 91–120 | `0, 1, 2, 3` + **`4`** | Onset of `wave1_mfs_layering`. |
| **Wave 2 Test** | Days 121–150 | `0, 1, 2, 3, 4` + **`5`** | Onset of `wave2_threshold_probe` (Wave 1 now known via 50 prior confirmed cases). |
| **Wave 3 Test** | Days 151–180 | `0, 1, 2, 3, 4, 5` + **`6`** | Onset of `wave3_dormant_drain` (Waves 1–2 now known via 50 prior confirmed cases each). |

### 2.3 Exact Leakage-Free $k$-Shot Sampling (`sample_k_shot_wave`)
For each emerging Wave $w \in \{4, 5, 6\}$ with onset timestamp $T_w^{\text{start}}$ and shot budget $k \in \{0, 5, 10, 20\}$ across **5 random seeds** (`seeds = [11, 22, 33, 44, 55]`):
1. **At $k = 0$:** Support set contains **zero** examples of class $w$. Evaluate on the entire wave window $[T_w^{\text{start}}, T_w^{\text{end}}]$ and specifically on the **first 72 hours** $[T_w^{\text{start}}, T_w^{\text{start}} + 72\text{h})$.
2. **At $k \in \{5, 10, 20\}$:**
   - Identify the **earliest onboarding candidate pool**: the first $M = \max(40, 2k)$ chronological transactions of class $w$ after $T_w^{\text{start}}$.
   - Using seed $s$, sample exactly $k$ transactions from that candidate pool (grouping or stratifying by `sequence_id` so the same attack sequence is **never** split across support and test!).
   - Define the **onboarding cutoff timestamp** $T_{w,k,s}^{\text{cut}} = \max(\text{timestamp of sampled } k \text{ rows})$.
   - **Hard Assertion:** Evaluate strictly on transactions with `timestamp > T_cut` (and `sequence_id` disjoint from the $k$ sampled rows), reporting metrics on both:
     - **72-Hour Post-Onboarding Window:** $(T_{w,k,s}^{\text{cut}}, T_{w,k,s}^{\text{cut}} + 72\text{h}]$
     - **Full Remaining Wave Window:** $(T_{w,k,s}^{\text{cut}}, T_w^{\text{end}}]$

---

## 3. Model Wrappers & Context-Window Engineering (`src/models.py`)

Every model implements one shared interface:

```python
class BaseThreatModel:
    name: str
    def fit(self, X_train, y_train, cat_cols, val_data=None) -> "BaseThreatModel": ...
    def predict_proba(self, X_test) -> np.ndarray:  # shape (N, num_active_classes)
        ...
```

### 3.1 Primary Models: `TabPFN-3.5` and `TabPFN-3.5-Fast`
- **Initialization:** Load via `tabpfn.TabPFNClassifier` on `device="cuda"` (Kaggle T4 16GB VRAM) using `HF_TOKEN` from Kaggle Secrets. Run both `TabPFN-3.5` (highest accuracy) and `TabPFN-3.5-Fast` (low-latency Tier-2 variant).
- **Stratified Context Builder (`build_tabpfn_context`):**
  - Target context cap: `MAX_CTX = 8000` rows (`4000` in `--fast-smoke` mode) to guarantee fast, OOM-free T4 execution.
  - **100% Rare-Class Retention:** Include **all** $k$ sampled rows of the emerging wave class $w$, plus up to `400` most-recent rows per known attack class (`1, 2, 3`, and prior onboarded waves).
  - **Time-Weighted Legitimate Sampling:** Fill the remaining context slots (~6,000–6,800 rows) with legitimate (`0`) transactions sampled with mild recency weighting (60% from the most recent 30 days, 40% from earlier days), explicitly preserving the natural ~4.5% benign edge-case ratio.
- **Exact Bayes Prior-Odds Recalibration:**
  Because subsampling legitimate rows changes the training class prior $\pi_{\text{ctx}}$ relative to the true banking prevalence $\pi_{\text{true}}$ estimated on Base Train + Val, recalibrate output probabilities before multi-class/open-set scoring:
  $$p_c^{\text{cal}} = \frac{p_c \cdot (\pi_{\text{true}, c} / \pi_{\text{ctx}, c})}{\sum_{j=0}^{C} p_j \cdot (\pi_{\text{true}, j} / \pi_{\text{ctx}, j})}$$
  *(For newly onboarded emerging wave $w$ with $k$ examples, set $\pi_{\text{true}, w}$ to a small conservative prior $\approx 0.004$ so it neither over-fires nor collapses to zero.)*

### 3.2 Fair Competing Baselines (`XGBoost`, `LightGBM`, `CatBoost`)
To guarantee a **reviewer-proof, fair comparison** (never handicapping GBDTs):
1. **Identical Label Budget:** Each baseline receives the **exact same $k$ confirmed examples** of Wave $w$ and the same base training history.
2. **Two Training Regimes Logged:**
   - **Full-History GBDTs (Primary Baseline):** Trained on **all** Base Train rows (~50k legit + known attacks) + $k$ wave rows, using dampened inverse-frequency class weights ($w_c \propto n_c^{-0.5}$, preventing rare $k=5$ classes from being ignored during tree splitting).
   - **Context-Matched GBDTs (Ablation):** Trained on the exact same `8,000`-row context window as TabPFN to isolate architecture vs. data-size effects.
3. **Hyperparameters:** Fixed, strong defaults tuned once on Validation (Days 76–90): `n_estimators=500` with early stopping (`patience=40` on validation multi-logloss), `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, fixed `random_state`.

---

## 4. Two-Stage Pre-Filter & Unified Open-Set Gate (`src/open_set.py`)

### 4.1 Tier-1 Fast Pre-Filter (Deployment Simulation)
- Train a lightweight depth-4 `LightGBM` binary anomaly/risk scorer on Base Train (Days 1–75).
- Measure both:
  1. **Full-Stream Evaluation** (primary scientific tables—zero pre-filter confounding).
  2. **Two-Stage Tier-1 → Tier-2 Evaluation** (Tier-1 forwards the top 15% highest-risk transactions to TabPFN Tier-2; report end-to-end recall retention + **6.7× throughput speedup** in Table 4).

### 4.2 Fixed-FPR Calibration & Open-Set `Unknown` Gate
Given recalibrated probabilities $\mathbf{p} = (p_0, p_1, \dots, p_C)$:
1. **Binary Attack Score:** $s_{\text{attack}} = 1 - p_0$.
2. **Fixed-FPR Thresholds (Calibrated Strictly on Validation Legitimate Rows `y_val == 0`):**
   - $\tau_{0.5\%} = \text{Quantile}_{0.995}(s_{\text{attack}} \mid y_{\text{val}} = 0)$
   - $\tau_{1.0\%} = \text{Quantile}_{0.990}(s_{\text{attack}} \mid y_{\text{val}} = 0)$
   - Always log **actual realized test FPR** on future legitimate traffic alongside recall to audit temporal threshold stability.
3. **Conditional Attack Attribution & Open-Set Routing (for rows with $s_{\text{attack}} \ge \tau_{\text{FPR}}$):**
   - Conditional distribution over known attack classes: $\tilde{p}_c = \frac{p_c}{\sum_{j=1}^{C} p_j + 10^{-12}}$
   - Peak confidence: $\tilde{p}_{\max} = \max_{c \ge 1} \tilde{p}_c$
   - Normalized Shannon entropy: $H_{\text{norm}} = -\frac{1}{\log C}\sum_{c=1}^{C} \tilde{p}_c \log(\tilde{p}_c + 10^{-12})$
   - **Calibration on Validation Known Attacks (`y_val > 0`):** Set $\gamma = \text{Quantile}_{0.10}(\tilde{p}_{\max} \mid y_{\text{val}} > 0)$ and $\eta = \text{Quantile}_{0.90}(H_{\text{norm}} \mid y_{\text{val}} > 0)$ (bounding false-`Unknown` routing on known attacks to ~10%).
   - **Routing Rule:**
     - If $s_{\text{attack}} < \tau_{\text{FPR}}$ → predict **`0` (`legitimate`)**
     - Else if $\tilde{p}_{\max} < \gamma$ **or** $H_{\text{norm}} > \eta$ → predict **`-1` (`unknown_emerging`)**
     - Else → predict $\arg\max_{c \ge 1} \tilde{p}_c$ (**exact known attack class**)

---

## 5. Metrics, Statistical Tests & Latency Profiling (`src/metrics.py`, `src/latency.py`)

### 5.1 Complete Metric Suite
1. **Binary Interception (Primary Objective 1):**
   - `recall_at_0.5_fpr`, `recall_at_1.0_fpr` (overall + unseen-wave-specific)
   - `actual_test_fpr_0.5`, `actual_test_fpr_1.0`
   - `pr_auc_binary` (average precision)
   - **`value_intercepted_72h_bdt`** and **`value_intercepted_72h_pct`**: sum of `amount_bdt` of true wave attacks flagged within the 72-hour post-onset/post-onboarding window at fixed 0.5% and 1.0% FPR.
2. **Multi-Class Attack Attribution (Primary Objective 2):**
   - `macro_f1_attacks` (Macro-F1 computed strictly over active attack classes `1..C`, so the 98% legitimate class never inflates the score!)
   - `wave_recall_multiclass` (exact attribution recall on the newly onboarded wave $w$ at $k = 5, 10, 20$)
   - **`known_retention_delta_f1`**: $\text{Macro-F1}_{\text{known}}(\text{after onboarding } w) - \text{Macro-F1}_{\text{known}}(\text{before onboarding } w)$ (verifies zero catastrophic forgetting).
3. **Open-Set Novelty at $k = 0$:**
   - `unknown_discovery_rate`: fraction of unseen-wave attacks at $k = 0$ correctly flagged as `-1` (`unknown_emerging`) rather than missed (`0`) or misassigned to a wrong old class.
   - `openset_entropy_auroc`: ROC-AUC of $H_{\text{norm}}$ separating `unseen_wave` vs. `known_attacks` at $k = 0$.
4. **Statistical Significance Across Seeds:**
   - Report **mean ± std** across all 5 seeds.
   - Compute **paired bootstrap 95% confidence intervals** (1,000 resamples) and **paired Wilcoxon signed-rank p-values** comparing `TabPFN-3.5` against the strongest GBDT baseline at each $(w, k)$.

### 5.2 Latency Profiling (`src/latency.py`)
- Warm up 2 forward passes before timing.
- Time 20 batches of `batch_size = 1000` transactions using `torch.cuda.synchronize()` around `predict_proba` on Kaggle T4 GPU (and `batch_size = 250` on CPU).
- Export `median_ms_per_1k`, `p95_ms_per_1k`, `ms_per_txn`, and effective Tier-2 throughput (`txns/sec` assuming Tier-1 forwards 15% of total bank volume).

---

## 6. Paper Tables & Publication Figures (`src/analyze_results.py`)

Auto-generate every paper asset into `/kaggle/working/outputs/tables/` (both `.csv` and booktabs `.tex`) and `/kaggle/working/outputs/figures/` (300-DPI `.png` + vector `.pdf`, muted colorblind-safe palette, clean Liberation/DejaVu Sans fonts):

| Artifact | Content |
| :--- | :--- |
| **`table1_binary_72h.tex/.csv`** | Binary Recall @ 0.5% / 1.0% FPR, PR-AUC, and 72h Simulated Fraud Value Intercepted (BDT & %) across $k = 0, 5, 10, 20$ for all 5 models (mean ± std). |
| **`table2_multiclass_attribution.tex/.csv`** | Attack-only Macro-F1 and per-wave Attribution Recall at $k = 5, 10, 20$ across Waves 1–3. |
| **`table3_openset_retention.tex/.csv`** | $k = 0$ Open-Set `Unknown` Discovery Rate, Open-Set Entropy AUROC, and Known-Attack Retention ($\Delta$ Macro-F1). |
| **`table4_latency_tier2.tex/.csv`** | Inference latency (p50, p95 ms/1k txns) on T4 GPU vs. CPU + Two-Stage Tier-1→Tier-2 end-to-end throughput & recall retention. |
| **`fig1_fewshot_curves.pdf/.png`** | 2-panel plot: Binary Recall @ 1% FPR (left) and Multi-Class Attack Macro-F1 (right) vs. $k \in \{0, 5, 10, 20\}$ with ±1 SD bands. |
| **`fig2_72h_value_intercepted.pdf/.png`** | Grouped bar chart of 72-hour simulated BDT fraud value intercepted across Waves 1, 2, and 3 at 1.0% FPR ($k = 10$). |
| **`fig3_confusion_k0_vs_k20.pdf/.png`** | Side-by-side normalized confusion matrices showing $k = 0$ (Wave routed to `Unknown`) vs. $k = 20$ (Wave cleanly attributed to its class). |
| **`fig4_openset_entropy_dist.pdf/.png`** | KDE density plot of normalized entropy $H_{\text{norm}}$ for Known Attacks vs. Unseen Waves at $k = 0$ with calibrated threshold $\eta$. |

---

## 7. Configuration & Kaggle GPU Runner Blueprint

### 7.1 `configs/experiment.yaml`
```yaml
project:
  name: "open_set_fewshot_banking_fraud"
  seeds: [11, 22, 33, 44, 55]
  smoke_seeds: [11]

splits:
  base_train_end_day: 75
  val_end_day: 90
  waves:
    - {class_id: 4, name: "wave1_mfs_layering", start_day: 91, end_day: 120}
    - {class_id: 5, name: "wave2_threshold_probe", start_day: 121, end_day: 150}
    - {class_id: 6, name: "wave3_dormant_drain", start_day: 151, end_day: 180}

few_shot:
  k_values: [0, 5, 10, 20]
  prior_wave_retention_cap: 50
  eval_horizon_hours: 72

models:
  tabpfn_max_ctx: 8000
  tabpfn_smoke_ctx: 4000
  gbdt_early_stopping: 40
  run_context_matched_gbdt_ablation: true

calibration:
  fpr_targets: [0.005, 0.01]
  openset_known_quantile_conf: 0.10
  openset_known_quantile_entropy: 0.90
  tier1_forward_fraction: 0.15
```

### 7.2 `kaggle/run_kaggle.py` (Auto-Triggered by `.github/workflows/run-kaggle.yml`)
```python
import os, shutil, subprocess, sys
from pathlib import Path

# 1. Load HF_TOKEN (and optional GH_PAT for private repo) from Kaggle Secrets
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
try:
    gh_pat = secrets.get_secret("GH_PAT")
except Exception:
    gh_pat = None

REPO_SLUG = "<your-github-username>/digital-banking-fewshot-fraud"
REPO_URL = f"https://{gh_pat}@github.com/{REPO_SLUG}.git" if gh_pat else f"https://github.com/{REPO_SLUG}.git"
WORK_REPO = Path("/kaggle/working/repo")
DATA_PATH = Path("/kaggle/input/digital-banking-fewshot-synthetic-ledger/digital_banking_ledger.parquet")
OUT_DIR = Path("/kaggle/working/outputs")

# 2. Clone latest commit from GitHub
if WORK_REPO.exists():
    shutil.rmtree(WORK_REPO)
subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(WORK_REPO)], check=True)

# 3. Install required packages not pre-installed on Kaggle
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn", "catboost", "pyyaml"], check=True)

# 4. Run benchmark + latency + paper table/figure export
env = {**os.environ, "PYTHONPATH": str(WORK_REPO)}
subprocess.run([
    sys.executable, str(WORK_REPO / "src/run_benchmark.py"),
    "--config", str(WORK_REPO / "configs/experiment.yaml"),
    "--data-path", str(DATA_PATH),
    "--output-dir", str(OUT_DIR),
], check=True, env=env)

subprocess.run([
    sys.executable, str(WORK_REPO / "src/analyze_results.py"),
    "--input-dir", str(OUT_DIR),
    "--output-dir", str(OUT_DIR),
], check=True, env=env)

print(f"Done. All tables, figures, and metrics saved to {OUT_DIR}")
```

### 7.3 Expected Kaggle T4 Runtime Budget
- **Smoke Run (`--fast-smoke`, 1 seed, 4k context):** ~3–4 minutes (verify CI/CD + Kaggle Secrets + output export).
- **Full Paper Run (5 seeds × 3 waves × 4 shot levels × 5 models + latency + plots):** ~50–80 minutes on a single Kaggle T4 GPU (well within Kaggle's 12-hour single-run limit and 30-hour weekly quota).
