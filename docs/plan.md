# Master Research & Engineering Plan

**Working Title:** Open-Set Few-Shot Detection and Attribution of Emerging Digital Banking Threats Using Tabular Foundation Models  
**Author:** Md. Tuhin Rana (M.Sc. in Data Science, CSE, BUET | B.Sc. in Statistics, University of Dhaka)  
**Primary Goal:** Produce a reproducible, peer-reviewed research paper first, backed by an open-source synthetic multi-channel banking benchmark and automated Kaggle GPU experiments controlled via GitHub.  
**Execution Target:** 1-Day End-to-End Coding & Experimental Sprint (with modular follow-up specs: `generate_data.md` and `analysis_code.md`).

---

## 1. Research Framing & Objectives

Modern banking attacks span mobile banking apps, internet banking portals, card/POS/e-commerce rails, and instant transfer networks (NPSB/RTGS/MFS bridges). Traditional binary fraud detectors ("fraud vs. legitimate") are no longer operationally sufficient because different attacks require different containment actions (e.g., card soft-lock vs. full account freeze vs. transfer hold + customer callback). Simultaneously, attackers introduce new tactics frequently, breaking static multi-class classifiers.

This research addresses **two equal primary objectives** connected by an **open-set discovery bridge**:

1. **Primary Objective 1 — Binary Threat Detection (Fixed-FPR Interception):** Reliably distinguish malicious transactions (both known and newly emerging) from legitimate traffic—including noisy benign edge cases—under strict false-positive ceilings (**0.5% and 1.0% FPR**).
2. **Primary Objective 2 — Multi-Class Attack-Type Attribution:** Accurately classify detected threats into their specific attack family so banks can trigger automated, attack-specific containment playbooks.
3. **Open-Set Bridge — Novelty Discovery ($k = 0$) & Few-Shot Onboarding ($k = 5, 10, 20$):**
   - At **$k = 0$** (before any confirmed labels of a new attack exist), route unseen attacks to an explicit **`Unknown / Emerging`** triage bucket rather than letting them pass as legitimate or forcing them into the wrong legacy attack class.
   - Once analysts confirm just **$k \in \{5, 10, 20\}$** cases of the new method, immediately onboard it as a recognized attack class via in-context learning in **TabPFN-3.5 / TabPFN-3.5-Fast** without degrading performance on previously known attack types.

### Core Research Questions
- **RQ1 (Binary Sample Efficiency):** Given identical newly confirmed labels ($k = 0, 5, 10, 20$) of an unseen banking attack wave, how much more simulated fraud value does TabPFN-3.5 / 3.5-Fast intercept in the first 72 hours at 0.5% and 1.0% FPR compared to retrained XGBoost, LightGBM, and CatBoost?
- **RQ2 (Multi-Class Attack Attribution):** How accurately can TabPFN-3.5 attribute the exact attack type across both known and newly onboarded classes from $k = 5, 10, 20$ examples without catastrophic forgetting of older attack classes?
- **RQ3 (Open-Set Novelty at $k = 0$):** How reliably does probability/entropy-based open-set gating isolate brand-new unseen attack waves into `Unknown / Emerging` before any labels are collected?
- **RQ4 (Operational Feasibility):** What is the measured inference latency (ms per 1,000 transactions) of TabPFN-3.5 and TabPFN-3.5-Fast on GPU vs. CPU when deployed as a Tier-2 scorer behind a fast Tier-1 filter?

---

## 2. Multi-Channel Synthetic Banking Environment

Real banks cannot release raw multi-channel fraud logs with known causal labels and controlled zero-day attack onset timestamps. A fixed-seed, logically reproducible Python simulator provides exact causal ground truth, zero PII risk, and repeatable regime-shift testing.

### 2.1 Scale, Timeline & Channels
- **Total Volume:** ~120,000 chronologically ordered transactions across **4,000 synthetic accounts** over **180 simulated days** (Days 1–180).
- **Digital Channels (`channel`):** `mobile_app`, `internet_banking`, `card_ecom_pos`, `instant_transfer_rail` (MFS/NPSB/RTGS style).
- **Customer Personas (`persona`):** `salaried` (40%), `sme_merchant` (25%), `student` (20%), `retail_general` (15%)—each with distinct balance distributions, transaction hours, weekly/monthly cadence, and channel preferences.
- **Benign Edge Cases (Anti-Shortcut Realism):** Explicitly inject realistic legitimate anomalies into normal traffic (~4%–5% of legitimate transactions) so models cannot cheat on trivial rules:
  - Salary-day & month-end bill spikes
  - Festival/seasonal high-value shopping bursts
  - Legitimate device upgrades (new phone/browser)
  - Domestic/international travel (new IP geolocation + merchant category shift)
  - Recurring high-value transfers (rent, tuition, supplier invoices)

### 2.2 Threat Taxonomy (3 Known Classes + 3 Emerging Unseen Waves)

| Class ID | Label Name | Availability | Primary Channels | Behavioral Signature |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `legitimate` | Days 1–180 | All 4 channels | Persona-consistent timing, device, velocity, and benign edge cases. |
| `1` | `known_cred_ato` | Days 1–180 (Known) | `internet_banking`, `mobile_app` | Failed-login burst, new device/IP, rapid high-balance transfer to new beneficiary. |
| `2` | `known_card_bin` | Days 1–180 (Known) | `card_ecom_pos` | Rapid sequence of tiny test authorizations followed by high-value e-commerce checkout. |
| `3` | `known_app_scam` | Days 1–180 (Known) | `mobile_app`, `instant_transfer_rail` | Normal device/IP and clean login, but abnormal session hesitation + large transfer to brand-new recipient. |
| `4` | `wave1_mfs_layering` | **Day 91+ (Unseen Wave 1)** | `instant_transfer_rail`, `mobile_app` | Rapid fan-in pooling from multiple unrelated senders followed by >90% pass-through cash-out within minutes. |
| `5` | `wave2_threshold_probe` | **Day 121+ (Unseen Wave 2)** | `internet_banking`, `card_ecom_pos` | Low-and-slow stepped small-to-medium transfers probing rule thresholds before staged extraction. |
| `6` | `wave3_dormant_drain` | **Day 151+ (Unseen Wave 3)** | `internet_banking`, `mobile_app` | Long-inactive account (>45 days dormant) suddenly reactivated with multiple just-under-limit transfers. |

*Note on Class Prevalence:* Maintain realistic severe class imbalance (~1.5%–2.5% total attack rate overall; ~0.3%–0.5% per individual emerging wave during its active window).

### 2.3 Feature Schema (Leakage-Free Tabular Representation)
All rolling features are computed **strictly causally** (using only past events prior to timestamp $t$):

| Feature Group | Features (~30 Total) |
| :--- | :--- |
| **Transaction Core** | `amount_bdt`, `log_amount`, `amount_to_balance_ratio`, `amount_zscore_user_30d`, `channel`, `txn_type`, `hour_sin`, `hour_cos`, `is_weekend`, `is_salary_window` |
| **Device, Auth & Network** | `is_new_device`, `device_age_days`, `is_new_ip_subnet`, `geo_distance_km`, `failed_logins_1h`, `otp_retries`, `session_duration_sec`, `login_to_txn_sec` |
| **Account Velocity & Dormancy** | `account_age_days`, `days_since_last_txn`, `txn_count_1h`, `txn_count_24h`, `txn_sum_24h`, `small_txn_count_1h`, `distinct_channels_24h`, `amount_step_ratio` |
| **Beneficiary & Flow Context** | `is_new_beneficiary`, `beneficiary_in_degree_24h`, `pass_through_ratio_1h`, `inflow_to_outflow_delay_min`, `user_persona` |

*(Detailed distribution parameters and exact generation formulas will be specified in `generate_data.md`.)*

---

## 3. Model Architecture & Decision Pipeline

### 3.1 Two-Stage Operational Architecture
1. **Tier-1 Fast Pre-Filter (Simulated Sub-10ms Gate):** Lightweight rule + fast LightGBM/Isolation risk score that passes clearly routine low-risk traffic and forwards the top elevated candidate slice (e.g., top 10%–15% risk band, capturing >98% of true attacks) to Tier-2—or runs full-stream evaluation offline for clean scientific benchmarking.
2. **Tier-2 Core Engine:**
   - **Primary Models:** `TabPFN-3.5` and `TabPFN-3.5-Fast` (`pip install tabpfn`, running locally on Kaggle T4 GPU using non-commercial research weights).
   - **Context Window Strategy:** Subsample a stratified, time-recent in-context support set (e.g., 4,000–8,000 legitimate rows + all available known-attack rows up to cap + exact $k$ confirmed examples of the active emerging wave) so TabPFN runs fast and cleanly within GPU memory.
   - **Fair Competing Baselines:** `XGBoost`, `LightGBM`, and `CatBoost`, retrained from scratch (or warm-started) on the **exact same training pool + identical $k$ confirmed examples** with tuned class weighting so every model sees identical information.

### 3.2 Unified Binary + Multi-Class + Open-Set Decision Rule
Given predicted class probability vector $\mathbf{p} = (p_0, p_1, \dots, p_C)$ where $p_0 = P(\text{Legitimate})$ and $p_1 \dots p_C$ are known/onboarded attack classes:

1. **Binary Attack Detection:**
   $$s_{\text{attack}} = 1 - p_0$$
   Flag as **Attack** if $s_{\text{attack}} \ge \tau_{\text{FPR}}$, where $\tau_{\text{FPR}}$ is calibrated strictly on the validation window to yield **exact 0.5% and 1.0% FPR** on legitimate traffic.
2. **Attack-Type Attribution vs. Open-Set `Unknown` Routing:**
   For flagged transactions ($s_{\text{attack}} \ge \tau_{\text{FPR}}$), normalize conditional attack probabilities $\tilde{p}_c = p_c / \sum_{j=1}^{C} p_j$ and compute:
   - Peak confidence: $\tilde{p}_{\max} = \max_{c \ge 1} \tilde{p}_c$
   - Normalized Shannon entropy: $H_{\text{norm}} = -\frac{1}{\log C} \sum_{c=1}^{C} \tilde{p}_c \log \tilde{p}_c$
   - **Decision:** If $\tilde{p}_{\max} < \gamma$ or $H_{\text{norm}} > \eta$ (thresholds calibrated on validation known-attack distributions), route to **`Unknown / Emerging Attack`**; otherwise assign $\hat{y} = \arg\max_{c \ge 1} \tilde{p}_c$.
3. **Few-Shot Class-Incremental Onboarding ($k = 5, 10, 20$):**
   When an emerging wave begins, draw $k$ earliest analyst-confirmed transactions from the wave's onset window (repeated across **5 random seeds**), assign the new class ID, append to the support/training set, and evaluate strictly on **subsequent future transactions** (e.g., the next 72 hours and full post-onboarding window).

### 3.3 Licensing & Production Path Note
- **Research Phase (This Paper):** `TabPFN-3.5` / `TabPFN-3.5-Fast` local weights are used strictly under their non-commercial license for academic research, benchmarking, and evaluation.
- **Production Discussion Section:** Note clearly that live bank deployment transitions to the higher-capacity enterprise **TabPFN-4** under a commercial on-premise license (or distilled lightweight surrogates) compliant with central bank ICT security rules.

---

## 4. Experimental Protocol & Paper-Ready Evaluation Suite

### 4.1 Strict Chronological Splits (Zero Temporal Leakage)
- **Base Training Window:** Days 1–75 (`legitimate` + 3 `known_*` attack classes)
- **Validation & Calibration Window:** Days 76–90 (used exclusively to calibrate $\tau_{0.5\%\text{FPR}}$, $\tau_{1.0\%\text{FPR}}$, $\gamma$, $\eta$, and baseline hyperparameters)
- **Wave 1 Test Window:** Days 91–120 (onset of `wave1_mfs_layering`; evaluate $k \in \{0, 5, 10, 20\}$ + first-72h value intercepted)
- **Wave 2 Test Window:** Days 121–150 (onset of `wave2_threshold_probe`; cumulative classes now include Wave 1)
- **Wave 3 Test Window:** Days 151–180 (onset of `wave3_dormant_drain`; cumulative classes now include Waves 1 & 2)

### 4.2 Paper Tables & Figures to Auto-Generate
Every table exports directly as `.csv` and publication-ready `.tex`; every figure exports as 300 DPI `.png` and `.pdf`:

1. **Table 1 — Binary Interception at Fixed FPR (0.5% & 1.0%):** Recall, PR-AUC, and **Simulated Fraud Value Intercepted in First 72 Hours (BDT & %)** across $k \in \{0, 5, 10, 20\}$ for TabPFN-3.5, TabPFN-3.5-Fast, XGBoost, LightGBM, and CatBoost (mean ± std across 5 seeds).
2. **Table 2 — Multi-Class Attack-Type Attribution:** Macro-F1 and per-wave Recall across all active attack classes at $k = 5, 10, 20$.
3. **Table 3 — Open-Set Discovery ($k = 0$) & Forgetting Check:** Percentage of unseen-wave attacks correctly routed to `Unknown / Emerging` at $k = 0$, plus **Known-Attack Retention ($\Delta$ Macro-F1)** before vs. after onboarding each new wave.
4. **Table 4 — Runtime & Inference Latency:** Median and p95 inference latency (ms per 1,000 transactions) on Kaggle T4 GPU vs. CPU.
5. **Figure 1:** Few-shot learning curves ($k = 0, 5, 10, 20$) showing Binary Recall @ 1% FPR and Multi-Class Macro-F1 (TabPFN vs. GBDTs with shaded ±1 std bands).
6. **Figure 2:** Simulated fraud value intercepted during the first 72 hours across Waves 1–3.
7. **Figure 3:** Side-by-side confusion matrices at $k = 0$ (open-set `Unknown` routing) vs. $k = 20$ (full multi-class attribution).
8. **Figure 4:** Open-set entropy / confidence density separation between Known Attacks and Unseen Waves at $k = 0$.

### 4.3 Built-In Automated Sanity Checks (Must Pass Before Writing Paper)
- **Non-Triviality Assertion:** Verify XGBoost does *not* trivially score >0.95 Recall at $k = 0$ on unseen waves (confirms waves are genuinely novel and benign edge cases create realistic difficulty).
- **Zero-Leakage Assertion:** Assert `max(train_timestamp) < min(test_timestamp)` and verify all rolling features depend strictly on `< t`.
- **Reproducibility Assertion:** Re-running `generate_data.py` with the same seed produces an identical SHA-256 checksum.

---

## 5. GitHub-Controlled Kaggle GPU Automation Architecture

**Yes—fully automated GitHub-to-Kaggle execution is directly supported** using the official **Kaggle CLI (`kaggle kernels push`)** inside **GitHub Actions**. Every time you push a commit to `main` (or manually trigger the workflow), GitHub automatically updates the Kaggle kernel and starts a fresh GPU run.

### 5.1 Recommended Repository Structure

```text
digital-banking-fewshot-fraud/
├── .github/
│   └── workflows/
│       └── run-kaggle.yml          # Auto-pushes & triggers Kaggle GPU run on git push
├── configs/
│   └── experiment.yaml             # Seeds, wave dates, FPR targets, k-shot levels
├── src/
│   ├── generate_data.py            # Fixed-seed multi-channel synthetic banking ledger
│   ├── features.py                 # Strictly causal rolling & behavioral features
│   ├── models.py                   # TabPFN-3.5 / 3.5-Fast + XGB/LGBM/CatBoost wrappers
│   ├── open_set.py                 # Fixed-FPR calibration + entropy/confidence gate
│   ├── run_benchmark.py            # Multi-seed chronological k-shot benchmark + latency
│   └── analyze_results.py          # Exports CSV, LaTeX tables, and 300-DPI figures
├── kaggle/
│   ├── kernel-metadata.json        # Kaggle GPU/internet config & kernel slug
│   └── run_kaggle.py               # Lightweight entrypoint: clones repo, runs pipeline
├── results/                        # Pulled outputs (tables/, figures/, metrics/)
├── docs/
│   ├── plan.md                     # This master plan
│   ├── generate_data.md            # Next spec: exact synthetic simulator blueprint
│   └── analysis_code.md            # Next spec: exact benchmark & plotting blueprint
└── requirements.txt
```

### 5.2 How Auto-Update & Auto-Run Works (`GitHub → Kaggle GPU`)
1. **One-Time Setup (5 Minutes):**
   - Accept the TabPFN-3.5 non-commercial license on Hugging Face and create a read-only `HF_TOKEN`.
   - In **Kaggle → Settings → Secrets** (or Notebook Add-ons → Secrets), save `HF_TOKEN` (never commit tokens to GitHub).
   - In **Kaggle → Settings → API**, generate `kaggle.json` (`username` and `key`).
   - In **GitHub Repo → Settings → Secrets and variables → Actions**, add `KAGGLE_USERNAME` and `KAGGLE_KEY`.
2. **Kaggle Metadata (`kaggle/kernel-metadata.json`):**
   ```json
   {
     "id": "<your-kaggle-username>/banking-fewshot-tabpfn-benchmark",
     "title": "Banking Few-Shot TabPFN Benchmark",
     "code_file": "run_kaggle.py",
     "language": "python",
     "kernel_type": "script",
     "is_private": "true",
     "enable_gpu": "true",
     "enable_internet": "true",
     "dataset_sources": [],
     "competition_sources": [],
     "kernel_sources": []
   }
   ```
3. **Kaggle Runner Entrypoint (`kaggle/run_kaggle.py`):**
   - Reads `HF_TOKEN` from `kaggle_secrets.UserSecretsClient()` (sets `os.environ["HF_TOKEN"]`).
   - Clones/pulls the exact latest commit of your GitHub repository into `/kaggle/working/repo` (for a private repo, also store a read-only GitHub PAT in Kaggle Secrets).
   - Installs `tabpfn`, `lightgbm`, `catboost`, `xgboost` (only what isn't pre-installed).
   - Runs `python src/generate_data.py`, `python src/run_benchmark.py`, and `python src/analyze_results.py`.
   - Copies all final CSVs, `.tex` tables, and `.png/.pdf` figures to `/kaggle/working/outputs/` so Kaggle persists them as kernel output.
4. **GitHub Action (`.github/workflows/run-kaggle.yml`):**
   ```yaml
   name: Push and Run on Kaggle GPU
   on:
     push:
       branches: [ main ]
       paths: [ "src/**", "configs/**", "kaggle/**" ]
     workflow_dispatch:

   jobs:
     trigger-kaggle:
       runs-on: ubuntu-latest
       steps:
         - uses: actions/checkout@v4
         - uses: actions/setup-python@v5
           with:
             python-version: "3.11"
         - name: Install Kaggle CLI
           run: pip install kaggle
         - name: Push kernel to Kaggle (auto-starts GPU run)
           env:
             KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}
             KAGGLE_KEY: ${{ secrets.KAGGLE_KEY }}
           run: kaggle kernels push -p kaggle/
   ```
5. **Checking Status & Pulling Results Back:**
   - Monitor status: `kaggle kernels status <username>/banking-fewshot-tabpfn-benchmark`
   - Download all tables & plots locally: `kaggle kernels output <username>/banking-fewshot-tabpfn-benchmark -p ./results`
   - **Kaggle Operational Notes:** Free Kaggle GPU quota is ~30 hours/week with a 12-hour per-run cap; our full 5-seed benchmark is designed to complete in **45–90 minutes** on a single T4 GPU. Keep `experiment.yaml` supporting a `--fast-smoke` mode (1 seed, 20k rows, ~3 minutes) to verify CI/CD before launching the full 5-seed paper run.

---

## 6. 1-Day Coding & Experiment Sprint Schedule

Designed for rapid execution with AI-assisted coding and automated Kaggle GPU runs:

| Time Block | Milestone | Concrete Output |
| :--- | :--- | :--- |
| **Hours 1–2** | **Repo & Kaggle CI/CD Wiring** | Initialize GitHub repo, configure `KAGGLE_USERNAME`/`KAGGLE_KEY` + Kaggle `HF_TOKEN`, verify 2-minute smoke push on Kaggle T4 GPU. |
| **Hours 2–4** | **Synthetic Data Engine (`generate_data.py`, `features.py`)** | Generate 120k multi-channel transactions (3 known attacks + 3 unseen waves + benign edge cases), verify SHA-256 reproducibility and zero temporal leakage. |
| **Hours 4–7** | **Core Benchmark & Open-Set Gate (`models.py`, `open_set.py`, `run_benchmark.py`)** | Implement TabPFN-3.5 / 3.5-Fast + XGBoost/LightGBM/CatBoost pipeline, fixed-FPR calibration, open-set `Unknown` gate ($k=0$), and few-shot onboarding ($k=5, 10, 20$). |
| **Hours 7–8.5** | **Full 5-Seed Kaggle GPU Run** | Push final commit to `main` → auto-run full multi-seed sweep + latency benchmark on Kaggle T4 (~60 mins); verify non-triviality and retention assertions. |
| **Hours 8.5–10** | **Paper Tables, Figures & Lock (`analyze_results.py`)** | Pull `/kaggle/working/outputs/` via `kaggle kernels output`, inspect all 4 tables (`.tex`/`.csv`) and 4 figures (300 DPI), freeze results for manuscript drafting. |

---

## 7. Next Modular Specifications (For Fresh Conversation)

Once this plan is approved, we will generate two focused implementation blueprints before writing code:
1. **`generate_data.md`** — Exact probabilistic distributions, persona parameters, causal feature formulas, exact wave-injection rules, and synthetic realism sanity checks.
2. **`analysis_code.md`** — Exact Python module interfaces, TabPFN context-sampling logic, fixed-FPR & open-set threshold calibration math, multi-seed loop, latency profiler, and plotting templates.
