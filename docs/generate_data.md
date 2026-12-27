# Synthetic Multi-Channel Digital Banking Data Specification (`generate_data.md`)

**Companion to:** `plan.md`  
**Module Location:** `data/` (decoupled from Kaggle GPU analysis code)  
**Output Artifact:** `data/output/digital_banking_ledger.parquet` + `data/output/dataset_manifest.json` (auto-published as a versioned **Kaggle Dataset** via GitHub Actions)

---

## 1. Three-Workflow GitHub Actions Architecture (Decoupled Pipeline)

Yes—**three total GitHub Actions workflows** give you a clean, modular, zero-waste pipeline where data generation runs on free GitHub CPU runners (saving your Kaggle GPU quota strictly for TabPFN & GBDT experiments):

| # | Workflow File | Trigger | What It Does |
| :--- | :--- | :--- | :--- |
| **1** | `.github/workflows/apply-patch.yml` | Push of `patch/*.patch` or `patch/*.diff` | Validates & applies the patch via `git apply`, moves it to `patch/applied/`, and commits/pushes back to `main` using `GH_PAT`. |
| **2** | `.github/workflows/generate-data.yml` | Changes in `data/src/**` or `data/config.yaml` (or manual dispatch) | Runs `generate_data.py` + `validate_data.py` on GitHub Ubuntu CPU (~25s), then publishes the verified Parquet dataset to **Kaggle Datasets** via `kaggle datasets version`. |
| **3** | `.github/workflows/run-kaggle.yml` | Changes in `src/**`, `configs/**`, `kaggle/**` (or manual dispatch) | Runs `kaggle kernels push -p kaggle/` to update and automatically start the Kaggle T4 GPU analysis script mounting the latest Kaggle Dataset. |

### Critical Chaining Rule (`GH_PAT`)
Commits pushed with GitHub's default `GITHUB_TOKEN` **do not trigger** downstream workflows. In `apply-patch.yml`, authenticate the push with a fine-grained Personal Access Token stored as a repo secret (`GH_PAT` with `contents: write`). That way:
- Pushing `patch/001_tune_wave2.patch` → triggers `apply-patch.yml` → applies changes to `data/config.yaml` and moves the file to `patch/applied/` → automatically triggers `generate-data.yml` → updates the Kaggle Dataset!
- Because `apply-patch.yml` only watches `patch/*.patch` and `patch/*.diff` (excluding `patch/applied/**`), it will **never** infinite-loop.

### Repository Layout for `data/` and `patch/`

```text
digital-banking-fewshot-fraud/
├── .github/workflows/
│   ├── apply-patch.yml
│   ├── generate-data.yml
│   └── run-kaggle.yml
├── patch/
│   └── applied/                    # Processed patches moved here automatically
├── data/
│   ├── config.yaml                 # All seeds, persona params, wave onset days, rates
│   ├── dataset-metadata.json       # Kaggle Dataset metadata (slug & title)
│   ├── src/
│   │   ├── generate_data.py        # Main entry: orchestrates Layers 1–5
│   │   ├── personas.py             # Account universe, balances, devices, payee graphs
│   │   ├── legitimate.py           # Non-homogeneous Poisson traffic + benign edge cases
│   │   ├── attacks.py              # 3 known attacks + 3 emerging unseen wave generators
│   │   ├── features.py             # Strictly causal rolling behavioral feature engine
│   │   └── validate_data.py        # Automated statistical, leakage & non-triviality gate
│   └── output/                     # Git-ignored locally; published to Kaggle Datasets
│       ├── digital_banking_ledger.parquet
│       └── dataset_manifest.json
├── src/                            # Analysis & TabPFN/GBDT benchmark (for analysis_code.md)
└── kaggle/                         # Kaggle GPU runner mounting the Kaggle Dataset
```

---

## 2. Reproducible RNG & Simulation Horizon

To guarantee that tuning an attack wave never perturbs the underlying legitimate customer universe, use hierarchical deterministic streams via NumPy's `SeedSequence`:

- **Master Seed:** `MASTER_SEED = 20261225`
- **Spawned Child Streams (`np.random.SeedSequence(MASTER_SEED).spawn(6)`):**
  1. `rng_accounts`: Account creation, personas, home cities, initial balances, device & payee graphs.
  2. `rng_legit`: Base legitimate transaction arrival times, channels, amounts, session telemetry.
  3. `rng_edge`: Benign edge cases (travel, device upgrade, salary/festival spikes, dormant reactivations).
  4. `rng_known`: Days 1–180 injection of Classes `1–3` (`known_cred_ato`, `known_card_bin`, `known_app_scam`).
  5. `rng_waves`: Future-window injection of Classes `4–6` (`wave1`, `wave2`, `wave3`).
  6. `rng_noise`: Realistic telemetry jitter & missing/noisy sensor variance.

### Timeline & Target Volume
- **Simulation Window:** `T = 180` days (`2026-01-01 00:00:00` to `2026-06-29 23:59:59`, UTC+6 / Asia/Dhaka).
- **Accounts:** `N_ACCOUNTS = 4,000` (with ~8% exhibiting natural 45–120 day dormant stretches).
- **Target Transactions:** `~120,000` total rows (`~117,400` legitimate + `~2,600` malicious ≈ **2.15% overall attack rate**).
- **Smoke Mode (`--fast-smoke`):** `N_ACCOUNTS = 800`, `~24,000` rows (~4 seconds runtime) for quick CI testing.

---

## 3. Layer 1: Account Population & Persona Distributions

Each account $u \in \{1, \dots, 4000\}$ is assigned a static profile plus evolving state (`current_balance`, `known_devices`, `home_lat/lon`, `habitual_beneficiaries`):

| Persona | Share | Monthly Inflow (BDT) | Initial Balance (BDT) | Base Txn Rate (txns/week) | Channel Mix (`mobile / web / card / instant`) |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `salaried` | 40% | $\text{LogNormal}(10.9, 0.45)$ (~৳35k–৳150k) | $\text{LogNormal}(11.3, 0.70)$ | $\text{Gamma}(4.0, 0.35)$ (~1.4/wk) | `0.45 / 0.12 / 0.28 / 0.15` |
| `sme_merchant` | 25% | $\text{LogNormal}(12.6, 0.80)$ (~৳150k–৳2M) | $\text{LogNormal}(12.8, 0.85)$ | $\text{Gamma}(5.0, 0.55)$ (~2.7/wk) | `0.20 / 0.30 / 0.10 / 0.40` |
| `student` | 20% | $\text{LogNormal}(9.4, 0.55)$ (~৳6k–৳35k) | $\text{LogNormal}(9.3, 0.65)$ | $\text{Gamma}(3.0, 0.35)$ (~1.0/wk) | `0.62 / 0.08 / 0.22 / 0.08` |
| `retail_general` | 15% | $\text{LogNormal}(10.5, 0.65)$ (~৳20k–৳100k) | $\text{LogNormal}(10.6, 0.75)$ | $\text{Gamma}(3.5, 0.35)$ (~1.2/wk) | `0.40 / 0.15 / 0.25 / 0.20` |

### Structural Realism Rules
- **Account Age:** `account_age_days` at Day 0 $\sim \text{Clip}(\text{Gamma}(2.5, 180), 15, 2500)$.
- **Home City & IP Subnet:** Sampled from 8 major Bangladeshi divisions/hubs (Dhaka 48%, Chattogram 16%, Sylhet 9%, Rajshahi 7%, Khulna 7%, Rangpur 5%, Barishal 4%, Mymensingh 4%) with Gaussian coordinate jitter ($\sigma = 4$ km).
- **Habitual Beneficiaries:** Each account draws $m_u \sim \text{DiscreteUniform}(3, 12)$ recurring beneficiaries (landlord, family, utilities, suppliers) selected via Zipf weights ($s = 1.3$); ~12% of normal transactions go to a new beneficiary (e-commerce/one-off merchant).
- **Balance Coherence:** Every 30 days (around Days 28–31 or 1–3 for `salaried`, weekly for `sme_merchant`), simulate salary/business inflows so account balances stay realistically solvent; outflow amounts are capped at `0.98 * current_balance`.

---

## 4. Layer 2: Legitimate Traffic & Benign Edge Cases

### 4.1 Non-Homogeneous Temporal Arrivals
For each account $u$, daily transaction counts follow a Poisson process modulated by:
- **Diurnal Hour Mixture:** $0.30\,\mathcal{N}(10.5, 1.5^2) + 0.35\,\mathcal{N}(15.0, 1.8^2) + 0.30\,\mathcal{N}(20.5, 1.6^2) + 0.05\,\text{Uniform}(0, 24)$ wrapped modulo 24.
- **Weekly Pattern (Bangladesh Calendar):** `sme_merchant` peaks Sunday–Thursday ($\times 1.25$) and dips Friday–Saturday ($\times 0.65$); `retail_general` and `student` rise slightly on Friday–Saturday ($\times 1.15$).
- **Salary Window:** Days 28–31 and 1–5 boost transaction volume by $\times 1.30$ and mean amount by $\times 1.25$.

### 4.2 Normal Telemetry Distributions
- **Amount:** $\text{LogNormal}(\mu_{p,c}, \sigma_{p,c})$ specific to persona $p$ and channel $c$, scaled to realistic BDT ranges (`card_ecom_pos` smaller median ~৳1,800; `internet_banking` / `instant_transfer_rail` larger median ~৳8,000–৳35,000).
- **Session & Auth:** `failed_logins_1h` $\sim \text{ZeroInflatedPoisson}(p_0=0.96, \lambda=1.1)$; `otp_retries` $\sim \text{ZeroInflatedPoisson}(p_0=0.95, \lambda=1.0)$; `session_duration_sec` $\sim \text{LogNormal}(4.2, 0.55)$ (~35–140s); `login_to_txn_sec` $\sim \text{LogNormal}(3.5, 0.60)$ (~15–70s).

### 4.3 Benign Edge Cases (~4.5% of Legitimate Traffic — Anti-Shortcut Realism)
Every attack signature intentionally overlaps with at least one legitimate edge case so single-feature rules fail and multivariate modeling is genuinely required:

| Benign Edge Case | Share of Legit | Behavioral Modification | Deliberately Overlaps With |
| :--- | :---: | :--- | :--- |
| **Device Upgrade** | 1.0% | `is_new_device=1`, `device_age_days=0`, `failed_logins_1h ∈ {0,1}`, normal amount & habitual payee | `known_cred_ato` |
| **Domestic/Intl Travel** | 1.0% | `is_new_ip_subnet=1`, `geo_distance_km ~ Uniform(120, 1800)`, slightly elevated card/mobile spend | `known_cred_ato` |
| **Festival / Salary Spike** | 1.2% | Amount multiplied by $\text{Uniform}(2.5, 5.0)$, `is_new_beneficiary=1` (60%), normal device & session | `known_app_scam` |
| **Split Bill / Merchant Micro-Txns** | 0.8% | 3–5 rapid small-to-medium legitimate payments within 20 min (e.g., utility/food/merchant orders) | `known_card_bin`, `wave2_threshold_probe` |
| **Legitimate Dormant Return** | 0.5% | Dormant account (`days_since_last_txn > 45`) executes 1 normal transfer/bill from usual device | `wave3_dormant_drain` |

---

## 5. Layer 3: Threat Taxonomy & Parametric Attack Generators

All attacks are injected as **coherent multi-event sequences** (not isolated single rows) so causal rolling features (`txn_count_1h`, `small_txn_count_1h`, `pass_through_ratio_1h`, `amount_step_ratio`) reflect realistic adversary mechanics. Add 8%–12% stochastic jitter to every attack parameter to prevent brittle synthetic artifacts.

### 5.1 Three Known Attack Classes (Days 1–180, Present in Initial Training)

1. **`known_cred_ato` (Class 1 — ~650 txns across Days 1–180):**
   - *Channels:* `internet_banking` (55%), `mobile_app` (45%).
   - *Mechanism:* Attacker compromises credentials and logs in from an unseen device (`is_new_device=1`, `device_age_days=0`) and distant IP (`is_new_ip_subnet=1`, `geo_distance_km ~ LogNormal(5.5, 0.8)`), with `failed_logins_1h ~ Poisson(2.4) + 1`, very fast `login_to_txn_sec ~ LogNormal(2.1, 0.4)` (5–15s automated/rushed), draining `0.45–0.85` of account balance to a new beneficiary (`is_new_beneficiary=1`).
2. **`known_card_bin` (Class 2 — ~650 txns across Days 1–180):**
   - *Channels:* `card_ecom_pos` (100%).
   - *Mechanism:* Burst of 3–6 micro-probes (`amount_bdt ~ Uniform(50, 350)`) spaced 1–4 minutes apart (`small_txn_count_1h` spikes), followed within 10 minutes by 1–2 high-value e-commerce checkouts (`amount_bdt ~ LogNormal(9.8, 0.5)`, ~৳12k–৳45k) on a new merchant/IP.
3. **`known_app_scam` (Class 3 — ~550 txns across Days 1–180):**
   - *Channels:* `mobile_app` (60%), `instant_transfer_rail` (40%).
   - *Mechanism:* Victim is socially engineered into sending funds themselves—so **`is_new_device=0`, `is_new_ip_subnet=0`, `geo_distance_km < 15`, `failed_logins_1h=0`** (defeats standard device/IP rules!). Distinguished by unusually long/hesitant `session_duration_sec ~ LogNormal(5.6, 0.45)` (3–8 min while on a scam call), `otp_retries ∈ {1, 2}`, `is_new_beneficiary=1`, and high `amount_to_balance_ratio ~ Uniform(0.35, 0.78)`.

### 5.2 Three Emerging Unseen Attack Waves (Strict Future Onset)

4. **`wave1_mfs_layering` (Class 4 — Onset Day 91+, ~260 txns in Days 91–180):**
   - *Channels:* `instant_transfer_rail` (70%), `mobile_app` (30%).
   - *Mechanism:* Compromised/rented mule account receives 3–5 rapid inflows from unrelated senders within 30 minutes (`beneficiary_in_degree_24h ∈ [3, 8]`) and immediately forwards `0.88–0.99` of received funds (`pass_through_ratio_1h`) within `inflow_to_outflow_delay_min ~ Uniform(2, 18)` minutes across 1–2 outbound transfers. Uses existing device ~70% of the time.
5. **`wave2_threshold_probe` (Class 5 — Onset Day 121+, ~250 txns in Days 121–180):**
   - *Channels:* `internet_banking` (55%), `card_ecom_pos` (45%).
   - *Mechanism:* Low-and-slow adversary maps rule thresholds by sending 3–5 stepped transfers spaced 15–45 minutes apart where each transaction escalates geometrically (`amount_step_ratio = amount_t / amount_{t-1} ∈ [1.6, 2.8]`, starting from ৳500–৳1,500 up to just under ৳48,000), rotating across 2 channels (`distinct_channels_24h >= 2`) with clean login (`failed_logins_1h = 0`).
6. **`wave3_dormant_drain` (Class 6 — Onset Day 151+, ~240 txns in Days 151–180):**
   - *Channels:* `internet_banking` (50%), `mobile_app` (50%).
   - *Mechanism:* Targets naturally dormant accounts (`days_since_last_txn ∈ [45, 120]`) with mid-to-high balances. Reactivates during off-peak hours (00:00–05:00 with 65% probability), executes 2–4 staged transfers each capped at `0.25–0.38` of balance (avoiding single-shot max-drain rules) to 1–2 new beneficiaries within 2 hours, with partial device spoofing (`is_new_device=1` only 50% of the time).

---

## 6. Layer 4: Strictly Causal Feature Engineering (`features.py`)

Sort the combined event table strictly by `(timestamp, txn_id)`. Every rolling feature for row $i$ at timestamp $t_i$ is computed strictly over rows $j$ with $t_j < t_i$:

| Feature | Exact Causal Definition | Type |
| :--- | :--- | :--- |
| `amount_bdt`, `log_amount` | Raw BDT amount and $\log(1 + \text{amount\_bdt})$ | float |
| `amount_to_balance_ratio` | $\text{amount\_bdt} / \max(\text{pre\_txn\_balance}, 1.0)$ | float |
| `amount_zscore_user_30d` | $(\text{amount\_bdt} - \mu_{u,30\text{d}}) / \max(\sigma_{u,30\text{d}}, 500)$ | float |
| `hour_sin`, `hour_cos` | $\sin(2\pi h / 24), \cos(2\pi h / 24)$ | float |
| `is_weekend`, `is_salary_window` | Bangladesh Fri/Sat indicator; Day-of-month ∈ {28..31, 1..5} | int |
| `channel`, `txn_type`, `user_persona` | Categorical codes (`transfer`, `bill_pay`, `ecom_purchase`, `cash_out`, `inflow`) | category |
| `is_new_device`, `device_age_days` | Whether `device_id` unseen in account's prior history; days since first seen | int / float |
| `is_new_ip_subnet`, `geo_distance_km` | Unseen `/24` subnet; Haversine distance from account's home/last known coord | int / float |
| `failed_logins_1h`, `otp_retries` | Auth telemetry attached to session | int |
| `session_duration_sec`, `login_to_txn_sec` | Session timing telemetry (seconds) | float |
| `account_age_days`, `days_since_last_txn` | Days since account open; $(t_i - t_{u,\text{prev}}) / 86400$ | float |
| `txn_count_1h`, `txn_count_24h`, `txn_sum_24h` | Account's prior 1h/24h transaction count and cumulative BDT volume | int / float |
| `small_txn_count_1h` | Account's prior 1h transactions with `amount_bdt <= 1000` | int |
| `distinct_channels_24h` | Number of distinct channels used by account in prior 24h | int |
| `amount_step_ratio` | $\text{amount\_bdt}_i / \max(\text{amount\_bdt}_{u,\text{prev}}, 1.0)$ if prior txn within 2h else `1.0` | float |
| `is_new_beneficiary` | `1` if `beneficiary_id` never paid by account $u$ before $t_i$, else `0` | int |
| `beneficiary_in_degree_24h` | Distinct senders transferring to account $u$ (or `beneficiary_id`) in prior 24h | int |
| `pass_through_ratio_1h` | $\text{amount\_bdt}_i / \max(\text{inflow\_sum}_{u, 1\text{h}}, 1.0)$ (clipped $[0, 2.0]$; `0` if no inflow) | float |
| `inflow_to_outflow_delay_min` | Minutes since most recent inflow to account $u$ (capped at `1440.0`) | float |

**Metadata Columns Retained (Excluded from Model Features):** `txn_id`, `account_id`, `timestamp`, `day_index`, `label_class` (`0–6`), `label_name`, `is_attack` (`0/1`), `is_benign_edge_case` (`0/1`), `sequence_id`.

---

## 7. Layer 5: Automated Statistical Validation Gate (`validate_data.py`)

`generate-data.yml` executes `validate_data.py` immediately after generation and **blocks Kaggle Dataset upload** if any assertion fails:

1. **Deterministic Reproducibility:** Confirm identical SHA-256 hash when re-run on the same seed (verified on smoke slice in CI).
2. **Zero Temporal Leakage:**
   - Assert `min(day_index[label_class == 4]) >= 91`
   - Assert `min(day_index[label_class == 5]) >= 121`
   - Assert `min(day_index[label_class == 6]) >= 151`
   - Assert timestamps are monotonically non-decreasing and zero `NaN`/`Inf` values exist.
3. **Physical & Financial Coherence:** Assert `amount_bdt > 0`, `amount_to_balance_ratio <= 1.05`, and all 4 channels + 4 personas match target proportions within ±3%.
4. **Non-Triviality Gate (Anti-Shortcut Audit):** Compute single-feature ROC-AUC of every individual numeric feature against each unseen wave (`4, 5, 6`) vs. `legitimate`. Assert **`max(single_feature_AUC) < 0.95`** on every wave—guaranteeing no single trivial feature solves the problem.
5. **Sample Adequacy Gate:** Assert each unseen wave has `≥ 200` total instances and `≥ 40` instances in its first 72 hours (sufficient for $k \in \{5, 10, 20\}$ onboarding + 5-seed evaluation).
6. **Manifest Export:** Write `data/output/dataset_manifest.json` containing SHA-256 hash, per-class counts by split, single-feature max AUCs, and generation timestamp.

---

## 8. Exact GitHub Actions Specifications (All 3 Workflows)

### Workflow 1: `.github/workflows/apply-patch.yml`
```yaml
name: Apply Incoming Patch
on:
  push:
    branches: [ main ]
    paths:
      - "patch/*.patch"
      - "patch/*.diff"
      - "!patch/applied/**"

jobs:
  apply-patch:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          token: ${{ secrets.GH_PAT }}
          fetch-depth: 0

      - name: Apply patches and archive to patch/applied
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          mkdir -p patch/applied
          shopt -s nullglob
          for f in patch/*.patch patch/*.diff; do
            echo "Applying $f ..."
            git apply --3way --whitespace=nowarn "$f"
            mv "$f" "patch/applied/$(basename "$f")"
          done
          git add -A
          if ! git diff --cached --quiet; then
            git commit -m "chore(patch): apply and archive patch files"
            git push origin main
          fi
```

### Workflow 2: `.github/workflows/generate-data.yml`
```yaml
name: Generate & Publish Synthetic Dataset to Kaggle
on:
  push:
    branches: [ main ]
    paths:
      - "data/src/**"
      - "data/config.yaml"
      - "data/dataset-metadata.json"
  workflow_dispatch:

jobs:
  build-and-publish-data:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install dependencies
        run: pip install numpy pandas pyarrow pyyaml scikit-learn kaggle
      - name: Generate multi-channel synthetic banking ledger
        run: python data/src/generate_data.py --config data/config.yaml
      - name: Run statistical, leakage & non-triviality validation gate
        run: python data/src/validate_data.py --data data/output/digital_banking_ledger.parquet
      - name: Copy Kaggle dataset metadata & publish version
        env:
          KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}
          KAGGLE_KEY: ${{ secrets.KAGGLE_KEY }}
        run: |
          cp data/dataset-metadata.json data/output/dataset-metadata.json
          kaggle datasets version -p data/output -m "Auto-update synthetic banking ledger (${GITHUB_SHA::7})" --dir-mode zip
```
*(First-time creation uses `kaggle datasets create -p data/output` once manually, or a 2-line fallback `kaggle datasets version ... || kaggle datasets create -p data/output` inside the workflow!)*

### Workflow 3: `.github/workflows/run-kaggle.yml`
```yaml
name: Push & Run Analysis on Kaggle GPU
on:
  push:
    branches: [ main ]
    paths:
      - "src/**"
      - "configs/**"
      - "kaggle/**"
  workflow_dispatch:

jobs:
  trigger-kaggle-gpu:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install Kaggle CLI
        run: pip install kaggle
      - name: Push kernel to Kaggle (mounts dataset & starts GPU run)
        env:
          KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}
          KAGGLE_KEY: ${{ secrets.KAGGLE_KEY }}
        run: kaggle kernels push -p kaggle/
```
In `kaggle/kernel-metadata.json`, simply set `"dataset_sources": ["<your-kaggle-username>/digital-banking-fewshot-synthetic-ledger"]` so the GPU analysis kernel automatically reads `/kaggle/input/digital-banking-fewshot-synthetic-ledger/digital_banking_ledger.parquet` without ever regenerating data on GPU!
