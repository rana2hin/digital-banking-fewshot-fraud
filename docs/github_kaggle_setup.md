# GitHub Actions & Kaggle GPU Setup Guide (`github_kaggle_setup.md`)

**Companion to:** `plan.md`, `generate_data.md`, `analysis_code.md`  
**Audience:** Human one-time credential setup + **Antigravity IDE** automated repo & workflow scaffolding  
**Architecture:** 3 decoupled GitHub Actions workflows (`apply-patch.yml` → `generate-data.yml` → `run-kaggle.yml`)

---

## 1. Responsibility Split (Human vs. Antigravity IDE)

| Step | Owner | Action |
| :--- | :---: | :--- |
| **Part A (Credentials & Accounts)** | **You (Browser UI, ~5 min)** | Create GitHub repo, generate `GH_PAT`, `kaggle.json`, and `HF_TOKEN`, and paste secrets into GitHub & Kaggle Settings. |
| **Part B (Repo & Workflow Files)** | **Antigravity IDE** | Scaffold folders, `.gitignore`, `requirements.txt`, metadata JSONs, all 3 `.github/workflows/*.yml` files, and `kaggle/run_kaggle.py`. |
| **Part C (3-Stage Smoke Test)** | **Antigravity IDE + You** | Verify patch chaining, Kaggle Dataset publishing, and Kaggle T4 GPU execution end-to-end before coding full models. |

---

## 2. Part A — One-Time Manual Setup (You Do Once in Browser)

### A1. Create the GitHub Repository
1. Create a new repository on GitHub (public or private), e.g.:  
   `https://github.com/<GH_USER>/digital-banking-fewshot-fraud`
2. Default branch must be **`main`**.

### A2. Create a Fine-Grained GitHub Personal Access Token (`GH_PAT`)
*Why this is mandatory:* Commits pushed by GitHub's default `GITHUB_TOKEN` **do not trigger** downstream workflows. Using `GH_PAT` in `apply-patch.yml` allows a patch touching `data/` or `src/` to automatically trigger `generate-data.yml` or `run-kaggle.yml`.
1. Go to **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Scope it strictly to **Only select repositories → `digital-banking-fewshot-fraud`**.
3. Permissions: **Contents → Read and write** (and **Workflows → Read and write** if patches may ever touch `.github/workflows/`).
4. Copy the token (`github_pat_...`).

### A3. Generate Kaggle API Key (`KAGGLE_USERNAME` & `KAGGLE_KEY`)
1. Go to **Kaggle → Profile → Settings → API → Create New Token** (downloads `kaggle.json`).
2. Open `kaggle.json` and note `"username"` (`<KAGGLE_USER>`) and `"key"` (`<KAGGLE_KEY>`).

### A4. Accept TabPFN-3.5 Non-Commercial License & Get `HF_TOKEN`
1. Log in to **Hugging Face**, open the official Prior Labs **TabPFN-3.5** model page, and accept the non-commercial research license agreement.
2. Go to **Hugging Face → Settings → Access Tokens → Create new token (Read-only)** and copy `hf_...`.

### A5. Register Secrets (Never Commit Secrets to Git!)
1. **In GitHub Repo → Settings → Secrets and variables → Actions → New repository secret**, add:
   - `GH_PAT` = your fine-grained GitHub token (`github_pat_...`)
   - `KAGGLE_USERNAME` = `<KAGGLE_USER>`
   - `KAGGLE_KEY` = `<KAGGLE_KEY>`
2. **In Kaggle → Settings → Secrets** (or inside the kernel's **Add-ons → Secrets** panel after the first push, then attach them to the kernel), add:
   - `HF_TOKEN` = `hf_...` (required to download gated TabPFN-3.5 weights)
   - `GH_PAT` = `github_pat_...` *(only needed if your GitHub repo is **private** so Kaggle can `git clone` it)*

---

## 3. Part B — Automated Scaffolding Instructions for Antigravity IDE

**Instructions for Antigravity IDE:** Ask the user for `<GH_USER>` and `<KAGGLE_USER>` (and whether the repo is private), then create the exact directory tree and files below.

### B1. Directory Tree to Create
```text
digital-banking-fewshot-fraud/
├── .github/workflows/
│   ├── apply-patch.yml
│   ├── generate-data.yml
│   └── run-kaggle.yml
├── configs/
│   └── experiment.yaml
├── data/
│   ├── config.yaml
│   ├── dataset-metadata.json
│   ├── src/
│   │   └── .gitkeep
│   └── output/
│       └── .gitkeep
├── docs/
│   ├── plan.md
│   ├── generate_data.md
│   ├── analysis_code.md
│   └── github_kaggle_setup.md
├── kaggle/
│   ├── kernel-metadata.json
│   └── run_kaggle.py
├── patch/
│   └── applied/
│       └── .gitkeep
├── results/
│   └── .gitkeep
├── src/
│   └── .gitkeep
├── .gitignore
└── requirements.txt
```

### B2. `.gitignore`
```gitignore
__pycache__/
*.pyc
.venv/
.env
kaggle.json
data/output/*.parquet
data/output/*.csv
data/output/*.json
!data/dataset-metadata.json
results/raw_predictions/
.DS_Store
```

### B3. `requirements.txt`
```text
numpy>=1.26
pandas>=2.2
pyarrow>=15.0
pyyaml>=6.0
scikit-learn>=1.5
scipy>=1.12
xgboost>=2.1
lightgbm>=4.5
catboost>=1.2
tabpfn>=10.0
matplotlib>=3.9
seaborn>=0.13
kaggle>=1.6
```

### B4. `data/dataset-metadata.json`
*(Replace `<KAGGLE_USER>` with the user's exact Kaggle username.)*
```json
{
  "title": "Digital Banking Few-Shot Synthetic Ledger",
  "id": "<KAGGLE_USER>/digital-banking-fewshot-synthetic-ledger",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
```

### B5. `kaggle/kernel-metadata.json`
*(Replace `<KAGGLE_USER>` with the user's exact Kaggle username. Note: `dataset_sources` mounts the dataset produced by Workflow 2.)*
```json
{
  "id": "<KAGGLE_USER>/banking-fewshot-tabpfn-benchmark",
  "title": "Banking Few-Shot TabPFN Benchmark",
  "code_file": "run_kaggle.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_tpu": "false",
  "enable_internet": "true",
  "dataset_sources": [
    "<KAGGLE_USER>/digital-banking-fewshot-synthetic-ledger"
  ],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
```

### B6. Workflow 1 — `.github/workflows/apply-patch.yml`
Applies any `.patch` or `.diff` committed into `patch/` (ignoring `patch/applied/`), moves it to `patch/applied/`, and pushes using `GH_PAT` so downstream workflows trigger automatically.

```yaml
name: 1 - Apply Incoming Patch

on:
  push:
    branches: [ main ]
    paths:
      - "patch/*.patch"
      - "patch/*.diff"
      - "!patch/applied/**"

concurrency:
  group: apply-patch-${{ github.ref }}
  cancel-in-progress: false

jobs:
  apply-patch:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository with GH_PAT
        uses: actions/checkout@v4
        with:
          token: ${{ secrets.GH_PAT }}
          fetch-depth: 0

      - name: Validate, apply, and archive patches
        run: |
          set -euo pipefail
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          mkdir -p patch/applied

          shopt -s nullglob
          patches=(patch/*.patch patch/*.diff)
          if [ ${#patches[@]} -eq 0 ]; then
            echo "No pending patch files found."
            exit 0
          fi

          for f in "${patches[@]}"; do
            echo "Checking & applying $f ..."
            git apply --3way --whitespace=nowarn "$f"
            mv "$f" "patch/applied/$(basename "$f")"
          done

          git add -A
          if ! git diff --cached --quiet; then
            git commit -m "chore(patch): apply and archive ${#patches[@]} patch file(s)"
            git push origin main
          fi
```

### B7. Workflow 2 — `.github/workflows/generate-data.yml`
Runs strictly on free GitHub Ubuntu CPU whenever `data/src/**`, `data/config.yaml`, or `data/dataset-metadata.json` changes. Automatically handles **first-time Kaggle Dataset creation** (`kaggle datasets create`) and **subsequent version updates** (`kaggle datasets version`).

```yaml
name: 2 - Generate & Publish Synthetic Dataset to Kaggle

on:
  push:
    branches: [ main ]
    paths:
      - "data/src/**"
      - "data/config.yaml"
      - "data/dataset-metadata.json"
  workflow_dispatch:
    inputs:
      smoke_mode:
        description: "Run fast smoke dataset (24k rows)"
        required: false
        default: "false"

concurrency:
  group: generate-data-${{ github.ref }}
  cancel-in-progress: true

jobs:
  build-and-publish-data:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: "pip"

      - name: Install data generation dependencies
        run: pip install numpy pandas pyarrow pyyaml scikit-learn kaggle

      - name: Generate synthetic banking ledger
        run: |
          mkdir -p data/output
          if [ "${{ github.event.inputs.smoke_mode }}" = "true" ]; then
            python data/src/generate_data.py --config data/config.yaml --fast-smoke
          else
            python data/src/generate_data.py --config data/config.yaml
          fi

      - name: Run statistical, zero-leakage & non-triviality validation gate
        run: python data/src/validate_data.py --data data/output/digital_banking_ledger.parquet

      - name: Publish dataset to Kaggle Datasets (create if new, else version)
        env:
          KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}
          KAGGLE_KEY: ${{ secrets.KAGGLE_KEY }}
        run: |
          set -euo pipefail
          cp data/dataset-metadata.json data/output/dataset-metadata.json
          MSG="Auto-update synthetic banking ledger (${GITHUB_SHA::7})"
          if ! kaggle datasets version -p data/output -m "$MSG" --dir-mode zip; then
            echo "Dataset does not exist yet on Kaggle; creating initial version..."
            kaggle datasets create -p data/output --dir-mode zip
          fi
```

### B8. Workflow 3 — `.github/workflows/run-kaggle.yml`
Pushes `kaggle/` to Kaggle and automatically triggers a fresh T4 GPU run whenever analysis code or configs change.

```yaml
name: 3 - Push & Run Analysis on Kaggle GPU

on:
  push:
    branches: [ main ]
    paths:
      - "src/**"
      - "configs/**"
      - "kaggle/**"
  workflow_dispatch:

concurrency:
  group: run-kaggle-${{ github.ref }}
  cancel-in-progress: false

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

      - name: Push kernel to Kaggle (auto-starts GPU execution)
        env:
          KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}
          KAGGLE_KEY: ${{ secrets.KAGGLE_KEY }}
        run: |
          set -euo pipefail
          kaggle kernels push -p kaggle/
          echo "Kernel pushed successfully. Monitor with:"
          echo "kaggle kernels status ${{ secrets.KAGGLE_USERNAME }}/banking-fewshot-tabpfn-benchmark"
```

---

## 4. Part C — 3-Stage End-to-End Smoke Verification Checklist

Run these three quick checks right after scaffolding (before writing the full research code) to confirm all pipelines work cleanly:

1. **Test Workflow 2 (`generate-data.yml`) First (Creates the Kaggle Dataset):**
   - Trigger **Actions → 2 - Generate & Publish Synthetic Dataset to Kaggle → Run workflow** (`smoke_mode: true`) once `data/src/generate_data.py` & `validate_data.py` exist.
   - Verify green checkmark and confirm `https://www.kaggle.com/datasets/<KAGGLE_USER>/digital-banking-fewshot-synthetic-ledger` appears on Kaggle.
2. **Test Workflow 3 (`run-kaggle.yml`) & Attach Kaggle Secrets Once:**
   - Trigger **Actions → 3 - Push & Run Analysis on Kaggle GPU → Run workflow**.
   - **Important Kaggle UI quirk:** On the *very first* push of a brand-new kernel, open the kernel once on Kaggle (`Edit → Add-ons → Secrets`) and toggle ON `HF_TOKEN` (and `GH_PAT` if private) so Kaggle attaches those secrets to all future automated pushes.
   - Monitor locally:
     ```bash
     kaggle kernels status <KAGGLE_USER>/banking-fewshot-tabpfn-benchmark
     ```
   - Pull generated tables & plots back to your repo:
     ```bash
     kaggle kernels output <KAGGLE_USER>/banking-fewshot-tabpfn-benchmark -p ./results
     ```
3. **Test Workflow 1 (`apply-patch.yml`) Chaining:**
   - Commit a tiny test patch (e.g., `patch/000_test_comment.patch` adding a comment in `data/config.yaml`) and push to `main`.
   - Confirm `apply-patch.yml` moves it to `patch/applied/000_test_comment.patch`, commits with `GH_PAT`, and **automatically chains** into `generate-data.yml`.

---

## 5. Common Failure Modes & Instant Fixes

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| `apply-patch.yml` succeeds, but `generate-data.yml` does **not** trigger | Pushed using default `GITHUB_TOKEN` instead of `GH_PAT` | Ensure `actions/checkout@v4` in `apply-patch.yml` uses `token: ${{ secrets.GH_PAT }}`. |
| `kaggle kernels push` fails with `403 Forbidden` or `Dataset not found` | Workflow 3 ran before Workflow 2 created the Kaggle Dataset, or wrong `<KAGGLE_USER>` | Run Workflow 2 first and verify exact slug match between `data/dataset-metadata.json` and `kaggle/kernel-metadata.json`. |
| `HF_TOKEN` missing or `401 Unauthorized` on TabPFN-3.5 inside Kaggle | Secret not attached to kernel or TabPFN-3.5 license not accepted on Hugging Face | Accept license on Hugging Face and toggle ON `HF_TOKEN` in Kaggle kernel **Add-ons → Secrets**. |
| `git clone` fails inside `kaggle/run_kaggle.py` | GitHub repo is private and `GH_PAT` is not in Kaggle Secrets | Add `GH_PAT` to Kaggle Secrets and attach it to the kernel. |
| `git apply` fails in `apply-patch.yml` | Context line mismatch or CRLF line endings | Generate patches with `git diff > patch/001_fix.patch` using Unix LF line endings; `--3way --whitespace=nowarn` handles minor offsets. |
