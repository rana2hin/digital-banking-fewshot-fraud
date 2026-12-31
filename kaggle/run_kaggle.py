"""Kaggle GPU runner entrypoint triggered via GitHub Actions."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from kaggle_secrets import UserSecretsClient

REPO_SLUG = "rana2hin/digital-banking-fewshot-fraud"
WORK_REPO = Path("/tmp/repo")
DATA_PATH = Path(
    "/kaggle/input/digital-banking-fewshot-synthetic-ledger/digital_banking_ledger.parquet"
)
OUT_DIR = Path("/kaggle/working/outputs")


def _clone_latest_repo(gh_pat: str | None) -> None:
    """Clone the latest commit on main without exposing GH_PAT in logs."""
    if WORK_REPO.exists():
        shutil.rmtree(WORK_REPO)

    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    askpass_path = Path("/tmp/git_askpass.sh")
    if gh_pat:
        repo_url = f"https://x-access-token@github.com/{REPO_SLUG}.git"
        askpass_path.write_text("#!/bin/sh\necho \"$GH_PAT_VALUE\"\n", encoding="utf-8")
        askpass_path.chmod(0o700)
        env["GIT_ASKPASS"] = str(askpass_path)
        env["GH_PAT_VALUE"] = gh_pat
    else:
        repo_url = f"https://github.com/{REPO_SLUG}.git"

    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(WORK_REPO)],
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Failed to clone {REPO_SLUG} (exit code {exc.returncode})."
        ) from None
    finally:
        if askpass_path.exists():
            askpass_path.unlink()


def main() -> None:
    secrets = UserSecretsClient()
    for secret_name in ("TABPFN_TOKEN", "HF_TOKEN"):
        try:
            val = secrets.get_secret(secret_name)
            if val:
                os.environ[secret_name] = val
        except Exception:
            pass
    if not os.environ.get("TABPFN_TOKEN"):
        raise RuntimeError("TABPFN_TOKEN is not loaded. Enable it in Kaggle Add-ons -> Secrets.")
    try:
        gh_pat = secrets.get_secret("GH_PAT")
    except Exception:
        gh_pat = None

    _clone_latest_repo(gh_pat)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "tabpfn>=10.0",
            "catboost>=1.2",
            "pyyaml>=6.0",
        ],
        check=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(WORK_REPO)}

    subprocess.run(
        [
            sys.executable,
            str(WORK_REPO / "src/run_benchmark.py"),
            "--config",
            str(WORK_REPO / "configs/experiment.yaml"),
            "--data-path",
            str(DATA_PATH),
            "--output-dir",
            str(OUT_DIR),
        ],
        check=True,
        env=env,
    )

    subprocess.run(
        [
            sys.executable,
            str(WORK_REPO / "src/analyze_results.py"),
            "--input-dir",
            str(OUT_DIR),
            "--output-dir",
            str(OUT_DIR),
        ],
        check=True,
        env=env,
    )

    print(f"Done. All tables, figures, and metrics saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
