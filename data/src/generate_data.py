"""Main entry point: generate reproducible multi-channel synthetic banking ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# Allow direct script execution via `python data/src/generate_data.py`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from attacks import generate_attacks
from features import compute_causal_features
from legitimate import generate_legitimate_transactions
from personas import generate_accounts


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_generation(config_path: Path, fast_smoke: bool = False) -> tuple[Path, Path]:
    t_start = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    master_seed = int(cfg["master_seed"])
    ss = np.random.SeedSequence(master_seed)
    children = ss.spawn(6)
    rng_accounts = np.random.default_rng(children[0])
    rng_legit = np.random.default_rng(children[1])
    rng_edge = np.random.default_rng(children[2])
    rng_known = np.random.default_rng(children[3])
    rng_waves = np.random.default_rng(children[4])
    rng_noise = np.random.default_rng(children[5])

    print(f"[1/4] Generating account population (fast_smoke={fast_smoke}) ...")
    accounts = generate_accounts(cfg, rng_accounts, fast_smoke=fast_smoke)

    print("[2/4] Generating legitimate traffic & benign edge cases ...")
    df_legit = generate_legitimate_transactions(accounts, cfg, rng_legit, rng_edge)

    print("[3/4] Injecting 3 known attack classes & 3 unseen emerging waves ...")
    df_attacks = generate_attacks(accounts, cfg, rng_known, rng_waves, fast_smoke=fast_smoke)

    print("[4/4] Computing strictly causal rolling features ...")
    df_raw = pd.concat([df_legit, df_attacks], ignore_index=True)
    df_final = compute_causal_features(df_raw, accounts, rng_noise)

    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / cfg["output"]["parquet_filename"]
    manifest_path = out_dir / cfg["output"]["manifest_filename"]

    df_final.to_parquet(parquet_path, index=False, compression="snappy")
    sha256 = _sha256_file(parquet_path)

    class_counts = {
        str(k): int(v) for k, v in df_final["label_name"].value_counts().sort_index().items()
    }
    manifest = {
        "master_seed": master_seed,
        "fast_smoke": fast_smoke,
        "n_accounts": int(len(accounts.account_ids)),
        "n_rows": int(len(df_final)),
        "overall_attack_rate": round(float(df_final["is_attack"].mean()), 5),
        "benign_edge_case_rate": round(
            float(df_final.loc[df_final["is_attack"] == 0, "is_benign_edge_case"].mean()), 5
        ),
        "class_counts": class_counts,
        "parquet_file": parquet_path.name,
        "parquet_sha256": sha256,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Saved {len(df_final):,} rows ({manifest['overall_attack_rate']*100:.2f}% attack) "
        f"to {parquet_path} in {manifest['elapsed_sec']}s | SHA-256: {sha256[:16]}..."
    )
    return parquet_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic digital banking ledger.")
    parser.add_argument("--config", type=Path, default=Path("data/config.yaml"))
    parser.add_argument("--fast-smoke", action="store_true")
    args = parser.parse_args()
    run_generation(args.config, fast_smoke=args.fast_smoke)


if __name__ == "__main__":
    main()
