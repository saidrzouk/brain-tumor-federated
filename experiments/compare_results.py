"""Compare the final test metrics of the centralized, IID and non-IID experiments.

All three numbers are measured on the same held-out test set:

* federated runs: the global model after the last round, read from
  ``results/iid_results.csv`` and ``results/noniid_results.csv``;
* centralized: the best-validation checkpoint evaluated on the test set by
  ``python -m model.evaluate``, which writes
  ``results/centralized_test_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).parent / "results"
CENTRALIZED_METRICS = "centralized_test_metrics.json"
FEDERATED_FILES = (("Federated IID", "iid_results.csv"),
                   ("Federated Non-IID", "noniid_results.csv"))


def _centralized_row(results_dir: Path):
    path = results_dir / CENTRALIZED_METRICS
    if not path.is_file():
        print(f"Centralized test metrics not found ({path.name}). "
              "Run: python -m model.evaluate", file=sys.stderr)
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return {"experiment": "Centralized",
            "test_accuracy": float(metrics["accuracy"]),
            "test_loss": float(metrics["loss"]),
            "rounds": None}


def _federated_row(name: str, path: Path):
    frame = pd.read_csv(path)
    if frame.empty:
        return None
    last = frame[frame["round"] == frame["round"].max()].iloc[0]
    return {"experiment": name,
            "test_accuracy": float(last["global_accuracy"]),
            "test_loss": float(last["global_loss"]),
            "rounds": int(last["round"])}


def summarize(results_dir: Path) -> pd.DataFrame:
    rows = [_centralized_row(results_dir)]
    for name, filename in FEDERATED_FILES:
        path = results_dir / filename
        rows.append(_federated_row(name, path) if path.is_file() else None)
    summary = pd.DataFrame([row for row in rows if row is not None])
    if not summary.empty:
        summary["rounds"] = summary["rounds"].astype("Int64")  # keeps "-" for centralized
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare final test accuracy and loss across experiments")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = summarize(args.results_dir)
    print(summary.to_string(index=False, na_rep="-",
                            float_format=lambda v: f"{v:.4f}")
          if not summary.empty else "No results found.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output, index=False)
