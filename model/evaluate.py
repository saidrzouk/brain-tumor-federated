"""Evaluate the centralized VGG16 model on the shared test set.

Reports accuracy, loss, macro and per-class precision / recall / F1, and the
confusion matrix for the four tumor classes.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

# Make the project root importable so this works both as a script and with -m.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.split_data import CLASSES, get_dataloaders  # noqa: E402
from model.vgg16_model import get_model  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "model" / "saved_models" / "vgg16_centralized.pth"
DEFAULT_OUTPUT = ROOT / "experiments" / "results" / "centralized_test_metrics.json"


def load_model(weights, device):
    """Build the model and load a centralized checkpoint (a plain state dict)."""
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(
            f"Weights not found: {weights}\n"
            "Train the centralized model first: python experiments/run_centralized.py"
        )
    model = get_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model


def evaluate_model(model, loader, device="cpu"):
    """Return accuracy, loss, macro and per-class precision / recall / F1,
    and the confusion matrix, computed over the whole loader."""
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum, preds, labels = 0.0, [], []

    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item()
            preds += out.argmax(1).cpu().tolist()
            labels += y.cpu().tolist()

    if not labels:
        raise ValueError("The test set is empty.")

    ids = list(range(len(CLASSES)))
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, labels=ids, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "loss": loss_sum / len(labels),
        "precision": float(np.mean(p)),
        "recall": float(np.mean(r)),
        "f1": float(np.mean(f1)),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i])}
            for i, c in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(labels, preds, labels=ids),
    }


def print_metrics(m):
    print(f"Accuracy : {m['accuracy']:.4f} | Loss : {m['loss']:.4f}")
    print(f"Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} "
          f"| F1: {m['f1']:.4f}  (macro)")

    print("\nPer class:")
    for c, v in m["per_class"].items():
        print(f"  {c:<12} P={v['precision']:.2f}  R={v['recall']:.2f}  F1={v['f1']:.2f}")

    print("\nConfusion matrix (rows = true class, columns = predicted class):")
    width = max(len(c) for c in CLASSES) + 2
    print(" " * width + "".join(f"{c:>{width}}" for c in CLASSES))
    for c, row in zip(CLASSES, m["confusion_matrix"]):
        print(f"{c:<{width}}" + "".join(f"{int(v):>{width}}" for v in row))


def save_metrics(m, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**m, "confusion_matrix": m["confusion_matrix"].tolist()}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to {path}")


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate the centralized VGG16 model on the test set."
    )
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                    help="checkpoint to evaluate (default: %(default)s)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                    help="JSON file the test metrics are saved to; compare_results.py "
                         "and the comparison plot read it (default: %(default)s)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = load_model(args.weights, device)
    except FileNotFoundError as exc:
        sys.exit(str(exc))

    _, _, test_loader = get_dataloaders(batch_size=args.batch_size)
    metrics = evaluate_model(model, test_loader, device)
    print_metrics(metrics)

    if args.output:
        save_metrics(metrics, args.output)


if __name__ == "__main__":
    main()