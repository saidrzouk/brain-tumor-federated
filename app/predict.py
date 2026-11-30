"""Model loading and prediction logic for brain MRI classification.

Weights are loaded lazily, so importing this module never fails when a
checkpoint is missing; the problem is reported when a prediction is requested.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import torch
from torchvision import models

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data.split_data import CLASSES, get_transforms  # noqa: E402
from model.vgg16_model import get_model  # noqa: E402


WEIGHTS_DIR = PROJECT_DIR / "model" / "saved_models"

# Display name -> checkpoint file
MODELS = {
    "Centralized VGG16": WEIGHTS_DIR / "vgg16_centralized.pth",
    "Federated VGG16 (IID)": WEIGHTS_DIR / "vgg16_iid.pth",
    "Federated VGG16 (Non-IID)": WEIGHTS_DIR / "vgg16_noniid.pth",
}


def default_model() -> str:
    """Return the first model whose weights exist, or the first listed."""
    return next((name for name, p in MODELS.items() if p.is_file()), next(iter(MODELS)))


@lru_cache(maxsize=3)
def load_model(checkpoint: str) -> tuple[torch.nn.Module, str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(checkpoint, map_location=device)

    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model_state_dict", state))

    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}

    if "classifier.6.weight" in state:
        output_classes = state["classifier.6.weight"].shape[0]
        if output_classes != len(CLASSES):
            raise ValueError(
                f"Checkpoint has {output_classes} classes, "
                f"but the app expects {len(CLASSES)}."
            )
        model = models.vgg16(weights=None)
        model.classifier[6] = torch.nn.Linear(4096, len(CLASSES))
    else:
        model = get_model(pretrained=False)

    model = model.to(device)
    model.load_state_dict(state)
    model.eval()
    return model, device


def predict(image, model_choice: str):
    """Classify a PIL image. Returns (class scores dict, markdown message)."""
    if image is None:
        return {}, "Upload an MRI image to begin."

    path = MODELS.get(model_choice)
    if path is None or not path.is_file():
        return {}, f"The weights for **{model_choice}** were not found."

    try:
        model, device = load_model(str(path.resolve()))
        tensor = get_transforms(train=False)(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()
    except (OSError, RuntimeError, ValueError) as exc:
        return {}, f"Could not run the model: {exc}"

    scores = {name: float(probabilities[i]) for i, name in enumerate(CLASSES)}
    label = max(scores, key=scores.get)
    return scores, f"### {label}\nConfidence: **{scores[label]:.1%}** · {model_choice}"
    