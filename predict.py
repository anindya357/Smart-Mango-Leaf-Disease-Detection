"""Model loading and inference for the mango leaf classifier."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "model" / "BEiT_Base_16_classifier_head.pt"


class MangoDiseasePredictor:
    """Load the trained classifier once and provide reusable inference."""

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        configured_path = checkpoint_path or os.getenv("MODEL_PATH") or DEFAULT_CHECKPOINT
        self.checkpoint_path = Path(configured_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")

        self.base_model: str = checkpoint["base_model"]
        self.class_names: list[str] = checkpoint["class_names"]
        self.label_to_id: dict[str, int] = checkpoint["label_to_id"]
        id_to_label = {index: label for index, label in enumerate(self.class_names)}

        self.processor = AutoImageProcessor.from_pretrained(self.base_model)
        self.model = AutoModelForImageClassification.from_pretrained(
            self.base_model,
            num_labels=len(self.class_names),
            id2label=id_to_label,
            label2id=self.label_to_id,
            ignore_mismatched_sizes=True,
        )
        self.model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Image.Image) -> dict[str, Any]:
        image = image.convert("RGB")
        inputs = {
            key: value.to(self.device)
            for key, value in self.processor(images=image, return_tensors="pt").items()
        }

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(**inputs).logits, dim=-1)[0]

        top_probs, top_indices = torch.topk(
            probabilities, k=min(3, len(self.class_names))
        )
        top_predictions = [
            {
                "class": self.class_names[index.item()],
                "confidence": round(probability.item(), 6),
            }
            for probability, index in zip(top_probs.cpu(), top_indices.cpu())
        ]
        return {
            "class": top_predictions[0]["class"],
            "confidence": top_predictions[0]["confidence"],
            "top_predictions": top_predictions,
        }


@lru_cache(maxsize=1)
def get_predictor() -> MangoDiseasePredictor:
    """Return the process-wide predictor instance."""
    return MangoDiseasePredictor()


def predict_image(image: str | Path | Image.Image) -> dict[str, Any]:
    """Backward-compatible helper for scripts and notebooks."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened_image:
            return get_predictor().predict(opened_image)
    return get_predictor().predict(image)


if __name__ == "__main__":
    result = predict_image(PROJECT_ROOT / "test_leaf.jpg")
    print(f"Disease: {result['class']}")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
    for prediction in result["top_predictions"]:
        print(f"{prediction['class']}: {prediction['confidence'] * 100:.2f}%")
