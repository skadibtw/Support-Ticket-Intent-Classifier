"""
Inference module for ticket routing.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np


class TicketRouter:
    """
    Ticket classifier with confidence-based human-in-the-loop routing.
    """

    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = Path(artifacts_dir)

        model_path = self.artifacts_dir / "model.joblib"
        self.model = joblib.load(model_path)

        labels_path = self.artifacts_dir / "labels.json"
        with open(labels_path, "r", encoding="utf-8") as f:
            labels_data = json.load(f)
            self.id2label = {
                int(k): v for k, v in labels_data["id2label"].items()}
            self.label2id = labels_data["label2id"]
            self.num_classes = labels_data["num_classes"]

        threshold_path = self.artifacts_dir / "threshold.json"
        with open(threshold_path, "r", encoding="utf-8") as f:
            threshold_data = json.load(f)
            self.threshold = threshold_data["threshold"]

    def predict(self, text: str, top_k: int = 3) -> Dict:
        """
        Returns:
            Dictionary with prediction results:
                - category: predicted category name
                - confidence: confidence score (max probability)
                - needs_human_review: whether this ticket needs manual review
                - top_k: list of (category, probability) tuples
                - threshold: threshold used for decision
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        top_k = max(1, min(top_k, self.num_classes))

        y_proba = self.model.predict_proba([text])[0]
        y_pred = self.model.predict([text])[0]

        confidence = float(np.max(y_proba))

        needs_human_review = confidence < self.threshold

        top_indices = np.argsort(y_proba)[::-1][:top_k]
        top_predictions = [
            (self.id2label[idx], float(y_proba[idx]))
            for idx in top_indices
        ]

        return {
            "category": self.id2label[y_pred],
            "confidence": confidence,
            "needs_human_review": needs_human_review,
            "top_k": top_predictions,
            "threshold": self.threshold
        }

    def predict_batch(self, texts: List[str], top_k: int = 3) -> List[Dict]:

        return [self.predict(text, top_k) for text in texts]


if __name__ == "__main__":
    # Example usage
    router = TicketRouter()

    examples = [
        "I can't activate my new card",
        "My card payment was declined",
        "How do I transfer money?"
    ]

    print("Ticket routing examples:\n")
    for text in examples:
        result = router.predict(text)
        print(f"Text: {text}")
        print(f"Category: {result['category']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Needs review: {result['needs_human_review']}")
        print(f"Top 3: {result['top_k'][:3]}")
        print()
