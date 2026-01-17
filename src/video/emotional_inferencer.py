from typing import Dict, Tuple, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class EmotionInferencer:
    """
    Wrapper around the trained emotion recognition model.
    Handles preprocessing and inference for face crops.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

        self.class_names = [
            "angry",
            "disgust",
            "fear",
            "happy",
            "neutral",
            "sad",
            "surprise",
        ]

        # ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _preprocess(self, face_bgr: np.ndarray) -> torch.Tensor:
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Invalid face image passed to EmotionInferencer")

        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_rgb = cv2.resize(face_rgb, (224, 224))

        face_rgb = face_rgb.astype(np.float32) / 255.0
        face_rgb = (face_rgb - self.mean) / self.std

        face_tensor = (
            torch.from_numpy(face_rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )

        return face_tensor

    @torch.no_grad()
    def predict(self, face_bgr: np.ndarray) -> Tuple[str, Dict[str, float]]:
        """
        Predict emotion for a single face crop.

        Returns:
            predicted_label
            probabilities {class_name: prob}
        """
        x = self._preprocess(face_bgr)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

        prob_dict = {
            cls: float(prob) for cls, prob in zip(self.class_names, probs)
        }

        predicted_label = self.class_names[int(np.argmax(probs))]
        return predicted_label, prob_dict

