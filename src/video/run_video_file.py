from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.model import create_model
from src.utils.device import get_device
from src.video.face_detector import FaceDetector
from src.video.emotional_inferencer import EmotionInferencer
from src.video.temporal_smoothing import TemporalSmoother


CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]


def run_video(
    input_video: str,
    output_video: str,
    model_checkpoint: str,
):

    # Device & model
    device = get_device()
    model, _ = create_model(num_classes=7, freeze_backbone=False)
    model.load_state_dict(torch.load(model_checkpoint, map_location=device))
    model.eval()

    # Components
    face_detector = FaceDetector()
    inferencer = EmotionInferencer(model=model, device=device)

    # EMA temporal smoothing
    smoother = TemporalSmoother(
        num_classes=len(CLASS_NAMES),
        alpha=0.4,
    )

    # Video IO
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    Path(output_video).parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    print(f"[INFO] Processing video: {input_video}")

    # Main loop with progress bar
    with tqdm(
        total=total_frames,
        desc="Processing frames",
        unit="frame",
    ) as pbar:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = face_detector.detect(frame)

            for (x, y, w, h) in faces:
                face_crop = frame[y : y + h, x : x + w]

                _, prob_dict = inferencer.predict(face_crop)

                probs = np.array(
                    [prob_dict[c] for c in CLASS_NAMES],
                    dtype=np.float32,
                )

                smooth_probs = smoother.update(probs)

                final_idx = int(np.argmax(smooth_probs))
                final_label = CLASS_NAMES[final_idx]
                confidence = smooth_probs[final_idx]

                # Bounding box
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2,
                )

                # Label (side of box)
                text = f"{final_label} ({confidence:.2f})"
                label_x = x + w + 10
                label_y = y + 25

                cv2.putText(
                    frame,
                    text,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            writer.write(frame)
            pbar.update(1)

    cap.release()
    writer.release()

    print(f"[INFO] Output saved to: {output_video}")
    print("[INFO] Video processing complete.")


if __name__ == "__main__":
    run_video(
        input_video="data/videos/sample_video.mp4",
        output_video="outputs/video_emotions_multidataset.mp4",
        model_checkpoint="checkpoints/best_model_multidataset.pt",
    )
