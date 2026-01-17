from typing import List, Tuple

import cv2


class FaceDetector:
    """
    Simple face detector based on OpenCV Haar Cascades.

    Responsibility:
    - Detect faces in a grayscale frame
    - Return bounding boxes (x, y, w, h)
    """

    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)

        if self.detector.empty():
            raise RuntimeError("Failed to load Haar Cascade for face detection.")

    def detect(self, frame_gray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in a grayscale frame.

        Args:
            frame_gray: Grayscale image (numpy array)

        Returns:
            List of bounding boxes (x, y, w, h)
        """
        faces = self.detector.detectMultiScale(
            frame_gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(40, 40)
        )

        return faces
