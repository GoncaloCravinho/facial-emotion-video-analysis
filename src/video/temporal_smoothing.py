import numpy as np


class TemporalSmoother:
    """
    Exponential Moving Average (EMA) smoothing
    over emotion probability vectors.
    """

    def __init__(self, num_classes: int, alpha: float = 0.4):
        """
        Args:
            num_classes: number of emotion classes
            alpha: smoothing factor (0 < alpha <= 1)
                   higher = more reactive
        """
        self.num_classes = num_classes
        self.alpha = alpha
        self.state = None

    def update(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype=np.float32)

        if probs.shape[0] != self.num_classes:
            raise ValueError(
                f"Expected probs of shape ({self.num_classes},), got {probs.shape}"
            )

        if self.state is None:
            self.state = probs
        else:
            self.state = self.alpha * probs + (1.0 - self.alpha) * self.state

        return self.state

