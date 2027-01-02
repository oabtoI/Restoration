"""Squeeze a practice picture through JPEG, as museum photos are."""

import cv2
import numpy as np


def as_jpeg(picture: np.ndarray, quality: int) -> np.ndarray:
    """`picture` is red, green, blue from 0 to 255. OpenCV expects blue first."""
    packed = cv2.imencode(".jpg", picture[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(packed, cv2.IMREAD_COLOR)[..., ::-1].copy()
