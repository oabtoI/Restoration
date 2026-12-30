"""Choose how to fill each loss: LaMa, or the painting model.

LaMa carries on nearby colours, which suits specks and plain areas such as sky or cloth. It smears
a face. The painting model can paint a nose or a mouth, but it invents things on plain areas. So
the model only gets the losses that cover a good share of a clearly visible face.
"""

from collections.abc import Callable

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

FINDER = {
    "repo_id": "opencv/face_detection_yunet",
    "filename": "face_detection_yunet_2023mar.onnx",
    "revision": "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
}
SIDE = 640  # the longest side of the picture the face finder looks at
SURE = 0.8  # how sure the finder must be. Flowers have scored 0.7
SHARE = 0.1  # how much of the face must be lost
ROOM = 1.6  # the side of the square shown around a face, compared with the face's longest side
Face = tuple[tuple[float, float, float, float], float]  # left, top, width, height, and how sure


def find_faces(photo: np.ndarray) -> list[Face]:
    """Faces in a photo that is already filled, because the finder is lost with bare canvas."""
    scale = SIDE / max(photo.shape[:2])
    way = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=way)
    finder = cv2.FaceDetectorYN.create(hf_hub_download(**FINDER), "", small.shape[1::-1], SURE)
    found = finder.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))[1]
    if found is None:
        return []
    return [(tuple(float(n) / scale for n in face[:4]), float(face[14])) for face in found]


def for_the_painter(
    filled: np.ndarray,
    lost: np.ndarray,
    faces: Callable[[np.ndarray], list[Face]] = find_faces,
) -> np.ndarray:
    """Which of the `lost` pixels the painting model should paint. LaMa keeps the rest."""
    chosen = np.zeros_like(lost)
    if not lost.any():
        return chosen
    _, pieces = cv2.connectedComponents(_joined(lost).astype(np.uint8))
    for (left, top, width, height), sure in faces(filled):
        face = np.zeros(lost.shape, np.uint8)
        middle = round(left + width / 2), round(top + 0.55 * height)
        size = max(1, round(0.5 * width)), max(1, round(0.55 * height))
        cv2.ellipse(face, middle, size, 0, 0, 360, 1, -1)
        inside = face > 0
        if sure < SURE or not inside.any() or lost[inside].mean() < SHARE:
            continue
        # The whole loss, not only what lies inside the face, or a seam would run along the cheek.
        touched = np.unique(pieces[inside & lost])
        chosen |= lost & np.isin(pieces, touched[touched > 0])
    return chosen


def whole_face(
    filled: np.ndarray,
    lost: np.ndarray,
    faces: Callable[[np.ndarray], list[Face]] = find_faces,
) -> tuple[slice, slice] | None:
    """The part of the photo that holds the loss and every face it touches, or None without one.

    Shown only the loss and its edges, the model often can't see the other eye, and paints one that
    doesn't match. Seeing the whole face brought the features 40% closer to where they were.
    """
    rows, columns = np.nonzero(lost)
    height, width = lost.shape
    margin = 0.03 * max(height, width)
    edges = [rows.min() - margin, rows.max() + margin]
    edges += [columns.min() - margin, columns.max() + margin]
    found = False
    for (left, top, wide, tall), sure in faces(filled):
        box = lost[max(0, int(top)) : int(top + tall) + 1, max(0, int(left)) : int(left + wide) + 1]
        if sure < SURE or not box.any():
            continue
        found, half = True, ROOM * max(wide, tall) / 2
        y, x = top + tall / 2, left + wide / 2
        edges[0], edges[1] = min(edges[0], y - half), max(edges[1], y + half)
        edges[2], edges[3] = min(edges[2], x - half), max(edges[3], x + half)
    if not found:
        return None
    top, bottom, left, right = edges
    return (
        slice(max(0, int(top)), min(height, int(bottom) + 1)),
        slice(max(0, int(left)), min(width, int(right) + 1)),
    )


def _joined(lost: np.ndarray) -> np.ndarray:
    """Treat bare threads that lie close together as one loss."""
    reach = 2 * max(1, round(0.004 * max(lost.shape))) + 1
    return cv2.dilate(lost.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
