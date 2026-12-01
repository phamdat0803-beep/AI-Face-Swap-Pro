import numpy as np


class TemporalStabilizer:
    """Làm mượt tọa độ landmark giữa các khung hình liên tiếp để loại bỏ rung mặt."""

    def __init__(self, momentum: float = 0.65):
        self.momentum = momentum
        self.prev_kps = None
        self.prev_bbox = None

    def reset(self):
        self.prev_kps = None
        self.prev_bbox = None

    def smooth(self, face):
        if self.prev_kps is None:
            self.prev_kps = face.kps.copy()
            self.prev_bbox = face.bbox.copy()
            return face

        shift = np.linalg.norm(face.kps - self.prev_kps)
        face_width = max(1.0, face.bbox[2] - face.bbox[0])
        if shift / face_width > 0.35:
            self.prev_kps = face.kps.copy()
            self.prev_bbox = face.bbox.copy()
            return face

        alpha = 1.0 - self.momentum
        face.kps = alpha * face.kps + self.momentum * self.prev_kps
        face.bbox = alpha * face.bbox + self.momentum * self.prev_bbox
        self.prev_kps = face.kps.copy()
        self.prev_bbox = face.bbox.copy()
        return face
