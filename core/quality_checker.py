import cv2
import numpy as np


class QualityChecker:
    """Đánh giá chất lượng tự động: Độ nét, Lệch màu da (Delta-E) và Độ giống danh tính."""

    def __init__(self, face_engine, source_embedding, cfg: dict):
        self.face_engine = face_engine
        self.source_emb = source_embedding
        self.cfg = cfg

    def evaluate_frame(self, frame_idx: int, original_bgr, swapped_bgr, bbox):
        x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
        roi_orig = original_bgr[y1:y2, x1:x2]
        roi_swap = swapped_bgr[y1:y2, x1:x2]
        if roi_swap.size == 0 or roi_orig.size == 0:
            return {"frame": frame_idx, "ok": True, "warnings": []}

        warnings = []
        gray = cv2.cvtColor(roi_swap, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < self.cfg.get("min_sharpness_var", 45.0):
            warnings.append(f"Mờ/mất nét (Sharpness={sharpness:.1f})")

        lab_o = cv2.cvtColor(roi_orig, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_s = cv2.cvtColor(roi_swap, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta_e = float(np.mean(np.linalg.norm(lab_o - lab_s, axis=2)))
        if delta_e > self.cfg.get("max_color_delta_e", 18.0):
            warnings.append(f"Lệch màu/ánh sáng (DeltaE={delta_e:.1f})")

        identity_score = 1.0
        detected = self.face_engine.detect_faces(roi_swap)
        if detected:
            identity_score = float(np.dot(detected[0].normed_embedding, self.source_emb))
            if identity_score < self.cfg.get("min_identity_score", 0.55):
                warnings.append(f"Độ giống thấp ({identity_score * 100:.1f}%)")

        return {
            "frame": frame_idx,
            "sharpness": sharpness,
            "delta_e": delta_e,
            "identity": identity_score,
            "ok": len(warnings) == 0,
            "warnings": warnings,
        }
