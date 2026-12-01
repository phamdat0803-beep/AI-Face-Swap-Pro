import os
import cv2
import numpy as np
import insightface
import onnxruntime as ort
from core.color_blending import match_skin_color_lab, preserve_high_freq_texture, seamless_blend_face


class ProFaceSwapper:
    def __init__(self, providers, models_dir: str):
        swapper_path = os.path.join(models_dir, "inswapper_128.onnx")
        if not os.path.exists(swapper_path):
            raise FileNotFoundError(f"Thiếu mô hình bắt buộc: {swapper_path}")
        self.swapper = insightface.model_zoo.get_model(swapper_path, providers=providers)

        enhancer_path = os.path.join(models_dir, "gfpgan_1.4.onnx")
        self.enhancer = ort.InferenceSession(enhancer_path, providers=providers) if os.path.exists(enhancer_path) else None

        occluder_path = os.path.join(models_dir, "occluder.onnx")
        self.occluder = ort.InferenceSession(occluder_path, providers=providers) if os.path.exists(occluder_path) else None

    def _get_occlusion_mask(self, crop_bgr):
        h, w = crop_bgr.shape[:2]
        if self.occluder is not None:
            try:
                inp = cv2.resize(crop_bgr, (256, 256)).astype(np.float32) / 255.0
                inp = np.expand_dims(inp, axis=0)
                pred = self.occluder.run(None, {self.occluder.get_inputs()[0].name: inp})[0][0]
                mask = (np.clip(pred.squeeze(), 0, 1) * 255).astype(np.uint8)
                return cv2.resize(mask, (w, h))
            except Exception:
                pass

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (w // 2, int(h * 0.52)), (int(w * 0.38), int(h * 0.44)), 0, 0, 360, 255, -1)
        return mask

    def _enhance_face_subtle(self, crop_bgr, blend: float = 0.30):
        if self.enhancer is None or blend <= 0.01:
            return crop_bgr
        try:
            h, w = crop_bgr.shape[:2]
            inp = cv2.resize(crop_bgr, (512, 512))
            inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = (inp - 0.5) / 0.5
            inp = np.transpose(inp, (2, 0, 1))[None, ...]

            out = self.enhancer.run(None, {self.enhancer.get_inputs()[0].name: inp})[0][0]
            out = np.clip((np.transpose(out, (1, 2, 0)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            out_bgr = cv2.resize(cv2.cvtColor(out, cv2.COLOR_RGB2BGR), (w, h))
            return cv2.addWeighted(out_bgr, blend, crop_bgr, 1.0 - blend, 0)
        except Exception:
            return crop_bgr

    def swap_single_face(self, frame_bgr, target_face, source_face, settings: dict):
        raw_swapped = self.swapper.get(frame_bgr.copy(), target_face, source_face, paste_back=True)

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in target_face.bbox]
        pad_x, pad_y = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)
        rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

        roi_orig = frame_bgr[ry1:ry2, rx1:rx2]
        roi_swap = raw_swapped[ry1:ry2, rx1:rx2]
        if roi_orig.size == 0 or roi_swap.size == 0:
            return frame_bgr

        if settings.get("preset") in ("high", "ultra"):
            roi_swap = self._enhance_face_subtle(roi_swap, blend=settings.get("enhancer_blend", 0.30))

        mask = self._get_occlusion_mask(roi_orig)
        roi_swap = match_skin_color_lab(
            roi_swap, roi_orig, mask, strength=settings.get("color_match_strength", 0.85)
        )

        if settings.get("preset") == "ultra":
            roi_swap = preserve_high_freq_texture(roi_swap, roi_orig, alpha=0.15)

        blended_roi = seamless_blend_face(
            roi_swap, roi_orig, mask, use_poisson=settings.get("use_seamless_clone", True)
        )

        result = frame_bgr.copy()
        result[ry1:ry2, rx1:rx2] = blended_roi
        return result
