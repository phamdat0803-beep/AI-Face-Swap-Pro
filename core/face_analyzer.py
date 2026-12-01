import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceEngine:
    def __init__(self, providers, models_dir: str, det_size=(640, 640)):
        self.app = FaceAnalysis(name="buffalo_l", root=models_dir, providers=providers)
        self.app.prepare(ctx_id=0, det_size=det_size)

    def detect_faces(self, image_bgr):
        faces = self.app.get(image_bgr)
        faces.sort(key=lambda f: f.bbox[0])
        return faces

    def build_multi_angle_source(self, image_paths):
        """Tổng hợp vector danh tính từ một hoặc nhiều ảnh nguồn (chính diện + góc nghiêng)."""
        embeddings = []
        base_face = None

        for path in image_paths:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            faces = self.detect_faces(img)
            if not faces:
                continue
            largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            if base_face is None:
                base_face = largest
            embeddings.append(largest.normed_embedding)

        if not embeddings:
            raise ValueError("Không phát hiện được khuôn mặt hợp lệ trong các ảnh nguồn đã chọn.")

        avg_emb = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(avg_emb)
        if norm > 0:
            avg_emb = avg_emb / norm
        base_face.embedding = avg_emb * np.linalg.norm(base_face.embedding)
        return base_face

    def scan_unique_faces_in_video(self, video_path: str, sample_frames: int = 30, threshold: float = 0.45):
        """Quét các khung hình đại diện trong video để liệt kê các nhân vật cần thay mặt."""
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return []

        step = max(1, total // sample_frames)
        unique_faces = []

        for idx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break
            for face in self.detect_faces(frame):
                emb = face.normed_embedding
                matched = any(float(np.dot(emb, uf["embedding"])) > threshold for uf in unique_faces)
                if not matched:
                    x1, y1, x2, y2 = [max(0, int(v)) for v in face.bbox]
                    crop = frame[y1:y2, x1:x2].copy()
                    if crop.size > 0:
                        unique_faces.append({
                            "embedding": emb,
                            "thumbnail": cv2.resize(crop, (96, 96)),
                            "face": face,
                        })
        cap.release()
        return unique_faces
