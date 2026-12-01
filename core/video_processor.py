import os
import time
import cv2
import subprocess
import numpy as np
from threading import Event
from core.paths import get_ffmpeg_path
from core.temporal_engine import TemporalStabilizer
from core.quality_checker import QualityChecker

RESOLUTION_MAP = {
    "Giữ nguyên gốc": None,
    "720p": 720,
    "1080p": 1080,
    "2K (1440p)": 1440,
    "4K (2160p)": 2160,
}


class VideoSwapPipeline:
    def __init__(self, face_engine, swapper, qa_cfg: dict):
        self.face_engine = face_engine
        self.swapper = swapper
        self.qa_cfg = qa_cfg
        self.pause_event = Event()
        self.cancel_event = Event()
        self.pause_event.set()

    def pause(self):
        self.pause_event.clear()

    def resume(self):
        self.pause_event.set()

    def cancel(self):
        self.cancel_event.set()
        self.pause_event.set()

    def process_video(
        self,
        video_path: str,
        output_path: str,
        source_face,
        target_embedding,
        settings: dict,
        progress_cb=None,
        preview_cb=None,
        qa_cb=None,
    ):
        self.cancel_event.clear()
        self.pause_event.set()

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        target_h = RESOLUTION_MAP.get(settings.get("resolution", "Giữ nguyên gốc"))
        if target_h and target_h != orig_h:
            scale = target_h / orig_h
            out_w = int(round(orig_w * scale / 2) * 2)
            out_h = int(round(target_h / 2) * 2)
        else:
            out_w, out_h = orig_w, orig_h

        temp_video = output_path + ".temp_noaudio.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(temp_video, fourcc, fps, (out_w, out_h))

        stabilizer = TemporalStabilizer(momentum=settings.get("temporal_smoothing", 0.65))
        qa_checker = QualityChecker(self.face_engine, source_face.normed_embedding, self.qa_cfg)
        qa_reports = []

        start_time = time.time()
        sim_thresh = settings.get("similarity_threshold", 0.45)

        for idx in range(total_frames):
            if self.cancel_event.is_set():
                break
            self.pause_event.wait()

            ret, frame = cap.read()
            if not ret:
                break

            out_frame = frame
            faces = self.face_engine.detect_faces(frame)

            best_face = None
            best_sim = -1.0
            for f in faces:
                sim = float(np.dot(f.normed_embedding, target_embedding))
                if sim > sim_thresh and sim > best_sim:
                    best_sim = sim
                    best_face = f

            if best_face is not None:
                best_face = stabilizer.smooth(best_face)
                out_frame = self.swapper.swap_single_face(frame, best_face, source_face, settings)

                qa_interval = 5 if settings.get("preset") == "ultra" else 15
                if idx % qa_interval == 0:
                    rep = qa_checker.evaluate_frame(idx, frame, out_frame, best_face.bbox)
                    if not rep["ok"]:
                        qa_reports.append(rep)
                        if qa_cb:
                            qa_cb(rep)
            else:
                stabilizer.reset()

            if (out_w, out_h) != (orig_w, orig_h):
                out_frame = cv2.resize(out_frame, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

            writer.write(out_frame)

            if idx % 3 == 0 or idx == total_frames - 1:
                elapsed = max(0.001, time.time() - start_time)
                cur_fps = (idx + 1) / elapsed
                eta = (total_frames - idx - 1) / max(0.01, cur_fps)
                if progress_cb:
                    progress_cb(idx + 1, total_frames, cur_fps, eta)
                if preview_cb:
                    preview_cb(frame, out_frame)

        cap.release()
        writer.release()

        if self.cancel_event.is_set():
            if os.path.exists(temp_video):
                os.remove(temp_video)
            return False, qa_reports

        self._mux_with_ffmpeg(temp_video, video_path, output_path, settings)
        if os.path.exists(temp_video):
            os.remove(temp_video)
        return True, qa_reports

    def _mux_with_ffmpeg(self, temp_video: str, orig_video: str, output_path: str, settings: dict):
        ffmpeg_exe = get_ffmpeg_path()
        codec = "libx265" if settings.get("codec") == "H.265 (HEVC)" else "libx264"
        bitrate = f"{settings.get('bitrate_mbps', 16)}M"
        cmd = [
            ffmpeg_exe, "-y",
            "-i", temp_video,
            "-i", orig_video,
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:v", codec,
            "-b:v", bitrate,
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-shortest",
            output_path,
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0 and os.path.exists(temp_video):
            if os.path.exists(output_path):
                os.remove(output_path)
            os.rename(temp_video, output_path)
