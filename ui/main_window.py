import os
import cv2
import yaml
import numpy as np
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QComboBox, QSlider, QProgressBar, QListWidget, QListWidgetItem,
    QGroupBox, QTextEdit, QMessageBox, QSpinBox, QCheckBox
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap, QIcon

from core.paths import get_models_dir, get_config_path, get_resource_path
from core.hardware import get_system_diagnostics, build_ort_providers
from core.model_manager import get_missing_models
from core.face_analyzer import FaceEngine
from core.face_swapper import ProFaceSwapper
from core.video_processor import VideoSwapPipeline
from ui.model_dialog import ModelDownloadDialog

DARK_STYLESHEET = """
QMainWindow, QWidget { background-color: #121418; color: #E4E7EB; font-family: 'Segoe UI'; font-size: 13px; }
QGroupBox { border: 1px solid #2A2F3A; border-radius: 8px; margin-top: 10px; padding: 10px; font-weight: bold; color: #7CC4FA; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
QPushButton { background-color: #2563EB; color: white; border: none; border-radius: 6px; padding: 8px 14px; font-weight: bold; }
QPushButton:hover { background-color: #3B82F6; }
QPushButton:disabled { background-color: #374151; color: #9CA3AF; }
QPushButton#dangerBtn { background-color: #DC2626; }
QPushButton#warnBtn { background-color: #D97706; }
QComboBox, QSpinBox, QListWidget, QTextEdit { background-color: #1C2026; border: 1px solid #323946; border-radius: 5px; padding: 4px; color: #E4E7EB; }
QProgressBar { border: 1px solid #323946; border-radius: 6px; text-align: center; background: #1C2026; height: 22px; }
QProgressBar::chunk { background-color: #10B981; border-radius: 5px; }
"""


def cv_to_pixmap(bgr_img, max_w: int = 640, max_h: int = 380) -> QPixmap:
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class SwapWorker(QThread):
    progress_sig = Signal(int, int, float, float)
    preview_sig = Signal(np.ndarray, np.ndarray)
    qa_sig = Signal(dict)
    finished_sig = Signal(bool, list)
    error_sig = Signal(str)

    def __init__(self, pipeline, video_path, out_path, src_face, tgt_emb, settings):
        super().__init__()
        self.pipeline = pipeline
        self.args = (video_path, out_path, src_face, tgt_emb, settings)

    def run(self):
        try:
            ok, reports = self.pipeline.process_video(
                *self.args,
                progress_cb=lambda c, t, f, e: self.progress_sig.emit(c, t, f, e),
                preview_cb=lambda b, a: self.preview_sig.emit(b, a),
                qa_cb=lambda r: self.qa_sig.emit(r),
            )
            self.finished_sig.emit(ok, reports)
        except Exception as e:
            self.error_sig.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI FACE SWAP PRO - Windows 64-bit")
        self.resize(1340, 840)
        self.setStyleSheet(DARK_STYLESHEET)

        icon_path = get_resource_path(os.path.join("assets", "app_icon.ico"))
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.models_dir = get_models_dir()
        cfg_path = get_config_path()
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.sys_info = get_system_diagnostics()
        self.source_paths = []
        self.video_path = None
        self.unique_faces = []
        self.selected_face_idx = 0
        self.last_before = None
        self.last_after = None
        self.face_engine = None
        self.swapper = None
        self.pipeline = None
        self.worker = None

        self._init_ui()

    def _init_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)

        left_col = QVBoxLayout()

        gb_src = QGroupBox("1. Ảnh khuôn mặt nguồn (Hỗ trợ nhiều góc mặt)")
        v_src = QVBoxLayout(gb_src)
        btn_add_src = QPushButton("Tải ảnh khuôn mặt (JPG/PNG/WEBP)")
        btn_add_src.clicked.connect(self.load_source_images)
        self.lbl_src_count = QLabel("Chưa chọn ảnh nguồn")
        v_src.addWidget(btn_add_src)
        v_src.addWidget(self.lbl_src_count)
        left_col.addWidget(gb_src)

        gb_vid = QGroupBox("2. Video gốc (MP4/MOV/AVI/MKV)")
        v_vid = QVBoxLayout(gb_vid)
        btn_vid = QPushButton("Tải video cần thay mặt")
        btn_vid.clicked.connect(self.load_target_video)
        self.lbl_vid_info = QLabel("Chưa chọn video")
        v_vid.addWidget(btn_vid)
        v_vid.addWidget(self.lbl_vid_info)
        left_col.addWidget(gb_vid)

        gb_faces = QGroupBox("3. Chọn khuôn mặt cần thay thế")
        v_faces = QVBoxLayout(gb_faces)
        btn_scan = QPushButton("Quét khuôn mặt trong video")
        btn_scan.clicked.connect(self.scan_video_faces)
        self.face_list = QListWidget()
        self.face_list.setViewMode(QListWidget.IconMode)
        self.face_list.setIconSize(cv_to_pixmap(np.zeros((80, 80, 3), np.uint8), 80, 80).size())
        self.face_list.currentRowChanged.connect(lambda i: setattr(self, "selected_face_idx", max(0, i)))
        v_faces.addWidget(btn_scan)
        v_faces.addWidget(self.face_list)
        left_col.addWidget(gb_faces)

        main_layout.addLayout(left_col, 3)

        mid_col = QVBoxLayout()
        gb_prev = QGroupBox("5. Xem trước kết quả (So sánh Before / After)")
        v_prev = QVBoxLayout(gb_prev)
        self.lbl_preview = QLabel("Khu vực hiển thị xem trước")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setMinimumHeight(420)
        self.lbl_preview.setStyleSheet("background-color: #0B0D10; border-radius: 6px;")

        self.slider_split = QSlider(Qt.Horizontal)
        self.slider_split.setRange(0, 100)
        self.slider_split.setValue(50)
        self.slider_split.valueChanged.connect(self._render_split_preview)

        btn_test_frame = QPushButton("Xem thử khung hình đầu tiên")
        btn_test_frame.clicked.connect(self.preview_single_frame)

        v_prev.addWidget(self.lbl_preview)
        v_prev.addWidget(QLabel("Kéo thanh trượt để so sánh Gốc (Trái) / Đã ghép (Phải):"))
        v_prev.addWidget(self.slider_split)
        v_prev.addWidget(btn_test_frame)
        mid_col.addWidget(gb_prev)

        gb_prog = QGroupBox("Trạng thái hệ thống & Kiểm tra chất lượng (QA)")
        v_prog = QVBoxLayout(gb_prog)
        hw_text = (
            f"GPU: {self.sys_info['gpu_name']} | RAM: {self.sys_info['ram_gb']} GB | "
            f"{self.sys_info['status_note']}"
        )
        self.lbl_gpu = QLabel(hw_text)
        self.lbl_gpu.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.lbl_stats = QLabel("FPS: 0.0 | Thời gian còn lại: --")
        self.qa_log = QTextEdit()
        self.qa_log.setReadOnly(True)
        self.qa_log.setMaximumHeight(140)
        v_prog.addWidget(self.lbl_gpu)
        v_prog.addWidget(self.progress_bar)
        v_prog.addWidget(self.lbl_stats)
        v_prog.addWidget(self.qa_log)
        mid_col.addWidget(gb_prog)

        main_layout.addLayout(mid_col, 5)

        right_col = QVBoxLayout()
        gb_set = QGroupBox("4. Cấu hình chất lượng xử lý")
        v_set = QVBoxLayout(gb_set)

        v_set.addWidget(QLabel("Chế độ xử lý:"))
        self.cb_preset = QComboBox()
        self.cb_preset.addItems(["fast (Nhanh)", "high (Chất lượng cao)", "ultra (Ultra Quality)"])
        self.cb_preset.setCurrentIndex(1)
        v_set.addWidget(self.cb_preset)

        v_set.addWidget(QLabel("Độ phân giải xuất:"))
        self.cb_res = QComboBox()
        self.cb_res.addItems(["Giữ nguyên gốc", "720p", "1080p", "2K (1440p)", "4K (2160p)"])
        v_set.addWidget(self.cb_res)

        v_set.addWidget(QLabel("Codec nén video:"))
        self.cb_codec = QComboBox()
        self.cb_codec.addItems(["H.264 (AVC)", "H.265 (HEVC)"])
        v_set.addWidget(self.cb_codec)

        v_set.addWidget(QLabel("Bitrate (Mbps):"))
        self.sp_bitrate = QSpinBox()
        self.sp_bitrate.setRange(4, 80)
        self.sp_bitrate.setValue(16)
        v_set.addWidget(self.sp_bitrate)

        v_set.addWidget(QLabel("Giới hạn VRAM (GB):"))
        self.sp_vram = QSpinBox()
        self.sp_vram.setRange(2, 24)
        self.sp_vram.setValue(self.cfg["hardware"]["vram_limit_gb"])
        v_set.addWidget(self.sp_vram)

        self.chk_seamless = QCheckBox("Bật Seamless Cloning (Chống lộ viền)")
        self.chk_seamless.setChecked(True)
        v_set.addWidget(self.chk_seamless)

        right_col.addWidget(gb_set)

        gb_exp = QGroupBox("6. Xuất video hoàn chỉnh")
        v_exp = QVBoxLayout(gb_exp)
        self.btn_start = QPushButton("BẮT ĐẦU XỬ LÝ & XUẤT VIDEO")
        self.btn_start.clicked.connect(self.start_export)
        self.btn_pause = QPushButton("Tạm dừng / Tiếp tục")
        self.btn_pause.setObjectName("warnBtn")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_cancel = QPushButton("Hủy xử lý")
        self.btn_cancel.setObjectName("dangerBtn")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_export)

        v_exp.addWidget(self.btn_start)
        v_exp.addWidget(self.btn_pause)
        v_exp.addWidget(self.btn_cancel)
        right_col.addWidget(gb_exp)
        right_col.addStretch()

        main_layout.addLayout(right_col, 3)

    def _ensure_models_and_ai(self) -> bool:
        missing = get_missing_models(self.models_dir)
        if missing:
            dlg = ModelDownloadDialog(missing, self.models_dir, self)
            if dlg.exec() != ModelDownloadDialog.Accepted:
                return False

        if self.face_engine is None:
            providers = build_ort_providers(
                use_gpu=self.sys_info["gpu_ready"], vram_limit_gb=self.sp_vram.value()
            )
            self.face_engine = FaceEngine(providers=providers, models_dir=self.models_dir)
            self.swapper = ProFaceSwapper(providers=providers, models_dir=self.models_dir)
            self.pipeline = VideoSwapPipeline(self.face_engine, self.swapper, self.cfg["quality_assurance"])
        return True

    def _collect_settings(self) -> dict:
        preset_key = self.cb_preset.currentText().split(" ")[0]
        return {
            "preset": preset_key,
            "resolution": self.cb_res.currentText(),
            "codec": self.cb_codec.currentText(),
            "bitrate_mbps": self.sp_bitrate.value(),
            "use_seamless_clone": self.chk_seamless.isChecked(),
            "color_match_strength": self.cfg["processing"]["color_match_strength"],
            "enhancer_blend": self.cfg["processing"]["enhancer_blend"],
            "temporal_smoothing": self.cfg["processing"]["temporal_smoothing"],
            "similarity_threshold": self.cfg["processing"]["similarity_threshold"],
        }

    def load_source_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Chọn ảnh khuôn mặt nguồn", "", "Images (*.jpg *.jpeg *.png *.webp)"
        )
        if files:
            self.source_paths = files
            self.lbl_src_count.setText(f"Đã nạp {len(files)} ảnh khuôn mặt nguồn.")

    def load_target_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn video gốc", "", "Videos (*.mp4 *.mov *.avi *.mkv)"
        )
        if path:
            self.video_path = path
            cap = cv2.VideoCapture(path)
            w, h = int(cap.get(3)), int(cap.get(4))
            fps = cap.get(cv2.CAP_PROP_FPS)
            ret, frame = cap.read()
            cap.release()
            self.lbl_vid_info.setText(f"{os.path.basename(path)} ({w}x{h} @ {fps:.1f} FPS)")
            if ret:
                self.last_before = frame
                self.last_after = frame
                self._render_split_preview()

    def scan_video_faces(self):
        if not self.video_path:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Vui lòng tải video gốc trước.")
            return
        if not self._ensure_models_and_ai():
            return
        self.qa_log.append("Đang quét khuôn mặt trong video...")
        self.unique_faces = self.face_engine.scan_unique_faces_in_video(self.video_path)
        self.face_list.clear()
        for i, uf in enumerate(self.unique_faces):
            item = QListWidgetItem(f"Nhân vật #{i + 1}")
            item.setIcon(QIcon(cv_to_pixmap(uf["thumbnail"], 80, 80)))
            self.face_list.addItem(item)
        if self.unique_faces:
            self.face_list.setCurrentRow(0)
            self.qa_log.append(f"Tìm thấy {len(self.unique_faces)} nhân vật.")
        else:
            self.qa_log.append("Không tìm thấy khuôn mặt nào trong video.")

    def preview_single_frame(self):
        if not self.source_paths or not self.video_path or not self.unique_faces:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Hãy tải ảnh nguồn, video và quét nhân vật trước.")
            return
        if not self._ensure_models_and_ai():
            return
        try:
            src_face = self.face_engine.build_multi_angle_source(self.source_paths)
        except ValueError as e:
            QMessageBox.warning(self, "Lỗi ảnh nguồn", str(e))
            return

        target_emb = self.unique_faces[self.selected_face_idx]["embedding"]
        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return
        faces = self.face_engine.detect_faces(frame)
        best = max(faces, key=lambda f: float(np.dot(f.normed_embedding, target_emb)), default=None)
        if best is not None:
            swapped = self.swapper.swap_single_face(frame, best, src_face, self._collect_settings())
            self.last_before, self.last_after = frame, swapped
            self._render_split_preview()

    def _render_split_preview(self):
        if self.last_before is None or self.last_after is None:
            return
        h, w = self.last_before.shape[:2]
        split_x = int(w * (self.slider_split.value() / 100.0))
        combined = self.last_after.copy()
        combined[:, :split_x] = self.last_before[:, :split_x]
        cv2.line(combined, (split_x, 0), (split_x, h), (59, 130, 246), 2)
        self.lbl_preview.setPixmap(cv_to_pixmap(combined, 640, 400))

    def start_export(self):
        if not self.source_paths or not self.video_path or not self.unique_faces:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Vui lòng chọn ảnh nguồn, video và quét nhân vật.")
            return
        out_path, _ = QFileDialog.getSaveFileName(self, "Lưu video kết quả", "output_faceswap.mp4", "MP4 (*.mp4)")
        if not out_path:
            return
        if not self._ensure_models_and_ai():
            return

        try:
            src_face = self.face_engine.build_multi_angle_source(self.source_paths)
        except ValueError as e:
            QMessageBox.warning(self, "Lỗi ảnh nguồn", str(e))
            return

        tgt_emb = self.unique_faces[self.selected_face_idx]["embedding"]
        self.qa_log.clear()
        self.qa_log.append("Bắt đầu xử lý video...")
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_cancel.setEnabled(True)

        self.worker = SwapWorker(self.pipeline, self.video_path, out_path, src_face, tgt_emb, self._collect_settings())
        self.worker.progress_sig.connect(self._on_progress)
        self.worker.preview_sig.connect(self._on_live_preview)
        self.worker.qa_sig.connect(lambda r: self.qa_log.append(f"[Cảnh báo Frame {r['frame']}] {', '.join(r['warnings'])}"))
        self.worker.finished_sig.connect(self._on_finished)
        self.worker.error_sig.connect(self._on_error)
        self.worker.start()

    def toggle_pause(self):
        if self.pipeline and self.pipeline.pause_event.is_set():
            self.pipeline.pause()
            self.qa_log.append("Đã tạm dừng xử lý.")
        elif self.pipeline:
            self.pipeline.resume()
            self.qa_log.append("Tiếp tục xử lý...")

    def cancel_export(self):
        if self.pipeline:
            self.pipeline.cancel()
            self.qa_log.append("Đang hủy tiến trình...")

    def _on_progress(self, cur, total, fps, eta):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(cur)
        self.lbl_stats.setText(f"Khung hình: {cur}/{total} | FPS: {fps:.2f} | Còn lại: {int(eta)}s")

    def _on_live_preview(self, before, after):
        self.last_before, self.last_after = before, after
        self._render_split_preview()

    def _on_error(self, err_msg: str):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        QMessageBox.critical(self, "Lỗi xử lý", f"Đã xảy ra lỗi trong quá trình xử lý:\n{err_msg}")

    def _on_finished(self, ok: bool, reports: list):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        if ok:
            self.qa_log.append(f"Hoàn tất! Tổng số frame cảnh báo chất lượng: {len(reports)}.")
            QMessageBox.information(self, "Hoàn tất", "Xuất video AI Face Swap thành công!")
        else:
            self.qa_log.append("Tiến trình đã bị hủy.")
