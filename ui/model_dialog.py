from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QProgressBar, QPushButton, QTextEdit, QMessageBox
)
from PySide6.QtCore import QThread, Signal
from core.model_manager import download_model_item


class ModelDownloadThread(QThread):
    status_sig = Signal(str)
    progress_sig = Signal(int, int)
    done_sig = Signal(bool, str)

    def __init__(self, missing_items: list, models_dir: str):
        super().__init__()
        self.missing_items = missing_items
        self.models_dir = models_dir
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        total_items = len(self.missing_items)
        for idx, item in enumerate(self.missing_items, start=1):
            if self._cancelled:
                self.done_sig.emit(False, "Đã hủy quá trình tải mô hình.")
                return
            self.status_sig.emit(f"[{idx}/{total_items}] Đang tải: {item['name']}...")
            try:
                download_model_item(
                    item,
                    self.models_dir,
                    progress_cb=lambda d, t: self.progress_sig.emit(int(d / 1024), max(1, int(t / 1024))),
                    cancel_check=lambda: self._cancelled,
                )
                self.status_sig.emit(f"✓ Hoàn tất: {item['name']} (Giấy phép: {item['license']})")
            except Exception as e:
                if item.get("required", True):
                    self.done_sig.emit(False, f"Lỗi khi tải mô hình bắt buộc '{item['name']}': {e}")
                    return
                self.status_sig.emit(f"⚠ Bỏ qua mô hình bổ trợ '{item['name']}' do lỗi mạng: {e}")
        self.done_sig.emit(True, "Tất cả mô hình AI đã sẵn sàng!")


class ModelDownloadDialog(QDialog):
    def __init__(self, missing_items: list, models_dir: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tải mô hình AI tự động - AI FACE SWAP PRO")
        self.setMinimumWidth(560)
        self.setModal(True)
        self.models_dir = models_dir
        self.missing_items = missing_items
        self.success = False

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Phần mềm cần tải các mô hình AI (~1.2 GB) cho lần khởi chạy đầu tiên.\n"
            "Vui lòng giữ kết nối Internet ổn định. Quá trình này chỉ thực hiện 1 lần duy nhất."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.lbl_current = QLabel("Chuẩn bị tải xuống...")
        layout.addWidget(self.lbl_current)

        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        layout.addWidget(self.pbar)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(160)
        layout.addWidget(self.log_box)

        self.btn_cancel = QPushButton("Hủy tải xuống")
        self.btn_cancel.clicked.connect(self._on_cancel)
        layout.addWidget(self.btn_cancel)

        self.worker = ModelDownloadThread(missing_items, models_dir)
        self.worker.status_sig.connect(self._on_status)
        self.worker.progress_sig.connect(self._on_progress)
        self.worker.done_sig.connect(self._on_done)
        self.worker.start()

    def _on_status(self, msg: str):
        self.lbl_current.setText(msg)
        self.log_box.append(msg)

    def _on_progress(self, cur_kb: int, tot_kb: int):
        pct = min(100, int(cur_kb * 100 / max(1, tot_kb)))
        self.pbar.setValue(pct)
        self.pbar.setFormat(f"{pct}% ({cur_kb / 1024:.1f} MB / {tot_kb / 1024:.1f} MB)")

    def _on_cancel(self):
        self.worker.cancel()
        self.btn_cancel.setEnabled(False)

    def _on_done(self, ok: bool, msg: str):
        self.success = ok
        if ok:
            QMessageBox.information(self, "Hoàn tất", msg)
            self.accept()
        else:
            QMessageBox.warning(self, "Chưa hoàn tất tải mô hình", msg)
            self.reject()
