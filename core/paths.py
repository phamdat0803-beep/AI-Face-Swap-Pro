import os
import sys
import shutil


def is_frozen() -> bool:
    return getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")


def get_app_dir() -> str:
    """Thư mục chứa file .exe hoặc thư mục gốc mã nguồn."""
    if is_frozen():
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_resource_path(relative_path: str) -> str:
    """Trả về đường dẫn tài nguyên đóng gói bên trong PyInstaller (_MEIPASS) hoặc thư mục gốc."""
    if is_frozen():
        meipass_path = os.path.join(sys._MEIPASS, relative_path)
        if os.path.exists(meipass_path):
            return meipass_path
    return os.path.join(get_app_dir(), relative_path)


def _is_dir_writable(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        test_file = os.path.join(path, ".write_test")
        with open(test_file, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(test_file)
        return True
    except OSError:
        return False


def get_user_data_dir() -> str:
    """
    Nếu chạy bản Portable (thư mục ghi được), lưu ngay tại thư mục ứng dụng.
    Nếu cài trong Program Files (không có quyền ghi), tự chuyển sang %LOCALAPPDATA%\AI_FACE_SWAP_PRO.
    """
    app_dir = get_app_dir()
    local_models = os.path.join(app_dir, "models")
    if _is_dir_writable(local_models):
        return app_dir

    local_app_data = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    user_dir = os.path.join(local_app_data, "AI_FACE_SWAP_PRO")
    os.makedirs(user_dir, exist_ok=True)
    return user_dir


def get_models_dir() -> str:
    models_dir = os.path.join(get_user_data_dir(), "models")
    os.makedirs(models_dir, exist_ok=True)
    return models_dir


def get_config_path() -> str:
    user_cfg = os.path.join(get_user_data_dir(), "config.yaml")
    if not os.path.exists(user_cfg):
        bundled_cfg = get_resource_path("config.yaml")
        if os.path.exists(bundled_cfg) and os.path.abspath(bundled_cfg) != os.path.abspath(user_cfg):
            shutil.copy2(bundled_cfg, user_cfg)
        else:
            return bundled_cfg
    return user_cfg


def get_ffmpeg_path() -> str:
    """Tìm ffmpeg.exe đi kèm phần mềm trước, sau đó mới tìm trong PATH hệ thống."""
    candidates = [
        os.path.join(get_app_dir(), "ffmpeg.exe"),
        os.path.join(get_app_dir(), "bin", "ffmpeg.exe"),
        get_resource_path("ffmpeg.exe"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    found = shutil.which("ffmpeg")
    return found if found else "ffmpeg"
