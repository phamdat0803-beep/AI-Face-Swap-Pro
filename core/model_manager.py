import os
import zipfile
import requests

MODEL_REGISTRY = [
    {
        "id": "inswapper_128",
        "name": "InSwapper 128 (Lõi thay thế khuôn mặt AI)",
        "filename": "inswapper_128.onnx",
        "url": "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "min_bytes": 400_000_000,
        "license": "InsightFace Non-Commercial Research License",
        "required": True,
    },
    {
        "id": "gfpgan_1.4",
        "name": "GFPGAN v1.4 (Phục hồi độ nét mắt/môi)",
        "filename": "gfpgan_1.4.onnx",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
        "min_bytes": 250_000_000,
        "license": "Apache 2.0 License",
        "required": False,
    },
    {
        "id": "occluder",
        "name": "XSeg Occluder (Phân vùng che khuất tay/tóc/kính)",
        "filename": "occluder.onnx",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/xseg_1.onnx",
        "min_bytes": 40_000_000,
        "license": "MIT License",
        "required": False,
    },
    {
        "id": "buffalo_l",
        "name": "InsightFace Buffalo_L (Nhận diện & căn chỉnh khuôn mặt)",
        "filename": "models/buffalo_l/det_10g.onnx",
        "zip_url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        "min_bytes": 10_000_000,
        "license": "InsightFace Non-Commercial Research License",
        "required": True,
        "is_zip": True,
        "extract_subdir": "models/buffalo_l",
    },
]


def get_missing_models(models_dir: str) -> list:
    missing = []
    for item in MODEL_REGISTRY:
        target_path = os.path.join(models_dir, item["filename"])
        if not os.path.exists(target_path) or os.path.getsize(target_path) < item["min_bytes"]:
            missing.append(item)
    return missing


def download_model_item(item: dict, models_dir: str, progress_cb=None, cancel_check=None):
    """Tải 1 mô hình AI với kiểm tra dung lượng & toàn vẹn file, hỗ trợ giải nén zip."""
    os.makedirs(models_dir, exist_ok=True)
    is_zip = item.get("is_zip", False)
    url = item["zip_url"] if is_zip else item["url"]
    dest_file = os.path.join(models_dir, f"{item['id']}.zip") if is_zip else os.path.join(models_dir, item["filename"])
    temp_file = dest_file + ".part"

    os.makedirs(os.path.dirname(dest_file), exist_ok=True)

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total_size = int(resp.headers.get("content-length", 0))
        downloaded = 0

        with open(temp_file, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if cancel_check and cancel_check():
                    raise InterruptedError("Người dùng đã hủy quá trình tải mô hình.")
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total_size)

    actual_size = os.path.getsize(temp_file)
    if total_size > 0 and actual_size < total_size * 0.98:
        os.remove(temp_file)
        raise IOError(f"File tải xuống bị thiếu dữ liệu ({actual_size}/{total_size} bytes).")
    if not is_zip and actual_size < item["min_bytes"]:
        os.remove(temp_file)
        raise IOError(f"File {item['filename']} không hợp lệ hoặc bị hỏng ({actual_size} bytes).")

    if os.path.exists(dest_file):
        os.remove(dest_file)
    os.rename(temp_file, dest_file)

    if is_zip:
        extract_dir = os.path.join(models_dir, item["extract_subdir"])
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(dest_file, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = os.path.basename(member.filename)
                if fname:
                    with zf.open(member) as src, open(os.path.join(extract_dir, fname), "wb") as dst:
                        dst.write(src.read())
        os.remove(dest_file)
