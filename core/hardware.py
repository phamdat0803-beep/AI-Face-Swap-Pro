import platform
import subprocess
import psutil
import onnxruntime as ort


def get_system_diagnostics() -> dict:
    """Tự động phát hiện cấu hình CPU, RAM, GPU NVIDIA và CUDA tương thích."""
    available = ort.get_available_providers()
    has_cuda_provider = "CUDAExecutionProvider" in available

    cpu_name = platform.processor() or "Windows x64 CPU"
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    gpu_name = "Không phát hiện GPU NVIDIA (Chạy bằng CPU)"
    cuda_version = "Không có"
    has_nvidia_gpu = False

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        if out:
            has_nvidia_gpu = True
            gpu_name = f"NVIDIA {out.splitlines()[0]}"
        smi_full = subprocess.check_output(
            ["nvidia-smi"],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for line in smi_full.splitlines():
            if "CUDA Version:" in line:
                cuda_version = line.split("CUDA Version:")[1].strip().split()[0]
                break
    except Exception:
        pass

    gpu_ready = has_cuda_provider and has_nvidia_gpu
    status_note = (
        f"Sẵn sàng tăng tốc GPU (CUDA {cuda_version})"
        if gpu_ready
        else "Chạy chế độ CPU (Hoạt động bình thường, tốc độ chậm hơn GPU)"
    )

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": cpu_name,
        "ram_gb": ram_gb,
        "gpu_name": gpu_name,
        "cuda_version": cuda_version,
        "gpu_ready": gpu_ready,
        "status_note": status_note,
    }


def build_ort_providers(use_gpu: bool = True, vram_limit_gb: int = 6):
    """Tạo danh sách Execution Providers an toàn, tự động fallback về CPU nếu lỗi CUDA."""
    available = ort.get_available_providers()
    if use_gpu and "CUDAExecutionProvider" in available:
        cuda_options = {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": int(vram_limit_gb * 1024 * 1024 * 1024),
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "do_copy_in_default_stream": True,
        }
        return [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]
