import cv2
import numpy as np


def match_skin_color_lab(swapped_bgr, target_bgr, mask_u8, strength: float = 0.85):
    """Đồng bộ màu da, nhiệt độ màu và ánh sáng trong không gian CIE LAB."""
    mask_bool = mask_u8 > 127
    if np.count_nonzero(mask_bool) < 50:
        return swapped_bgr

    src_lab = cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    for ch in range(3):
        s_vals = src_lab[:, :, ch][mask_bool]
        t_vals = tgt_lab[:, :, ch][mask_bool]

        s_mean, s_std = np.mean(s_vals), max(np.std(s_vals), 1e-4)
        t_mean, t_std = np.mean(t_vals), max(np.std(t_vals), 1e-4)

        std_ratio = np.clip(t_std / s_std, 0.7, 1.35)
        transferred = (src_lab[:, :, ch] - s_mean) * std_ratio + t_mean
        out_lab[:, :, ch] = src_lab[:, :, ch] * (1.0 - strength) + transferred * strength

    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def preserve_high_freq_texture(swapped_bgr, target_bgr, alpha: float = 0.15):
    """Giữ lại kết cấu da và nhiễu hạt ánh sáng tự nhiên của video gốc."""
    blur_t = cv2.GaussianBlur(target_bgr.astype(np.float32), (0, 0), 3.0)
    high_freq = target_bgr.astype(np.float32) - blur_t
    result = swapped_bgr.astype(np.float32) + high_freq * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def seamless_blend_face(swapped_bgr, target_bgr, mask_u8, use_poisson: bool = True):
    """Hòa trộn không lộ viền ghép bằng Poisson Seamless Clone kết hợp làm mềm viền."""
    ys, xs = np.where(mask_u8 > 20)
    if len(xs) == 0 or len(ys) == 0:
        return target_bgr

    kernel_size = max(7, int((xs.max() - xs.min()) * 0.08) | 1)
    soft_mask = cv2.GaussianBlur(mask_u8, (kernel_size, kernel_size), 0)

    if use_poisson:
        try:
            x1, x2 = max(1, xs.min()), min(target_bgr.shape[1] - 2, xs.max())
            y1, y2 = max(1, ys.min()), min(target_bgr.shape[0] - 2, ys.max())
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            eroded = cv2.erode(mask_u8, np.ones((5, 5), np.uint8), iterations=1)
            if np.count_nonzero(eroded) > 50:
                cloned = cv2.seamlessClone(swapped_bgr, target_bgr, eroded, center, cv2.NORMAL_CLONE)
                alpha = (soft_mask.astype(np.float32) / 255.0)[:, :, None]
                return (cloned * alpha + target_bgr * (1.0 - alpha)).astype(np.uint8)
        except cv2.error:
            pass

    alpha = (soft_mask.astype(np.float32) / 255.0)[:, :, None]
    return (swapped_bgr * alpha + target_bgr * (1.0 - alpha)).astype(np.uint8)
