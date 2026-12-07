import gc
import os
import math
import zipfile
import tempfile
import cv2
import numpy as np

# 針對 Render 512 MB 免費方案調降上限（可由環境變數覆蓋，本機需要時也能調回）
MAX_VIDEO_MB = float(os.environ.get("MAX_VIDEO_MB", "6.0"))
MAX_VIDEO_FRAMES = int(os.environ.get("MAX_VIDEO_FRAMES", "24"))
VIDEO_PROC_W, VIDEO_PROC_H = 256, 192


def release_memory(*objs):
    """主動清除大陣列參考並觸發 Python 垃圾回收。"""
    del objs
    gc.collect()
    
SAMPLE_IMAGE_CHOICES = [
    "綜合測試圖",
    "高頻同心圓 (Zone Plate)",
    "標準棋盤格 (Checkerboard)",
    "階梯與銳利邊緣 (Edges & Ramp)",
    "類人像平滑紋理 (Portrait-like)",
    "高頻雜訊與細紋 (Texture & Noise)",
]

DEMO_VIDEO_CHOICES = [
    "綜合平移與彈跳 (Default)",
    "攝影機縮放 (Zoom)",
    "旋轉目標 (Rotation)",
    "高速運動 (Fast Motion)",
    "場景切換 (Scene Cut)",
]

JPEG_Q_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

JPEG_Q_CHROMA = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float32)


# =====================================================================
# Basic Image Conversions & Quality Metrics
# =====================================================================
def normalize_rgb(image):
    if image is None:
        return None
    img = image.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img.astype(np.uint8)


def to_gray_u8(image, size=None):
    if image is None:
        return None
    img = image.copy()
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if size is not None:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.uint8)


def calc_mse(orig, proc):
    return float(np.mean((orig.astype(np.float64) - proc.astype(np.float64)) ** 2))


def calc_mae(orig, proc):
    return float(np.mean(np.abs(orig.astype(np.float64) - proc.astype(np.float64))))


def calc_psnr(orig, proc):
    mse = calc_mse(orig, proc)
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10((255.0 ** 2) / mse)


def calc_ssim(orig, proc):
    if orig.ndim == 3:
        return float(np.mean([calc_ssim(orig[:, :, c], proc[:, :, c]) for c in range(3)]))
    x = orig.astype(np.float64)
    y = proc.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def calc_blockiness(img, block_size=8):
    """估算 8x8 區塊效應：邊界像素平均梯度減去區塊內部平均梯度（越高代表方塊效應越明顯）。"""
    if img is None:
        return 0.0
    gray = to_gray_u8(img).astype(np.float64)
    h, w = gray.shape
    if h < block_size * 2 or w < block_size * 2:
        return 0.0
    dh = np.abs(np.diff(gray, axis=1))
    dv = np.abs(np.diff(gray, axis=0))
    mask_c = np.zeros(w - 1, dtype=bool)
    mask_c[np.arange(block_size - 1, w - 1, block_size)] = True
    mask_r = np.zeros(h - 1, dtype=bool)
    mask_r[np.arange(block_size - 1, h - 1, block_size)] = True
    boundary = 0.5 * (float(np.mean(dh[:, mask_c])) + float(np.mean(dv[mask_r, :])))
    interior = 0.5 * (float(np.mean(dh[:, ~mask_c])) + float(np.mean(dv[~mask_r, :])))
    return float(max(0.0, boundary - interior))


def calc_entropy(arr):
    _, counts = np.unique(arr, return_counts=True)
    probs = counts.astype(np.float64) / max(arr.size, 1)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def fmt_psnr(val):
    return "INF dB (Lossless)" if math.isinf(val) else f"{val:.2f} dB"


# =====================================================================
# Visualization & Spectrum Helpers
# =====================================================================
def make_error_heatmap(orig, proc, gain=5.0):
    diff = np.abs(orig.astype(np.float32) - proc.astype(np.float32))
    if diff.ndim == 3:
        diff = np.mean(diff, axis=2)
    scaled = np.clip(diff * gain, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def make_split_comparison(orig_img, proc_img, split_pct=50):
    """左右拉條對比圖（相容所有 Gradio 版本，不會因 ImageSlider 版本差異報錯）。"""
    if orig_img is None and proc_img is None:
        return None
    if orig_img is None:
        return normalize_rgb(proc_img)
    if proc_img is None:
        return normalize_rgb(orig_img)

    a = normalize_rgb(orig_img)
    b = normalize_rgb(proc_img)
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = a.shape[:2]
    x = int(np.clip(round(w * float(split_pct) / 100.0), 0, w))
    out = b.copy()
    if x > 0:
        out[:, :x] = a[:, :x]

    if 1 <= x <= w - 2:
        cv2.line(out, (x, 0), (x, h), (29, 78, 216), 2)
        cv2.circle(out, (x, h // 2), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (x, h // 2), 6, (29, 78, 216), 2, cv2.LINE_AA)

    cv2.rectangle(out, (6, 6), (62, 24), (255, 255, 255), -1)
    cv2.rectangle(out, (6, 6), (62, 24), (148, 163, 184), 1)
    cv2.putText(out, "ORIG", (14, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 23, 42), 1, cv2.LINE_AA)

    rx0 = max(68, w - 64)
    cv2.rectangle(out, (rx0, 6), (w - 6, 24), (29, 78, 216), -1)
    cv2.putText(out, "PROC", (rx0 + 7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def vis_spectrum(arr):
    mag = np.log1p(np.abs(arr))
    mx = float(np.max(mag))
    return np.zeros(arr.shape, dtype=np.uint8) if mx == 0 else np.clip(mag / mx * 255.0, 0, 255).astype(np.uint8)


def compute_fft_spectrum(gray_u8, window_type="Hanning"):
    h, w = gray_u8.shape
    f = gray_u8.astype(np.float64) - float(np.mean(gray_u8))
    if window_type == "Hanning":
        f = f * np.outer(np.hanning(h), np.hanning(w))
    elif window_type == "Hamming":
        f = f * np.outer(np.hamming(h), np.hamming(w))
    F = np.fft.fftshift(np.fft.fft2(f))
    mag = np.log1p(np.abs(F))
    mx = float(np.max(mag)) or 1.0
    mag_u8 = np.clip(mag / mx * 255.0, 0, 255).astype(np.uint8)
    phase_u8 = np.clip((np.angle(F) + math.pi) / (2.0 * math.pi) * 255.0, 0, 255).astype(np.uint8)
    return mag_u8, phase_u8


# =====================================================================
# Standard Test Images & Demo Videos
# =====================================================================
def generate_sample_image(kind="綜合測試圖"):
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if kind == "高頻同心圓 (Zone Plate)":
        r2 = (xx - 128.0) ** 2 + (yy - 128.0) ** 2
        gray = np.clip(127.5 + 127.5 * np.cos(0.015 * r2), 0, 255).astype(np.uint8)
        gray[220:, :] = np.linspace(0, 255, w, dtype=np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    if kind == "標準棋盤格 (Checkerboard)":
        tile = 16
        board = (((yy // tile).astype(np.int32) + (xx // tile).astype(np.int32)) % 2) * 215 + 20
        return cv2.cvtColor(board.astype(np.uint8), cv2.COLOR_GRAY2RGB)

    if kind == "階梯與銳利邊緣 (Edges & Ramp)":
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # 上半部：8 階灰階色階
        step_val = (np.floor(xx / 32.0) * 36.0).clip(0, 255).astype(np.uint8)
        img[:128, :, :] = step_val[:128, :, None]
        # 下半部：平滑漸層 + 高對比幾何形狀
        ramp = np.linspace(15, 240, w, dtype=np.uint8)
        img[128:, :, :] = ramp[None, :, None]
        cv2.rectangle(img, (26, 150), (96, 230), (20, 20, 20), -1)
        cv2.circle(img, (186, 190), 38, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.line(img, (110, 145), (145, 238), (220, 45, 45), 3, cv2.LINE_AA)
        return img

    if kind == "類人像平滑紋理 (Portrait-like)":
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # 柔和背景漸層
        img[:, :, 0] = np.clip(180 - 0.25 * yy, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(195 - 0.20 * xx, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(215 - 0.15 * yy, 0, 255).astype(np.uint8)
        # 模擬臉部橢圓與光影（平滑漸變 + 邊緣輪廓）
        ell_d = ((xx - 128.0) / 56.0) ** 2 + ((yy - 118.0) / 70.0) ** 2
        face_mask = ell_d <= 1.0
        light = np.clip(1.0 - 0.55 * np.sqrt(((xx - 108.0) / 70.0) ** 2 + ((yy - 95.0) / 80.0) ** 2), 0.35, 1.0)
        img[face_mask, 0] = np.clip(235 * light[face_mask], 0, 255).astype(np.uint8)
        img[face_mask, 1] = np.clip(190 * light[face_mask], 0, 255).astype(np.uint8)
        img[face_mask, 2] = np.clip(162 * light[face_mask], 0, 255).astype(np.uint8)
        # 肩部與細部特徵
        cv2.ellipse(img, (128, 245), (96, 58), 0, 180, 360, (48, 72, 110), -1, cv2.LINE_AA)
        cv2.ellipse(img, (128, 66), (62, 34), 0, 180, 360, (42, 34, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (106, 110), 6, (35, 30, 28), -1, cv2.LINE_AA)
        cv2.circle(img, (150, 110), 6, (35, 30, 28), -1, cv2.LINE_AA)
        cv2.ellipse(img, (128, 150), (16, 8), 0, 15, 165, (165, 78, 78), 2, cv2.LINE_AA)
        return cv2.GaussianBlur(img, (3, 3), 0.6)

    if kind == "高頻雜訊與細紋 (Texture & Noise)":
        rng = np.random.default_rng(2026)
        base = 128.0 + 48.0 * np.sin(0.28 * xx) * np.cos(0.22 * yy)
        noise = rng.normal(0.0, 22.0, (h, w))
        gray = np.clip(base + noise, 0, 255).astype(np.uint8)
        # 局部乾淨區塊對照去噪能力
        cv2.rectangle(gray, (16, 16), (104, 104), 210, -1)
        cv2.circle(gray, (60, 60), 26, 45, -1, cv2.LINE_AA)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    # Default: 綜合測試圖
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(xx * 0.75 + 40, 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(yy * 0.75 + 30, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(220 - 0.5 * xx, 0, 255).astype(np.uint8)
    for r in range(20, 100, 10):
        for c in range(20, 100, 10):
            img[r:r + 10, c:c + 10] = (235, 235, 235) if ((r + c) // 10) % 2 == 0 else (35, 35, 45)
    cx, cy, rad = 180.0, 82.0, 48.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = dist <= rad
    shade = np.clip(1.0 - dist / rad, 0.0, 1.0)
    highlight = np.clip(1.0 - np.sqrt((xx - (cx - 16)) ** 2 + (yy - (cy - 16)) ** 2) / 36.0, 0.0, 1.0)
    img[mask, 0] = np.clip(60 + 185 * shade[mask] + 60 * highlight[mask], 0, 255).astype(np.uint8)
    img[mask, 1] = np.clip(40 + 110 * shade[mask] + 80 * highlight[mask], 0, 255).astype(np.uint8)
    img[mask, 2] = np.clip(110 + 130 * shade[mask] + 70 * highlight[mask], 0, 255).astype(np.uint8)
    colors = [(230, 60, 60), (60, 210, 90), (60, 130, 240), (240, 220, 60), (210, 80, 210), (60, 220, 220)]
    for idx, col in enumerate(colors):
        x0 = 20 + idx * 36
        cv2.rectangle(img, (x0, 145), (x0 + 30, 200), col, -1)
    cv2.rectangle(img, (20, 212), (236, 242), (20, 20, 24), -1)
    cv2.putText(img, "PIXELCODEC", (42, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 165, 25), 2, cv2.LINE_AA)
    return img


# =====================================================================
# Safe Video I/O & Multi-Scenario Demo Video Generator
# =====================================================================
def save_frames_to_video(frames_rgb, fps, prefix):
    if not frames_rgb:
        return None
    h, w = frames_rgb[0].shape[:2]
    tmp_dir = tempfile.gettempdir()
    for fourcc_str, ext in (("avc1", ".mp4"), ("vp80", ".webm"), ("mp4v", ".mp4")):
        out_path = os.path.join(tmp_dir, f"{prefix}_{fourcc_str}{ext}")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc_str), float(fps), (w, h))
        if not writer.isOpened():
            writer.release()
            continue
        for fr in frames_rgb:
            bgr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR) if fr.ndim == 2 else cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
            writer.write(bgr)
        writer.release()
        if os.path.exists(out_path) and os.path.getsize(out_path) > 256:
            return out_path
    return None


def generate_demo_video(kind="綜合平移與彈跳 (Default)"):
    w, h = VIDEO_PROC_W, VIDEO_PROC_H
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames = []
    n_frames = min(24, MAX_VIDEO_FRAMES)  # 修改處 1：原本為 30
    cut_t = n_frames // 2

    for t in range(n_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        if kind == "場景切換 (Scene Cut)" and t >= cut_t:
            # 後半段切換為完全不同色調與物件之場景
            img[:, :, 0] = np.clip(195 - 0.3 * yy, 0, 255).astype(np.uint8)
            img[:, :, 1] = np.clip(110 + 0.2 * xx, 0, 255).astype(np.uint8)
            img[:, :, 2] = np.clip(75 + 0.2 * yy, 0, 255).astype(np.uint8)
            cx = int(210 - (t - cut_t) * 9)
            cv2.rectangle(img, (cx - 28, 56), (cx + 28, 136), (30, 58, 138), -1)
            cv2.putText(img, "SCENE B", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            frames.append(img)
            continue

        shift = t * (4.0 if kind == "高速運動 (Fast Motion)" else 2.0)
        img[:, :, 0] = np.clip(38 + 0.30 * yy, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(52 + 0.25 * ((xx + shift) % w), 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(95 - 0.20 * yy, 0, 255).astype(np.uint8)
        for i in range(0, w, 32):
            gx = int((i + shift) % w)
            cv2.line(img, (gx, 0), (gx, h), (70, 82, 102), 1)
        for j in range(0, h, 32):
            cv2.line(img, (0, j), (w, j), (70, 82, 102), 1)

        if kind == "攝影機縮放 (Zoom)":
            scale = 1.0 + 0.025 * t
            rad = int(22 * scale)
            cv2.circle(img, (w // 2, h // 2), rad, (245, 158, 11), -1, cv2.LINE_AA)
            s = int(18 * scale)
            cv2.rectangle(img, (w // 2 - s, h // 2 - s), (w // 2 + s, h // 2 + s), (29, 78, 216), 2)
        elif kind == "旋轉目標 (Rotation)":
            ang = t * 8.0
            base = img.copy()
            cv2.rectangle(base, (w // 2 - 52, h // 2 - 22), (w // 2 + 52, h // 2 + 22), (245, 158, 11), -1)
            cv2.circle(base, (w // 2 + 34, h // 2), 12, (239, 68, 68), -1, cv2.LINE_AA)
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
            img = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        else:
            speed = 9.5 if kind == "高速運動 (Fast Motion)" else 5.5
            bx = int((36 + t * speed) % (w - 30) + 15)
            by = int(68 + 30 * math.sin(t * 0.35))
            cv2.circle(img, (bx, by), 22, (245, 158, 11), -1, cv2.LINE_AA)
            cv2.circle(img, (bx - 6, by - 6), 7, (254, 240, 138), -1, cv2.LINE_AA)
            rx = int(max(12, 198 - t * (speed * 0.7)))
            ry = int(102 + t * 1.4)
            cv2.rectangle(img, (rx, ry), (rx + 46, ry + 40), (34, 197, 94), -1)
            cv2.putText(img, f"{t:02d}", (rx + 8, ry + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (15, 23, 42), 2, cv2.LINE_AA)
        frames.append(img)

    safe_tag = f"pixelcodec_demo_{abs(hash(kind)) % 10000}"
    # 修改處 2：寫檔後清空影格列表並回收記憶體
    out_path = save_frames_to_video(frames, fps=12.0, prefix=safe_tag)
    frames.clear()
    gc.collect()
    return out_path


def extract_video_path(video_val):
    if video_val is None:
        return None
    if isinstance(video_val, dict):
        return video_val.get("path") or video_val.get("name")
    return str(video_val)


def get_video_frame_count(video_val):
    """回傳影片有效總影格數（上限 MAX_VIDEO_FRAMES），供動態調整影格滑桿上限。"""
    path = extract_video_path(video_val)
    if not path or not os.path.exists(path):
        return MAX_VIDEO_FRAMES
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return MAX_VIDEO_FRAMES
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if cnt <= 1:
        return MAX_VIDEO_FRAMES
    return min(cnt, MAX_VIDEO_FRAMES)


def load_video_frames_safe(video_val, start_frame=0, max_frames=30):
    path = extract_video_path(video_val)
    if not path or not os.path.exists(path):
        return None, 0.0, "請先上傳影片（上限 10 MB）或點擊「載入測試影片」。"

    size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
    if size_mb > MAX_VIDEO_MB:
        return None, 0.0, f"檔案大小為 {size_mb:.2f} MB，超過上限 {MAX_VIDEO_MB:.0f} MB，請剪短或壓縮後再上傳。"

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, 0.0, "無法讀取此影片格式，請改用標準 MP4 (H.264) 或 WebM 檔案。"

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 15.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_idx = max(0, int(start_frame))
    if total_frames > 0 and start_idx >= total_frames - 1:
        start_idx = max(0, total_frames - 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    limit = max(2, min(int(max_frames), MAX_VIDEO_FRAMES))
    frames = []
    while len(frames) < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (VIDEO_PROC_W, VIDEO_PROC_H), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
    cap.release()

    if len(frames) < 2:
        return None, fps, "影片有效影格數少於 2 張，無法進行時域分析。"
    return frames, fps, None


# =====================================================================
# Report Exporter (ZIP with PNGs + Parameters / Stats)
# =====================================================================
def export_zip_report(prefix, images_dict, report_text):
    """將多個結果圖與參數報告打包為 ZIP，供交作業下載。"""
    tmp_path = os.path.join(tempfile.gettempdir(), f"{prefix}_report.zip")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report_summary.txt", report_text or "")
        for name, img in images_dict.items():
            if img is None:
                continue
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
            ok, buf = cv2.imencode(".png", bgr)
            if ok:
                zf.writestr(f"{name}.png", buf.tobytes())
    return tmp_path
