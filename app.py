import os
import json
import heapq
import math
import gradio as gr
import cv2
import numpy as np

# =====================================================================
# Part 1: Shared Configs, Constants & Utility Functions
# =====================================================================
EFFECT_CHOICES = [
    "無",
    "灰階 (Grayscale)",
    "負片反轉 (Invert)",
    "復古懷舊 (Sepia)",
    "自動對比增強 (CLAHE)",
    "Canny 邊緣偵測",
    "Sobel 邊緣偵測",
    "浮雕效果 (Emboss)",
    "鉛筆素描 (Sketch)",
]

DEFAULTS = {
    "contrast": 1.0,
    "r": 0, "g": 0, "b": 0,
    "y": 0, "u": 0, "v": 0,
    "gauss": 0, "median": 0, "bilateral": 0, "sharpen": 0.0,
    "effect": "無",
}

MID_FREQ_POS = [
    (0, 3), (1, 2), (2, 1), (3, 0),
    (4, 0), (3, 1), (2, 2), (1, 3),
    (0, 4), (0, 5), (1, 4), (2, 3),
    (3, 2), (4, 1), (5, 0), (4, 2),
]

# Standard JPEG Annex K Luminance & Chrominance Quantization Tables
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


def calc_entropy(arr):
    _, counts = np.unique(arr, return_counts=True)
    probs = counts.astype(np.float64) / arr.size
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def make_error_heatmap(orig, proc, gain=5.0):
    diff = np.abs(orig.astype(np.float32) - proc.astype(np.float32))
    if diff.ndim == 3:
        diff = np.mean(diff, axis=2)
    scaled = np.clip(diff * gain, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fmt_psnr(val):
    return "∞ dB (無失真)" if math.isinf(val) else f"{val:.2f} dB"


def generate_sample_image(kind="綜合測試圖"):
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if kind == "高頻同心圓 (Zone Plate)":
        r2 = (xx - 128.0) ** 2 + (yy - 128.0) ** 2
        val = 127.5 + 127.5 * np.cos(0.015 * r2)
        gray = np.clip(val, 0, 255).astype(np.uint8)
        # Bottom grayscale ramp
        gray[220:, :] = np.linspace(0, 255, w, dtype=np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    if kind == "視訊影格 t-1":
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Textured sky & ground background
        img[:, :, 0] = np.clip(40 + 0.5 * yy, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(70 + 0.4 * xx, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(140 - 0.3 * yy, 0, 255).astype(np.uint8)
        for i in range(0, w, 32):
            cv2.line(img, (i, 0), (i, h), (75, 95, 130), 1)
        for j in range(0, h, 32):
            cv2.line(img, (0, j), (w, j), (75, 95, 130), 1)
        # Moving objects at position t-1
        cv2.circle(img, (84, 96), 34, (240, 180, 60), -1, cv2.LINE_AA)
        cv2.circle(img, (84, 96), 16, (90, 45, 20), -1, cv2.LINE_AA)
        cv2.rectangle(img, (140, 130), (205, 195), (70, 215, 150), -1)
        cv2.putText(img, "VC", (150, 173), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 40, 30), 3, cv2.LINE_AA)
        return img

    if kind == "視訊影格 t":
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = np.clip(40 + 0.5 * yy, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(70 + 0.4 * xx, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(140 - 0.3 * yy, 0, 255).astype(np.uint8)
        for i in range(0, w, 32):
            cv2.line(img, (i, 0), (i, h), (75, 95, 130), 1)
        for j in range(0, h, 32):
            cv2.line(img, (0, j), (w, j), (75, 95, 130), 1)
        # Circle moves (+12, +6), Square moves (-10, +8)
        cv2.circle(img, (96, 102), 34, (240, 180, 60), -1, cv2.LINE_AA)
        cv2.circle(img, (96, 102), 16, (90, 45, 20), -1, cv2.LINE_AA)
        cv2.rectangle(img, (130, 138), (195, 203), (70, 215, 150), -1)
        cv2.putText(img, "VC", (140, 181), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 40, 30), 3, cv2.LINE_AA)
        return img

    # Default: 綜合測試圖 (gradients + sharp edges + textures + color patches)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(xx * 0.75 + 40, 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(yy * 0.75 + 30, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(220 - 0.5 * xx, 0, 255).astype(np.uint8)
    # Checkerboard texture patch
    for r in range(20, 100, 10):
        for c in range(20, 100, 10):
            if ((r + c) // 10) % 2 == 0:
                img[r:r + 10, c:c + 10] = (235, 235, 235)
            else:
                img[r:r + 10, c:c + 10] = (35, 35, 45)
    # Smooth sphere shading
    cx, cy, rad = 180.0, 82.0, 48.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = dist <= rad
    shade = np.clip(1.0 - dist / rad, 0.0, 1.0)
    highlight = np.clip(1.0 - np.sqrt((xx - (cx - 16)) ** 2 + (yy - (cy - 16)) ** 2) / 36.0, 0.0, 1.0)
    img[mask, 0] = np.clip(60 + 185 * shade[mask] + 60 * highlight[mask], 0, 255).astype(np.uint8)
    img[mask, 1] = np.clip(40 + 110 * shade[mask] + 80 * highlight[mask], 0, 255).astype(np.uint8)
    img[mask, 2] = np.clip(110 + 130 * shade[mask] + 70 * highlight[mask], 0, 255).astype(np.uint8)
    # High-contrast bars & text
    colors = [(230, 60, 60), (60, 210, 90), (60, 130, 240), (240, 220, 60), (210, 80, 210), (60, 220, 220)]
    for idx, col in enumerate(colors):
        x0 = 20 + idx * 36
        cv2.rectangle(img, (x0, 145), (x0 + 30, 200), col, -1)
    cv2.rectangle(img, (20, 212), (236, 242), (25, 28, 36), -1)
    cv2.putText(img, "VCDemo Web DIP", (30, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 245, 255), 2, cv2.LINE_AA)
    return img


# =====================================================================
# Part 2: Tab 1 — Image Processing & Filter Console (Upgraded)
# =====================================================================
def apply_pipeline(orig_rgb, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    if orig_rgb is None:
        return None

    img = orig_rgb.astype(np.float32)

    if contrast != 1.0:
        img = (img - 128.0) * contrast + 128.0

    img[:, :, 0] += r
    img[:, :, 1] += g
    img[:, :, 2] += b
    img = np.clip(img, 0, 255).astype(np.uint8)

    if y != 0 or u != 0 or v != 0:
        yuv_img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV).astype(np.float32)
        yuv_img[:, :, 0] += y
        yuv_img[:, :, 1] += u
        yuv_img[:, :, 2] += v
        yuv_img = np.clip(yuv_img, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(yuv_img, cv2.COLOR_YUV2RGB)

    if gauss_k > 0:
        k = int(gauss_k) * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), 0)

    if median_k > 0:
        k = int(median_k) * 2 + 1
        img = cv2.medianBlur(img, k)

    if bilateral_d > 0:
        img = cv2.bilateralFilter(img, d=int(bilateral_d), sigmaColor=75, sigmaSpace=75)

    if sharpen_val > 0:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
        img = cv2.addWeighted(img, 1.0 + sharpen_val, blurred, -sharpen_val, 0)

    if effect == "灰階 (Grayscale)":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif effect == "負片反轉 (Invert)":
        img = cv2.bitwise_not(img)
    elif effect == "復古懷舊 (Sepia)":
        kernel = np.array([
            [0.393, 0.769, 0.189],
            [0.349, 0.686, 0.168],
            [0.272, 0.534, 0.131],
        ])
        img = np.clip(cv2.transform(img, kernel), 0, 255).astype(np.uint8)
    elif effect == "自動對比增強 (CLAHE)":
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b_ch)), cv2.COLOR_LAB2RGB)
    elif effect == "Canny 邊緣偵測":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.cvtColor(cv2.Canny(gray, 100, 200), cv2.COLOR_GRAY2RGB)
    elif effect == "Sobel 邊緣偵測":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.clip(cv2.magnitude(sx, sy), 0, 255).astype(np.uint8)
        img = cv2.cvtColor(mag, cv2.COLOR_GRAY2RGB)
    elif effect == "浮雕效果 (Emboss)":
        kernel = np.array([
            [-2, -1, 0],
            [-1,  1, 1],
            [ 0,  1, 2],
        ])
        img = cv2.filter2D(img, -1, kernel)
    elif effect == "鉛筆素描 (Sketch)":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        img = cv2.cvtColor(sketch, cv2.COLOR_GRAY2RGB)

    return img


def draw_histogram(rgb_img):
    if rgb_img is None:
        return None
    h, w = 180, 512
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)

    for gx in (128, 256, 384):
        cv2.line(canvas, (gx, 0), (gx, h), (55, 55, 55), 1)
    for gy in (45, 90, 135):
        cv2.line(canvas, (0, gy), (w, gy), (45, 45, 45), 1)

    y_ch = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2YUV)[:, :, 0]
    channels = [
        (rgb_img[:, :, 0], (255, 85, 85)),
        (rgb_img[:, :, 1], (80, 220, 110)),
        (rgb_img[:, :, 2], (85, 160, 255)),
        (y_ch,             (235, 235, 235)),
    ]

    hists = [cv2.calcHist([ch], [0], None, [256], [0, 256]).flatten() for ch, _ in channels]
    inner_max = max(float(np.max(hist[1:255])) for hist in hists)
    global_max = max(float(np.max(hist)) for hist in hists)
    scale_max = inner_max if inner_max > 0 else (global_max if global_max > 0 else 1.0)

    xs = np.linspace(0, w - 1, 256).astype(np.int32)
    for hist, (_, color) in zip(hists, channels):
        norm = np.clip(hist / scale_max, 0.0, 1.0)
        ys = (h - 12 - norm * (h - 30)).astype(np.int32)
        pts = np.column_stack((xs, ys)).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    cv2.putText(canvas, "R", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 85, 85), 1, cv2.LINE_AA)
    cv2.putText(canvas, "G", (32, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 110), 1, cv2.LINE_AA)
    cv2.putText(canvas, "B", (54, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (85, 160, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Y(Luma)", (76, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, "0", (4, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    cv2.putText(canvas, "128", (244, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    cv2.putText(canvas, "255", (484, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    return canvas


def build_channel_stats_md(orig_rgb, proc_rgb):
    if orig_rgb is None or proc_rgb is None:
        return "上傳圖片後，這裡會即時顯示 **RGB / YUV 平均值、標準差與 PSNR / SSIM** 的連動變化。"

    psnr_val = calc_psnr(orig_rgb, proc_rgb)
    ssim_val = calc_ssim(orig_rgb, proc_rgb)
    orig_yuv = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2YUV)
    proc_yuv = cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2YUV)

    rows = [
        ("R (紅)",   orig_rgb[:, :, 0], proc_rgb[:, :, 0]),
        ("G (綠)",   orig_rgb[:, :, 1], proc_rgb[:, :, 1]),
        ("B (藍)",   orig_rgb[:, :, 2], proc_rgb[:, :, 2]),
        ("Y (明度)", orig_yuv[:, :, 0], proc_yuv[:, :, 0]),
        ("U (色度)", orig_yuv[:, :, 1], proc_yuv[:, :, 1]),
        ("V (色度)", orig_yuv[:, :, 2], proc_yuv[:, :, 2]),
    ]

    lines = [
        f"**整體差異指標**：PSNR `{fmt_psnr(psnr_val)}` ｜ SSIM `{ssim_val:.4f}`",
        "",
        "| 通道 | 原圖平均 | 目前平均 (變化) | 原圖標準差 | 目前標準差 (對比變化) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, o, p in rows:
        om, pm = float(np.mean(o)), float(np.mean(p))
        os_, ps = float(np.std(o)), float(np.std(p))
        lines.append(
            f"| **{name}** | {om:.1f} | {pm:.1f} (`{pm - om:+.1f}`) | {os_:.1f} | {ps:.1f} (`{ps - os_:+.1f}`) |"
        )
    return "\n".join(lines)


def build_changes_and_json(contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    current = {
        "contrast": round(float(contrast), 2),
        "r": int(r), "g": int(g), "b": int(b),
        "y": int(y), "u": int(u), "v": int(v),
        "gauss": int(gauss_k), "median": int(median_k),
        "bilateral": int(bilateral_d), "sharpen": round(float(sharpen_val), 2),
        "effect": effect,
    }
    preset = {k: val for k, val in current.items() if val != DEFAULTS[k]}
    json_str = json.dumps(preset, ensure_ascii=False)

    tags = []
    if current["r"] != 0 or current["g"] != 0 or current["b"] != 0:
        if current["r"] == current["g"] == current["b"]:
            tags.append(f"`亮度 (R/G/B同步): {current['r']:+d}`")
        else:
            avg_b = round((current["r"] + current["g"] + current["b"]) / 3)
            tags.append(f"`亮度(均): {avg_b:+d}`")
            tags.append(f"`R: {current['r']:+d}`")
            tags.append(f"`G: {current['g']:+d}`")
            tags.append(f"`B: {current['b']:+d}`")

    if current["contrast"] != 1.0:
        tags.append(f"`對比: {current['contrast']}x`")
    if current["y"] != 0:
        tags.append(f"`Y: {current['y']:+d}`")
    if current["u"] != 0:
        tags.append(f"`U: {current['u']:+d}`")
    if current["v"] != 0:
        tags.append(f"`V: {current['v']:+d}`")
    if current["gauss"] > 0:
        tags.append(f"`高斯模糊: {current['gauss']}`")
    if current["median"] > 0:
        tags.append(f"`中值濾波: {current['median']}`")
    if current["bilateral"] > 0:
        tags.append(f"`雙邊濾波: {current['bilateral']}`")
    if current["sharpen"] > 0:
        tags.append(f"`銳化: {current['sharpen']}`")
    if current["effect"] != "無":
        tags.append(f"`特效: {current['effect']}`")

    summary_md = "**目前變動項目**：尚無調整（原圖狀態）" if not tags else "**目前變動項目**：" + " · ".join(tags)
    return summary_md, json_str


def render_outputs(image, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    orig_rgb = normalize_rgb(image)
    proc_rgb = apply_pipeline(orig_rgb, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    diff_img = make_error_heatmap(orig_rgb, proc_rgb, gain=4.0) if orig_rgb is not None else None
    hist_img = draw_histogram(proc_rgb)
    stats_md = build_channel_stats_md(orig_rgb, proc_rgb)
    changes_md, json_str = build_changes_and_json(contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    return proc_rgb, diff_img, hist_img, stats_md, changes_md, json_str


def on_brightness_release(image, brightness, prev_b, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    delta = int(brightness) - int(prev_b)
    new_r = int(np.clip(r + delta, -100, 100))
    new_g = int(np.clip(g + delta, -100, 100))
    new_b = int(np.clip(b + delta, -100, 100))
    new_prev_b = int(brightness)
    res = render_outputs(image, contrast, new_r, new_g, new_b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    return (new_r, new_g, new_b, new_prev_b) + res


def on_rgb_release(image, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    avg_b = int(np.clip(round((r + g + b) / 3), -100, 100))
    res = render_outputs(image, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    return (avg_b, avg_b) + res


def apply_preset_json(image, json_text):
    try:
        raw = (json_text or "").strip()
        data = json.loads(raw) if raw else {}
        if not isinstance(data, dict):
            raise ValueError("格式必須為 JSON 物件")
    except Exception:
        return (*(gr.update() for _ in range(20)), "❌ 參數格式錯誤，請確認貼上的是完整的 `{ ... }` 參數代碼。")

    cfg = DEFAULTS.copy()
    if "brightness" in data and not any(k in data for k in ("r", "g", "b")):
        b_val = int(np.clip(float(data["brightness"]), -100, 100))
        cfg["r"] = cfg["g"] = cfg["b"] = b_val

    cfg["contrast"] = round(float(np.clip(float(data.get("contrast", cfg["contrast"])), 0.1, 3.0)), 1)
    for ch in ("r", "g", "b", "y", "u", "v"):
        cfg[ch] = int(np.clip(float(data.get(ch, cfg[ch])), -100, 100))
    cfg["gauss"] = int(np.clip(float(data.get("gauss", cfg["gauss"])), 0, 15))
    cfg["median"] = int(np.clip(float(data.get("median", cfg["median"])), 0, 10))
    cfg["bilateral"] = int(np.clip(float(data.get("bilateral", cfg["bilateral"])), 0, 15))
    cfg["sharpen"] = round(float(np.clip(float(data.get("sharpen", cfg["sharpen"])), 0.0, 3.0)), 1)
    eff = data.get("effect", cfg["effect"])
    cfg["effect"] = eff if eff in EFFECT_CHOICES else "無"

    brightness = int(np.clip(round((cfg["r"] + cfg["g"] + cfg["b"]) / 3), -100, 100))
    res = render_outputs(
        image, cfg["contrast"], cfg["r"], cfg["g"], cfg["b"], cfg["y"], cfg["u"], cfg["v"],
        cfg["gauss"], cfg["median"], cfg["bilateral"], cfg["sharpen"], cfg["effect"]
    )
    return (
        brightness, cfg["r"], cfg["g"], cfg["b"], brightness,
        cfg["contrast"], cfg["y"], cfg["u"], cfg["v"],
        cfg["gauss"], cfg["median"], cfg["bilateral"], cfg["sharpen"],
        cfg["effect"],
        *res,
        "✅ 已成功套用修圖參數！",
    )


def reset_all(image):
    res = render_outputs(image, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, "無")
    return (
        0, 0, 0, 0, 0,
        1.0, 0, 0, 0,
        0, 0, 0, 0.0,
        "無",
        *res,
        "🔄 已重置所有參數。",
    )


# =====================================================================
# Part 3: Tab 2 — VCDemo Quantization, VQ, Chroma Subsampling & Bit-Plane
# =====================================================================
def compute_quantizer_levels(gray, method, n_bits):
    L = 1 << int(n_bits)
    if method == "均勻量化 (Uniform PCM)":
        step = 256.0 / L
        thresholds = np.array([i * step for i in range(1, L)], dtype=np.float64)
        levels = np.array([(i + 0.5) * step for i in range(L)], dtype=np.float64)
        return thresholds, levels

    if method == "μ-Law 非均勻壓擴量化":
        mu = 255.0
        # Normalized [-1, 1] -> compand -> uniform quantize -> expand
        u_edges = np.linspace(-1.0, 1.0, L + 1)
        u_mids = 0.5 * (u_edges[:-1] + u_edges[1:])
        def inv_mu(y):
            return np.sign(y) * (1.0 / mu) * ((1.0 + mu) ** np.abs(y) - 1.0)
        thresholds = (inv_mu(u_edges[1:-1]) + 1.0) * 127.5
        levels = (inv_mu(u_mids) + 1.0) * 127.5
        return thresholds, np.clip(levels, 0.0, 255.0)

    # Lloyd-Max optimal non-uniform quantizer
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten().astype(np.float64)
    xs = np.arange(256, dtype=np.float64)
    levels = np.linspace(255.0 / (2 * L), 255.0 - 255.0 / (2 * L), L)
    for _ in range(30):
        thresholds = 0.5 * (levels[:-1] + levels[1:])
        edges = np.concatenate(([0.0], thresholds, [256.0]))
        new_levels = levels.copy()
        for i in range(L):
            lo, hi = int(np.ceil(edges[i])), int(np.ceil(edges[i + 1]))
            lo = max(0, min(255, lo))
            hi = max(lo, min(256, hi))
            w_sum = np.sum(hist[lo:hi])
            if w_sum > 0:
                new_levels[i] = np.sum(xs[lo:hi] * hist[lo:hi]) / w_sum
            else:
                new_levels[i] = 0.5 * (edges[i] + edges[i + 1])
        if np.max(np.abs(new_levels - levels)) < 1e-3:
            levels = new_levels
            break
        levels = new_levels
    thresholds = 0.5 * (levels[:-1] + levels[1:])
    return thresholds, np.clip(levels, 0.0, 255.0)


def apply_scalar_quant_core(gray, method, n_bits, use_dither=False):
    thresholds, levels = compute_quantizer_levels(gray, method, n_bits)
    if not use_dither:
        idx = np.digitize(gray.astype(np.float64), thresholds)
        rec = np.clip(np.round(levels[idx]), 0, 255).astype(np.uint8)
        return rec, thresholds, levels

    # Floyd-Steinberg error diffusion dithering
    buf = gray.astype(np.float64).copy()
    h, w = buf.shape
    for r in range(h):
        for c in range(w):
            old_val = buf[r, c]
            idx = int(np.searchsorted(thresholds, old_val))
            new_val = levels[idx]
            buf[r, c] = new_val
            err = old_val - new_val
            if c + 1 < w:
                buf[r, c + 1] += err * (7.0 / 16.0)
            if r + 1 < h:
                if c > 0:
                    buf[r + 1, c - 1] += err * (3.0 / 16.0)
                buf[r + 1, c] += err * (5.0 / 16.0)
                if c + 1 < w:
                    buf[r + 1, c + 1] += err * (1.0 / 16.0)
    return np.clip(np.round(buf), 0, 255).astype(np.uint8), thresholds, levels


def draw_quant_transfer_plot(gray, thresholds, levels):
    h, w = 260, 320
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 38, 16, 26, 28
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    # Grid & axes
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (65, 65, 75), 1)
    cv2.line(canvas, (pad_l, pad_t + ph), (pad_l + pw, pad_t), (60, 60, 70), 1, cv2.LINE_AA)

    # Background pixel histogram
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    h_max = float(np.max(hist)) if np.max(hist) > 0 else 1.0
    for i in range(256):
        x = pad_l + int(i / 255.0 * pw)
        bh = int((hist[i] / h_max) * (ph * 0.65))
        cv2.line(canvas, (x, pad_t + ph - 1), (x, pad_t + ph - 1 - bh), (52, 68, 95), 1)

    # Staircase transfer curve
    xs = np.arange(256, dtype=np.float64)
    idx = np.digitize(xs, thresholds)
    ys = levels[idx]
    pts = []
    for x_v, y_v in zip(xs, ys):
        px = pad_l + int(x_v / 255.0 * pw)
        py = pad_t + ph - int(y_v / 255.0 * ph)
        pts.append([px, py])
    pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [pts_arr], False, (95, 225, 185), 2, cv2.LINE_AA)

    cv2.putText(canvas, "Quantizer Transfer Curve & Hist", (pad_l, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 235, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "0", (pad_l - 12, pad_t + ph + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 165, 175), 1)
    cv2.putText(canvas, "255", (pad_l + pw - 20, pad_t + ph + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 165, 175), 1)
    cv2.putText(canvas, "In", (pad_l + pw // 2 - 6, pad_t + ph + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1)
    cv2.putText(canvas, "Out", (4, pad_t + ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1)
    return canvas


def run_scalar_quant(image, method, n_bits, use_dither):
    if image is None:
        return None, None, None, None, "請先上傳圖片或點擊「載入測試圖」。"
    gray = to_gray_u8(image, size=256)
    rec, thresholds, levels = apply_scalar_quant_core(gray, method, int(n_bits), bool(use_dither))
    err_map = make_error_heatmap(gray, rec, gain=6.0)
    curve = draw_quant_transfer_plot(gray, thresholds, levels)

    mse = calc_mse(gray, rec)
    psnr = calc_psnr(gray, rec)
    ssim = calc_ssim(gray, rec)
    h_orig = calc_entropy(gray)
    h_rec = calc_entropy(rec)
    bpp = float(n_bits)
    cr = 8.0 / bpp

    md = (
        f"### 量化分析結果（{method}，{int(n_bits)} bits / {1 << int(n_bits)} 階）\n"
        f"| 指標 | 數值 | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **固定位元率 (Bitrate)** | `{bpp:.2f} bpp` | 壓縮比 `{cr:.2f} : 1` |\n"
        f"| **原圖熵值 / 量化後熵值** | `{h_orig:.3f}` → `{h_rec:.3f} bpp` | 搭配熵編碼可再省位元 |\n"
        f"| **MSE / PSNR** | `{mse:.2f}` / **`{fmt_psnr(psnr)}`** | 失真越低 PSNR 越高 |\n"
        f"| **SSIM 結構相似度** | `{ssim:.4f}` | 越接近 1.0 視覺越逼真 |"
    )
    return gray, rec, err_map, curve, md


def run_vq(image, block_size_str, codebook_size):
    if image is None:
        return None, None, None, "請先上傳圖片或點擊「載入測試圖」。"
    b = 2 if block_size_str == "2×2" else 4
    k = int(codebook_size)
    gray = to_gray_u8(image, size=256)
    h, w = gray.shape
    blocks = gray.reshape(h // b, b, w // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b).astype(np.float32)

    k = min(k, len(blocks))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _, labels, centers = cv2.kmeans(blocks, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    rec_blocks = np.clip(np.round(centers[labels.flatten()]), 0, 255).astype(np.uint8)
    rec = rec_blocks.reshape(h // b, w // b, b, b).transpose(0, 2, 1, 3).reshape(h, w)
    err_map = make_error_heatmap(gray, rec, gain=6.0)

    # Render Codebook tile visualization
    cols = int(math.ceil(math.sqrt(k)))
    rows = int(math.ceil(k / cols))
    tile = 24
    pad = 2
    cb_vis = np.full((rows * (tile + pad) + pad, cols * (tile + pad) + pad, 3), 30, dtype=np.uint8)
    # Sort codevectors by mean brightness for cleaner visual layout
    order = np.argsort(np.mean(centers, axis=1))
    for idx, c_idx in enumerate(order):
        rr, cc = divmod(idx, cols)
        patch = np.clip(np.round(centers[c_idx]), 0, 255).astype(np.uint8).reshape(b, b)
        patch_big = cv2.resize(patch, (tile, tile), interpolation=cv2.INTER_NEAREST)
        y0, x0 = pad + rr * (tile + pad), pad + cc * (tile + pad)
        cb_vis[y0:y0 + tile, x0:x0 + tile] = cv2.cvtColor(patch_big, cv2.COLOR_GRAY2RGB)

    psnr = calc_psnr(gray, rec)
    ssim = calc_ssim(gray, rec)
    index_bpp = math.log2(k) / (b * b)
    index_entropy_bpp = calc_entropy(labels.flatten()) / (b * b)
    cr = 8.0 / index_bpp

    md = (
        f"### 向量量化 VQ（LBG / K-Means，區塊 `{b}×{b}`，碼本大小 `K={k}`）\n"
        f"- **理論索引位元率**：`{index_bpp:.3f} bpp`（壓縮比 `{cr:.2f} : 1`）\n"
        f"- **索引熵值估計位元率**：`{index_entropy_bpp:.3f} bpp`\n"
        f"- **PSNR**：`{fmt_psnr(psnr)}` ｜ **SSIM**：`{ssim:.4f}`\n"
        f"- **說明**：每個 `{b}×{b}` 像素區塊只存一個碼本編號（`{math.log2(k):.1f}` bits），右側即為訓練出的所有碼字（Codewords）。"
    )
    return rec, cb_vis, err_map, md


def run_chroma_subsampling(image, mode):
    if image is None:
        return None, None, None, "請先上傳彩色圖片或點擊「載入測試圖」。"
    rgb = cv2.resize(normalize_rgb(image), (256, 256), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y_ch, cr, cb = cv2.split(ycrcb)

    h, w = y_ch.shape
    if mode == "4:4:4 (無次取樣)":
        cr_sub, cb_sub = cr, cb
        bw_ratio = 1.0
    elif mode == "4:2:2 (水平減半)":
        cr_sub = cv2.resize(cv2.resize(cr, (w // 2, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        cb_sub = cv2.resize(cv2.resize(cb, (w // 2, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        bw_ratio = 2.0 / 3.0
    elif mode == "4:2:0 (水平與垂直皆減半)":
        cr_sub = cv2.resize(cv2.resize(cr, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        cb_sub = cv2.resize(cv2.resize(cb, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        bw_ratio = 0.5
    else:  # 4:1:1
        cr_sub = cv2.resize(cv2.resize(cr, (w // 4, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        cb_sub = cv2.resize(cv2.resize(cb, (w // 4, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        bw_ratio = 0.5

    rec = cv2.cvtColor(cv2.merge([y_ch, cr_sub, cb_sub]), cv2.COLOR_YCrCb2RGB)
    err_map = make_error_heatmap(rgb, rec, gain=8.0)

    # Combine Y, Cb, Cr planes side-by-side (visualized in color)
    mid = np.full_like(y_ch, 128)
    y_vis = cv2.cvtColor(y_ch, cv2.COLOR_GRAY2RGB)
    cb_vis = cv2.cvtColor(cv2.merge([mid, mid, cb_sub]), cv2.COLOR_YCrCb2RGB)
    cr_vis = cv2.cvtColor(cv2.merge([mid, cr_sub, mid]), cv2.COLOR_YCrCb2RGB)
    strip = np.hstack([
        cv2.resize(y_vis, (160, 160)),
        cv2.resize(cb_vis, (160, 160)),
        cv2.resize(cr_vis, (160, 160)),
    ])
    cv2.putText(strip, "Y (Luma)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(strip, "Cb (Blue-Diff)", (168, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(strip, "Cr (Red-Diff)", (328, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    psnr = calc_psnr(rgb, rec)
    ssim = calc_ssim(rgb, rec)
    md = (
        f"### 色度次取樣分析（`{mode}`）\n"
        f"- **頻寬節省**：僅需原始 RGB 資料量的 **`{bw_ratio * 100:.1f}%`**（相當於 `{24 * bw_ratio:.1f} bpp`，壓縮比 `{1.0 / bw_ratio:.2f} : 1`）\n"
        f"- **重建畫質**：PSNR `{fmt_psnr(psnr)}` ｜ SSIM `{ssim:.4f}`\n"
        f"- **人眼特性**：人類視覺對明度 `Y` 敏感、對色度 `Cb/Cr` 較鈍，因此 `4:2:0` 省下一半資料量仍幾乎看不出失真。"
    )
    return rec, err_map, strip, md


def run_bitplanes(image, code_mode):
    if image is None:
        return None, "請先上傳圖片或點擊「載入測試圖」。"
    gray = to_gray_u8(image, size=256)
    src = gray ^ (gray >> 1) if code_mode == "格雷碼 (Gray Code)" else gray

    tiles = []
    ent_rows = []
    for bit in range(7, -1, -1):
        plane = ((src >> bit) & 1).astype(np.uint8)
        ent = calc_entropy(plane)
        ent_rows.append((bit, ent))
        vis = cv2.resize(plane * 255, (140, 140), interpolation=cv2.INTER_NEAREST)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_GRAY2RGB)
        cv2.rectangle(vis_rgb, (0, 0), (139, 22), (25, 30, 45), -1)
        tag = f"Bit {bit} (MSB)" if bit == 7 else (f"Bit {bit} (LSB)" if bit == 0 else f"Bit {bit}")
        cv2.putText(vis_rgb, f"{tag} H={ent:.2f}", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (120, 235, 200), 1, cv2.LINE_AA)
        tiles.append(vis_rgb)

    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    total_ent = sum(e for _, e in ent_rows)
    md = (
        f"### 位元平面切片（{code_mode}）\n"
        f"- **各平面熵值總和**：`{total_ent:.3f} bpp`（高位元平面具高度空間相關性，低位元趨近隨機雜訊）\n"
        f"- 切換至 **Gray Code** 通常可觀察到高位元平面的邊緣較少、較平滑，更利於遊程編碼（RLE）。"
    )
    return grid, md


# =====================================================================
# Part 4: Tab 3 — VCDemo Predictive Coding (Closed-Loop DPCM)
# =====================================================================
def dpcm_core(gray, predictor, n_bits, step_size):
    h, w = gray.shape
    x = gray.astype(np.float64)
    rec = np.zeros((h, w), dtype=np.float64)
    pred_img = np.zeros((h, w), dtype=np.float64)
    raw_err = np.zeros((h, w), dtype=np.float64)
    q_indices = np.zeros((h, w), dtype=np.int32)

    delta = max(1.0, float(step_size))
    n_b = int(n_bits)
    max_q = (1 << (n_b - 1)) - 1
    min_q = -(1 << (n_b - 1))

    for r in range(h):
        for c in range(w):
            if r == 0 and c == 0:
                p = 128.0
            elif r == 0:
                p = rec[r, c - 1]
            elif c == 0:
                p = rec[r - 1, c]
            else:
                a = rec[r, c - 1]
                b = rec[r - 1, c]
                cc = rec[r - 1, c - 1]
                if predictor == "1D 左鄰像素 (A)":
                    p = a
                elif predictor == "1D 上鄰像素 (B)":
                    p = b
                elif predictor == "2D 平均預測 ((A+B)/2)":
                    p = 0.5 * (a + b)
                elif predictor == "2D 平面預測 (A+B-C)":
                    p = min(255.0, max(0.0, a + b - cc))
                else:  # JPEG-LS MED
                    if cc >= max(a, b):
                        p = min(a, b)
                    elif cc <= min(a, b):
                        p = max(a, b)
                    else:
                        p = a + b - cc

            pred_img[r, c] = p
            e = x[r, c] - p
            raw_err[r, c] = e
            qi = int(round(e / delta))
            if qi > max_q:
                qi = max_q
            elif qi < min_q:
                qi = min_q
            q_indices[r, c] = qi
            val = p + qi * delta
            rec[r, c] = 0.0 if val < 0.0 else (255.0 if val > 255.0 else val)

    return (
        np.clip(np.round(pred_img), 0, 255).astype(np.uint8),
        raw_err,
        q_indices,
        np.clip(np.round(rec), 0, 255).astype(np.uint8),
    )


def draw_dpcm_hist_comparison(gray, raw_err):
    h, w = 220, 512
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 30, 14, 28, 26
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    # Left half: Original [0..255], Right half: Residual [-128..127]
    hist_o = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    err_shifted = np.clip(np.round(raw_err + 128.0), 0, 255).astype(np.uint8)
    hist_e = cv2.calcHist([err_shifted], [0], None, [256], [0, 256]).flatten()

    max_o = float(np.max(hist_o)) or 1.0
    max_e = float(np.max(hist_e)) or 1.0
    xs = np.linspace(pad_l, pad_l + pw, 256).astype(np.int32)

    pts_o = np.column_stack((xs, (pad_t + ph - (hist_o / max_o) * ph).astype(np.int32))).reshape((-1, 1, 2))
    pts_e = np.column_stack((xs, (pad_t + ph - (hist_e / max_e) * ph).astype(np.int32))).reshape((-1, 1, 2))

    cv2.line(canvas, (pad_l + pw // 2, pad_t), (pad_l + pw // 2, pad_t + ph), (65, 65, 80), 1)
    cv2.polylines(canvas, [pts_o], False, (100, 175, 255), 2, cv2.LINE_AA)
    cv2.polylines(canvas, [pts_e], False, (255, 130, 95), 2, cv2.LINE_AA)

    cv2.putText(canvas, "Original Hist [0..255]", (pad_l, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 175, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "DPCM Residual Hist [-128..+127] (Laplacian Peak)", (pad_l + 185, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 130, 95), 1, cv2.LINE_AA)
    cv2.putText(canvas, "0 / -128", (pad_l, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 160, 170), 1)
    cv2.putText(canvas, "128 / 0", (pad_l + pw // 2 - 22, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 160, 170), 1)
    cv2.putText(canvas, "255 / +127", (pad_l + pw - 62, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 160, 170), 1)
    return canvas


def run_dpcm(image, predictor, n_bits, step_size):
    if image is None:
        return None, None, None, None, None, "請先上傳圖片或點擊「載入測試圖」。"
    gray = to_gray_u8(image, size=256)
    pred_img, raw_err, q_idx, rec = dpcm_core(gray, predictor, int(n_bits), float(step_size))

    res_vis = np.clip(np.round(raw_err * 2.0 + 128.0), 0, 255).astype(np.uint8)
    err_map = make_error_heatmap(gray, rec, gain=6.0)
    hist_plot = draw_dpcm_hist_comparison(gray, raw_err)

    h_orig = calc_entropy(gray)
    h_raw_res = calc_entropy(np.round(raw_err).astype(np.int32))
    h_q_idx = calc_entropy(q_idx)
    psnr = calc_psnr(gray, rec)
    ssim = calc_ssim(gray, rec)

    md = (
        f"### 閉迴路 DPCM 預測編碼分析（{predictor}，量化 `{int(n_bits)} bits`，步階 `Δ={float(step_size):.1f}`）\n"
        f"| 指標 | 數值 | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **原圖熵值 H(x)** | `{h_orig:.3f} bpp` | 像素分布較分散 |\n"
        f"| **未量化殘差熵值 H(e)** | `{h_raw_res:.3f} bpp` | 預測後能量高度集中在 0 附近 |\n"
        f"| **量化後索引熵值 H(q)** | **`{h_q_idx:.3f} bpp`** | 實際配合熵編碼所需位元率（固定位元率為 `{int(n_bits):.1f} bpp`） |\n"
        f"| **重建畫質 PSNR / SSIM** | **`{fmt_psnr(psnr)}`** / `{ssim:.4f}` | 若 `Δ` 太小且位元數不足，邊緣會出現「斜率過載 (Slope Overload)」 |"
    )
    return pred_img, res_vis, rec, err_map, hist_plot, md


# =====================================================================
# Part 5: Tab 4 — VCDemo Transform Coding (DCT / WHT / Haar) & JPEG
# =====================================================================
def build_transform_matrix(kind, n):
    if kind == "2D-DCT (離散餘弦轉換)":
        mat = np.zeros((n, n), dtype=np.float32)
        for u in range(n):
            alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
            for x in range(n):
                mat[u, x] = alpha * math.cos(((2 * x + 1) * u * math.pi) / (2.0 * n))
        return mat

    if kind == "Walsh-Hadamard (WHT)":
        h = np.array([[1.0]], dtype=np.float32)
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        # Order rows by sequency (number of sign changes)
        seq = [int(np.sum(np.diff(np.sign(row)) != 0)) for row in h]
        order = np.argsort(seq)
        return (h[order] / math.sqrt(n)).astype(np.float32)

    # Orthonormal Haar matrix
    mat = np.zeros((n, n), dtype=np.float32)
    mat[0, :] = 1.0 / math.sqrt(n)
    row_idx = 1
    stages = int(math.log2(n))
    for p in range(stages):
        span = n // (1 << p)
        half = span // 2
        amp = 1.0 / math.sqrt(span)
        for q in range(1 << p):
            start = q * span
            mat[row_idx, start:start + half] = amp
            mat[row_idx, start + half:start + span] = -amp
            row_idx += 1
    return mat


def zigzag_indices(n):
    coords = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            r_start = min(s, n - 1)
            r_end = max(0, s - n + 1)
            for r in range(r_start, r_end - 1, -1):
                coords.append((r, s - r))
        else:
            c_start = min(s, n - 1)
            c_end = max(0, s - n + 1)
            for c in range(c_start, c_end - 1, -1):
                coords.append((s - c, c))
    return coords


def jpeg_scaled_qtable(base_q, quality):
    q = int(np.clip(quality, 1, 100))
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    qt = np.floor((base_q * scale + 50.0) / 100.0)
    return np.clip(qt, 1.0, 255.0).astype(np.float32)


def transform_plane(plane_u8, T, n, mode, keep_k, thresh, q_table=None):
    h, w = plane_u8.shape
    bh, bw = h // n, w // n
    src = plane_u8[:bh * n, :bw * n].astype(np.float32) - 128.0
    blocks = src.reshape(bh, n, bw, n).transpose(0, 2, 1, 3)  # (bh, bw, n, n)

    coeffs = T @ blocks @ T.T

    if mode == "JPEG 量化表模式":
        qt = q_table if q_table is not None else np.ones((n, n), dtype=np.float32)
        if qt.shape[0] != n:
            qt = cv2.resize(qt, (n, n), interpolation=cv2.INTER_LINEAR)
        q_coeffs = np.round(coeffs / qt)
        coeffs_mod = q_coeffs * qt
        quant_symbols = q_coeffs.astype(np.int32)
    elif mode == "區域保留 (Zonal Zigzag 前 K 項)":
        mask = np.zeros((n, n), dtype=np.float32)
        zz = zigzag_indices(n)
        for r, c in zz[:min(int(keep_k), n * n)]:
            mask[r, c] = 1.0
        coeffs_mod = coeffs * mask
        quant_symbols = np.round(coeffs_mod).astype(np.int32)
    else:  # Threshold Coding
        coeffs_mod = np.where(np.abs(coeffs) >= float(thresh), coeffs, 0.0)
        quant_symbols = np.round(coeffs_mod).astype(np.int32)

    rec_blocks = T.T @ coeffs_mod @ T
    rec = rec_blocks.transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    rec_u8 = np.clip(np.round(rec + 128.0), 0, 255).astype(np.uint8)

    spec_orig = coeffs.transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    spec_mod = coeffs_mod.transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    nz_ratio = float(np.count_nonzero(quant_symbols)) / quant_symbols.size
    est_bpp = calc_entropy(quant_symbols)
    return rec_u8, spec_orig, spec_mod, nz_ratio, est_bpp


def render_basis_grid(T, n):
    cell = max(16, 192 // n)
    pad = 2
    out_sz = n * (cell + pad) + pad
    canvas = np.full((out_sz, out_sz, 3), 32, dtype=np.uint8)
    for u in range(n):
        for v in range(n):
            basis = np.outer(T[u], T[v])
            bmin, bmax = float(basis.min()), float(basis.max())
            if bmax - bmin > 1e-8:
                norm = ((basis - bmin) / (bmax - bmin) * 255.0).astype(np.uint8)
            else:
                norm = np.full((n, n), 128, dtype=np.uint8)
            tile = cv2.resize(norm, (cell, cell), interpolation=cv2.INTER_NEAREST)
            y0, x0 = pad + u * (cell + pad), pad + v * (cell + pad)
            canvas[y0:y0 + cell, x0:x0 + cell] = cv2.cvtColor(tile, cv2.COLOR_GRAY2RGB)
    return canvas


def vis_spectrum(arr):
    mag = np.log1p(np.abs(arr))
    mx = float(np.max(mag))
    if mx == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip(mag / mx * 255.0, 0, 255).astype(np.uint8)


def run_transform_coding(image, tc_type, block_size_str, mode, keep_k, thresh, jpeg_q, color_mode):
    if image is None:
        return (None,) * 5 + ("請先上傳圖片或點擊「載入測試圖」。",)

    n = int(block_size_str.split("×")[0])
    T = build_transform_matrix(tc_type, n)
    basis_vis = render_basis_grid(T, n)

    if color_mode == "彩色 JPEG 模擬 (YCbCr 4:2:0)":
        rgb = cv2.resize(normalize_rgb(image), (256, 256), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        y_ch, cr, cb = cv2.split(ycrcb)
        ql = jpeg_scaled_qtable(JPEG_Q_LUMA, jpeg_q)
        qc = jpeg_scaled_qtable(JPEG_Q_CHROMA, jpeg_q)

        # Subsample chroma 4:2:0 before block transform
        cr_half = cv2.resize(cr, (128, 128), interpolation=cv2.INTER_AREA)
        cb_half = cv2.resize(cb, (128, 128), interpolation=cv2.INTER_AREA)

        y_rec, s_orig, s_mod, nz_y, bpp_y = transform_plane(y_ch, T, n, mode, keep_k, thresh, ql)
        cr_rec_h, _, _, nz_cr, bpp_cr = transform_plane(cr_half, T, n, mode, keep_k, thresh, qc)
        cb_rec_h, _, _, nz_cb, bpp_cb = transform_plane(cb_half, T, n, mode, keep_k, thresh, qc)

        cr_rec = cv2.resize(cr_rec_h, (256, 256), interpolation=cv2.INTER_LINEAR)
        cb_rec = cv2.resize(cb_rec_h, (256, 256), interpolation=cv2.INTER_LINEAR)
        rec = cv2.cvtColor(cv2.merge([y_rec, cr_rec, cb_rec]), cv2.COLOR_YCrCb2RGB)
        orig_ref = rgb
        nz_ratio = (nz_y + 0.25 * nz_cr + 0.25 * nz_cb) / 1.5
        est_bpp = bpp_y + 0.25 * bpp_cr + 0.25 * bpp_cb
        orig_bpp = 24.0
    else:
        gray = to_gray_u8(image, size=256)
        ql = jpeg_scaled_qtable(JPEG_Q_LUMA, jpeg_q)
        rec, s_orig, s_mod, nz_ratio, est_bpp = transform_plane(gray, T, n, mode, keep_k, thresh, ql)
        orig_ref = gray
        orig_bpp = 8.0

    err_map = make_error_heatmap(orig_ref, rec, gain=6.0)
    psnr = calc_psnr(orig_ref, rec)
    ssim = calc_ssim(orig_ref, rec)
    cr_est = orig_bpp / max(est_bpp, 1e-4)

    md = (
        f"### 轉換編碼分析（{tc_type}，區塊 `{n}×{n}`，{mode}）\n"
        f"| 指標 | 數值 | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **非零係數保留比例** | **`{nz_ratio * 100:.2f}%`** | 丟棄 `{(1.0 - nz_ratio) * 100:.2f}%` 高頻/細微係數 |\n"
        f"| **估計位元率 (Entropy)** | **`{est_bpp:.3f} bpp`** | 估計壓縮比 `{cr_est:.2f} : 1` |\n"
        f"| **重建畫質 PSNR / SSIM** | **`{fmt_psnr(psnr)}`** / `{ssim:.4f}` | 右下圖可觀察 `{n}×{n}` 正交基底函數 |"
    )
    return rec, err_map, vis_spectrum(s_orig), vis_spectrum(s_mod), basis_vis, md


# =====================================================================
# Part 6: Tab 5 — VCDemo Multi-Level Wavelet / Subband Coding (DWT)
# =====================================================================
def _shift_left_dup(a):
    return np.concatenate([a[1:], a[-1:]], axis=0)


def _shift_right_dup(a):
    return np.concatenate([a[:1], a[:-1]], axis=0)


def dwt1d_fwd(x, wv_type):
    even = x[0::2].astype(np.float64)
    odd = x[1::2].astype(np.float64)
    if wv_type == "Haar 小波":
        s = (even + odd) / math.sqrt(2.0)
        d = (odd - even) / math.sqrt(2.0)
        return np.concatenate([s, d], axis=0)

    if wv_type == "CDF 5/3 (JPEG2000 無失真)":
        d = odd - 0.5 * (even + _shift_left_dup(even))
        s = even + 0.25 * (_shift_right_dup(d) + d)
        return np.concatenate([s * math.sqrt(2.0), d / math.sqrt(2.0)], axis=0)

    # CDF 9/7 (JPEG2000 Lossy Lifting)
    alpha, beta, gamma, delta = -1.586134342, -0.05298011854, 0.8829110762, 0.4435068522
    scale = 1.1496043988602418  # orthonormal DC gain = sqrt(2)
    d = odd + alpha * (even + _shift_left_dup(even))
    s = even + beta * (_shift_right_dup(d) + d)
    d = d + gamma * (s + _shift_left_dup(s))
    s = s + delta * (_shift_right_dup(d) + d)
    return np.concatenate([s * scale, d / scale], axis=0)


def dwt1d_inv(coeff, wv_type):
    half = coeff.shape[0] // 2
    s = coeff[:half].astype(np.float64)
    d = coeff[half:].astype(np.float64)

    if wv_type == "Haar 小波":
        even = (s - d) / math.sqrt(2.0)
        odd = (s + d) / math.sqrt(2.0)
    elif wv_type == "CDF 5/3 (JPEG2000 無失真)":
        s = s / math.sqrt(2.0)
        d = d * math.sqrt(2.0)
        even = s - 0.25 * (_shift_right_dup(d) + d)
        odd = d + 0.5 * (even + _shift_left_dup(even))
    else:
        alpha, beta, gamma, delta = -1.586134342, -0.05298011854, 0.8829110762, 0.4435068522
        scale = 1.1496043988602418
        s = s / scale
        d = d * scale
        s = s - delta * (_shift_right_dup(d) + d)
        d = d - gamma * (s + _shift_left_dup(s))
        even = s - beta * (_shift_right_dup(d) + d)
        odd = d - alpha * (even + _shift_left_dup(even))

    out = np.empty_like(coeff, dtype=np.float64)
    out[0::2] = even
    out[1::2] = odd
    return out


def dwt2d_fwd(img_f64, levels, wv_type):
    out = img_f64.copy()
    h, w = out.shape
    for _ in range(levels):
        sub = out[:h, :w]
        # Columns then rows (axis=0 works directly on 2D array!)
        tmp = dwt1d_fwd(sub, wv_type)
        out[:h, :w] = dwt1d_fwd(tmp.T, wv_type).T
        h //= 2
        w //= 2
    return out


def dwt2d_inv(coeff_f64, levels, wv_type):
    out = coeff_f64.copy()
    h0, w0 = out.shape
    sizes = [(h0 // (1 << lv), w0 // (1 << lv)) for lv in range(levels - 1, -1, -1)]
    for h, w in sizes:
        sub = out[:h, :w]
        tmp = dwt1d_inv(sub.T, wv_type).T
        out[:h, :w] = dwt1d_inv(tmp, wv_type)
    return out


def visualize_dwt_pyramid(coeff, levels):
    h, w = coeff.shape
    vis = np.zeros((h, w), dtype=np.uint8)
    ll_h, ll_w = h // (1 << levels), w // (1 << levels)

    # LL subband normalized linearly
    ll = coeff[:ll_h, :ll_w]
    lmin, lmax = float(ll.min()), float(ll.max())
    vis[:ll_h, :ll_w] = np.clip((ll - lmin) / max(lmax - lmin, 1e-6) * 255.0, 0, 255).astype(np.uint8)

    # Detail subbands normalized with log magnitude
    ch, cw = h, w
    for _ in range(levels):
        hh, hw = ch // 2, cw // 2
        for sl in (
            (slice(0, hh), slice(hw, cw)),
            (slice(hh, ch), slice(0, hw)),
            (slice(hh, ch), slice(hw, cw)),
        ):
            band = np.log1p(np.abs(coeff[sl]))
            mx = float(band.max()) or 1.0
            vis[sl] = np.clip(band / mx * 255.0, 0, 255).astype(np.uint8)
        ch, cw = hh, hw

    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_GRAY2RGB)
    # Draw crisp subband dividers
    ch, cw = h, w
    for _ in range(levels):
        hh, hw = ch // 2, cw // 2
        cv2.line(vis_rgb, (hw, 0), (hw, ch), (85, 220, 175), 1)
        cv2.line(vis_rgb, (0, hh), (cw, hh), (85, 220, 175), 1)
        ch, cw = hh, hw
    return vis_rgb


def run_wavelet_coding(image, wv_filter, levels, mode, keep_pct, thresh, q_step):
    if image is None:
        return None, None, None, "請先上傳圖片或點擊「載入測試圖」。"
    gray = to_gray_u8(image, size=256)
    lv = int(levels)
    coeffs = dwt2d_fwd(gray.astype(np.float64), lv, wv_filter)

    if mode == "保留前 P% 最大係數 (SPIHT/EZW 概念)":
        flat_abs = np.abs(coeffs.ravel())
        k = max(1, int(round(flat_abs.size * (float(keep_pct) / 100.0))))
        if k >= flat_abs.size:
            cutoff = 0.0
        else:
            cutoff = float(np.partition(flat_abs, flat_abs.size - k)[flat_abs.size - k])
        mod = np.where(np.abs(coeffs) >= cutoff, coeffs, 0.0)
        q_sym = np.round(mod / 2.0).astype(np.int32)
    elif mode == "硬門檻值修剪 (Hard Threshold)":
        t = float(thresh)
        mod = np.where(np.abs(coeffs) >= t, coeffs, 0.0)
        q_sym = np.round(mod / max(1.0, t / 2.0)).astype(np.int32)
    elif mode == "軟門檻值去噪 (Soft Threshold)":
        t = float(thresh)
        mod = np.sign(coeffs) * np.maximum(np.abs(coeffs) - t, 0.0)
        q_sym = np.round(mod / max(1.0, t / 2.0)).astype(np.int32)
    else:  # Dead-Zone Uniform Quantization (JPEG 2000 style)
        step = max(1.0, float(q_step))
        q_sym = np.trunc(coeffs / step).astype(np.int32)
        mod = np.where(q_sym != 0, (q_sym + 0.5 * np.sign(q_sym)) * step, 0.0)

    rec_f = dwt2d_inv(mod, lv, wv_filter)
    rec = np.clip(np.round(rec_f), 0, 255).astype(np.uint8)
    pyr_vis = visualize_dwt_pyramid(mod, lv)
    err_map = make_error_heatmap(gray, rec, gain=6.0)

    nz_ratio = float(np.count_nonzero(mod)) / mod.size
    est_bpp = calc_entropy(q_sym)
    psnr = calc_psnr(gray, rec)
    ssim = calc_ssim(gray, rec)

    # Energy breakdown of LL vs detail bands
    ll_h = 256 // (1 << lv)
    total_e = float(np.sum(coeffs ** 2)) or 1.0
    ll_e = float(np.sum(coeffs[:ll_h, :ll_h] ** 2)) / total_e * 100.0

    md = (
        f"### 小波 / 次頻帶編碼分析（{wv_filter}，{lv} 層分解，{mode}）\n"
        f"| 指標 | 數值 | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **LL 低頻子帶能量佔比** | `{ll_e:.2f}%` | 絕大部分影像能量集中在左上角 `{ll_h}×{ll_h}` LL 層 |\n"
        f"| **非零係數保留比例** | **`{nz_ratio * 100:.2f}%`** | 相當於壓縮掉 `{(1.0 - nz_ratio) * 100:.2f}%` 的係數 |\n"
        f"| **估計位元率 (Entropy)** | **`{est_bpp:.3f} bpp`** | 估計壓縮比 `{8.0 / max(est_bpp, 1e-4):.2f} : 1` |\n"
        f"| **重建畫質 PSNR / SSIM** | **`{fmt_psnr(psnr)}`** / `{ssim:.4f}` | 小波無區塊效應（Blocking Artifact），高壓縮比下更平滑 |"
    )
    return pyr_vis, rec, err_map, md


# =====================================================================
# Part 7: Tab 6 — Video Motion Estimation (ME/MC), Entropy Lab & R-D Curve
# =====================================================================
def block_matching_me(ref_u8, cur_u8, algo, block_size, search_range, metric):
    h, w = ref_u8.shape
    b = int(block_size)
    p = int(search_range)
    bh, bw = h // b, w // b
    ref = ref_u8[:bh * b, :bw * b].astype(np.float32)
    cur = cur_u8[:bh * b, :bw * b].astype(np.float32)
    H, W = bh * b, bw * b

    # Pad reference frame so all searches are valid
    ref_pad = cv2.copyMakeBorder(ref, p, p, p, p, cv2.BORDER_REPLICATE)
    mv_y = np.zeros((bh, bw), dtype=np.int32)
    mv_x = np.zeros((bh, bw), dtype=np.int32)
    best_cost = np.full((bh, bw), np.inf, dtype=np.float32)
    ops_count = 0

    if algo == "全域搜尋 (Full Search)":
        for dy in range(-p, p + 1):
            for dx in range(-p, p + 1):
                shifted = ref_pad[p + dy:p + dy + H, p + dx:p + dx + W]
                diff = cur - shifted
                if metric == "SAD (絕對差和)":
                    cost_map = np.abs(diff).reshape(bh, b, bw, b).sum(axis=(1, 3))
                else:
                    cost_map = (diff * diff).reshape(bh, b, bw, b).mean(axis=(1, 3))
                better = cost_map < best_cost
                best_cost[better] = cost_map[better]
                mv_y[better] = dy
                mv_x[better] = dx
                ops_count += bh * bw
    else:
        # Three-Step Search (TSS)
        init_step = max(1, 1 << max(0, int(math.ceil(math.log2(max(2, p)))) - 1))
        for br in range(bh):
            r0 = br * b
            for bc in range(bw):
                c0 = bc * b
                cur_blk = cur[r0:r0 + b, c0:c0 + b]
                cy, cx = 0, 0
                step = init_step
                best_c = np.inf
                while step >= 1:
                    best_local_y, best_local_x = cy, cx
                    for oy in (-step, 0, step):
                        for ox in (-step, 0, step):
                            ny, nx = cy + oy, cx + ox
                            if abs(ny) > p or abs(nx) > p:
                                continue
                            ref_blk = ref_pad[p + r0 + ny:p + r0 + ny + b, p + c0 + nx:p + c0 + nx + b]
                            diff = cur_blk - ref_blk
                            c_val = float(np.sum(np.abs(diff))) if metric == "SAD (絕對差和)" else float(np.mean(diff * diff))
                            ops_count += 1
                            if c_val < best_c:
                                best_c = c_val
                                best_local_y, best_local_x = ny, nx
                    cy, cx = best_local_y, best_local_x
                    step //= 2
                mv_y[br, bc] = cy
                mv_x[br, bc] = cx

    # Motion Compensation (reconstruct predicted frame)
    pred = np.zeros((H, W), dtype=np.float32)
    for br in range(bh):
        r0 = br * b
        for bc in range(bw):
            c0 = bc * b
            dy, dx = int(mv_y[br, bc]), int(mv_x[br, bc])
            pred[r0:r0 + b, c0:c0 + b] = ref_pad[p + r0 + dy:p + r0 + dy + b, p + c0 + dx:p + c0 + dx + b]

    pred_u8 = np.clip(np.round(pred), 0, 255).astype(np.uint8)
    return mv_y, mv_x, pred_u8, ops_count


def draw_motion_vectors(base_u8, mv_y, mv_x, block_size):
    vis = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2RGB)
    b = int(block_size)
    bh, bw = mv_y.shape
    for br in range(bh):
        for bc in range(bw):
            cy = br * b + b // 2
            cx = bc * b + b // 2
            dy, dx = int(mv_y[br, bc]), int(mv_x[br, bc])
            if dx == 0 and dy == 0:
                cv2.circle(vis, (cx, cy), 1, (100, 120, 140), -1)
            else:
                # Arrow points from reference position to current block (motion direction = -dx, -dy)
                cv2.arrowedLine(
                    vis, (cx, cy), (cx - dx, cy - dy),
                    (70, 245, 165), 1, tipLength=0.35, line_type=cv2.LINE_AA
                )
    return vis


def run_video_memc(frame1, frame2, algo, block_size_str, search_range, metric, synth_dx, synth_dy):
    if frame1 is None:
        return None, None, None, None, "請先上傳參考影格 $t-1$，或點擊「載入視訊測試影格」。"
    ref = to_gray_u8(frame1, size=256)
    if frame2 is None:
        # Synthesize frame t by translating frame t-1
        M = np.float32([[1, 0, float(synth_dx)], [0, 1, float(synth_dy)]])
        cur = cv2.warpAffine(ref, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        source_note = f"（未上傳影格 t，已自動平移 `dx={int(synth_dx)}, dy={int(synth_dy)}` 合成測試影格）"
    else:
        cur = to_gray_u8(frame2, size=256)
        source_note = ""

    b = int(block_size_str.split("×")[0])
    mv_y, mv_x, pred, ops = block_matching_me(ref, cur, algo, b, int(search_range), metric)

    mv_vis = draw_motion_vectors(cur, mv_y, mv_x, b)
    raw_diff = make_error_heatmap(cur, ref, gain=4.0)
    dfd_diff = make_error_heatmap(cur, pred, gain=4.0)

    psnr_no_mc = calc_psnr(cur, ref)
    psnr_mc = calc_psnr(cur, pred)
    ent_no_mc = calc_entropy(cur.astype(np.int16) - ref.astype(np.int16))
    ent_mc = calc_entropy(cur.astype(np.int16) - pred.astype(np.int16))
    fs_ops = (256 // b) ** 2 * ((2 * int(search_range) + 1) ** 2)
    speedup = fs_ops / max(ops, 1)

    md = (
        f"### 區塊比對動態估測分析（{algo}，區塊 `{b}×{b}`，搜尋範圍 `±{int(search_range)}`）{source_note}\n"
        f"| 項目 | 無動態補償 (直接影格差) | 經動態補償 (MC / DFD) |\n"
        f"| :--- | :---: | :---: |\n"
        f"| **預測畫質 PSNR** | `{fmt_psnr(psnr_no_mc)}` | **`{fmt_psnr(psnr_mc)}`** |\n"
        f"| **殘差圖熵值 (所需位元率)** | `{ent_no_mc:.3f} bpp` | **`{ent_mc:.3f} bpp`** |\n"
        f"| **區塊比對次數** | — | `{ops:,}` 次（相較 Full Search 加速 **`{speedup:.1f}x`**） |"
    )
    return mv_vis, pred, raw_diff, dfd_diff, md


def build_huffman_codes(arr):
    vals, counts = np.unique(arr, return_counts=True)
    if len(vals) == 1:
        return {int(vals[0]): "0"}, {int(vals[0]): int(counts[0])}
    heap = [[int(cnt), [int(val), ""]] for val, cnt in zip(vals, counts)]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] = "0" + pair[1]
        for pair in hi[1:]:
            pair[1] = "1" + pair[1]
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    codes = {val: code for val, code in heap[0][1:]}
    freq_map = {int(v): int(c) for v, c in zip(vals, counts)}
    return codes, freq_map


def calc_rle_bits(binary_plane):
    flat = binary_plane.ravel()
    changes = np.nonzero(np.diff(flat))[0]
    num_runs = len(changes) + 1
    # Estimate 8 bits per run-length counter
    return (num_runs * 8.0) / flat.size


def run_entropy_lab(image):
    if image is None:
        return None, "請先上傳圖片或點擊「載入測試圖」。", ""
    gray = to_gray_u8(image, size=256)
    total_px = gray.size

    # 1. Raw pixel Huffman
    h_raw = calc_entropy(gray)
    codes_raw, freq_raw = build_huffman_codes(gray)
    l_raw = sum(freq_raw[v] * len(codes_raw[v]) for v in freq_raw) / total_px

    # 2. Lossless DPCM Residual (2D Average) Huffman
    _, raw_err, _, _ = dpcm_core(gray, "2D 平均預測 ((A+B)/2)", 8, 1.0)
    err_int = np.round(raw_err).astype(np.int32)
    h_err = calc_entropy(err_int)
    codes_err, freq_err = build_huffman_codes(err_int)
    l_err = sum(freq_err[v] * len(codes_err[v]) for v in freq_err) / total_px

    # 3. MSB Bit-plane RLE (Binary vs Gray Code)
    msb_bin = (gray >> 7) & 1
    msb_gray = ((gray ^ (gray >> 1)) >> 7) & 1
    rle_bin_bpp = calc_rle_bits(msb_bin)
    rle_gray_bpp = calc_rle_bits(msb_gray)

    # Draw probability distribution bar plot
    h, w = 210, 512
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten() / total_px
    mx = float(np.max(hist)) or 1.0
    xs = np.linspace(20, w - 16, 256).astype(np.int32)
    for i in range(256):
        bh = int((hist[i] / mx) * (h - 50))
        cv2.line(canvas, (xs[i], h - 24), (xs[i], h - 24 - bh), (110, 185, 255), 1)
    cv2.putText(canvas, f"Pixel PMF | H(X)={h_raw:.3f} bpp | Huffman L={l_raw:.3f} bpp", (16, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 250), 1, cv2.LINE_AA)

    eff_raw = (h_raw / l_raw * 100.0) if l_raw > 0 else 100.0
    eff_err = (h_err / l_err * 100.0) if l_err > 0 else 100.0

    summary_md = (
        f"### 熵編碼與無失真壓縮比較（256×256 灰階）\n"
        f"| 編碼方式 | 理論熵值 H | 霍夫曼平均碼長 L | 編碼效率 η | 無失真壓縮比 |\n"
        f"| :--- | :---: | :---: | :---: | :---: |\n"
        f"| **原始像素直接 Huffman** | `{h_raw:.3f} bpp` | `{l_raw:.3f} bpp` | `{eff_raw:.2f}%` | `{8.0 / l_raw:.2f} : 1` |\n"
        f"| **DPCM 預測殘差 + Huffman** | **`{h_err:.3f} bpp`** | **`{l_err:.3f} bpp`** | `{eff_err:.2f}%` | **`{8.0 / l_err:.2f} : 1`** |\n\n"
        f"- **MSB 位元平面 RLE 估計**：Binary 碼 `{rle_bin_bpp:.3f} bpp` vs. Gray 碼 `{rle_gray_bpp:.3f} bpp`（越低代表連續相同位元越長）。"
    )

    # Top 12 symbols code table
    top_syms = sorted(freq_raw.items(), key=lambda kv: kv[1], reverse=True)[:12]
    lines = [
        "#### 出現頻率前 12 名灰階值之 Huffman 編碼表（越常出現碼長越短）",
        "| 灰階符號 | 出現次數 | 機率 P(x) | Huffman 二進位碼字 | 碼長 (bits) |",
        "| :---: | :---: | :---: | :--- | :---: |",
    ]
    for val, cnt in top_syms:
        code = codes_raw[val]
        lines.append(f"| `{val}` | {cnt} | `{cnt / total_px:.4f}` | `{code}` | {len(code)} |")

    return canvas, summary_md, "\n".join(lines)


def run_rd_curve(image):
    if image is None:
        return None, "請先上傳圖片或點擊「載入測試圖」。"
    gray = to_gray_u8(image, size=256)

    # 1. Uniform PCM (1..7 bits)
    pcm_pts = []
    for b in (1, 2, 3, 4, 5, 6, 7):
        rec, _, _ = apply_scalar_quant_core(gray, "均勻量化 (Uniform PCM)", b, False)
        pcm_pts.append((float(b), calc_psnr(gray, rec)))

    # 2. Lloyd-Max (1..6 bits)
    lm_pts = []
    for b in (1, 2, 3, 4, 5, 6):
        rec, _, _ = apply_scalar_quant_core(gray, "Lloyd-Max 最佳非均勻量化", b, False)
        lm_pts.append((float(b), calc_psnr(gray, rec)))

    # 3. 8x8 DCT (JPEG Q-Table across Quality 5..95)
    T_dct = build_transform_matrix("2D-DCT (離散餘弦轉換)", 8)
    dct_pts = []
    for q in (5, 10, 20, 35, 50, 70, 85, 95):
        qt = jpeg_scaled_qtable(JPEG_Q_LUMA, q)
        rec, _, _, _, bpp = transform_plane(gray, T_dct, 8, "JPEG 量化表模式", 16, 10, qt)
        dct_pts.append((bpp, calc_psnr(gray, rec)))
    dct_pts.sort(key=lambda x: x[0])

    # 4. 3-Level Wavelet CDF 9/7 (Dead-Zone Quantization across steps)
    coeffs = dwt2d_fwd(gray.astype(np.float64), 3, "CDF 9/7 (JPEG2000 有失真)")
    wv_pts = []
    for step in (120.0, 80.0, 50.0, 30.0, 18.0, 10.0, 5.0, 2.0):
        q_sym = np.trunc(coeffs / step).astype(np.int32)
        mod = np.where(q_sym != 0, (q_sym + 0.5 * np.sign(q_sym)) * step, 0.0)
        rec = np.clip(np.round(dwt2d_inv(mod, 3, "CDF 9/7 (JPEG2000 有失真)")), 0, 255).astype(np.uint8)
        wv_pts.append((calc_entropy(q_sym), calc_psnr(gray, rec)))
    wv_pts.sort(key=lambda x: x[0])

    # Render RD Curve chart using OpenCV
    h, w = 360, 620
    canvas = np.full((h, w, 3), 22, dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 58, 22, 42, 42
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_x = 7.0
    min_y, max_y = 10.0, 55.0

    # Grid lines
    for gx in range(0, 8):
        px = pad_l + int(gx / max_x * pw)
        cv2.line(canvas, (px, pad_t), (px, pad_t + ph), (48, 52, 62), 1)
        cv2.putText(canvas, f"{gx}", (px - 4, pad_t + ph + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (165, 170, 185), 1)
    for gy in range(10, 60, 5):
        py = pad_t + ph - int((gy - min_y) / (max_y - min_y) * ph)
        cv2.line(canvas, (pad_l, py), (pad_l + pw, py), (48, 52, 62), 1)
        cv2.putText(canvas, f"{gy}", (pad_l - 30, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (165, 170, 185), 1)

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (90, 95, 110), 1)

    series = [
        ("Uniform PCM", pcm_pts, (140, 155, 180)),
        ("Lloyd-Max", lm_pts, (250, 190, 85)),
        ("8x8 DCT (JPEG)", dct_pts, (95, 185, 255)),
        ("Wavelet CDF 9/7", wv_pts, (85, 235, 165)),
    ]

    for idx, (label, pts, color) in enumerate(series):
        pix_pts = []
        for bx, py_db in pts:
            if math.isinf(py_db):
                py_db = max_y
            cx = pad_l + int(np.clip(bx / max_x, 0.0, 1.0) * pw)
            cy = pad_t + ph - int(np.clip((py_db - min_y) / (max_y - min_y), 0.0, 1.0) * ph)
            pix_pts.append((cx, cy))
            cv2.circle(canvas, (cx, cy), 4, color, -1, cv2.LINE_AA)
        if len(pix_pts) >= 2:
            cv2.polylines(canvas, [np.array(pix_pts, dtype=np.int32).reshape((-1, 1, 2))], False, color, 2, cv2.LINE_AA)
        lx = pad_l + idx * 135
        cv2.line(canvas, (lx, 24), (lx + 16, 24), color, 3)
        cv2.putText(canvas, label, (lx + 21, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    cv2.putText(canvas, "Rate-Distortion (R-D) Curve: PSNR vs. Bitrate", (pad_l, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Bitrate (bpp)", (pad_l + pw // 2 - 42, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 205, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "PSNR", (6, pad_t + ph // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 205, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "(dB)", (8, pad_t + ph // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 205, 220), 1, cv2.LINE_AA)

    # Summary table near ~1.0 bpp and ~2.0 bpp
    def nearest_psnr(pts, target_bpp):
        best = min(pts, key=lambda p: abs(p[0] - target_bpp))
        return f"`{best[1]:.2f} dB` (@ `{best[0]:.2f} bpp`)"

    md = (
        "### R-D 率失真基準比較（曲線越靠「左上角」代表壓縮效率越高）\n"
        "| 演算法 | 約 1.0 bpp 附近畫質 | 約 2.0 bpp 附近畫質 | 約 4.0 bpp 附近畫質 |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| **Uniform PCM** | {nearest_psnr(pcm_pts, 1.0)} | {nearest_psnr(pcm_pts, 2.0)} | {nearest_psnr(pcm_pts, 4.0)} |\n"
        f"| **Lloyd-Max 量化** | {nearest_psnr(lm_pts, 1.0)} | {nearest_psnr(lm_pts, 2.0)} | {nearest_psnr(lm_pts, 4.0)} |\n"
        f"| **8×8 DCT (JPEG)** | {nearest_psnr(dct_pts, 1.0)} | {nearest_psnr(dct_pts, 2.0)} | {nearest_psnr(dct_pts, 4.0)} |\n"
        f"| **Wavelet CDF 9/7** | {nearest_psnr(wv_pts, 1.0)} | {nearest_psnr(wv_pts, 2.0)} | {nearest_psnr(wv_pts, 4.0)} |"
    )
    return canvas, md


# =====================================================================
# Part 8: Tab 7 — DCT Digital Watermarking Core Functions (Original Kept)
# =====================================================================
def generate_default_logo():
    canvas = np.full((128, 128), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (6, 6), (121, 121), 0, 4)
    cv2.circle(canvas, (64, 46), 22, 0, -1)
    cv2.circle(canvas, (64, 46), 10, 255, -1)
    cv2.putText(canvas, "DIP", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 0, 4, cv2.LINE_AA)
    return canvas


def prepare_host(image, color_mode):
    img = image.copy()
    if color_mode == "彩色保留模式（於 Y 明度層嵌入）":
        img_rgb = normalize_rgb(img)
        img_256 = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(img_256, cv2.COLOR_RGB2YCrCb)
        return ycrcb[:, :, 0], (ycrcb[:, :, 1], ycrcb[:, :, 2])
    return to_gray_u8(img, size=256), None


def prepare_watermark(wm_img):
    gray = generate_default_logo() if wm_img is None else to_gray_u8(wm_img, size=128)
    _, binary = cv2.threshold(gray, 127, 1, cv2.THRESH_BINARY)
    return binary.astype(np.uint8)


def permute_2d(mat, key, inverse=False):
    h, w = mat.shape
    flat = mat.reshape(-1)
    rng = np.random.default_rng(int(key))
    idx = rng.permutation(h * w)
    if not inverse:
        out = flat[idx]
    else:
        out = np.empty_like(flat)
        out[idx] = flat
    return out.reshape(h, w)


def block_dct_256(plane_u8):
    src = plane_u8.astype(np.float32) - 128.0
    dct_map = np.zeros((256, 256), dtype=np.float32)
    for r in range(0, 256, 8):
        for c in range(0, 256, 8):
            dct_map[r:r + 8, c:c + 8] = cv2.dct(src[r:r + 8, c:c + 8])
    return dct_map


def block_idct_256(dct_map):
    rec = np.zeros((256, 256), dtype=np.float32)
    for r in range(0, 256, 8):
        for c in range(0, 256, 8):
            rec[r:r + 8, c:c + 8] = cv2.idct(dct_map[r:r + 8, c:c + 8])
    return np.clip(np.round(rec + 128.0), 0, 255).astype(np.uint8)


def reduce_coeffs(dct_map):
    B = np.zeros((128, 128), dtype=np.float32)
    for br in range(32):
        for bc in range(32):
            blk = dct_map[br * 8:(br + 1) * 8, bc * 8:(bc + 1) * 8]
            vals = [blk[u, v] for (u, v) in MID_FREQ_POS]
            B[br * 4:(br + 1) * 4, bc * 4:(bc + 1) * 4] = np.array(vals, dtype=np.float32).reshape(4, 4)
    return B


def embed_coeffs(dct_map, B_mod):
    G = dct_map.copy()
    for br in range(32):
        for bc in range(32):
            sub = B_mod[br * 4:(br + 1) * 4, bc * 4:(bc + 1) * 4].reshape(-1)
            blk = G[br * 8:(br + 1) * 8, bc * 8:(bc + 1) * 8]
            for k, (u, v) in enumerate(MID_FREQ_POS):
                blk[u, v] = sub[k]
    return G


def run_embed(host_img, wm_img, key, alpha, color_mode):
    if host_img is None:
        return (None,) * 8 + ("請先上傳原圖 f(x,y)。", None)

    plane, chroma = prepare_host(host_img, color_mode)
    w_bin = prepare_watermark(wm_img)

    wp = permute_2d(w_bin, key, inverse=False)
    F = block_dct_256(plane)
    B = reduce_coeffs(F)

    a = float(alpha)
    B_mod = np.where(wp > 0, np.maximum(B, a), np.minimum(B, -a))

    G = embed_coeffs(F, B_mod)
    g_plane = block_idct_256(G)

    if chroma is not None:
        cr, cb = chroma
        g_out = cv2.cvtColor(cv2.merge([g_plane, cr, cb]), cv2.COLOR_YCrCb2RGB)
        orig_for_psnr = cv2.cvtColor(cv2.merge([plane, cr, cb]), cv2.COLOR_YCrCb2RGB)
    else:
        g_out = g_plane
        orig_for_psnr = plane

    psnr = calc_psnr(orig_for_psnr, g_out)
    info = (
        f"**嵌入完成！**｜"
        f"**畫質指標 PSNR**：`{psnr:.2f} dB`（通常 > 30 dB 肉眼已難以察覺差異）｜"
        f"**密鑰 Key**：`{int(key)}`｜**強度 α**：`{a:.1f}`"
    )

    return (
        g_out,
        w_bin * 255,
        wp * 255,
        vis_spectrum(F),
        vis_spectrum(B),
        vis_spectrum(B_mod),
        vis_spectrum(G),
        orig_for_psnr,
        info,
        w_bin,
    )


def apply_attack(img, attack_type):
    if attack_type == "無攻擊（直接擷取）":
        return img
    elif attack_type == "JPEG 壓縮 (品質 80)":
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        flag = cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE
        return cv2.imdecode(enc, flag) if ok else img
    elif attack_type == "JPEG 壓縮 (品質 50)":
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        flag = cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE
        return cv2.imdecode(enc, flag) if ok else img
    elif attack_type == "高斯模糊 (3×3)":
        return cv2.GaussianBlur(img, (3, 3), 0)
    elif attack_type == "輕微高斯雜訊 (σ=5)":
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 5.0, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif attack_type == "亮度微調 (+15)":
        return np.clip(img.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    elif attack_type == "局部遮擋攻擊 (中心 64×64 塗黑)":
        out = img.copy()
        h, w = out.shape[:2]
        out[h // 2 - 32:h // 2 + 32, w // 2 - 32:w // 2 + 32] = 0
        return out
    return img


def run_extract(wm_host_img, key, color_mode, attack_type, orig_w_bin):
    if wm_host_img is None:
        return (None,) * 5 + ("請先上傳含浮水印的圖片 g(x,y)，或從嵌入頁一鍵傳送過來。",)

    attacked = apply_attack(wm_host_img.copy(), attack_type)
    plane, chroma = prepare_host(attacked, color_mode)

    G = block_dct_256(plane)
    B_ext = reduce_coeffs(G)
    wp_ext = (B_ext >= 0).astype(np.uint8)
    wr_ext = permute_2d(wp_ext, key, inverse=True)

    fr_plane = block_idct_256(G)
    if chroma is not None:
        cr, cb = chroma
        fr_out = cv2.cvtColor(cv2.merge([fr_plane, cr, cb]), cv2.COLOR_YCrCb2RGB)
    else:
        fr_out = fr_plane

    status = f"**擷取完成！**｜測試條件：`{attack_type}`｜密鑰 Key：`{int(key)}`"
    if orig_w_bin is not None:
        acc = float(np.mean(wr_ext == orig_w_bin)) * 100.0
        a_f = orig_w_bin.astype(np.float64) * 2 - 1
        b_f = wr_ext.astype(np.float64) * 2 - 1
        denom = np.linalg.norm(a_f) * np.linalg.norm(b_f)
        nc = float(np.sum(a_f * b_f) / denom) if denom > 0 else 0.0
        status += f"｜**位元還原率**：`{acc:.2f}%`｜**相關係數 NC**：`{nc:.4f}`"

    return (
        wr_ext * 255,
        wp_ext * 255,
        vis_spectrum(B_ext),
        vis_spectrum(G),
        fr_out,
        status,
    )


def send_to_extract(g_img, key, mode):
    return g_img, key, mode


# =====================================================================
# Part 9: Modern Unified Gradio Interface Builder
# =====================================================================
CUSTOM_CSS = """
.app-header {
    background: linear-gradient(135deg, #1e293b 0%, #312e81 100%);
    color: #f8fafc;
    padding: 18px 24px;
    border-radius: 14px;
    margin-bottom: 12px;
}
.app-header h1 { color: #ffffff !important; margin: 0 0 6px 0 !important; font-size: 1.55rem !important; }
.app-header p { color: #cbd5e1 !important; margin: 0 !important; font-size: 0.92rem !important; }
"""

with gr.Blocks(title="VCDemo Web — 整合型數位影像處理、壓縮與浮水印實驗室") as demo:
    orig_w_state = gr.State(None)
    prev_brightness = gr.State(0)

    gr.HTML("""
    <div class="app-header">
      <h1>🧪 VCDemo Web Studio — 數位影像處理、視訊壓縮與安全浮水印實驗室</h1>
      <p>涵蓋空間域濾波 · 純量/向量量化 · 色度次取樣 · 閉迴路 DPCM · DCT/WHT/Haar 轉換與 JPEG · 多層小波 DWT · 動態估測 ME/MC · 熵編碼與 R-D 率失真曲線 · DCT 數位浮水印</p>
    </div>
    """)

    with gr.Tabs() as main_tabs:
        # =============================================================
        # TAB 1: 影像處理與濾波控制台
        # =============================================================
        with gr.Tab("🎨 1. 影像處理控制台", id="tab_dip"):
            with gr.Row():
                sample_dip_btn1 = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                sample_dip_btn2 = gr.Button("🎯 載入高頻同心圓 (Zone Plate)", size="sm")
            with gr.Row():
                img_input = gr.Image(label="原圖 (支援手機相簿上傳或拍照)", type="numpy")
                img_output = gr.Image(label="處理結果 (右上角可下載)", interactive=False, format="png")
                diff_output = gr.Image(label="與原圖差異熱力圖 (放大 4×)", interactive=False, format="png")

            with gr.Accordion("📊 即時 RGB / YUV 通道數值與直方圖監測", open=True):
                with gr.Row():
                    hist_output = gr.Image(label="即時 RGB & Y(明度) 直方圖", interactive=False, height=200, format="png")
                    stats_md = gr.Markdown("上傳圖片後，這裡會即時顯示 **RGB / YUV 平均值、標準差與 PSNR / SSIM**。")

            with gr.Tabs():
                with gr.Tab("亮度、對比與色彩"):
                    with gr.Row():
                        brightness = gr.Slider(-100, 100, 0, step=1, label="亮度（連動 R/G/B 滑桿）")
                        contrast = gr.Slider(0.1, 3.0, 1.0, step=0.1, label="對比（以 128 為中心縮放）")
                    with gr.Row():
                        r_slider = gr.Slider(-100, 100, 0, step=1, label="R (紅)")
                        g_slider = gr.Slider(-100, 100, 0, step=1, label="G (綠)")
                        b_slider = gr.Slider(-100, 100, 0, step=1, label="B (藍)")
                    with gr.Row():
                        y_slider = gr.Slider(-100, 100, 0, step=1, label="Y (明度微調)")
                        u_slider = gr.Slider(-100, 100, 0, step=1, label="U (色度微調)")
                        v_slider = gr.Slider(-100, 100, 0, step=1, label="V (色度微調)")

                with gr.Tab("濾波與銳化"):
                    gauss_slider = gr.Slider(0, 15, 0, step=1, label="高斯模糊 (Gaussian Blur)")
                    median_slider = gr.Slider(0, 10, 0, step=1, label="中值濾波 (去椒鹽雜訊)")
                    bilateral_slider = gr.Slider(0, 15, 0, step=1, label="雙邊濾波 (保邊平滑／磨皮)")
                    sharpen_slider = gr.Slider(0.0, 3.0, 0.0, step=0.1, label="銳化強度 (Unsharp Mask)")

                with gr.Tab("特效與邊緣"):
                    effect_dropdown = gr.Dropdown(choices=EFFECT_CHOICES, value="無", label="選擇特效或邊緣濾鏡")

            with gr.Accordion("📋 目前所有變動 & 修圖參數分享（複製／貼上）", open=False):
                changes_md = gr.Markdown("**目前變動項目**：尚無調整（原圖狀態）")
                param_box = gr.Textbox(
                    label="參數配方代碼（JSON）— 複製給朋友，或貼上別人的代碼後按「套用參數」",
                    value="{}", lines=2, buttons=["copy"], interactive=True
                )
                with gr.Row():
                    copy_btn = gr.Button("📋 一鍵複製參數", variant="secondary")
                    paste_btn = gr.Button("📥 從剪貼簿貼上", variant="secondary")
                    apply_btn = gr.Button("✨ 套用參數", variant="primary")
                    reset_btn = gr.Button("🔄 重置所有參數", variant="secondary")
                param_status = gr.Markdown("")

        # =============================================================
        # TAB 2: 量化、向量量化與色度次取樣 (VCDemo Quantization)
        # =============================================================
        with gr.Tab("📉 2. 量化與色度取樣", id="tab_quant"):
            with gr.Tabs():
                # 2A: Scalar Quantization
                with gr.Tab("純量量化 (PCM / Lloyd-Max / μ-Law)"):
                    with gr.Row():
                        q_img_in = gr.Image(label="輸入影像（自動轉 256×256 灰階）", type="numpy")
                        with gr.Column():
                            q_sample_btn = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                            q_method = gr.Radio(
                                choices=["均勻量化 (Uniform PCM)", "Lloyd-Max 最佳非均勻量化", "μ-Law 非均勻壓擴量化"],
                                value="均勻量化 (Uniform PCM)", label="量化器類型"
                            )
                            q_bits = gr.Slider(1, 8, value=3, step=1, label="量化位元數 (Bits / Pixel)")
                            q_dither = gr.Checkbox(value=False, label="啟用 Floyd-Steinberg 誤差擴散抖動 (Dithering)")
                            q_run_btn = gr.Button("⚡ 執行純量量化", variant="primary")
                    q_metrics_md = gr.Markdown("上傳圖片並執行量化以查看 PSNR、熵值與量化轉移曲線。")
                    with gr.Row():
                        q_orig_out = gr.Image(label="原圖 (8-bit)", interactive=False, format="png")
                        q_rec_out = gr.Image(label="量化重建圖", interactive=False, format="png")
                        q_err_out = gr.Image(label="量化誤差熱力圖 (6×)", interactive=False, format="png")
                        q_curve_out = gr.Image(label="量化轉移曲線與直方圖", interactive=False, format="png")

                # 2B: Vector Quantization
                with gr.Tab("向量量化 (VQ / LBG 碼本)"):
                    with gr.Row():
                        vq_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy")
                        with gr.Column():
                            vq_sample_btn = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                            vq_block_size = gr.Radio(choices=["2×2", "4×4"], value="4×4", label="區塊大小 (Vector Dimension)")
                            vq_codebook_size = gr.Slider(8, 128, value=32, step=8, label="碼本大小 K (Codebook Size)")
                            vq_run_btn = gr.Button("⚡ 訓練碼本並執行 VQ", variant="primary")
                    vq_metrics_md = gr.Markdown("訓練碼本並以碼字索引重建影像。")
                    with gr.Row():
                        vq_rec_out = gr.Image(label="VQ 重建結果", interactive=False, format="png")
                        vq_cb_out = gr.Image(label="訓練出的碼本 (Codebook 視覺化)", interactive=False, format="png")
                        vq_err_out = gr.Image(label="重建誤差熱力圖 (6×)", interactive=False, format="png")

                # 2C: Chroma Subsampling
                with gr.Tab("色度次取樣 (4:4:4 / 4:2:2 / 4:2:0 / 4:1:1)"):
                    with gr.Row():
                        cs_img_in = gr.Image(label="輸入彩色影像", type="numpy")
                        with gr.Column():
                            cs_sample_btn = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                            cs_mode = gr.Radio(
                                choices=["4:4:4 (無次取樣)", "4:2:2 (水平減半)", "4:2:0 (水平與垂直皆減半)", "4:1:1 (水平 1/4)"],
                                value="4:2:0 (水平與垂直皆減半)", label="色度取樣格式"
                            )
                            cs_run_btn = gr.Button("⚡ 執行色度次取樣", variant="primary")
                    cs_metrics_md = gr.Markdown("觀察 YCbCr 色度降取樣後的頻寬節省與人眼視覺表現。")
                    with gr.Row():
                        cs_rec_out = gr.Image(label="次取樣重建彩圖", interactive=False, format="png")
                        cs_err_out = gr.Image(label="誤差熱力圖 (8×)", interactive=False, format="png")
                    cs_planes_out = gr.Image(label="Y / Cb / Cr 三通道分離視覺化", interactive=False, format="png")

                # 2D: Bit-Plane Slicing
                with gr.Tab("位元平面切片 (Binary / Gray Code)"):
                    with gr.Row():
                        bp_img_in = gr.Image(label="輸入影像", type="numpy")
                        with gr.Column():
                            bp_sample_btn = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                            bp_code_mode = gr.Radio(
                                choices=["標準二進位碼 (Binary)", "格雷碼 (Gray Code)"],
                                value="標準二進位碼 (Binary)", label="位元編碼表示法"
                            )
                            bp_run_btn = gr.Button("⚡ 展開 8 個位元平面", variant="primary")
                    bp_metrics_md = gr.Markdown("檢視 Bit 7 (MSB) 至 Bit 0 (LSB) 的空間結構與各層熵值。")
                    bp_grid_out = gr.Image(label="Bit 7 (MSB) → Bit 0 (LSB) 切片總覽", interactive=False, format="png")

        # =============================================================
        # TAB 3: 預測編碼 (VCDemo DPCM)
        # =============================================================
        with gr.Tab("🔮 3. 預測編碼 (DPCM)", id="tab_dpcm"):
            with gr.Row():
                dpcm_img_in = gr.Image(label="輸入影像 (256×256 灰階)", type="numpy")
                with gr.Column():
                    dpcm_sample_btn = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                    dpcm_predictor = gr.Dropdown(
                        choices=[
                            "1D 左鄰像素 (A)",
                            "1D 上鄰像素 (B)",
                            "2D 平均預測 ((A+B)/2)",
                            "2D 平面預測 (A+B-C)",
                            "JPEG-LS 中值邊緣預測 (MED)",
                        ],
                        value="2D 平均預測 ((A+B)/2)", label="預測器模型 (Predictor)"
                    )
                    dpcm_bits = gr.Slider(1, 8, value=3, step=1, label="殘差量化位元數 (Bits)")
                    dpcm_step = gr.Slider(1, 32, value=8, step=1, label="量化步階 Δ (Step Size)")
                    dpcm_run_btn = gr.Button("⚡ 執行閉迴路 DPCM", variant="primary")

            dpcm_metrics_md = gr.Markdown("比較不同預測器與量化步階對殘差分布、熵值與斜率過載失真的影響。")
            with gr.Row():
                dpcm_pred_out = gr.Image(label="預測影像 x̂", interactive=False, format="png")
                dpcm_res_out = gr.Image(label="預測殘差圖 e (×2 + 128)", interactive=False, format="png")
                dpcm_rec_out = gr.Image(label="閉迴路重建圖 x̃", interactive=False, format="png")
                dpcm_err_out = gr.Image(label="重建誤差熱力圖 (6×)", interactive=False, format="png")
            dpcm_hist_out = gr.Image(label="原圖直方圖 (藍) vs. 殘差拉普拉斯直方圖 (橘)", interactive=False, format="png")

        # =============================================================
        # TAB 4: 轉換編碼與 JPEG 模擬 (VCDemo Transform / JPEG)
        # =============================================================
        with gr.Tab("📐 4. 轉換編碼與 JPEG", id="tab_transform"):
            with gr.Row():
                tc_img_in = gr.Image(label="輸入影像", type="numpy")
                with gr.Column():
                    with gr.Row():
                        tc_sample_btn1 = gr.Button("🖼️ 綜合測試圖", size="sm")
                        tc_sample_btn2 = gr.Button("🎯 高頻同心圓", size="sm")
                    tc_type = gr.Radio(
                        choices=["2D-DCT (離散餘弦轉換)", "Walsh-Hadamard (WHT)", "Haar 正交轉換"],
                        value="2D-DCT (離散餘弦轉換)", label="正交轉換類型"
                    )
                    with gr.Row():
                        tc_block_size = gr.Radio(choices=["4×4", "8×8", "16×16"], value="8×8", label="區塊大小")
                        tc_color_mode = gr.Radio(
                            choices=["灰階模式", "彩色 JPEG 模擬 (YCbCr 4:2:0)"],
                            value="彩色 JPEG 模擬 (YCbCr 4:2:0)", label="色彩模式"
                        )
                    tc_mode = gr.Radio(
                        choices=["JPEG 量化表模式", "區域保留 (Zonal Zigzag 前 K 項)", "門檻值修剪 (Threshold Coding)"],
                        value="JPEG 量化表模式", label="係數壓縮策略"
                    )
                    with gr.Row():
                        tc_jpeg_q = gr.Slider(1, 100, value=30, step=1, label="JPEG 品質因子 Q (1~100)")
                        tc_keep_k = gr.Slider(1, 64, value=10, step=1, label="Zonal 保留係數 K")
                        tc_thresh = gr.Slider(0, 120, value=15, step=1, label="Threshold 門檻值 T")
                    tc_run_btn = gr.Button("⚡ 執行轉換編碼", variant="primary")

            tc_metrics_md = gr.Markdown("測試 DCT / WHT / Haar 的能量集中特性與 JPEG 區塊效應。")
            with gr.Row():
                tc_rec_out = gr.Image(label="轉換重建影像", interactive=False, format="png")
                tc_err_out = gr.Image(label="誤差熱力圖 (6×)", interactive=False, format="png")
                tc_basis_out = gr.Image(label="正交基底函數矩陣 (Basis Functions)", interactive=False, format="png")
            with gr.Row():
                tc_spec_orig_out = gr.Image(label="原始轉換頻譜 (Log 視覺化)", interactive=False, format="png")
                tc_spec_mod_out = gr.Image(label="量化／修剪後頻譜", interactive=False, format="png")

        # =============================================================
        # TAB 5: 小波與次頻帶編碼 (VCDemo Wavelet / Subband)
        # =============================================================
        with gr.Tab("🌊 5. 小波與次頻帶 (DWT)", id="tab_wavelet"):
            with gr.Row():
                wv_img_in = gr.Image(label="輸入影像 (256×256 灰階)", type="numpy")
                with gr.Column():
                    with gr.Row():
                        wv_sample_btn1 = gr.Button("🖼️ 綜合測試圖", size="sm")
                        wv_sample_btn2 = gr.Button("🎯 高頻同心圓", size="sm")
                    wv_filter = gr.Radio(
                        choices=["Haar 小波", "CDF 5/3 (JPEG2000 無失真)", "CDF 9/7 (JPEG2000 有失真)"],
                        value="CDF 9/7 (JPEG2000 有失真)", label="小波濾波器組"
                    )
                    wv_levels = gr.Slider(1, 4, value=3, step=1, label="小波分解層數 (Levels)")
                    wv_mode = gr.Radio(
                        choices=[
                            "保留前 P% 最大係數 (SPIHT/EZW 概念)",
                            "Dead-Zone 均勻量化 (JPEG2000 概念)",
                            "硬門檻值修剪 (Hard Threshold)",
                            "軟門檻值去噪 (Soft Threshold)",
                        ],
                        value="保留前 P% 最大係數 (SPIHT/EZW 概念)", label="子帶係數處理模式"
                    )
                    with gr.Row():
                        wv_keep_pct = gr.Slider(1, 100, value=10, step=1, label="保留前 P% 係數")
                        wv_step = gr.Slider(1, 120, value=20, step=1, label="Dead-Zone 步階 Δ")
                        wv_thresh = gr.Slider(0, 120, value=15, step=1, label="門檻值 T")
                    wv_run_btn = gr.Button("⚡ 執行多層小波編碼", variant="primary")

            wv_metrics_md = gr.Markdown("觀察多解析度小波金字塔（LL / LH / HL / HH）與極低位元率下的重建表現。")
            with gr.Row():
                wv_pyramid_out = gr.Image(label="小波多層子帶金字塔 (綠線為子帶邊界)", interactive=False, format="png")
                wv_rec_out = gr.Image(label="反小波轉換重建圖 (IDWT)", interactive=False, format="png")
                wv_err_out = gr.Image(label="重建誤差熱力圖 (6×)", interactive=False, format="png")

        # =============================================================
        # TAB 6: 視訊動態估測 ME/MC、熵編碼與 R-D 率失真曲線
        # =============================================================
        with gr.Tab("🎬 6. 動態估測、熵與 R-D 曲線", id="tab_video_rd"):
            with gr.Tabs():
                # 6A: Video Motion Estimation & Compensation
                with gr.Tab("視訊區塊比對動態估測 (ME/MC)"):
                    with gr.Row():
                        me_frame1 = gr.Image(label="參考影格 Frame t-1", type="numpy")
                        me_frame2 = gr.Image(label="目前影格 Frame t（選填，留空可自動平移合成）", type="numpy")
                    with gr.Row():
                        me_sample_btn = gr.Button("🎞️ 載入內建視訊測試影格對 (t-1 & t)", size="sm")
                        me_algo = gr.Radio(choices=["全域搜尋 (Full Search)", "三步搜尋法 (Three-Step Search)"], value="全域搜尋 (Full Search)", label="搜尋演算法")
                        me_block_size = gr.Radio(choices=["8×8", "16×16"], value="16×16", label="宏區塊大小")
                    with gr.Row():
                        me_search_range = gr.Slider(4, 24, value=14, step=2, label="搜尋半徑 p (±pixels)")
                        me_metric = gr.Radio(choices=["SAD (絕對差和)", "MSE (均方誤差)"], value="SAD (絕對差和)", label="比對準則")
                        me_synth_dx = gr.Slider(-16, 16, value=8, step=1, label="自動合成位移 dx")
                        me_synth_dy = gr.Slider(-16, 16, value=-6, step=1, label="自動合成位移 dy")
                    me_run_btn = gr.Button("⚡ 執行動態估測與補償 (ME/MC)", variant="primary")
                    me_metrics_md = gr.Markdown("比較直接影格差與動態補償殘差 (DFD) 的壓縮增益與運算次數。")
                    with gr.Row():
                        me_mv_out = gr.Image(label="動態向量場 (Motion Vectors)", interactive=False, format="png")
                        me_pred_out = gr.Image(label="動態補償預測影格 (MC Predicted)", interactive=False, format="png")
                        me_raw_diff_out = gr.Image(label="無補償直接影格差 (4×)", interactive=False, format="png")
                        me_dfd_out = gr.Image(label="動態補償後殘差 DFD (4×)", interactive=False, format="png")

                # 6B: Entropy & Huffman Coding Lab
                with gr.Tab("熵編碼與霍夫曼實驗室 (Huffman / RLE)"):
                    with gr.Row():
                        ent_img_in = gr.Image(label="輸入影像", type="numpy")
                        with gr.Column():
                            ent_sample_btn = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                            ent_run_btn = gr.Button("⚡ 計算熵值與建立 Huffman 樹", variant="primary")
                            ent_plot_out = gr.Image(label="像素機率分布 PMF", interactive=False, format="png")
                    ent_summary_md = gr.Markdown("分析零階熵值 H(X)、Huffman 平均碼長與無失真 DPCM+Huffman 壓縮比。")
                    ent_table_md = gr.Markdown("")

                # 6C: Rate-Distortion Curve Benchmark
                with gr.Tab("率失真曲線比較 (R-D Curve)"):
                    with gr.Row():
                        rd_img_in = gr.Image(label="輸入影像（自動掃描 4 種演算法）", type="numpy")
                        with gr.Column():
                            rd_sample_btn1 = gr.Button("🖼️ 載入綜合測試圖", size="sm")
                            rd_sample_btn2 = gr.Button("🎯 載入高頻同心圓", size="sm")
                            rd_run_btn = gr.Button("📈 一鍵生成多演算法 R-D 率失真曲線", variant="primary")
                    rd_plot_out = gr.Image(label="PSNR (dB) vs. Bitrate (bpp) 率失真曲線", interactive=False, format="png")
                    rd_table_md = gr.Markdown("同時評測 Uniform PCM、Lloyd-Max、8×8 DCT (JPEG) 與 3 層 Wavelet CDF 9/7。")

        # =============================================================
        # TAB 7: DCT 數位浮水印系統 (保留原完整功能)
        # =============================================================
        with gr.Tab("🔐 7. DCT 頻域數位浮水印", id="tab_watermark"):
            with gr.Tabs():
                with gr.Tab("1. 浮水印嵌入 (Embedding)"):
                    with gr.Row():
                        host_in = gr.Image(label="原圖 f(x,y)（自動縮放為 256×256）", type="numpy")
                        wm_in = gr.Image(label="浮水印 Logo w(x,y)（選填，未上傳將使用內建 128×128 Logo）", type="numpy")
                    with gr.Row():
                        wm_sample_btn = gr.Button("🖼️ 載入原圖測試範例", size="sm")
                        key_embed = gr.Number(value=2026, precision=0, label="置亂密鑰 Key（嵌入與擷取需相同）")
                        alpha_slider = gr.Slider(2, 50, value=15, step=1, label="嵌入強度 α（越大越抗攻擊，越小畫質 PSNR 越高）")
                        mode_embed = gr.Radio(
                            choices=["灰階（投影片標準 256×256）", "彩色保留模式（於 Y 明度層嵌入）"],
                            value="灰階（投影片標準 256×256）", label="處理模式"
                        )
                    with gr.Row():
                        embed_btn = gr.Button("🚀 執行浮水印嵌入", variant="primary")
                        send_btn = gr.Button("➡️ 將結果圖 g(x,y) 傳送到擷取頁測試", variant="secondary")

                    embed_info = gr.Markdown("上傳原圖後點擊「執行浮水印嵌入」。")
                    with gr.Row():
                        f_resized_out = gr.Image(label="原圖 f(x,y) (256×256)", interactive=False, format="png")
                        g_out = gr.Image(label="含浮水印結果 g(x,y)（請下載 PNG 避免壓縮破壞）", interactive=False, format="png")

                    with gr.Accordion("🔍 展開查看投影片各步驟中間圖（Permute / DCT / Reduce / Adjust / Embed）", open=True):
                        with gr.Row():
                            w_vis = gr.Image(label="w(x,y) 二值 Logo (128×128)", interactive=False, format="png")
                            wp_vis = gr.Image(label="1. Permute → wp(x,y)", interactive=False, format="png")
                            F_vis = gr.Image(label="2. DCT → F(u,v)", interactive=False, format="png")
                        with gr.Row():
                            B_vis = gr.Image(label="3. Reduce → Bj(l)", interactive=False, format="png")
                            Bmod_vis = gr.Image(label="4. Adjust → Bj'(l)", interactive=False, format="png")
                            G_vis = gr.Image(label="5. Embed → G(u,v)", interactive=False, format="png")

                with gr.Tab("2. 浮水印擷取 (Extracting)"):
                    with gr.Row():
                        g_in = gr.Image(label="含浮水印圖片 g(x,y)（無需原圖即可擷取）", type="numpy")
                        wr_out = gr.Image(label="4. 反置亂還原 Logo → Wr(x,y)", interactive=False, format="png")
                    with gr.Row():
                        key_extract = gr.Number(value=2026, precision=0, label="還原密鑰 Key（填錯會還原成雜訊）")
                        mode_extract = gr.Radio(
                            choices=["灰階（投影片標準 256×256）", "彩色保留模式（於 Y 明度層嵌入）"],
                            value="灰階（投影片標準 256×256）", label="處理模式"
                        )
                        attack_dd = gr.Dropdown(
                            choices=[
                                "無攻擊（直接擷取）",
                                "JPEG 壓縮 (品質 80)",
                                "JPEG 壓縮 (品質 50)",
                                "高斯模糊 (3×3)",
                                "輕微高斯雜訊 (σ=5)",
                                "亮度微調 (+15)",
                                "局部遮擋攻擊 (中心 64×64 塗黑)",
                            ],
                            value="無攻擊（直接擷取）", label="（選用）強健度攻擊模擬"
                        )

                    extract_btn = gr.Button("🔓 執行浮水印擷取", variant="primary")
                    extract_info = gr.Markdown("上傳含浮水印圖片，或從嵌入頁按「傳送到擷取頁」後執行。")
                    with gr.Accordion("🔍 展開查看擷取中間步驟（DCT / Reduce / Polarity / IDCT）", open=True):
                        with gr.Row():
                            G_ext_vis = gr.Image(label="1. DCT → G(u,v)", interactive=False, format="png")
                            B_ext_vis = gr.Image(label="2. Reduce → Bj'(l)", interactive=False, format="png")
                            wp_ext_vis = gr.Image(label="3. Polarity → Wp'(x,y)", interactive=False, format="png")
                            fr_out = gr.Image(label="5. IDCT → Target Image fr(x,y)", interactive=False, format="png")

    # =====================================================================
    # Part 10: Events Mapping & Binding
    # =====================================================================
    # --- Sample Loaders ---
    sample_dip_btn1.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[img_input])
    sample_dip_btn2.click(fn=lambda: generate_sample_image("高頻同心圓 (Zone Plate)"), outputs=[img_input])
    q_sample_btn.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[q_img_in])
    vq_sample_btn.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[vq_img_in])
    cs_sample_btn.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[cs_img_in])
    bp_sample_btn.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[bp_img_in])
    dpcm_sample_btn.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[dpcm_img_in])
    tc_sample_btn1.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[tc_img_in])
    tc_sample_btn2.click(fn=lambda: generate_sample_image("高頻同心圓 (Zone Plate)"), outputs=[tc_img_in])
    wv_sample_btn1.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[wv_img_in])
    wv_sample_btn2.click(fn=lambda: generate_sample_image("高頻同心圓 (Zone Plate)"), outputs=[wv_img_in])
    me_sample_btn.click(
        fn=lambda: (generate_sample_image("視訊影格 t-1"), generate_sample_image("視訊影格 t")),
        outputs=[me_frame1, me_frame2],
    )
    ent_sample_btn.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[ent_img_in])
    rd_sample_btn1.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[rd_img_in])
    rd_sample_btn2.click(fn=lambda: generate_sample_image("高頻同心圓 (Zone Plate)"), outputs=[rd_img_in])
    wm_sample_btn.click(fn=lambda: generate_sample_image("綜合測試圖"), outputs=[host_in])

    # --- Tab 1 Events ---
    common_inputs = [
        img_input, contrast,
        r_slider, g_slider, b_slider,
        y_slider, u_slider, v_slider,
        gauss_slider, median_slider, bilateral_slider, sharpen_slider,
        effect_dropdown,
    ]
    common_outputs = [img_output, diff_output, hist_output, stats_md, changes_md, param_box]

    brightness.release(
        fn=on_brightness_release,
        inputs=[img_input, brightness, prev_brightness] + common_inputs[1:],
        outputs=[r_slider, g_slider, b_slider, prev_brightness] + common_outputs,
    )
    for rgb_ctrl in (r_slider, g_slider, b_slider):
        rgb_ctrl.release(
            fn=on_rgb_release,
            inputs=common_inputs,
            outputs=[brightness, prev_brightness] + common_outputs,
        )
    for ctrl in (contrast, y_slider, u_slider, v_slider, gauss_slider, median_slider, bilateral_slider, sharpen_slider):
        ctrl.release(fn=render_outputs, inputs=common_inputs, outputs=common_outputs)

    img_input.change(fn=render_outputs, inputs=common_inputs, outputs=common_outputs)
    effect_dropdown.change(fn=render_outputs, inputs=common_inputs, outputs=common_outputs)

    copy_btn.click(
        fn=None,
        inputs=[param_box],
        outputs=[param_status],
        js="""async (txt) => {
            try {
                await navigator.clipboard.writeText(txt || "{}");
                return "✅ 已複製參數代碼到剪貼簿！直接傳給別人就能套用";
            } catch (e) {
                return "⚠️ 瀏覽器阻擋自動複製，請改點上方代碼框右上角的複製圖示";
            }
        }"""
    )
    paste_btn.click(
        fn=None,
        inputs=[param_box],
        outputs=[param_box, param_status],
        js="""async (cur) => {
            try {
                const t = await navigator.clipboard.readText();
                if (!t) return [cur, "⚠️ 剪貼簿目前沒有文字"];
                return [t, "📥 已貼上剪貼簿內容，請點「✨ 套用參數」讓畫面生效"];
            } catch (e) {
                return [cur, "⚠️ 瀏覽器限制自動讀取剪貼簿，請直接點上方輸入框手動貼上後再按「✨ 套用參數」"];
            }
        }"""
    )

    all_state_and_outputs = [
        brightness, r_slider, g_slider, b_slider, prev_brightness,
        contrast, y_slider, u_slider, v_slider,
        gauss_slider, median_slider, bilateral_slider, sharpen_slider,
        effect_dropdown,
    ] + common_outputs + [param_status]

    apply_btn.click(fn=apply_preset_json, inputs=[img_input, param_box], outputs=all_state_and_outputs)
    param_box.submit(fn=apply_preset_json, inputs=[img_input, param_box], outputs=all_state_and_outputs)
    reset_btn.click(fn=reset_all, inputs=[img_input], outputs=all_state_and_outputs)

    # --- Tab 2 Events ---
    q_run_btn.click(
        fn=run_scalar_quant,
        inputs=[q_img_in, q_method, q_bits, q_dither],
        outputs=[q_orig_out, q_rec_out, q_err_out, q_curve_out, q_metrics_md],
    )
    vq_run_btn.click(
        fn=run_vq,
        inputs=[vq_img_in, vq_block_size, vq_codebook_size],
        outputs=[vq_rec_out, vq_cb_out, vq_err_out, vq_metrics_md],
    )
    cs_run_btn.click(
        fn=run_chroma_subsampling,
        inputs=[cs_img_in, cs_mode],
        outputs=[cs_rec_out, cs_err_out, cs_planes_out, cs_metrics_md],
    )
    bp_run_btn.click(
        fn=run_bitplanes,
        inputs=[bp_img_in, bp_code_mode],
        outputs=[bp_grid_out, bp_metrics_md],
    )

    # --- Tab 3 Events ---
    dpcm_run_btn.click(
        fn=run_dpcm,
        inputs=[dpcm_img_in, dpcm_predictor, dpcm_bits, dpcm_step],
        outputs=[dpcm_pred_out, dpcm_res_out, dpcm_rec_out, dpcm_err_out, dpcm_hist_out, dpcm_metrics_md],
    )

    # --- Tab 4 Events ---
    tc_run_btn.click(
        fn=run_transform_coding,
        inputs=[tc_img_in, tc_type, tc_block_size, tc_mode, tc_keep_k, tc_thresh, tc_jpeg_q, tc_color_mode],
        outputs=[tc_rec_out, tc_err_out, tc_spec_orig_out, tc_spec_mod_out, tc_basis_out, tc_metrics_md],
    )

    # --- Tab 5 Events ---
    wv_run_btn.click(
        fn=run_wavelet_coding,
        inputs=[wv_img_in, wv_filter, wv_levels, wv_mode, wv_keep_pct, wv_thresh, wv_step],
        outputs=[wv_pyramid_out, wv_rec_out, wv_err_out, wv_metrics_md],
    )

    # --- Tab 6 Events ---
    me_run_btn.click(
        fn=run_video_memc,
        inputs=[me_frame1, me_frame2, me_algo, me_block_size, me_search_range, me_metric, me_synth_dx, me_synth_dy],
        outputs=[me_mv_out, me_pred_out, me_raw_diff_out, me_dfd_out, me_metrics_md],
    )
    ent_run_btn.click(
        fn=run_entropy_lab,
        inputs=[ent_img_in],
        outputs=[ent_plot_out, ent_summary_md, ent_table_md],
    )
    rd_run_btn.click(
        fn=run_rd_curve,
        inputs=[rd_img_in],
        outputs=[rd_plot_out, rd_table_md],
    )

    # --- Tab 7 Events ---
    embed_btn.click(
        fn=run_embed,
        inputs=[host_in, wm_in, key_embed, alpha_slider, mode_embed],
        outputs=[g_out, w_vis, wp_vis, F_vis, B_vis, Bmod_vis, G_vis, f_resized_out, embed_info, orig_w_state],
    )
    send_btn.click(
        fn=send_to_extract,
        inputs=[g_out, key_embed, mode_embed],
        outputs=[g_in, key_extract, mode_extract],
    )
    extract_btn.click(
        fn=run_extract,
        inputs=[g_in, key_extract, mode_extract, attack_dd, orig_w_state],
        outputs=[wr_out, wp_ext_vis, B_ext_vis, G_ext_vis, fr_out, extract_info],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        css=CUSTOM_CSS,
        server_name="0.0.0.0",
        server_port=port,
    )
