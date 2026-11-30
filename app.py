import os
import json
import gradio as gr
import cv2
import numpy as np

# =====================================================================
# Part 1: Shared Configs & Variables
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

# =====================================================================
# Part 2: Image Processing Core Functions
# =====================================================================
def normalize_rgb(image):
    if image is None:
        return None
    img = image.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img


def apply_pipeline(orig_rgb, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    if orig_rgb is None:
        return None

    img = orig_rgb.astype(np.float32)

    # 1. 對比調整
    if contrast != 1.0:
        img = (img - 128.0) * contrast + 128.0

    # 2. RGB 通道偏移
    img[:, :, 0] += r
    img[:, :, 1] += g
    img[:, :, 2] += b
    img = np.clip(img, 0, 255).astype(np.uint8)

    # 3. YUV 通道調整
    if y != 0 or u != 0 or v != 0:
        yuv_img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV).astype(np.float32)
        yuv_img[:, :, 0] += y
        yuv_img[:, :, 1] += u
        yuv_img[:, :, 2] += v
        yuv_img = np.clip(yuv_img, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(yuv_img, cv2.COLOR_YUV2RGB)

    # 4. 模糊與降噪濾波器
    if gauss_k > 0:
        k = int(gauss_k) * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), 0)

    if median_k > 0:
        k = int(median_k) * 2 + 1
        img = cv2.medianBlur(img, k)

    if bilateral_d > 0:
        img = cv2.bilateralFilter(img, d=int(bilateral_d), sigmaColor=75, sigmaSpace=75)

    # 5. 銳化 (Unsharp Masking)
    if sharpen_val > 0:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
        img = cv2.addWeighted(img, 1.0 + sharpen_val, blurred, -sharpen_val, 0)

    # 6. 特效與邊緣偵測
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
        return "上傳圖片後，這裡會即時顯示 **RGB / YUV 平均值與標準差（對比度）** 的連動變化。"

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

    if not tags:
        summary_md = "**目前變動項目**：尚無調整（原圖狀態）"
    else:
        summary_md = "**目前變動項目**：" + " · ".join(tags)

    return summary_md, json_str


def render_outputs(image, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    orig_rgb = normalize_rgb(image)
    proc_rgb = apply_pipeline(orig_rgb, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    hist_img = draw_histogram(proc_rgb)
    stats_md = build_channel_stats_md(orig_rgb, proc_rgb)
    changes_md, json_str = build_changes_and_json(contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    return proc_rgb, hist_img, stats_md, changes_md, json_str


def on_brightness_release(image, brightness, prev_b, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    delta = int(brightness) - int(prev_b)
    new_r = int(np.clip(r + delta, -100, 100))
    new_g = int(np.clip(g + delta, -100, 100))
    new_b = int(np.clip(b + delta, -100, 100))
    new_prev_b = int(brightness)
    proc_rgb, hist_img, stats_md, changes_md, json_str = render_outputs(image, contrast, new_r, new_g, new_b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    return new_r, new_g, new_b, new_prev_b, proc_rgb, hist_img, stats_md, changes_md, json_str


def on_rgb_release(image, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect):
    avg_b = int(np.clip(round((r + g + b) / 3), -100, 100))
    proc_rgb, hist_img, stats_md, changes_md, json_str = render_outputs(image, contrast, r, g, b, y, u, v, gauss_k, median_k, bilateral_d, sharpen_val, effect)
    return avg_b, avg_b, proc_rgb, hist_img, stats_md, changes_md, json_str


def apply_preset_json(image, json_text):
    try:
        raw = (json_text or "").strip()
        data = json.loads(raw) if raw else {}
        if not isinstance(data, dict):
            raise ValueError("格式必須為 JSON 物件")
    except Exception:
        return (*(gr.update() for _ in range(19)), "❌ 參數格式錯誤，請確認貼上的是完整的 `{ ... }` 參數代碼。")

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
    proc_rgb, hist_img, stats_md, changes_md, clean_json = render_outputs(
        image, cfg["contrast"], cfg["r"], cfg["g"], cfg["b"], cfg["y"], cfg["u"], cfg["v"],
        cfg["gauss"], cfg["median"], cfg["bilateral"], cfg["sharpen"], cfg["effect"]
    )
    return (
        brightness, cfg["r"], cfg["g"], cfg["b"], brightness,
        cfg["contrast"], cfg["y"], cfg["u"], cfg["v"],
        cfg["gauss"], cfg["median"], cfg["bilateral"], cfg["sharpen"],
        cfg["effect"],
        proc_rgb, hist_img, stats_md, changes_md, clean_json,
        "✅ 已成功套用修圖參數！",
    )


def reset_all(image):
    proc_rgb, hist_img, stats_md, changes_md, clean_json = render_outputs(image, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, "無")
    return (
        0, 0, 0, 0, 0,
        1.0, 0, 0, 0,
        0, 0, 0, 0.0,
        "無",
        proc_rgb, hist_img, stats_md, changes_md, clean_json,
        "🔄 已重置所有參數。",
    )

# =====================================================================
# Part 3: DCT Digital Watermarking Core Functions
# =====================================================================
def generate_default_logo():
    canvas = np.full((128, 128), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (6, 6), (121, 121), 0, 4)
    cv2.circle(canvas, (64, 46), 22, 0, -1)
    cv2.circle(canvas, (64, 46), 10, 255, -1)
    cv2.putText(canvas, "DIP", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 0, 4, cv2.LINE_AA)
    return canvas


def to_gray_256(image):
    img = image.copy()
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)


def prepare_host(image, color_mode):
    img = image.copy()
    if color_mode == "彩色保留模式（於 Y 明度層嵌入）":
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        img_256 = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(img_256, cv2.COLOR_RGB2YCrCb)
        return ycrcb[:, :, 0], (ycrcb[:, :, 1], ycrcb[:, :, 2])
    else:
        return to_gray_256(img), None


def prepare_watermark(wm_img):
    if wm_img is None:
        gray = generate_default_logo()
    else:
        img = wm_img.copy()
        if img.ndim == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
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


def vis_spectrum(arr):
    mag = np.log1p(np.abs(arr))
    mx = float(np.max(mag))
    if mx == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip(mag / mx * 255.0, 0, 255).astype(np.uint8)


def calc_psnr(orig, proc):
    mse = float(np.mean((orig.astype(np.float64) - proc.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10((255.0 ** 2) / mse)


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
# Part 4: Unified Gradio Interface Builder
# =====================================================================
with gr.Blocks() as demo:
    orig_w_state = gr.State(None)
    prev_brightness = gr.State(0)

    gr.Markdown("# 🛠️ 整合型數位影像處理與安全浮水印系統")

    with gr.Tabs() as main_tabs:
        # --- 第一大分頁：影像處理控制台 ---
        with gr.Tab("🎨 影像處理與濾波控制台", id="img_proc_tab"):
            gr.Markdown("### 調整亮度、對比、頻域濾波器與快速特效套用")
            with gr.Row():
                img_input = gr.Image(label="原圖 (支援手機相簿上傳或拍照)", type="numpy")
                img_output = gr.Image(label="處理結果 (右上角可下載)", interactive=False, format="png")

            with gr.Accordion("📊 即時 RGB / YUV 通道數值與直方圖監測", open=True):
                with gr.Row():
                    hist_output = gr.Image(label="即時 RGB & Y(明度) 直方圖", interactive=False, height=200, format="png")
                    stats_md = gr.Markdown("上傳圖片後，這裡會即時顯示 **RGB / YUV 平均值與標準差（對比度）** 的連動變化。")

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

            with gr.Accordion("📋 目前所有變動 & 修圖參數分享（複製／貼上）", open=True):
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

        # --- 第二大分頁：DCT 數位浮水印系統 ---
        with gr.Tab("🔐 DCT 頻域數位浮水印系統", id="watermark_tab"):
            with gr.Tabs():
                # 嵌入子頁
                with gr.Tab("1. 浮水印嵌入 (Embedding)"):
                    with gr.Row():
                        host_in = gr.Image(label="原圖 f(x,y)（自動縮放為 256×256）", type="numpy")
                        wm_in = gr.Image(label="浮水印 Logo w(x,y)（選填，未上傳將使用內建 128×128 Logo）", type="numpy")
                    with gr.Row():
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

                # 擷取子頁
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
    # Part 5: Events Mapping & Binding
    # =====================================================================
    # 影像處理控制台事件
    common_inputs = [
        img_input, contrast,
        r_slider, g_slider, b_slider,
        y_slider, u_slider, v_slider,
        gauss_slider, median_slider, bilateral_slider, sharpen_slider,
        effect_dropdown,
    ]
    common_outputs = [img_output, hist_output, stats_md, changes_md, param_box]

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

    # 數位浮水印系統事件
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
        theme=gr.themes.Soft(),
        server_name="0.0.0.0",
        server_port=port,
    )
