import json
import gradio as gr
import cv2
import numpy as np

from theme_ui import CHART_PALETTE
from core_utils import (
    SAMPLE_IMAGE_CHOICES,
    normalize_rgb,
    calc_psnr,
    calc_ssim,
    calc_mae,
    calc_blockiness,
    calc_entropy,
    fmt_psnr,
    make_error_heatmap,
    make_split_comparison,
    generate_sample_image,
    export_zip_report,
)

EFFECT_CHOICES = [
    "無",
    "灰階 (Grayscale)",
    "負片反轉 (Invert)",
    "復古懷舊 (Sepia)",
    "Canny 邊緣偵測",
    "Sobel 邊緣偵測",
    "浮雕效果 (Emboss)",
    "鉛筆素描 (Sketch)",
]

HIST_MODE_CHOICES = [
    "無",
    "全域直方圖均衡 (Global HE)",
    "局部對比增強 (CLAHE)",
    "直方圖匹配：均勻分布 (Uniform)",
    "直方圖匹配：常態分布 (Gaussian)",
    "直方圖匹配：雙峰分布 (Bimodal)",
]

THRESH_MODE_CHOICES = [
    "無",
    "手動二值化 (Manual)",
    "Otsu 自動最佳閾值",
]

DEFAULTS = {
    "contrast": 1.0,
    "gamma": 1.0,
    "log_gain": 0.0,
    "r": 0, "g": 0, "b": 0,
    "y": 0, "u": 0, "v": 0,
    "hist_mode": "無",
    "thresh_mode": "無",
    "thresh_val": 128,
    "gauss": 0, "median": 0, "bilateral": 0, "sharpen": 0.0,
    "effect": "無",
}


def _match_histogram_luma(luma_u8, target_mode):
    xs = np.arange(256, dtype=np.float64)
    if target_mode == "直方圖匹配：均勻分布 (Uniform)":
        pdf = np.ones(256, dtype=np.float64)
    elif target_mode == "直方圖匹配：常態分布 (Gaussian)":
        pdf = np.exp(-0.5 * ((xs - 128.0) / 42.0) ** 2)
    else:
        pdf = np.exp(-0.5 * ((xs - 64.0) / 26.0) ** 2) + np.exp(-0.5 * ((xs - 192.0) / 26.0) ** 2)
    pdf /= np.sum(pdf)
    target_cdf = np.cumsum(pdf)

    src_hist = cv2.calcHist([luma_u8], [0], None, [256], [0, 256]).flatten().astype(np.float64)
    src_cdf = np.cumsum(src_hist) / max(luma_u8.size, 1)
    lut = np.interp(src_cdf, target_cdf, xs)
    return np.clip(np.round(lut[luma_u8]), 0, 255).astype(np.uint8)


def apply_pipeline(
    orig_rgb, contrast, gamma, log_gain,
    r, g, b, y, u, v,
    hist_mode, thresh_mode, thresh_val,
    gauss_k, median_k, bilateral_d, sharpen_val, effect,
):
    if orig_rgb is None:
        return None, None

    img = orig_rgb.astype(np.float32)

    # 1. 點運算：對比、Gamma 冪次轉換、對數轉換
    if contrast != 1.0:
        img = (img - 128.0) * float(contrast) + 128.0

    if abs(float(gamma) - 1.0) > 1e-3:
        norm = np.clip(img, 0.0, 255.0) / 255.0
        img = (norm ** float(gamma)) * 255.0

    if float(log_gain) > 0.0:
        lg = float(log_gain)
        norm = np.clip(img, 0.0, 255.0) / 255.0
        log_mapped = np.log1p(lg * norm) / np.log1p(lg)
        img = log_mapped * 255.0

    img[:, :, 0] += float(r)
    img[:, :, 1] += float(g)
    img[:, :, 2] += float(b)
    img = np.clip(img, 0, 255).astype(np.uint8)

    if y != 0 or u != 0 or v != 0:
        yuv_img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV).astype(np.float32)
        yuv_img[:, :, 0] += float(y)
        yuv_img[:, :, 1] += float(u)
        yuv_img[:, :, 2] += float(v)
        img = cv2.cvtColor(np.clip(yuv_img, 0, 255).astype(np.uint8), cv2.COLOR_YUV2RGB)

    # 2. 直方圖均衡 / 匹配（作用於明度通道以維持色彩自然）
    if hist_mode != "無":
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        y_ch, cr, cb = cv2.split(ycrcb)
        if hist_mode == "全域直方圖均衡 (Global HE)":
            y_ch = cv2.equalizeHist(y_ch)
        elif hist_mode == "局部對比增強 (CLAHE)":
            y_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(y_ch)
        else:
            y_ch = _match_histogram_luma(y_ch, hist_mode)
        img = cv2.cvtColor(cv2.merge([y_ch, cr, cb]), cv2.COLOR_YCrCb2RGB)

    # 3. 空間濾波與銳化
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
        img = cv2.addWeighted(img, 1.0 + float(sharpen_val), blurred, -float(sharpen_val), 0)

    # 4. 特效與邊緣
    if effect == "灰階 (Grayscale)":
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    elif effect == "負片反轉 (Invert)":
        img = cv2.bitwise_not(img)
    elif effect == "復古懷舊 (Sepia)":
        kernel = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]])
        img = np.clip(cv2.transform(img, kernel), 0, 255).astype(np.uint8)
    elif effect == "Canny 邊緣偵測":
        img = cv2.cvtColor(cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 100, 200), cv2.COLOR_GRAY2RGB)
    elif effect == "Sobel 邊緣偵測":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        img = cv2.cvtColor(np.clip(cv2.magnitude(sx, sy), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif effect == "浮雕效果 (Emboss)":
        img = cv2.filter2D(img, -1, np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]))
    elif effect == "鉛筆素描 (Sketch)":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(255 - gray, (21, 21), 0)
        img = cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2RGB)

    # 5. 閾值化 / Otsu
    otsu_t = None
    if thresh_mode == "手動二值化 (Manual)":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, bw = cv2.threshold(gray, int(thresh_val), 255, cv2.THRESH_BINARY)
        img = cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)
    elif thresh_mode == "Otsu 自動最佳閾值":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        t_val, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_t = int(round(t_val))
        img = cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)

    return img, otsu_t


def draw_light_histogram(rgb_img):
    """淺色高對比 RGB + Y(Luma) 直方圖。"""
    if rgb_img is None:
        return None
    h, w = 188, 520
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 20
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    for frac in (0.25, 0.5, 0.75):
        gx = pad_l + int(frac * pw)
        gy = pad_t + int(frac * ph)
        cv2.line(canvas, (gx, pad_t), (gx, pad_t + ph), CHART_PALETTE["grid"], 1)
        cv2.line(canvas, (pad_l, gy), (pad_l + pw, gy), CHART_PALETTE["grid"], 1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    y_ch = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2YUV)[:, :, 0]
    channels = [
        (rgb_img[:, :, 0], CHART_PALETTE["danger"]),
        (rgb_img[:, :, 1], CHART_PALETTE["green"]),
        (rgb_img[:, :, 2], CHART_PALETTE["primary"]),
        (y_ch,             CHART_PALETTE["text"]),
    ]
    hists = [cv2.calcHist([ch], [0], None, [256], [0, 256]).flatten() for ch, _ in channels]
    inner_max = max(float(np.max(hist[1:255])) for hist in hists)
    global_max = max(float(np.max(hist)) for hist in hists)
    scale_max = inner_max if inner_max > 0 else (global_max if global_max > 0 else 1.0)

    xs = np.linspace(pad_l, pad_l + pw, 256).astype(np.int32)
    for hist, (_, color) in zip(hists, channels):
        norm = np.clip(hist / scale_max, 0.0, 1.0)
        ys = (pad_t + ph - 2 - norm * (ph - 8)).astype(np.int32)
        pts = np.column_stack((xs, ys)).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)

    cv2.putText(canvas, "R", (pad_l, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, CHART_PALETTE["danger"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "G", (pad_l + 22, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, CHART_PALETTE["green"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "B", (pad_l + 44, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, CHART_PALETTE["primary"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "Y (Luma)", (pad_l + 68, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "0", (pad_l, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, CHART_PALETTE["muted"], 1)
    cv2.putText(canvas, "128", (pad_l + pw // 2 - 12, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, CHART_PALETTE["muted"], 1)
    cv2.putText(canvas, "255", (pad_l + pw - 22, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, CHART_PALETTE["muted"], 1)
    return canvas


def build_stats_md(orig_rgb, proc_rgb, otsu_t=None):
    if orig_rgb is None or proc_rgb is None:
        return "上傳圖片或載入測試圖後，即時顯示 **RGB / YUV 統計值、PSNR、SSIM、MAE 與 Blockiness**。"

    h, w, c = orig_rgb.shape
    psnr_val = calc_psnr(orig_rgb, proc_rgb)
    ssim_val = calc_ssim(orig_rgb, proc_rgb)
    mae_val = calc_mae(orig_rgb, proc_rgb)
    blk_val = calc_blockiness(proc_rgb)
    orig_yuv = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2YUV)
    proc_yuv = cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2YUV)
    ent_y = calc_entropy(proc_yuv[:, :, 0])

    extra = f" ｜ **Otsu 閾值**：`{otsu_t}`" if otsu_t is not None else ""
    lines = [
        f"**規格**：`{w}×{h}×{c}` ｜ **PSNR**：`{fmt_psnr(psnr_val)}` ｜ **SSIM**：`{ssim_val:.4f}` ｜ **MAE**：`{mae_val:.2f}` ｜ **Blockiness**：`{blk_val:.2f}` ｜ **Y 熵值**：`{ent_y:.3f} bpp`{extra}",
        "",
        "| 通道 | 原圖平均 | 目前平均 (變化) | 原圖標準差 | 目前標準差 (變化) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    rows = [
        ("R (紅)", orig_rgb[:, :, 0], proc_rgb[:, :, 0]),
        ("G (綠)", orig_rgb[:, :, 1], proc_rgb[:, :, 1]),
        ("B (藍)", orig_rgb[:, :, 2], proc_rgb[:, :, 2]),
        ("Y (明度)", orig_yuv[:, :, 0], proc_yuv[:, :, 0]),
        ("U (色度)", orig_yuv[:, :, 1], proc_yuv[:, :, 1]),
        ("V (色度)", orig_yuv[:, :, 2], proc_yuv[:, :, 2]),
    ]
    for name, o, p in rows:
        om, pm = float(np.mean(o)), float(np.mean(p))
        os_, ps = float(np.std(o)), float(np.std(p))
        lines.append(f"| **{name}** | {om:.1f} | {pm:.1f} (`{pm - om:+.1f}`) | {os_:.1f} | {ps:.1f} (`{ps - os_:+.1f}`) |")
    return "\n".join(lines)


def build_changes_and_json(
    contrast, gamma, log_gain, r, g, b, y, u, v,
    hist_mode, thresh_mode, thresh_val,
    gauss_k, median_k, bilateral_d, sharpen_val, effect,
):
    current = {
        "contrast": round(float(contrast), 2),
        "gamma": round(float(gamma), 2),
        "log_gain": round(float(log_gain), 1),
        "r": int(r), "g": int(g), "b": int(b),
        "y": int(y), "u": int(u), "v": int(v),
        "hist_mode": hist_mode,
        "thresh_mode": thresh_mode,
        "thresh_val": int(thresh_val),
        "gauss": int(gauss_k), "median": int(median_k),
        "bilateral": int(bilateral_d), "sharpen": round(float(sharpen_val), 2),
        "effect": effect,
    }
    preset = {k: val for k, val in current.items() if val != DEFAULTS[k]}
    if current["thresh_mode"] != "手動二值化 (Manual)":
        preset.pop("thresh_val", None)
    json_str = json.dumps(preset, ensure_ascii=False)
    summary_md = "**目前變動項目**：尚無調整（原圖狀態）" if not preset else "**目前變動項目**：" + " · ".join(f"`{k}: {v}`" for k, v in preset.items())
    return summary_md, json_str


def build_tab01(shared_img_state):
    """建置 01 影像處理頁（左控制面板 + 右預覽畫布）。"""
    prev_brightness = gr.State(0)
    proc_cache_state = gr.State(None)

    with gr.Row(equal_height=False):
        # ==================== 左欄：輸入與參數控制面板 ====================
        with gr.Column(scale=4, min_width=340, elem_classes=["ctrl-panel"]):
            img_input = gr.Image(label="輸入影像（上傳或從下方載入測試圖）", type="numpy", height=220)
            with gr.Row():
                sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value=SAMPLE_IMAGE_CHOICES[0], label="內建標準測試圖", scale=3)
                load_sample_btn = gr.Button("載入", size="sm", scale=1)
            with gr.Row():
                pull_shared_btn = gr.Button("讀取全域共用圖", size="sm")
                push_shared_btn = gr.Button("設為全域共用圖", size="sm", variant="secondary")
            sync_status = gr.Markdown("")

            with gr.Tabs():
                with gr.Tab("點運算 / 色彩"):
                    with gr.Row():
                        brightness = gr.Slider(-100, 100, 0, step=1, label="亮度 (R/G/B 同步)")
                        contrast = gr.Slider(0.1, 3.0, 1.0, step=0.1, label="對比 (Contrast)")
                    with gr.Row():
                        gamma_slider = gr.Slider(0.2, 3.0, 1.0, step=0.05, label="Gamma 校正")
                        log_slider = gr.Slider(0.0, 20.0, 0.0, step=0.5, label="對數轉換強度 (Log)")
                    with gr.Row():
                        r_slider = gr.Slider(-100, 100, 0, step=1, label="R")
                        g_slider = gr.Slider(-100, 100, 0, step=1, label="G")
                        b_slider = gr.Slider(-100, 100, 0, step=1, label="B")
                    with gr.Row():
                        y_slider = gr.Slider(-100, 100, 0, step=1, label="Y")
                        u_slider = gr.Slider(-100, 100, 0, step=1, label="U")
                        v_slider = gr.Slider(-100, 100, 0, step=1, label="V")

                with gr.Tab("直方圖 / 閾值"):
                    hist_mode_dd = gr.Dropdown(choices=HIST_MODE_CHOICES, value="無", label="直方圖均衡與匹配")
                    thresh_mode_dd = gr.Radio(choices=THRESH_MODE_CHOICES, value="無", label="閾值二值化模式")
                    thresh_val_slider = gr.Slider(0, 255, 128, step=1, label="手動閾值 T（僅手動模式生效）")

                with gr.Tab("濾波 / 特效"):
                    gauss_slider = gr.Slider(0, 15, 0, step=1, label="高斯模糊 (Gaussian)")
                    median_slider = gr.Slider(0, 10, 0, step=1, label="中值濾波 (Median)")
                    bilateral_slider = gr.Slider(0, 15, 0, step=1, label="雙邊濾波 (Bilateral)")
                    sharpen_slider = gr.Slider(0.0, 3.0, 0.0, step=0.1, label="銳化 (Unsharp Mask)")
                    effect_dropdown = gr.Dropdown(choices=EFFECT_CHOICES, value="無", label="特效與邊緣偵測")

                with gr.Tab("配方與匯出"):
                    changes_md = gr.Markdown("**目前變動項目**：尚無調整（原圖狀態）")
                    param_box = gr.Textbox(label="參數配方 (JSON)", value="{}", lines=2, interactive=True)
                    with gr.Row():
                        apply_btn = gr.Button("套用 JSON", variant="primary", size="sm")
                        reset_btn = gr.Button("全部重置", variant="secondary", size="sm")
                    param_status = gr.Markdown("")
                    export_btn = gr.Button("匯出本頁實驗報告 (ZIP)", variant="secondary")
                    export_file = gr.File(label="下載報告壓縮檔", interactive=False)

        # ==================== 右欄：高對比畫布與數據監測 ====================
        with gr.Column(scale=7, elem_classes=["canvas-panel"]):
            with gr.Tabs():
                with gr.Tab("滑桿對比檢視 (Split View)"):
                    split_view_out = gr.Image(label="左：原圖 (ORIG) ｜ 右：處理結果 (PROC)", interactive=False, format="png", height=420)
                    split_slider = gr.Slider(0, 100, 50, step=1, label="拖曳分隔線位置 (%)")

                with gr.Tab("並排與誤差熱力圖"):
                    with gr.Row():
                        img_output = gr.Image(label="處理結果 (右上角可下載 PNG)", interactive=False, format="png", height=340)
                        diff_output = gr.Image(label="差異熱力圖 (4×)", interactive=False, format="png", height=340)

            with gr.Row():
                hist_output = gr.Image(label="RGB & Y(Luma) 即時直方圖", interactive=False, height=205, format="png", scale=5)
                with gr.Column(scale=6):
                    stats_md = gr.Markdown("上傳圖片或載入測試圖後，即時顯示 **RGB / YUV 統計值、PSNR、SSIM、MAE 與 Blockiness**。")

    # ==================== 事件邏輯綁定 ====================
    def render_outputs(
        image, contrast_v, gamma_v, log_v, r_v, g_v, b_v, y_v, u_v, v_v,
        h_mode, t_mode, t_val, g_k, m_k, bi_d, sh_v, eff, sp_pct,
    ):
        orig_rgb = normalize_rgb(image)
        proc_rgb, otsu_t = apply_pipeline(
            orig_rgb, contrast_v, gamma_v, log_v, r_v, g_v, b_v, y_v, u_v, v_v,
            h_mode, t_mode, t_val, g_k, m_k, bi_d, sh_v, eff,
        )
        split_img = make_split_comparison(orig_rgb, proc_rgb, sp_pct) if orig_rgb is not None else None
        diff_img = make_error_heatmap(orig_rgb, proc_rgb, gain=4.0) if orig_rgb is not None else None
        hist_img = draw_light_histogram(proc_rgb)
        s_md = build_stats_md(orig_rgb, proc_rgb, otsu_t)
        c_md, j_str = build_changes_and_json(
            contrast_v, gamma_v, log_v, r_v, g_v, b_v, y_v, u_v, v_v,
            h_mode, t_mode, t_val, g_k, m_k, bi_d, sh_v, eff,
        )
        return split_img, proc_rgb, diff_img, hist_img, s_md, c_md, j_str, proc_rgb

    def on_brightness_release(
        image, b_val, prev_b, contrast_v, gamma_v, log_v, r_v, g_v, b_c, y_v, u_v, v_v,
        h_mode, t_mode, t_val, g_k, m_k, bi_d, sh_v, eff, sp_pct,
    ):
        delta = int(b_val) - int(prev_b)
        nr = int(np.clip(r_v + delta, -100, 100))
        ng = int(np.clip(g_v + delta, -100, 100))
        nb = int(np.clip(b_c + delta, -100, 100))
        res = render_outputs(
            image, contrast_v, gamma_v, log_v, nr, ng, nb, y_v, u_v, v_v,
            h_mode, t_mode, t_val, g_k, m_k, bi_d, sh_v, eff, sp_pct,
        )
        return (nr, ng, nb, int(b_val)) + res

    def on_rgb_release(
        image, contrast_v, gamma_v, log_v, r_v, g_v, b_c, y_v, u_v, v_v,
        h_mode, t_mode, t_val, g_k, m_k, bi_d, sh_v, eff, sp_pct,
    ):
        avg_b = int(np.clip(round((r_v + g_v + b_c) / 3), -100, 100))
        res = render_outputs(
            image, contrast_v, gamma_v, log_v, r_v, g_v, b_c, y_v, u_v, v_v,
            h_mode, t_mode, t_val, g_k, m_k, bi_d, sh_v, eff, sp_pct,
        )
        return (avg_b, avg_b) + res

    def apply_preset_json(image, json_text, sp_pct):
        try:
            data = json.loads((json_text or "").strip() or "{}")
            if not isinstance(data, dict):
                raise ValueError("JSON 必須為物件")
        except Exception:
            return (*(gr.update() for _ in range(27)), "[ERROR] JSON 格式錯誤，請確認為 `{ ... }`。")

        cfg = DEFAULTS.copy()
        cfg["contrast"] = round(float(np.clip(float(data.get("contrast", 1.0)), 0.1, 3.0)), 1)
        cfg["gamma"] = round(float(np.clip(float(data.get("gamma", 1.0)), 0.2, 3.0)), 2)
        cfg["log_gain"] = round(float(np.clip(float(data.get("log_gain", 0.0)), 0.0, 20.0)), 1)
        for ch in ("r", "g", "b", "y", "u", "v"):
            cfg[ch] = int(np.clip(float(data.get(ch, 0)), -100, 100))
        cfg["hist_mode"] = data.get("hist_mode", "無") if data.get("hist_mode") in HIST_MODE_CHOICES else "無"
        cfg["thresh_mode"] = data.get("thresh_mode", "無") if data.get("thresh_mode") in THRESH_MODE_CHOICES else "無"
        cfg["thresh_val"] = int(np.clip(float(data.get("thresh_val", 128)), 0, 255))
        cfg["gauss"] = int(np.clip(float(data.get("gauss", 0)), 0, 15))
        cfg["median"] = int(np.clip(float(data.get("median", 0)), 0, 10))
        cfg["bilateral"] = int(np.clip(float(data.get("bilateral", 0)), 0, 15))
        cfg["sharpen"] = round(float(np.clip(float(data.get("sharpen", 0.0)), 0.0, 3.0)), 1)
        cfg["effect"] = data.get("effect", "無") if data.get("effect") in EFFECT_CHOICES else "無"

        avg_b = int(np.clip(round((cfg["r"] + cfg["g"] + cfg["b"]) / 3), -100, 100))
        res = render_outputs(
            image, cfg["contrast"], cfg["gamma"], cfg["log_gain"],
            cfg["r"], cfg["g"], cfg["b"], cfg["y"], cfg["u"], cfg["v"],
            cfg["hist_mode"], cfg["thresh_mode"], cfg["thresh_val"],
            cfg["gauss"], cfg["median"], cfg["bilateral"], cfg["sharpen"], cfg["effect"], sp_pct,
        )
        return (
            avg_b, cfg["r"], cfg["g"], cfg["b"], avg_b,
            cfg["contrast"], cfg["gamma"], cfg["log_gain"],
            cfg["y"], cfg["u"], cfg["v"],
            cfg["hist_mode"], cfg["thresh_mode"], cfg["thresh_val"],
            cfg["gauss"], cfg["median"], cfg["bilateral"], cfg["sharpen"], cfg["effect"],
            *res,
            "[OK] 已套用參數配方。",
        )

    def reset_all(image, sp_pct):
        return apply_preset_json(image, "{}", sp_pct)[:-1] + ("[OK] 已重置所有參數。",)

    def do_export(orig, proc, diff, hist_img, stats_text, recipe_json):
        if orig is None or proc is None:
            return None
        txt = f"=== PixelCodec Studio - Tab 01 Report ===\n\nRecipe JSON:\n{recipe_json}\n\nMetrics:\n{stats_text}\n"
        return export_zip_report(
            "tab01_spatial",
            {"original": normalize_rgb(orig), "processed": proc, "error_heatmap": diff, "histogram": hist_img},
            txt,
        )

    def push_to_shared(img):
        if img is None:
            return gr.update(), "目前沒有影像可推送。"
        return normalize_rgb(img), "[OK] 已推送至全域共用影像區，其他分頁可直接讀取。"

    def pull_from_shared(shared_img):
        if shared_img is None:
            return gr.update(), "全域共用區目前為空，請先在任一頁點擊「設為全域共用圖」。"
        return shared_img, "[OK] 已載入全域共用影像。"

    common_inputs = [
        img_input, contrast, gamma_slider, log_slider,
        r_slider, g_slider, b_slider, y_slider, u_slider, v_slider,
        hist_mode_dd, thresh_mode_dd, thresh_val_slider,
        gauss_slider, median_slider, bilateral_slider, sharpen_slider,
        effect_dropdown, split_slider,
    ]
    common_outputs = [
        split_view_out, img_output, diff_output, hist_output,
        stats_md, changes_md, param_box, proc_cache_state,
    ]

    load_sample_btn.click(fn=generate_sample_image, inputs=[sample_dd], outputs=[img_input])
    push_shared_btn.click(fn=push_to_shared, inputs=[img_input], outputs=[shared_img_state, sync_status])
    pull_shared_btn.click(fn=pull_from_shared, inputs=[shared_img_state], outputs=[img_input, sync_status])

    brightness.release(
        fn=on_brightness_release,
        inputs=[img_input, brightness, prev_brightness] + common_inputs[1:],
        outputs=[r_slider, g_slider, b_slider, prev_brightness] + common_outputs,
    )
    for rgb_ctrl in (r_slider, g_slider, b_slider):
        rgb_ctrl.release(fn=on_rgb_release, inputs=common_inputs, outputs=[brightness, prev_brightness] + common_outputs)

    for ctrl in (contrast, gamma_slider, log_slider, y_slider, u_slider, v_slider, thresh_val_slider, gauss_slider, median_slider, bilateral_slider, sharpen_slider):
        ctrl.release(fn=render_outputs, inputs=common_inputs, outputs=common_outputs)

    for dd in (img_input, hist_mode_dd, thresh_mode_dd, effect_dropdown):
        dd.change(fn=render_outputs, inputs=common_inputs, outputs=common_outputs)

    # 拉動分隔滑桿時只重繪對比圖，避免重算濾波造成延遲
    split_slider.change(
        fn=make_split_comparison,
        inputs=[img_input, proc_cache_state, split_slider],
        outputs=[split_view_out],
    )

    all_reset_outputs = [
        brightness, r_slider, g_slider, b_slider, prev_brightness,
        contrast, gamma_slider, log_slider,
        y_slider, u_slider, v_slider,
        hist_mode_dd, thresh_mode_dd, thresh_val_slider,
        gauss_slider, median_slider, bilateral_slider, sharpen_slider, effect_dropdown,
    ] + common_outputs + [param_status]

    apply_btn.click(fn=apply_preset_json, inputs=[img_input, param_box, split_slider], outputs=all_reset_outputs)
    reset_btn.click(fn=reset_all, inputs=[img_input, split_slider], outputs=all_reset_outputs)
    export_btn.click(
        fn=do_export,
        inputs=[img_input, proc_cache_state, diff_output, hist_output, stats_md, param_box],
        outputs=[export_file],
    )
