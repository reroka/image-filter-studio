import math
import gradio as gr
import cv2
import numpy as np

from core_utils import (
    SAMPLE_IMAGE_CHOICES,
    normalize_rgb,
    to_gray_u8,
    calc_psnr,
    calc_ssim,
    calc_mae,
    calc_entropy,
    fmt_psnr,
    make_error_heatmap,
    compute_fft_spectrum,
    generate_sample_image,
    export_zip_report,
)


def _build_freq_filter_mask(h, w, filter_type, pass_mode, d0, butter_order):
    """建置中心化 2D 頻域轉移函數 H(u, v)。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = h / 2.0, w / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    cutoff = max(1.0, float(d0))

    if filter_type == "理想濾波 (Ideal)":
        h_lp = (dist <= cutoff).astype(np.float64)
    elif filter_type == "巴特沃斯 (Butterworth)":
        n = max(1, int(butter_order))
        h_lp = 1.0 / (1.0 + (dist / cutoff) ** (2 * n))
    else:
        h_lp = np.exp(-(dist ** 2) / (2.0 * (cutoff ** 2)))

    if pass_mode == "高通濾波 (High-Pass)":
        return 1.0 - h_lp
    return h_lp


def run_fft_and_freq_filter(image, win_type, filter_type, pass_mode, d0, butter_order):
    if image is None:
        return (None,) * 7 + ("請先上傳影像或載入測試圖。",)

    gray = to_gray_u8(image, size=256)
    h, w = gray.shape

    # 檢視用原圖頻譜（支援窗函數抑制邊界頻譜洩漏）
    spec_orig_vis, phase_vis = compute_fft_spectrum(gray, win_type)

    # 實際頻域濾波（對原圖做完整 2D DFT 以保持正確反轉換重建）
    F_shift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    total_energy = float(np.sum(np.abs(F_shift) ** 2)) or 1.0

    if filter_type == "無濾波（僅檢視 2D FFT 頻譜）":
        H = np.ones((h, w), dtype=np.float64)
        F_filt = F_shift
        rec_u8 = gray.copy()
        hpf_note = ""
    else:
        H = _build_freq_filter_mask(h, w, filter_type, pass_mode, d0, butter_order)
        F_filt = F_shift * H
        rec_raw = np.real(np.fft.ifft2(np.fft.ifftshift(F_filt)))
        if pass_mode == "高通濾波 (High-Pass)":
            # 高通濾波移除直流分量，加入 +128 偏移以便觀察正負邊緣響應
            rec_u8 = np.clip(np.round(rec_raw + 128.0), 0, 255).astype(np.uint8)
            hpf_note = "（高通結果已加 `+128` 灰階偏移以視覺化正負邊緣）"
        else:
            rec_u8 = np.clip(np.round(rec_raw), 0, 255).astype(np.uint8)
            hpf_note = ""

    # 濾波後振幅譜與轉移函數視覺化
    mag_filt = np.log1p(np.abs(F_filt))
    mx_f = float(np.max(mag_filt)) or 1.0
    spec_filt_vis = np.clip(mag_filt / mx_f * 255.0, 0, 255).astype(np.uint8)
    mask_vis = np.clip(H * 255.0, 0, 255).astype(np.uint8)
    err_map = make_error_heatmap(gray, rec_u8, gain=5.0)

    kept_energy = float(np.sum(np.abs(F_filt) ** 2)) / total_energy * 100.0
    psnr = calc_psnr(gray, rec_u8)
    ssim = calc_ssim(gray, rec_u8)
    ent = calc_entropy(gray)

    md = (
        f"### 2D FFT 頻譜與頻域濾波分析（`{filter_type}` / `{pass_mode}`）\n"
        f"| 指標 | 數值 | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **頻域設定** | 截止半徑 `D0={int(d0)}` ｜ 階數 `n={int(butter_order)}` | 頻譜檢視窗函數：`{win_type}` |\n"
        f"| **保留能量比例** | **`{kept_energy:.2f}%`** | 濾波後總頻譜能量佔比；原圖零階熵 `{ent:.3f} bpp` |\n"
        f"| **重建 PSNR / SSIM** | **`{fmt_psnr(psnr)}`** / `{ssim:.4f}` | 理想濾波器易產生振鈴效應 (Ringing)，高斯濾波最平滑 {hpf_note} |"
    )
    return gray, rec_u8, err_map, spec_orig_vis, mask_vis, spec_filt_vis, phase_vis, md


def run_spatial_subsampling(image, factor_str, prefilter, interp_mode, win_type):
    if image is None:
        return (None,) * 4 + ("請先上傳影像或載入高頻同心圓測試圖。",)

    gray = to_gray_u8(image, size=256)
    factor = int(factor_str.replace("×", ""))
    filtered = gray.copy()

    if prefilter == "Box 平均濾波 (Box Filter)":
        k = factor * 2 - 1
        filtered = cv2.blur(gray, (k, k))
    elif prefilter == "Triangular 三角濾波 (Bartlett)":
        vec = np.concatenate([np.arange(1, factor + 1), np.arange(factor - 1, 0, -1)]).astype(np.float32)
        vec /= np.sum(vec)
        filtered = cv2.filter2D(gray, -1, np.outer(vec, vec))
    elif prefilter == "Gaussian 高斯低通濾波":
        k = factor * 2 + 1
        filtered = cv2.GaussianBlur(gray, (k, k), sigmaX=factor * 0.6)

    small = filtered[::factor, ::factor]
    interp_flag = cv2.INTER_NEAREST if interp_mode == "最近鄰 (Nearest)" else cv2.INTER_LINEAR
    rec = cv2.resize(small, (256, 256), interpolation=interp_flag)

    err_map = make_error_heatmap(gray, rec, gain=6.0)
    spec_orig, _ = compute_fft_spectrum(gray, win_type)
    spec_sub, _ = compute_fft_spectrum(rec, win_type)

    psnr = calc_psnr(gray, rec)
    ssim = calc_ssim(gray, rec)
    mae = calc_mae(gray, rec)
    ratio = factor * factor

    md = (
        f"### 空間次取樣與抗混疊分析（倍率 `{factor}×`，前置濾波：`{prefilter}`）\n"
        f"| 指標 | 數值 | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **取樣點壓縮比** | **`{ratio} : 1`** (`{small.shape[1]}×{small.shape[0]}`) | 相當於 `{8.0 / ratio:.2f} bpp` |\n"
        f"| **重建品質** | PSNR **`{fmt_psnr(psnr)}`** ｜ SSIM `{ssim:.4f}` ｜ MAE `{mae:.2f}` | 對比無濾波與低通濾波可觀察高頻混疊 (Aliasing) 紋路差異 |"
    )
    return rec, err_map, spec_orig, spec_sub, md


def run_chroma_subsampling(image, mode):
    if image is None:
        return (None,) * 3 + ("請先上傳彩色影像或載入綜合測試圖。",)

    rgb = cv2.resize(normalize_rgb(image), (256, 256), interpolation=cv2.INTER_AREA)
    y_ch, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    h, w = y_ch.shape

    if mode == "4:4:4 (無次取樣)":
        cr_sub, cb_sub, bw_ratio = cr, cb, 1.0
    elif mode == "4:2:2 (水平減半)":
        cr_sub = cv2.resize(cv2.resize(cr, (w // 2, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        cb_sub = cv2.resize(cv2.resize(cb, (w // 2, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        bw_ratio = 2.0 / 3.0
    elif mode == "4:2:0 (水平與垂直皆減半)":
        cr_sub = cv2.resize(cv2.resize(cr, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        cb_sub = cv2.resize(cv2.resize(cb, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        bw_ratio = 0.5
    else:
        cr_sub = cv2.resize(cv2.resize(cr, (w // 4, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        cb_sub = cv2.resize(cv2.resize(cb, (w // 4, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        bw_ratio = 0.5

    rec = cv2.cvtColor(cv2.merge([y_ch, cr_sub, cb_sub]), cv2.COLOR_YCrCb2RGB)
    err_map = make_error_heatmap(rgb, rec, gain=8.0)

    mid = np.full_like(y_ch, 128)
    y_vis = cv2.cvtColor(y_ch, cv2.COLOR_GRAY2RGB)
    cb_vis = cv2.cvtColor(cv2.merge([mid, mid, cb_sub]), cv2.COLOR_YCrCb2RGB)
    cr_vis = cv2.cvtColor(cv2.merge([mid, cr_sub, mid]), cv2.COLOR_YCrCb2RGB)
    strip = np.hstack([cv2.resize(y_vis, (170, 170)), cv2.resize(cb_vis, (170, 170)), cv2.resize(cr_vis, (170, 170))])

    for x0, title in ((6, "Y (Luma)"), (176, "Cb (Blue-Diff)"), (346, "Cr (Red-Diff)")):
        cv2.rectangle(strip, (x0, 6), (x0 + 112, 24), (255, 255, 255), -1)
        cv2.putText(strip, title, (x0 + 5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 23, 42), 1, cv2.LINE_AA)

    psnr, ssim = calc_psnr(rgb, rec), calc_ssim(rgb, rec)
    md = (
        f"### 色度次取樣分析（`{mode}`）\n"
        f"- **頻寬佔比**：原始 24-bit RGB 的 **`{bw_ratio * 100:.1f}%`**（`{24 * bw_ratio:.1f} bpp`，壓縮比 `{1.0 / bw_ratio:.2f} : 1`）\n"
        f"- **重建品質**：PSNR **`{fmt_psnr(psnr)}`** ｜ SSIM `{ssim:.4f}`"
    )
    return rec, err_map, strip, md


def build_tab02(shared_img_state):
    """建置 02 頻譜、頻域濾波與次取樣頁（左控制、右畫布）。"""
    def _pull(shared):
        return (shared, "[OK] 已載入全域共用影像。") if shared is not None else (gr.update(), "全域共用區目前為空。")

    def _push(img):
        return (normalize_rgb(img), "[OK] 已設為全域共用影像。") if img is not None else (gr.update(), "目前無影像可推送。")

    with gr.Tabs():
        # ==================== 子頁 1: 2D FFT 與頻域濾波 ====================
        with gr.Tab("2D FFT 頻譜與頻域濾波"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    fft_img_in = gr.Image(label="輸入影像 (自動縮放 256×256 灰階)", type="numpy", height=200)
                    with gr.Row():
                        fft_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        fft_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        fft_pull_btn = gr.Button("讀取共用圖", size="sm")
                        fft_push_btn = gr.Button("設為共用圖", size="sm")
                    fft_sync_md = gr.Markdown("")

                    fft_filter_type = gr.Radio(
                        choices=[
                            "無濾波（僅檢視 2D FFT 頻譜）",
                            "理想濾波 (Ideal)",
                            "巴特沃斯 (Butterworth)",
                            "高斯濾波 (Gaussian)",
                        ],
                        value="高斯濾波 (Gaussian)",
                        label="頻域濾波器類型",
                    )
                    fft_pass_mode = gr.Radio(choices=["低通濾波 (Low-Pass)", "高通濾波 (High-Pass)"], value="低通濾波 (Low-Pass)", label="通帶模式")
                    with gr.Row():
                        fft_d0 = gr.Slider(4, 120, value=32, step=2, label="截止頻率半徑 D0")
                        fft_order = gr.Slider(1, 6, value=2, step=1, label="Butterworth 階數 n")
                    fft_win = gr.Radio(choices=["Hanning", "Hamming", "Rectangular"], value="Hanning", label="原圖頻譜窗函數 (抑制洩漏)")
                    fft_run_btn = gr.Button("執行 2D FFT 與頻域濾波", variant="primary")
                    fft_export_btn = gr.Button("匯出本頁報告 (ZIP)", variant="secondary", size="sm")
                    fft_export_file = gr.File(label="下載報告", interactive=False)

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    fft_md = gr.Markdown("選擇濾波器與截止頻率 `D0` 後點擊執行，可同步觀察空間域重建結果與濾波前後頻譜變化。")
                    with gr.Row():
                        fft_orig_out = gr.Image(label="原圖 (256×256)", interactive=False, format="png")
                        fft_rec_out = gr.Image(label="頻域濾波重建結果 (IDFT)", interactive=False, format="png")
                        fft_err_out = gr.Image(label="誤差熱力圖 (5×)", interactive=False, format="png")
                    with gr.Row():
                        fft_spec_orig = gr.Image(label="原圖振幅譜 |F(u,v)|", interactive=False, format="png")
                        fft_mask_out = gr.Image(label="濾波器轉移函數 H(u,v)", interactive=False, format="png")
                        fft_spec_filt = gr.Image(label="濾波後振幅譜 |F·H|", interactive=False, format="png")
                        fft_phase_out = gr.Image(label="原圖相位譜 Phase", interactive=False, format="png")

        # ==================== 子頁 2: 空間次取樣與抗混疊 ====================
        with gr.Tab("空間次取樣與抗混疊 (Spatial Subsampling)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    ss_img_in = gr.Image(label="輸入影像 (推薦使用高頻同心圓)", type="numpy", height=200)
                    with gr.Row():
                        ss_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="高頻同心圓 (Zone Plate)", label="標準測試圖", scale=3)
                        ss_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        ss_pull_btn = gr.Button("讀取共用圖", size="sm")
                        ss_push_btn = gr.Button("設為共用圖", size="sm")
                    ss_sync_md = gr.Markdown("")

                    ss_factor = gr.Radio(choices=["2×", "4×", "8×"], value="4×", label="降取樣倍率 (Factor)")
                    ss_prefilter = gr.Radio(
                        choices=[
                            "無濾波 (Direct Decimation / 觀察 Aliasing)",
                            "Box 平均濾波 (Box Filter)",
                            "Triangular 三角濾波 (Bartlett)",
                            "Gaussian 高斯低通濾波",
                        ],
                        value="無濾波 (Direct Decimation / 觀察 Aliasing)",
                        label="前置低通濾波器 (Anti-Aliasing Pre-filter)",
                    )
                    ss_interp = gr.Radio(choices=["最近鄰 (Nearest)", "雙線性 (Bilinear)"], value="雙線性 (Bilinear)", label="重建內插方式")
                    ss_win = gr.Radio(choices=["Hanning", "Hamming", "Rectangular"], value="Hanning", label="頻譜窗函數")
                    ss_run_btn = gr.Button("執行空間次取樣與頻譜比對", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    ss_md = gr.Markdown("切換「無濾波」與「高斯低通濾波」，觀察高頻同心圓外圈的摩爾紋混疊 (Aliasing) 與頻譜折疊。")
                    with gr.Row():
                        ss_rec_out = gr.Image(label="次取樣重建圖", interactive=False, format="png")
                        ss_err_out = gr.Image(label="誤差熱力圖 (6×)", interactive=False, format="png")
                    with gr.Row():
                        ss_spec_orig = gr.Image(label="原圖 2D FFT 頻譜", interactive=False, format="png")
                        ss_spec_sub = gr.Image(label="次取樣重建後 2D FFT 頻譜", interactive=False, format="png")

        # ==================== 子頁 3: 色度次取樣 ====================
        with gr.Tab("色度次取樣 (YCbCr 4:4:4 / 4:2:2 / 4:2:0 / 4:1:1)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    cs_img_in = gr.Image(label="輸入彩色影像", type="numpy", height=200)
                    with gr.Row():
                        cs_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        cs_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        cs_pull_btn = gr.Button("讀取共用圖", size="sm")
                        cs_push_btn = gr.Button("設為共用圖", size="sm")
                    cs_sync_md = gr.Markdown("")

                    cs_mode = gr.Radio(
                        choices=["4:4:4 (無次取樣)", "4:2:2 (水平減半)", "4:2:0 (水平與垂直皆減半)", "4:1:1 (水平 1/4)"],
                        value="4:2:0 (水平與垂直皆減半)",
                        label="色度取樣格式",
                    )
                    cs_run_btn = gr.Button("執行色度次取樣", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    cs_md = gr.Markdown("利用人眼對明度 Y 敏感、對色度 Cb/Cr 較不敏感的特性節省頻寬。")
                    with gr.Row():
                        cs_rec_out = gr.Image(label="次取樣重建彩圖", interactive=False, format="png")
                        cs_err_out = gr.Image(label="誤差熱力圖 (8×)", interactive=False, format="png")
                    cs_planes_out = gr.Image(label="Y / Cb / Cr 通道分離檢視", interactive=False, format="png")

    # ==================== 事件綁定 ====================
    fft_sample_btn.click(fn=generate_sample_image, inputs=[fft_sample_dd], outputs=[fft_img_in])
    fft_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[fft_img_in, fft_sync_md])
    fft_push_btn.click(fn=_push, inputs=[fft_img_in], outputs=[shared_img_state, fft_sync_md])
    fft_run_btn.click(
        fn=run_fft_and_freq_filter,
        inputs=[fft_img_in, fft_win, fft_filter_type, fft_pass_mode, fft_d0, fft_order],
        outputs=[fft_orig_out, fft_rec_out, fft_err_out, fft_spec_orig, fft_mask_out, fft_spec_filt, fft_phase_out, fft_md],
    )
    fft_export_btn.click(
        fn=lambda o, r, s0, m, s1, md: export_zip_report(
            "tab02_freq", {"orig": o, "filtered": r, "spec_orig": s0, "filter_mask": m, "spec_filtered": s1}, md
        ) if o is not None else None,
        inputs=[fft_orig_out, fft_rec_out, fft_spec_orig, fft_mask_out, fft_spec_filt, fft_md],
        outputs=[fft_export_file],
    )

    ss_sample_btn.click(fn=generate_sample_image, inputs=[ss_sample_dd], outputs=[ss_img_in])
    ss_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[ss_img_in, ss_sync_md])
    ss_push_btn.click(fn=_push, inputs=[ss_img_in], outputs=[shared_img_state, ss_sync_md])
    ss_run_btn.click(
        fn=run_spatial_subsampling,
        inputs=[ss_img_in, ss_factor, ss_prefilter, ss_interp, ss_win],
        outputs=[ss_rec_out, ss_err_out, ss_spec_orig, ss_spec_sub, ss_md],
    )

    cs_sample_btn.click(fn=generate_sample_image, inputs=[cs_sample_dd], outputs=[cs_img_in])
    cs_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[cs_img_in, cs_sync_md])
    cs_push_btn.click(fn=_push, inputs=[cs_img_in], outputs=[shared_img_state, cs_sync_md])
    cs_run_btn.click(
        fn=run_chroma_subsampling,
        inputs=[cs_img_in, cs_mode],
        outputs=[cs_rec_out, cs_err_out, cs_planes_out, cs_md],
    )
