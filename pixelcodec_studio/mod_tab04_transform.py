import math
import gradio as gr
import cv2
import numpy as np

from theme_ui import CHART_PALETTE
from core_utils import (
    SAMPLE_IMAGE_CHOICES,
    JPEG_Q_LUMA,
    JPEG_Q_CHROMA,
    normalize_rgb,
    to_gray_u8,
    calc_psnr,
    calc_ssim,
    calc_mae,
    calc_blockiness,
    calc_entropy,
    fmt_psnr,
    make_error_heatmap,
    vis_spectrum,
    generate_sample_image,
    export_zip_report,
)


# =====================================================================
# Core Transform Matrices & Quantization Helpers (Reusable by Tab 06)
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
        seq = [int(np.sum(np.diff(np.sign(row)) != 0)) for row in h]
        return (h[np.argsort(seq)] / math.sqrt(n)).astype(np.float32)

    # Haar 正交轉換
    mat = np.zeros((n, n), dtype=np.float32)
    mat[0, :] = 1.0 / math.sqrt(n)
    row_idx = 1
    for p in range(int(math.log2(n))):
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
            for r in range(min(s, n - 1), max(0, s - n + 1) - 1, -1):
                coords.append((r, s - r))
        else:
            for c in range(min(s, n - 1), max(0, s - n + 1) - 1, -1):
                coords.append((s - c, c))
    return coords


def jpeg_scaled_qtable(base_q, quality):
    q = int(np.clip(quality, 1, 100))
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return np.clip(np.floor((base_q * scale + 50.0) / 100.0), 1.0, 255.0).astype(np.float32)


def transform_plane(plane_u8, T, n, mode, keep_k, thresh, q_table=None):
    h, w = plane_u8.shape
    bh, bw = h // n, w // n
    src = plane_u8[:bh * n, :bw * n].astype(np.float32) - 128.0
    blocks = src.reshape(bh, n, bw, n).transpose(0, 2, 1, 3)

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
        for r, c in zigzag_indices(n)[:min(int(keep_k), n * n)]:
            mask[r, c] = 1.0
        coeffs_mod = coeffs * mask
        quant_symbols = np.round(coeffs_mod).astype(np.int32)
    else:
        coeffs_mod = np.where(np.abs(coeffs) >= float(thresh), coeffs, 0.0)
        quant_symbols = np.round(coeffs_mod).astype(np.int32)

    rec = (T.T @ coeffs_mod @ T).transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    rec_u8 = np.clip(np.round(rec + 128.0), 0, 255).astype(np.uint8)
    spec_orig = coeffs.transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    spec_mod = coeffs_mod.transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    nz_ratio = float(np.count_nonzero(quant_symbols)) / quant_symbols.size
    return rec_u8, spec_orig, spec_mod, nz_ratio, calc_entropy(quant_symbols)


# =====================================================================
# KLT / PCA Transform (Data-Adaptive Karhunen-Loeve Transform)
# =====================================================================
def fit_klt_basis(plane_u8, n):
    h, w = plane_u8.shape
    bh, bw = h // n, w // n
    src = plane_u8[:bh * n, :bw * n].astype(np.float64)
    vecs = src.reshape(bh, n, bw, n).transpose(0, 2, 1, 3).reshape(-1, n * n)
    mean_vec = np.mean(vecs, axis=0)
    centered = vecs - mean_vec
    cov = (centered.T @ centered) / max(len(vecs), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    U = eigvecs[:, order].T.astype(np.float32)  # rows = principal basis vectors
    return U, mean_vec.astype(np.float32), eigvals, bh, bw


def transform_plane_klt(plane_u8, n, mode, keep_k, thresh, q_table=None):
    U, mean_vec, _, bh, bw = fit_klt_basis(plane_u8, n)
    src = plane_u8[:bh * n, :bw * n].astype(np.float32)
    vecs = src.reshape(bh, n, bw, n).transpose(0, 2, 1, 3).reshape(-1, n * n)
    coeffs = (vecs - mean_vec) @ U.T  # shape: (M, n*n)

    if mode == "JPEG 量化表模式":
        qt = q_table if q_table is not None else np.ones((n, n), dtype=np.float32)
        if qt.shape[0] != n:
            qt = cv2.resize(qt, (n, n), interpolation=cv2.INTER_LINEAR)
        zz = zigzag_indices(n)
        q_1d = np.array([qt[r, c] for (r, c) in zz], dtype=np.float32)
        q_coeffs = np.round(coeffs / q_1d)
        coeffs_mod = q_coeffs * q_1d
        quant_symbols = q_coeffs.astype(np.int32)
    elif mode == "區域保留 (Zonal Zigzag 前 K 項)":
        k = min(int(keep_k), n * n)
        coeffs_mod = coeffs.copy()
        coeffs_mod[:, k:] = 0.0
        quant_symbols = np.round(coeffs_mod).astype(np.int32)
    else:
        coeffs_mod = np.where(np.abs(coeffs) >= float(thresh), coeffs, 0.0)
        quant_symbols = np.round(coeffs_mod).astype(np.int32)

    rec_vecs = coeffs_mod @ U + mean_vec
    rec = rec_vecs.reshape(bh, bw, n, n).transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    rec_u8 = np.clip(np.round(rec), 0, 255).astype(np.uint8)
    spec_orig = coeffs.reshape(bh, bw, n, n).transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    spec_mod = coeffs_mod.reshape(bh, bw, n, n).transpose(0, 2, 1, 3).reshape(bh * n, bw * n)
    nz_ratio = float(np.count_nonzero(quant_symbols)) / quant_symbols.size
    return rec_u8, spec_orig, spec_mod, nz_ratio, calc_entropy(quant_symbols), U


# =====================================================================
# Visualizations: Basis Grid & Energy Compaction Comparison
# =====================================================================
def render_basis_grid(T, n, is_klt=False):
    cell = max(14, 192 // n)
    pad = 2
    out_sz = n * (cell + pad) + pad
    canvas = np.full((out_sz, out_sz, 3), CHART_PALETTE["grid"], dtype=np.uint8)
    for u in range(n):
        for v in range(n):
            idx = u * n + v
            basis = T[idx].reshape(n, n) if is_klt else np.outer(T[u], T[v])
            bmin, bmax = float(basis.min()), float(basis.max())
            norm = ((basis - bmin) / (bmax - bmin) * 255.0).astype(np.uint8) if bmax - bmin > 1e-8 else np.full((n, n), 128, dtype=np.uint8)
            tile = cv2.resize(norm, (cell, cell), interpolation=cv2.INTER_NEAREST)
            y0, x0 = pad + u * (cell + pad), pad + v * (cell + pad)
            canvas[y0:y0 + cell, x0:x0 + cell] = cv2.cvtColor(tile, cv2.COLOR_GRAY2RGB)
    return canvas


def draw_energy_compaction_chart(gray_u8, n):
    """同圖比較 KLT、2D-DCT、WHT、Haar 的前 k 項係數累積能量佔比 (%)。"""
    bh, bw = gray_u8.shape[0] // n, gray_u8.shape[1] // n
    src = gray_u8[:bh * n, :bw * n].astype(np.float64)
    blocks = src.reshape(bh, n, bw, n).transpose(0, 2, 1, 3)
    mean_patch = np.mean(blocks, axis=(0, 1), keepdims=True)
    centered = blocks - mean_patch
    zz = zigzag_indices(n)
    d = n * n

    # 1. KLT eigenvalues (already ordered by descending variance)
    _, _, eigvals, _, _ = fit_klt_basis(gray_u8, n)
    klt_cum = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-9) * 100.0

    # 2. Orthogonal transforms in Zigzag order (AC/centered variance energy)
    curves = [("KLT / PCA (Optimal)", klt_cum, CHART_PALETTE["danger"])]
    specs = [
        ("2D-DCT", "2D-DCT (離散餘弦轉換)", CHART_PALETTE["primary"]),
        ("WHT", "Walsh-Hadamard (WHT)", CHART_PALETTE["accent"]),
        ("Haar", "Haar 正交轉換", CHART_PALETTE["warn"]),
    ]
    for short_name, kind, color in specs:
        T = build_transform_matrix(kind, n).astype(np.float64)
        c_arr = T @ centered @ T.T
        e_map = np.mean(c_arr ** 2, axis=(0, 1))
        e_zz = np.array([e_map[r, c] for (r, c) in zz], dtype=np.float64)
        cum = np.cumsum(e_zz) / max(float(np.sum(e_zz)), 1e-9) * 100.0
        curves.append((short_name, cum, color))

    h, w = 235, 580
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 48, 18, 42, 32
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    for y_pct in (50, 70, 85, 95, 100):
        py = pad_t + ph - int(((y_pct - 40.0) / 60.0) * ph)
        if pad_t <= py <= pad_t + ph:
            cv2.line(canvas, (pad_l, py), (pad_l + pw, py), CHART_PALETTE["grid"], 1)
            cv2.putText(canvas, f"{y_pct}%", (6, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    max_show = min(d, max(16, d // 2))
    for idx, (label, cum, color) in enumerate(curves):
        pts = []
        for k in range(max_show):
            cx = pad_l + int(k / max(max_show - 1, 1) * pw)
            val = float(np.clip(cum[k], 40.0, 100.0))
            cy = pad_t + ph - int(((val - 40.0) / 60.0) * ph)
            pts.append([cx, cy])
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, color, 2, cv2.LINE_AA)
        lx = pad_l + idx * 130
        cv2.line(canvas, (lx, 28), (lx + 14, 28), color, 3)
        cv2.putText(canvas, label, (lx + 18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.37, color, 1, cv2.LINE_AA)

    cv2.putText(canvas, f"Energy Compaction ({n}x{n} Block, Top 1..{max_show} Coeffs)", (pad_l, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "1", (pad_l, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, CHART_PALETTE["muted"], 1)
    cv2.putText(canvas, f"Kept Coefficients k (1..{max_show})", (pad_l + pw // 2 - 75, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, CHART_PALETTE["muted"], 1)
    cv2.putText(canvas, f"{max_show}", (pad_l + pw - 16, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, CHART_PALETTE["muted"], 1)
    return canvas


def run_transform_coding(image, tc_type, block_size_str, mode, keep_k, thresh, jpeg_q, color_mode):
    if image is None:
        return (None,) * 6 + ("請先上傳圖片或載入測試圖。",)

    n = int(block_size_str.split("×")[0])
    is_klt = (tc_type == "KLT / PCA (資料自適應最佳轉換)")
    gray_ref = to_gray_u8(image, size=256)
    energy_plot = draw_energy_compaction_chart(gray_ref, n)

    if is_klt:
        if color_mode == "彩色 JPEG 模擬 (YCbCr 4:2:0)":
            rgb = cv2.resize(normalize_rgb(image), (256, 256), interpolation=cv2.INTER_AREA)
            y_ch, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
            ql, qc = jpeg_scaled_qtable(JPEG_Q_LUMA, jpeg_q), jpeg_scaled_qtable(JPEG_Q_CHROMA, jpeg_q)
            y_rec, s_orig, s_mod, nz_y, bpp_y, U_y = transform_plane_klt(y_ch, n, mode, keep_k, thresh, ql)
            cr_h, _, _, nz_cr, bpp_cr, _ = transform_plane_klt(cv2.resize(cr, (128, 128), interpolation=cv2.INTER_AREA), n, mode, keep_k, thresh, qc)
            cb_h, _, _, nz_cb, bpp_cb, _ = transform_plane_klt(cv2.resize(cb, (128, 128), interpolation=cv2.INTER_AREA), n, mode, keep_k, thresh, qc)
            rec = cv2.cvtColor(cv2.merge([y_rec, cv2.resize(cr_h, (256, 256)), cv2.resize(cb_h, (256, 256))]), cv2.COLOR_YCrCb2RGB)
            orig_ref = rgb
            nz_ratio = (nz_y + 0.25 * nz_cr + 0.25 * nz_cb) / 1.5
            est_bpp, orig_bpp = bpp_y + 0.25 * bpp_cr + 0.25 * bpp_cb, 24.0
            basis_vis = render_basis_grid(U_y, n, is_klt=True)
        else:
            rec, s_orig, s_mod, nz_ratio, est_bpp, U_y = transform_plane_klt(gray_ref, n, mode, keep_k, thresh, jpeg_scaled_qtable(JPEG_Q_LUMA, jpeg_q))
            orig_ref, orig_bpp = gray_ref, 8.0
            basis_vis = render_basis_grid(U_y, n, is_klt=True)
    else:
        T = build_transform_matrix(tc_type, n)
        basis_vis = render_basis_grid(T, n, is_klt=False)
        if color_mode == "彩色 JPEG 模擬 (YCbCr 4:2:0)":
            rgb = cv2.resize(normalize_rgb(image), (256, 256), interpolation=cv2.INTER_AREA)
            y_ch, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
            ql, qc = jpeg_scaled_qtable(JPEG_Q_LUMA, jpeg_q), jpeg_scaled_qtable(JPEG_Q_CHROMA, jpeg_q)
            y_rec, s_orig, s_mod, nz_y, bpp_y = transform_plane(y_ch, T, n, mode, keep_k, thresh, ql)
            cr_h, _, _, nz_cr, bpp_cr = transform_plane(cv2.resize(cr, (128, 128), interpolation=cv2.INTER_AREA), T, n, mode, keep_k, thresh, qc)
            cb_h, _, _, nz_cb, bpp_cb = transform_plane(cv2.resize(cb, (128, 128), interpolation=cv2.INTER_AREA), T, n, mode, keep_k, thresh, qc)
            rec = cv2.cvtColor(cv2.merge([y_rec, cv2.resize(cr_h, (256, 256)), cv2.resize(cb_h, (256, 256))]), cv2.COLOR_YCrCb2RGB)
            orig_ref = rgb
            nz_ratio = (nz_y + 0.25 * nz_cr + 0.25 * nz_cb) / 1.5
            est_bpp, orig_bpp = bpp_y + 0.25 * bpp_cr + 0.25 * bpp_cb, 24.0
        else:
            rec, s_orig, s_mod, nz_ratio, est_bpp = transform_plane(gray_ref, T, n, mode, keep_k, thresh, jpeg_scaled_qtable(JPEG_Q_LUMA, jpeg_q))
            orig_ref, orig_bpp = gray_ref, 8.0

    err_map = make_error_heatmap(orig_ref, rec, gain=6.0)
    psnr = calc_psnr(orig_ref, rec)
    ssim = calc_ssim(orig_ref, rec)
    mae = calc_mae(orig_ref, rec)
    blk = calc_blockiness(rec, block_size=n)
    klt_note = "（KLT 需額外傳輸特徵基底矩陣，實務上 DCT 因不依賴影像且逼近 KLT 而成標準）" if is_klt else ""

    md = (
        f"### 轉換編碼結果（{tc_type}，區塊 `{n}×{n}`，{mode}）\n"
        f"| 指標 | 數值 | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **非零係數 / 理論熵估計** | `{nz_ratio * 100:.2f}%` / **`{est_bpp:.3f} bpp`** | 理論壓縮比 `{orig_bpp / max(est_bpp, 1e-4):.2f} : 1`（僅零階熵估計） |\n"
        f"| **重建品質指標** | PSNR **`{fmt_psnr(psnr)}`** ｜ SSIM `{ssim:.4f}` ｜ MAE `{mae:.2f}` | 區塊效應 Blockiness：`{blk:.2f}` {klt_note} |"
    )
    return rec, err_map, vis_spectrum(s_orig), vis_spectrum(s_mod), basis_vis, energy_plot, md


# =====================================================================
# Sub-tab 2: Progressive Zigzag Reconstruction + Real JPEG/WebP Sweep
# =====================================================================
def run_progressive_reconstruction(image, tc_type, k_current):
    if image is None:
        return None, None, "請先上傳圖片或載入測試圖。"
    gray = to_gray_u8(image, size=256)
    n = 8
    is_klt = (tc_type == "KLT / PCA (資料自適應最佳轉換)")
    T = None if is_klt else build_transform_matrix(tc_type, n)

    def _rec_at(k_val):
        if is_klt:
            r, _, _, _, _, _ = transform_plane_klt(gray, n, "區域保留 (Zonal Zigzag 前 K 項)", k_val, 0)
            return r
        r, _, _, _, _ = transform_plane(gray, T, n, "區域保留 (Zonal Zigzag 前 K 項)", k_val, 0)
        return r

    cur_rec = _rec_at(int(k_current))
    cur_psnr = calc_psnr(gray, cur_rec)
    cur_ssim = calc_ssim(gray, cur_rec)

    milestones = [1, 3, 6, 10, 15, 28]
    tiles = []
    for k_m in milestones:
        r_m = _rec_at(k_m)
        p_m = calc_psnr(gray, r_m)
        t_img = cv2.resize(cv2.cvtColor(r_m, cv2.COLOR_GRAY2RGB), (140, 140), interpolation=cv2.INTER_AREA)
        hdr = np.full((22, 140, 3), CHART_PALETTE["plot_bg"], dtype=np.uint8)
        cv2.line(hdr, (0, 21), (139, 21), CHART_PALETTE["border"], 1)
        cv2.putText(hdr, f"K={k_m:2d}/64 ({p_m:.1f}dB)", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, CHART_PALETTE["primary"], 1, cv2.LINE_AA)
        tiles.append(np.vstack([hdr, t_img]))
    strip = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])

    md = (
        f"### 逐步加入係數重建（`{tc_type}`，8×8 區塊，目前保留前 **`{int(k_current)} / 64`** 項）\n"
        f"- **目前畫質**：PSNR **`{fmt_psnr(cur_psnr)}`** ｜ SSIM `{cur_ssim:.4f}` ｜ 係數保留比例 `{int(k_current) / 64.0 * 100:.1f}%`\n"
        f"- 拖曳滑桿 `K` 可即時觀察從純直流塊狀 (`K=1`) 逐步疊加高頻細節的過程。"
    )
    return cur_rec, strip, md


def run_real_codec_sweep(image):
    """批次掃描 Q=5..95：比對真實 cv2.imencode JPEG / WebP 與模擬 8x8 DCT 熵位元率。"""
    if image is None:
        return None, None, "請先上傳圖片或載入測試圖。"

    rgb = cv2.resize(normalize_rgb(image), (256, 256), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    total_px = float(rgb.shape[0] * rgb.shape[1])
    T8 = build_transform_matrix("2D-DCT (離散餘弦轉換)", 8)
    y_ch, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    cr_half = cv2.resize(cr, (128, 128), interpolation=cv2.INTER_AREA)
    cb_half = cv2.resize(cb, (128, 128), interpolation=cv2.INTER_AREA)

    qualities = [5, 15, 30, 50, 70, 85, 95]
    sim_pts, jpg_pts, webp_pts = [], [], []
    rows = [
        "### 真實壓縮編碼 vs. 模擬 8×8 DCT 批次掃描對照（256×256 彩色影像）",
        "| Q | 模擬 DCT 熵 (bpp / PSNR) | 真實 JPEG (bpp / KB / PSNR / Blk) | 真實 WebP (bpp / KB / PSNR) |",
        "| :---: | :---: | :---: | :---: |",
    ]

    preview_tiles = []
    for q in qualities:
        # 1. 模擬 8x8 DCT (4:2:0)
        ql, qc = jpeg_scaled_qtable(JPEG_Q_LUMA, q), jpeg_scaled_qtable(JPEG_Q_CHROMA, q)
        y_rec, _, _, _, bpp_y = transform_plane(y_ch, T8, 8, "JPEG 量化表模式", 16, 0, ql)
        cr_r, _, _, _, bpp_cr = transform_plane(cr_half, T8, 8, "JPEG 量化表模式", 16, 0, qc)
        cb_r, _, _, _, bpp_cb = transform_plane(cb_half, T8, 8, "JPEG 量化表模式", 16, 0, qc)
        sim_rec = cv2.cvtColor(cv2.merge([y_rec, cv2.resize(cr_r, (256, 256)), cv2.resize(cb_r, (256, 256))]), cv2.COLOR_YCrCb2RGB)
        sim_bpp = bpp_y + 0.25 * bpp_cr + 0.25 * bpp_cb
        sim_psnr = calc_psnr(rgb, sim_rec)
        sim_pts.append((sim_bpp, sim_psnr))

        # 2. 真實 JPEG (含檔頭、DC 差分、RLC + Huffman)
        ok_j, buf_j = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        dec_j = cv2.cvtColor(cv2.imdecode(buf_j, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if ok_j else rgb
        jpg_kb = len(buf_j) / 1024.0
        jpg_bpp = (len(buf_j) * 8.0) / total_px
        jpg_psnr = calc_psnr(rgb, dec_j)
        jpg_blk = calc_blockiness(dec_j, 8)
        jpg_pts.append((jpg_bpp, jpg_psnr))

        # 3. 真實 WebP (現代區塊預測 + 算術編碼)
        ok_w, buf_w = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), q])
        if ok_w:
            dec_w = cv2.cvtColor(cv2.imdecode(buf_w, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            w_kb = len(buf_w) / 1024.0
            w_bpp = (len(buf_w) * 8.0) / total_px
            w_psnr = calc_psnr(rgb, dec_w)
            webp_pts.append((w_bpp, w_psnr))
            w_cell = f"`{w_bpp:.2f}` / {w_kb:.1f}KB / **{w_psnr:.2f}dB**"
        else:
            w_cell = "環境不支援 WebP"

        rows.append(
            f"| **{q}** | `{sim_bpp:.2f}` / {sim_psnr:.2f}dB | `{jpg_bpp:.2f}` / {jpg_kb:.1f}KB / **{jpg_psnr:.2f}dB** / `{jpg_blk:.1f}` | {w_cell} |"
        )

        if q == 15:
            for tag, im in ((f"Orig", rgb), (f"Sim DCT Q=15", sim_rec), (f"Real JPEG Q=15", dec_j)):
                t = cv2.resize(im, (170, 170), interpolation=cv2.INTER_AREA)
                hdr = np.full((22, 170, 3), CHART_PALETTE["plot_bg"], dtype=np.uint8)
                cv2.putText(hdr, tag, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, CHART_PALETTE["text"], 1, cv2.LINE_AA)
                preview_tiles.append(np.vstack([hdr, t]))

    # 繪製淺色 R-D 比較圖
    h, w = 280, 580
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 52, 20, 42, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)

    all_bpp = [p[0] for p in (sim_pts + jpg_pts + webp_pts)]
    max_x = max(4.0, math.ceil(max(all_bpp)))
    min_y, max_y = 20.0, 52.0

    for gx in range(0, int(max_x) + 1):
        px = pad_l + int(gx / max_x * pw)
        cv2.line(canvas, (px, pad_t), (px, pad_t + ph), CHART_PALETTE["grid"], 1)
        cv2.putText(canvas, str(gx), (px - 4, pad_t + ph + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, CHART_PALETTE["muted"], 1)
    for gy in range(20, 55, 5):
        py = pad_t + ph - int((gy - min_y) / (max_y - min_y) * ph)
        cv2.line(canvas, (pad_l, py), (pad_l + pw, py), CHART_PALETTE["grid"], 1)
        cv2.putText(canvas, f"{gy}dB", (6, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    series = [
        ("Sim 8x8 DCT (Entropy)", sim_pts, CHART_PALETTE["warn"]),
        ("Real JPEG (cv2)", jpg_pts, CHART_PALETTE["primary"]),
        ("Real WebP (cv2)", webp_pts, CHART_PALETTE["accent"]),
    ]
    for idx, (lbl, pts, col) in enumerate(series):
        pix = []
        for bx, py_v in pts:
            cx = pad_l + int(np.clip(bx / max_x, 0.0, 1.0) * pw)
            cy = pad_t + ph - int(np.clip((py_v - min_y) / (max_y - min_y), 0.0, 1.0) * ph)
            pix.append([cx, cy])
            cv2.circle(canvas, (cx, cy), 4, col, -1, cv2.LINE_AA)
        if len(pix) >= 2:
            cv2.polylines(canvas, [np.array(pix, dtype=np.int32).reshape((-1, 1, 2))], False, col, 2, cv2.LINE_AA)
        lx = pad_l + idx * 170
        cv2.line(canvas, (lx, 28), (lx + 14, 28), col, 3)
        cv2.putText(canvas, lbl, (lx + 18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    cv2.putText(canvas, "Real JPEG / WebP File Bitrate vs. Simulated DCT Entropy (Q=5..95)", (pad_l, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.41, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "Bitrate (bpp)", (pad_l + pw // 2 - 36, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, CHART_PALETTE["muted"], 1)

    preview = np.hstack(preview_tiles) if preview_tiles else None
    rows.append("\n> **解讀重點**：真實 JPEG 包含檔案標頭（約 600 bytes）與 RLC/Huffman 封裝，因此極低 Q 時檔案位元率略高於純理論熵；WebP 因採幀內預測與算術編碼，在同畫質下通常更省位元率。")
    return canvas, preview, "\n".join(rows)


# =====================================================================
# Tab 04 UI Assembly
# =====================================================================
def build_tab04(shared_img_state):
    """建置 04 轉換編碼與 JPEG 頁（左控制、右畫布）。"""
    def _pull(shared):
        return (shared, "[OK] 已載入全域共用影像。") if shared is not None else (gr.update(), "全域共用區目前為空。")

    def _push(img):
        return (normalize_rgb(img), "[OK] 已設為全域共用影像。") if img is not None else (gr.update(), "目前無影像可推送。")

    with gr.Tabs():
        # ==================== 子頁 1: 正交轉換與 KLT/PCA ====================
        with gr.Tab("正交轉換編碼 (DCT / KLT / WHT / Haar)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    tc_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=190)
                    with gr.Row():
                        tc_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        tc_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        tc_pull_btn = gr.Button("讀取共用圖", size="sm")
                        tc_push_btn = gr.Button("設為共用圖", size="sm")
                    tc_sync_md = gr.Markdown("")

                    tc_type = gr.Radio(
                        choices=[
                            "2D-DCT (離散餘弦轉換)",
                            "KLT / PCA (資料自適應最佳轉換)",
                            "Walsh-Hadamard (WHT)",
                            "Haar 正交轉換",
                        ],
                        value="2D-DCT (離散餘弦轉換)",
                        label="轉換基底類型",
                    )
                    with gr.Row():
                        tc_block_size = gr.Radio(choices=["4×4", "8×8", "16×16"], value="8×8", label="區塊大小")
                        tc_color_mode = gr.Radio(
                            choices=["灰階模式", "彩色 JPEG 模擬 (YCbCr 4:2:0)"],
                            value="彩色 JPEG 模擬 (YCbCr 4:2:0)",
                            label="色彩模式",
                        )
                    tc_mode = gr.Radio(
                        choices=["JPEG 量化表模式", "區域保留 (Zonal Zigzag 前 K 項)", "門檻值修剪 (Threshold Coding)"],
                        value="JPEG 量化表模式",
                        label="係數壓縮策略",
                    )
                    tc_jpeg_q = gr.Slider(1, 100, value=30, step=1, label="JPEG 品質因子 Q")
                    with gr.Row():
                        tc_keep_k = gr.Slider(1, 64, value=10, step=1, label="Zonal 保留數 K")
                        tc_thresh = gr.Slider(0, 120, value=15, step=1, label="Threshold 門檻 T")
                    tc_run_btn = gr.Button("執行轉換編碼與能量分析", variant="primary")
                    tc_export_btn = gr.Button("匯出本頁報告 (ZIP)", variant="secondary", size="sm")
                    tc_export_file = gr.File(label="下載報告", interactive=False)

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    tc_md = gr.Markdown("執行後可同台比較 **KLT / DCT / WHT / Haar** 的基底形狀、能量集中曲線與區塊效應。")
                    with gr.Row():
                        tc_rec_out = gr.Image(label="轉換重建影像", interactive=False, format="png")
                        tc_err_out = gr.Image(label="誤差熱力圖 (6×)", interactive=False, format="png")
                        tc_basis_out = gr.Image(label="正交 / 特徵基底函數 (Basis)", interactive=False, format="png")
                    tc_energy_out = gr.Image(label="四種轉換之累積能量集中度比較 (KLT vs DCT vs WHT vs Haar)", interactive=False, format="png")
                    with gr.Row():
                        tc_spec_orig_out = gr.Image(label="步驟 1：原始轉換係數頻譜", interactive=False, format="png")
                        tc_spec_mod_out = gr.Image(label="步驟 2：量化／修剪後頻譜", interactive=False, format="png")

        # ==================== 子頁 2: 逐步係數重建 ====================
        with gr.Tab("逐步加入係數重建 (Progressive Zigzag / KLT)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    pg_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=190)
                    with gr.Row():
                        pg_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="類人像平滑紋理 (Portrait-like)", label="標準測試圖", scale=3)
                        pg_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        pg_pull_btn = gr.Button("讀取共用圖", size="sm")
                        pg_push_btn = gr.Button("設為共用圖", size="sm")
                    pg_sync_md = gr.Markdown("")

                    pg_type = gr.Radio(
                        choices=["2D-DCT (離散餘弦轉換)", "KLT / PCA (資料自適應最佳轉換)", "Walsh-Hadamard (WHT)"],
                        value="2D-DCT (離散餘弦轉換)",
                        label="轉換類型 (8×8 區塊)",
                    )
                    pg_k = gr.Slider(1, 64, value=6, step=1, label="累積保留前 K 項係數 (即時拖曳觀察)")
                    pg_run_btn = gr.Button("生成漸進重建比較", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    pg_md = gr.Markdown("觀察從 `K=1`（純 DC 平均值）逐步加入 AC 係數至 `K=64` 的重建演化。")
                    with gr.Row():
                        pg_cur_out = gr.Image(label="目前 K 值重建結果", interactive=False, format="png")
                        pg_strip_out = gr.Image(label="六階段漸進重建總覽 (K = 1, 3, 6, 10, 15, 28)", interactive=False, format="png")

        # ==================== 子頁 3: 真實 JPEG / WebP 批次掃描 ====================
        with gr.Tab("真實 JPEG / WebP 對照與批次掃描 (Q=5..95)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    rc_img_in = gr.Image(label="輸入彩色影像 (256×256)", type="numpy", height=200)
                    with gr.Row():
                        rc_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        rc_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        rc_pull_btn = gr.Button("讀取共用圖", size="sm")
                        rc_push_btn = gr.Button("設為共用圖", size="sm")
                    rc_sync_md = gr.Markdown("")
                    rc_run_btn = gr.Button("執行 Q=5..95 批次壓縮掃描", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    rc_plot_out = gr.Image(label="真實檔案位元率 vs. 模擬 DCT 熵率失真曲線", interactive=False, format="png")
                    rc_preview_out = gr.Image(label="低品質 (Q=15) 視覺對照：原圖 vs. 模擬 DCT vs. 真實 JPEG", interactive=False, format="png")
                    rc_table_md = gr.Markdown("點擊左側按鈕後，將以 `cv2.imencode` 實測真實 JPEG 與 WebP 檔案大小並對照模擬值。")

    # ==================== 事件綁定 ====================
    tc_sample_btn.click(fn=generate_sample_image, inputs=[tc_sample_dd], outputs=[tc_img_in])
    tc_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[tc_img_in, tc_sync_md])
    tc_push_btn.click(fn=_push, inputs=[tc_img_in], outputs=[shared_img_state, tc_sync_md])
    tc_run_btn.click(
        fn=run_transform_coding,
        inputs=[tc_img_in, tc_type, tc_block_size, tc_mode, tc_keep_k, tc_thresh, tc_jpeg_q, tc_color_mode],
        outputs=[tc_rec_out, tc_err_out, tc_spec_orig_out, tc_spec_mod_out, tc_basis_out, tc_energy_out, tc_md],
    )
    tc_export_btn.click(
        fn=lambda r, e, b, en, md: export_zip_report("tab04_transform", {"reconstructed": r, "error": e, "basis": b, "energy_compaction": en}, md) if r is not None else None,
        inputs=[tc_rec_out, tc_err_out, tc_basis_out, tc_energy_out, tc_md],
        outputs=[tc_export_file],
    )

    pg_sample_btn.click(fn=generate_sample_image, inputs=[pg_sample_dd], outputs=[pg_img_in])
    pg_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[pg_img_in, pg_sync_md])
    pg_push_btn.click(fn=_push, inputs=[pg_img_in], outputs=[shared_img_state, pg_sync_md])
    pg_run_btn.click(fn=run_progressive_reconstruction, inputs=[pg_img_in, pg_type, pg_k], outputs=[pg_cur_out, pg_strip_out, pg_md])
    pg_k.release(fn=run_progressive_reconstruction, inputs=[pg_img_in, pg_type, pg_k], outputs=[pg_cur_out, pg_strip_out, pg_md])

    rc_sample_btn.click(fn=generate_sample_image, inputs=[rc_sample_dd], outputs=[rc_img_in])
    rc_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[rc_img_in, rc_sync_md])
    rc_push_btn.click(fn=_push, inputs=[rc_img_in], outputs=[shared_img_state, rc_sync_md])
    rc_run_btn.click(fn=run_real_codec_sweep, inputs=[rc_img_in], outputs=[rc_plot_out, rc_preview_out, rc_table_md])
