import math
import gradio as gr
import cv2
import numpy as np

from theme_ui import CHART_PALETTE
from core_utils import (
    SAMPLE_IMAGE_CHOICES,
    normalize_rgb,
    to_gray_u8,
    calc_mse,
    calc_psnr,
    calc_ssim,
    calc_entropy,
    fmt_psnr,
    make_error_heatmap,
    generate_sample_image,
    export_zip_report,
)

# 理論最佳 Lloyd-Max 量化器 SNR (dB) 參考表（單位變異數 Gaussian / Laplacian 訊號源）
THEORY_GAUSS_SNR = {1: 4.40, 2: 9.30, 3: 14.62, 4: 20.22, 5: 26.01, 6: 31.89, 7: 37.82, 8: 43.78}
THEORY_LAPLACE_SNR = {1: 3.01, 2: 7.54, 3: 12.64, 4: 18.13, 5: 23.87, 6: 29.74, 7: 35.69, 8: 41.66}


# =====================================================================
# 1. Scalar Quantization (Uniform / Lloyd-Max with Convergence / u-Law)
# =====================================================================
def compute_quantizer_levels(gray, method, n_bits):
    L = 1 << int(n_bits)
    if method == "均勻量化 (Uniform PCM)":
        step = 256.0 / L
        thresholds = np.array([i * step for i in range(1, L)], dtype=np.float64)
        levels = np.array([(i + 0.5) * step for i in range(L)], dtype=np.float64)
        return thresholds, levels, []

    if method == "μ-Law 非均勻壓擴量化":
        mu = 255.0
        u_edges = np.linspace(-1.0, 1.0, L + 1)
        u_mids = 0.5 * (u_edges[:-1] + u_edges[1:])
        def inv_mu(y):
            return np.sign(y) * (1.0 / mu) * ((1.0 + mu) ** np.abs(y) - 1.0)
        thresholds = (inv_mu(u_edges[1:-1]) + 1.0) * 127.5
        levels = (inv_mu(u_mids) + 1.0) * 127.5
        return thresholds, np.clip(levels, 0.0, 255.0), []

    # Lloyd-Max 迭代最佳化（同步記錄每次迭代的 MSE 收斂歷程）
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten().astype(np.float64)
    total_px = float(np.sum(hist)) or 1.0
    xs = np.arange(256, dtype=np.float64)
    levels = np.linspace(255.0 / (2 * L), 255.0 - 255.0 / (2 * L), L)
    mse_hist = []

    for _ in range(35):
        thresholds = 0.5 * (levels[:-1] + levels[1:])
        idx_map = np.digitize(xs, thresholds)
        iter_mse = float(np.sum(hist * ((xs - levels[idx_map]) ** 2)) / total_px)
        mse_hist.append(iter_mse)

        edges = np.concatenate(([0.0], thresholds, [256.0]))
        new_levels = levels.copy()
        for i in range(L):
            lo, hi = max(0, min(255, int(np.ceil(edges[i])))), max(0, min(256, int(np.ceil(edges[i + 1]))))
            w_sum = np.sum(hist[lo:hi]) if hi > lo else 0.0
            new_levels[i] = (np.sum(xs[lo:hi] * hist[lo:hi]) / w_sum) if w_sum > 0 else 0.5 * (edges[i] + edges[i + 1])
        if np.max(np.abs(new_levels - levels)) < 1e-3:
            levels = new_levels
            thresholds = 0.5 * (levels[:-1] + levels[1:])
            idx_map = np.digitize(xs, thresholds)
            mse_hist.append(float(np.sum(hist * ((xs - levels[idx_map]) ** 2)) / total_px))
            break
        levels = new_levels

    thresholds = 0.5 * (levels[:-1] + levels[1:])
    return thresholds, np.clip(levels, 0.0, 255.0), mse_hist


def apply_scalar_quant_core(gray, method, n_bits, use_dither=False):
    thresholds, levels, mse_hist = compute_quantizer_levels(gray, method, n_bits)
    if not use_dither:
        idx = np.digitize(gray.astype(np.float64), thresholds)
        return np.clip(np.round(levels[idx]), 0, 255).astype(np.uint8), thresholds, levels, mse_hist

    # 加速版 Floyd-Steinberg：使用原生 Python list 與 bisect 取代 NumPy 逐格純量索引（速度提升約 10 倍）
    from bisect import bisect_right
    h, w = gray.shape
    buf = gray.astype(np.float64).tolist()
    th_list = thresholds.tolist()
    lv_list = levels.tolist()
    w1, w2, w3, w4 = 7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0

    for r in range(h):
        row = buf[r]
        next_row = buf[r + 1] if r + 1 < h else None
        for c in range(w):
            old_val = row[c]
            new_val = lv_list[bisect_right(th_list, old_val)]
            row[c] = new_val
            err = old_val - new_val
            if c + 1 < w:
                row[c + 1] += err * w1
            if next_row is not None:
                if c > 0:
                    next_row[c - 1] += err * w2
                next_row[c] += err * w3
                if c + 1 < w:
                    next_row[c + 1] += err * w4

    rec = np.clip(np.round(np.array(buf, dtype=np.float64)), 0, 255).astype(np.uint8)
    return rec, thresholds, levels, mse_hist


def draw_quant_transfer_and_convergence(gray, thresholds, levels, mse_hist):
    """並排繪製淺色講義風「量化轉移曲線」與「Lloyd-Max 迭代收斂曲線」。"""
    h, w = 250, 620
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)

    # 左圖：量化轉移曲線 + 像素直方圖
    l_x0, l_y0, l_w, l_h = 40, 28, 250, 190
    cv2.rectangle(canvas, (l_x0, l_y0), (l_x0 + l_w, l_y0 + l_h), CHART_PALETTE["plot_bg"], -1)
    cv2.rectangle(canvas, (l_x0, l_y0), (l_x0 + l_w, l_y0 + l_h), CHART_PALETTE["border"], 1)
    cv2.line(canvas, (l_x0, l_y0 + l_h), (l_x0 + l_w, l_y0), CHART_PALETTE["grid"], 1, cv2.LINE_AA)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    h_max = float(np.max(hist)) or 1.0
    for i in range(256):
        px = l_x0 + int(i / 255.0 * l_w)
        bh = int((hist[i] / h_max) * (l_h * 0.62))
        cv2.line(canvas, (px, l_y0 + l_h - 1), (px, l_y0 + l_h - 1 - bh), (203, 213, 225), 1)

    xs = np.arange(256, dtype=np.float64)
    ys = levels[np.digitize(xs, thresholds)]
    pts = [[l_x0 + int(xv / 255.0 * l_w), l_y0 + l_h - int(yv / 255.0 * l_h)] for xv, yv in zip(xs, ys)]
    cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, CHART_PALETTE["primary"], 2, cv2.LINE_AA)
    cv2.putText(canvas, "Quantizer Transfer Curve & Hist", (l_x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "0", (l_x0 - 4, l_y0 + l_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, CHART_PALETTE["muted"], 1)
    cv2.putText(canvas, "255", (l_x0 + l_w - 22, l_y0 + l_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, CHART_PALETTE["muted"], 1)

    # 右圖：Lloyd-Max 收斂曲線
    r_x0, r_y0, r_w, r_h = 348, 28, 254, 190
    cv2.rectangle(canvas, (r_x0, r_y0), (r_x0 + r_w, r_y0 + r_h), CHART_PALETTE["plot_bg"], -1)
    cv2.rectangle(canvas, (r_x0, r_y0), (r_x0 + r_w, r_y0 + r_h), CHART_PALETTE["border"], 1)
    cv2.putText(canvas, "Lloyd-Max MSE Convergence", (r_x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, CHART_PALETTE["text"], 1, cv2.LINE_AA)

    if len(mse_hist) >= 2:
        mn, mx = min(mse_hist), max(mse_hist)
        span = max(mx - mn, 1e-6)
        c_pts = []
        for idx, mv in enumerate(mse_hist):
            cx = r_x0 + int(idx / (len(mse_hist) - 1) * (r_w - 12)) + 6
            cy = r_y0 + r_h - 10 - int(((mv - mn) / span) * (r_h - 24))
            c_pts.append([cx, cy])
            cv2.circle(canvas, (cx, cy), 2, CHART_PALETTE["accent"], -1, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(c_pts, dtype=np.int32).reshape((-1, 1, 2))], False, CHART_PALETTE["accent"], 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{mx:.1f}", (r_x0 - 42, r_y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
        cv2.putText(canvas, f"{mn:.1f}", (r_x0 - 42, r_y0 + r_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
        cv2.putText(canvas, f"Iter 1 .. {len(mse_hist)} (Final MSE={mse_hist[-1]:.2f})", (r_x0 + 8, r_y0 + r_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, CHART_PALETTE["muted"], 1)
    else:
        cv2.putText(canvas, "Select Lloyd-Max to view", (r_x0 + 38, r_y0 + r_h // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, CHART_PALETTE["muted"], 1, cv2.LINE_AA)
        cv2.putText(canvas, "iteration convergence curve", (r_x0 + 30, r_y0 + r_h // 2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, CHART_PALETTE["muted"], 1, cv2.LINE_AA)

    return canvas


def run_scalar_quant(image, method, n_bits, use_dither):
    if image is None:
        return (None,) * 4 + ("請先上傳圖片或載入測試圖。",)
    b = int(n_bits)
    gray = to_gray_u8(image, size=256)
    rec, thresholds, levels, mse_hist = apply_scalar_quant_core(gray, method, b, bool(use_dither))
    err_map = make_error_heatmap(gray, rec, gain=6.0)
    plot_img = draw_quant_transfer_and_convergence(gray, thresholds, levels, mse_hist)

    mse, psnr, ssim = calc_mse(gray, rec), calc_psnr(gray, rec), calc_ssim(gray, rec)
    sig_var = float(np.var(gray.astype(np.float64)))
    actual_snr = 10.0 * math.log10(sig_var / max(mse, 1e-12)) if mse > 0 else float("inf")
    h_orig, h_rec = calc_entropy(gray), calc_entropy(rec)

    snr_str = "INF dB" if math.isinf(actual_snr) else f"{actual_snr:.2f} dB"
    unif_theory = 6.02 * b
    gauss_theory = THEORY_GAUSS_SNR.get(b, 6.02 * b)
    lap_theory = THEORY_LAPLACE_SNR.get(b, 6.02 * b)

    md = (
        f"### PCM 純量量化結果（{method}，{b} bits / {1 << b} 階）\n"
        f"| 指標 | 數值 | 理論對照（{b}-bit 訊號源 SNR） |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **位元率 / 熵值** | `{b:.2f} bpp`（量化後熵 `{h_rec:.3f} bpp`，原圖 `{h_orig:.3f}`） | 均勻分布理論：`{unif_theory:.2f} dB` (`6.02B`) |\n"
        f"| **PSNR / SSIM / MSE** | **`{fmt_psnr(psnr)}`** / `{ssim:.4f}` / `{mse:.2f}` | Gaussian Lloyd-Max：`{gauss_theory:.2f} dB` |\n"
        f"| **本圖實測 SNR** | **`{snr_str}`** | Laplacian Lloyd-Max：`{lap_theory:.2f} dB` |"
    )
    return gray, rec, err_map, plot_img, md


# =====================================================================
# 2. Accelerated Closed-Loop DPCM
# =====================================================================
def dpcm_core(gray, predictor, n_bits, step_size):
    """加速版閉迴路 DPCM（改用 Python list 索引，消除 NumPy 逐格取值開銷）。"""
    h, w = gray.shape
    x_list = gray.astype(np.float64).tolist()
    rec = [[0.0] * w for _ in range(h)]
    pred_img = [[0.0] * w for _ in range(h)]
    raw_err = [[0.0] * w for _ in range(h)]
    q_indices = [[0] * w for _ in range(h)]

    delta = max(1.0, float(step_size))
    inv_delta = 1.0 / delta
    n_b = int(n_bits)
    max_q = (1 << (n_b - 1)) - 1
    min_q = -(1 << (n_b - 1))

    mode = 0
    if predictor == "1D 左鄰像素 (A)":
        mode = 1
    elif predictor == "1D 上鄰像素 (B)":
        mode = 2
    elif predictor == "2D 平均預測 ((A+B)/2)":
        mode = 3
    elif predictor == "2D 平面預測 (A+B-C)":
        mode = 4
    else:
        mode = 5  # MED

    for r in range(h):
        x_row = x_list[r]
        rec_row = rec[r]
        rec_prev = rec[r - 1] if r > 0 else None
        p_row = pred_img[r]
        e_row = raw_err[r]
        q_row = q_indices[r]
        for c in range(w):
            if r == 0 and c == 0:
                p = 128.0
            elif r == 0:
                p = rec_row[c - 1]
            elif c == 0:
                p = rec_prev[0]
            else:
                a = rec_row[c - 1]
                b = rec_prev[c]
                if mode == 1:
                    p = a
                elif mode == 2:
                    p = b
                elif mode == 3:
                    p = 0.5 * (a + b)
                elif mode == 4:
                    v = a + b - rec_prev[c - 1]
                    p = 0.0 if v < 0.0 else (255.0 if v > 255.0 else v)
                else:
                    cc = rec_prev[c - 1]
                    mx = a if a > b else b
                    mn = b if a > b else a
                    if cc >= mx:
                        p = mn
                    elif cc <= mn:
                        p = mx
                    else:
                        p = a + b - cc

            p_row[c] = p
            e = x_row[c] - p
            e_row[c] = e
            qi = int(round(e * inv_delta))
            if qi > max_q:
                qi = max_q
            elif qi < min_q:
                qi = min_q
            q_row[c] = qi
            val = p + qi * delta
            rec_row[c] = 0.0 if val < 0.0 else (255.0 if val > 255.0 else val)

    return (
        np.clip(np.round(np.array(pred_img, dtype=np.float64)), 0, 255).astype(np.uint8),
        np.array(raw_err, dtype=np.float64),
        np.array(q_indices, dtype=np.int32),
        np.clip(np.round(np.array(rec, dtype=np.float64)), 0, 255).astype(np.uint8),
    )


def draw_dpcm_hist_light(gray, raw_err):
    h, w = 205, 560
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 26, 16, 28, 22
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    cv2.line(canvas, (pad_l + pw // 2, pad_t), (pad_l + pw // 2, pad_t + ph), CHART_PALETTE["grid"], 1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    hist_o = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    err_shifted = np.clip(np.round(raw_err + 128.0), 0, 255).astype(np.uint8)
    hist_e = cv2.calcHist([err_shifted], [0], None, [256], [0, 256]).flatten()

    max_o, max_e = float(np.max(hist_o)) or 1.0, float(np.max(hist_e)) or 1.0
    xs = np.linspace(pad_l, pad_l + pw, 256).astype(np.int32)
    pts_o = np.column_stack((xs, (pad_t + ph - (hist_o / max_o) * (ph - 8)).astype(np.int32))).reshape((-1, 1, 2))
    pts_e = np.column_stack((xs, (pad_t + ph - (hist_e / max_e) * (ph - 8)).astype(np.int32))).reshape((-1, 1, 2))

    cv2.polylines(canvas, [pts_o], False, CHART_PALETTE["muted"], 2, cv2.LINE_AA)
    cv2.polylines(canvas, [pts_e], False, CHART_PALETTE["primary"], 2, cv2.LINE_AA)

    cv2.putText(canvas, "Original Pixel Hist [0..255]", (pad_l, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, CHART_PALETTE["muted"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "DPCM Residual [-128..+127] (Laplacian Peak)", (pad_l + 215, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, CHART_PALETTE["primary"], 1, cv2.LINE_AA)
    return canvas


def run_dpcm(image, predictor, n_bits, step_size):
    if image is None:
        return (None,) * 5 + ("請先上傳圖片或載入測試圖。",)
    gray = to_gray_u8(image, size=256)
    pred_img, raw_err, q_idx, rec = dpcm_core(gray, predictor, int(n_bits), float(step_size))
    res_vis = np.clip(np.round(raw_err * 2.0 + 128.0), 0, 255).astype(np.uint8)
    err_map = make_error_heatmap(gray, rec, gain=6.0)
    hist_plot = draw_dpcm_hist_light(gray, raw_err)

    h_orig = calc_entropy(gray)
    h_raw_res = calc_entropy(np.round(raw_err).astype(np.int32))
    h_q_idx = calc_entropy(q_idx)
    psnr, ssim = calc_psnr(gray, rec), calc_ssim(gray, rec)

    md = (
        f"### 閉迴路 DPCM 預測編碼（{predictor}，{int(n_bits)} bits，步階 `Δ={float(step_size):.1f}`）\n"
        f"- **熵值變化**：原圖 `{h_orig:.3f} bpp` → 未量化殘差 `{h_raw_res:.3f} bpp` → 量化後索引 **`{h_q_idx:.3f} bpp`**\n"
        f"- **重建品質**：PSNR **`{fmt_psnr(psnr)}`** ｜ SSIM `{ssim:.4f}`"
    )
    return pred_img, res_vis, rec, err_map, hist_plot, md


# =====================================================================
# 3. True LBG Splitting VQ & Tree-Structured VQ (TSVQ)
# =====================================================================
def _assign_nearest(blocks, codebook):
    """利用矩陣乘法展開 ||x - c||^2，高速計算所有向量之最近碼字。"""
    x2 = np.sum(blocks * blocks, axis=1, keepdims=True)
    c2 = np.sum(codebook * codebook, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, x2 + c2 - 2.0 * (blocks @ codebook.T))
    labels = np.argmin(d2, axis=1)
    min_d2 = d2[np.arange(len(blocks)), labels]
    return labels, float(np.mean(min_d2))


def _lbg_refine(blocks, codebook, max_iter=15, eps=1e-3):
    cb = codebook.copy()
    prev_mse = float("inf")
    labels = np.zeros(len(blocks), dtype=np.int32)
    cur_mse = 0.0
    for _ in range(max_iter):
        labels, cur_mse = _assign_nearest(blocks, cb)
        k = len(cb)
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                cb[i] = np.mean(blocks[mask], axis=0)
            else:
                # 空群處理：由最大群分裂補位
                counts = np.bincount(labels, minlength=k)
                big = int(np.argmax(counts))
                cb[i] = np.clip(cb[big] * 1.01 + 0.5, 0.0, 255.0)
        if abs(prev_mse - cur_mse) / max(prev_mse, 1e-6) < eps:
            break
        prev_mse = cur_mse
    labels, cur_mse = _assign_nearest(blocks, cb)
    return cb, labels, cur_mse / blocks.shape[1]


def train_lbg_splitting(blocks, target_k, split_eps=0.02):
    """標準 LBG 分裂演算法：由 K=1 逐步倍增至 target_k，記錄每次分裂失真。"""
    cb = np.mean(blocks, axis=0, keepdims=True).astype(np.float32)
    _, init_d2 = _assign_nearest(blocks, cb)
    stage_history = [(1, init_d2 / blocks.shape[1])]

    while len(cb) < target_k:
        perturb = np.maximum(np.abs(cb) * split_eps, 0.5).astype(np.float32)
        cb = np.vstack([np.clip(cb + perturb, 0.0, 255.0), np.clip(cb - perturb, 0.0, 255.0)])
        cb, labels, mse_px = _lbg_refine(blocks, cb, max_iter=15)
        stage_history.append((len(cb), mse_px))

    labels, final_d2 = _assign_nearest(blocks, cb)
    return cb, labels, stage_history


def train_tsvq(blocks, target_k, split_eps=0.02):
    """樹狀結構向量量化 (TSVQ)：每層對各葉節點做二元 LBG 分裂，搜尋複雜度由 O(K) 降至 O(log2 K)。"""
    depth = int(round(math.log2(target_k)))
    n = len(blocks)
    # 初始根節點
    leaves = [np.arange(n, dtype=np.int32)]
    centroids = [np.mean(blocks, axis=0).astype(np.float32)]
    init_mse = float(np.mean((blocks - centroids[0]) ** 2))
    stage_history = [(1, init_mse)]

    for _ in range(depth):
        new_leaves = []
        new_centroids = []
        total_sq_err = 0.0
        for idxs, cen in zip(leaves, centroids):
            if len(idxs) <= 1:
                c1 = cen.copy()
                c2 = np.clip(cen + 0.5, 0.0, 255.0)
                new_leaves.extend([idxs, np.array([], dtype=np.int32)])
                new_centroids.extend([c1, c2])
                continue
            sub = blocks[idxs]
            p = np.maximum(np.abs(cen) * split_eps, 0.5).astype(np.float32)
            pair_cb = np.vstack([np.clip(cen + p, 0.0, 255.0), np.clip(cen - p, 0.0, 255.0)])
            pair_cb, sub_lbl, _ = _lbg_refine(sub, pair_cb, max_iter=12)
            left_idx = idxs[sub_lbl == 0]
            right_idx = idxs[sub_lbl == 1]
            new_leaves.extend([left_idx, right_idx])
            new_centroids.extend([pair_cb[0], pair_cb[1]])
            if len(left_idx) > 0:
                total_sq_err += float(np.sum((blocks[left_idx] - pair_cb[0]) ** 2))
            if len(right_idx) > 0:
                total_sq_err += float(np.sum((blocks[right_idx] - pair_cb[1]) ** 2))
        leaves = new_leaves
        centroids = new_centroids
        stage_history.append((len(centroids), total_sq_err / blocks.size))

    cb = np.vstack(centroids).astype(np.float32)
    labels = np.zeros(n, dtype=np.int32)
    for cid, idxs in enumerate(leaves):
        if len(idxs) > 0:
            labels[idxs] = cid
    return cb, labels, stage_history


def draw_lbg_split_curve(stage_history, vq_mode):
    h, w = 220, 520
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 54, 24, 30, 32
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    ks = [s[0] for s in stage_history]
    mses = [s[1] for s in stage_history]
    psnrs = [10.0 * math.log10((255.0 ** 2) / max(m, 1e-6)) for m in mses]

    max_m = max(mses) or 1.0
    n = len(ks)
    pts = []
    for i, (k_val, m_val, p_val) in enumerate(zip(ks, mses, psnrs)):
        cx = pad_l + int(i / max(n - 1, 1) * (pw - 24)) + 12
        cy = pad_t + ph - 10 - int((m_val / max_m) * (ph - 26))
        pts.append([cx, cy])
        cv2.circle(canvas, (cx, cy), 4, CHART_PALETTE["primary"], -1, cv2.LINE_AA)
        cv2.putText(canvas, f"K={k_val}", (cx - 14, pad_t + ph + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
        cv2.putText(canvas, f"{p_val:.1f}dB", (cx - 16, max(pad_t + 12, cy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, CHART_PALETTE["accent"], 1)

    if len(pts) >= 2:
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, CHART_PALETTE["primary"], 2, cv2.LINE_AA)

    title = "LBG Splitting Distortion Drop (MSE & PSNR per Split)" if "LBG" in vq_mode else "TSVQ Tree Depth Splitting Distortion Drop"
    cv2.putText(canvas, title, (pad_l, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{max_m:.0f}", (6, pad_t + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
    cv2.putText(canvas, "MSE", (6, pad_t + ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
    return canvas


def run_vq(image, vq_mode, block_size_str, codebook_size_str):
    if image is None:
        return (None,) * 4 + ("請先上傳圖片或載入測試圖。",)

    b = 2 if block_size_str == "2×2" else 4
    k = int(codebook_size_str)
    gray = to_gray_u8(image, size=256)
    h, w = gray.shape
    blocks = gray.reshape(h // b, b, w // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b).astype(np.float32)

    if vq_mode == "標準 LBG 分裂 (Full-Search LBG)":
        centers, labels, stage_hist = train_lbg_splitting(blocks, k)
        search_ops = k
        search_desc = f"每區塊比對 `{k}` 個碼字 ($O(K)$)"
    else:
        centers, labels, stage_hist = train_tsvq(blocks, k)
        depth = int(round(math.log2(k)))
        search_ops = 2 * depth
        search_desc = f"樹深 `{depth}`，每區塊僅比對 `{search_ops}` 次（相較 Full-Search 加速 **`{k / search_ops:.1f}x`**）"

    rec_blocks = np.clip(np.round(centers[labels]), 0, 255).astype(np.uint8)
    rec = rec_blocks.reshape(h // b, w // b, b, b).transpose(0, 2, 1, 3).reshape(h, w)
    err_map = make_error_heatmap(gray, rec, gain=6.0)
    curve_vis = draw_lbg_split_curve(stage_hist, vq_mode)

    # 淺色邊框碼本視覺化
    cols = int(math.ceil(math.sqrt(k)))
    rows = int(math.ceil(k / cols))
    tile, pad = 24, 2
    cb_vis = np.full((rows * (tile + pad) + pad, cols * (tile + pad) + pad, 3), CHART_PALETTE["grid"], dtype=np.uint8)
    order = np.argsort(np.mean(centers, axis=1))
    for idx, c_idx in enumerate(order):
        rr, cc = divmod(idx, cols)
        patch = np.clip(np.round(centers[c_idx]), 0, 255).astype(np.uint8).reshape(b, b)
        patch_big = cv2.resize(patch, (tile, tile), interpolation=cv2.INTER_NEAREST)
        y0, x0 = pad + rr * (tile + pad), pad + cc * (tile + pad)
        cb_vis[y0:y0 + tile, x0:x0 + tile] = cv2.cvtColor(patch_big, cv2.COLOR_GRAY2RGB)

    psnr, ssim = calc_psnr(gray, rec), calc_ssim(gray, rec)
    index_bpp = math.log2(k) / (b * b)
    index_ent_bpp = calc_entropy(labels) / (b * b)

    md = (
        f"### 向量量化結果（{vq_mode}，區塊 `{b}×{b}`，碼本 `K={k}`）\n"
        f"- **位元率**：固定索引 `{index_bpp:.3f} bpp`（壓縮比 `{8.0 / index_bpp:.2f} : 1`）｜ 索引熵 `{index_ent_bpp:.3f} bpp`\n"
        f"- **重建品質**：PSNR **`{fmt_psnr(psnr)}`** ｜ SSIM `{ssim:.4f}`\n"
        f"- **編碼搜尋複雜度**：{search_desc}"
    )
    return rec, cb_vis, err_map, curve_vis, md


# =====================================================================
# 4. Bit-Plane Slicing (Binary / Gray Code)
# =====================================================================
def run_bitplanes(image, code_mode):
    if image is None:
        return None, "請先上傳圖片或載入測試圖。"
    gray = to_gray_u8(image, size=256)
    src = gray ^ (gray >> 1) if code_mode == "格雷碼 (Gray Code)" else gray

    tiles, ent_rows = [], []
    for bit in range(7, -1, -1):
        plane = ((src >> bit) & 1).astype(np.uint8)
        ent = calc_entropy(plane)
        ent_rows.append((bit, ent))
        vis = cv2.resize(plane * 255, (150, 150), interpolation=cv2.INTER_NEAREST)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_GRAY2RGB)
        header = np.full((24, 150, 3), CHART_PALETTE["plot_bg"], dtype=np.uint8)
        cv2.line(header, (0, 23), (149, 23), CHART_PALETTE["border"], 1)
        tag = f"Bit {bit} (MSB)" if bit == 7 else (f"Bit {bit} (LSB)" if bit == 0 else f"Bit {bit}")
        cv2.putText(header, f"{tag} H={ent:.2f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, CHART_PALETTE["primary"], 1, cv2.LINE_AA)
        tiles.append(np.vstack([header, vis_rgb]))

    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    md = (
        f"### 位元平面切片（{code_mode}）\n"
        f"- **各平面熵值總和**：`{sum(e for _, e in ent_rows):.3f} bpp`（格雷碼在平滑漸層處僅翻轉單一位元，通常使高階平面結構更連貫、熵值更低）"
    )
    return grid, md


# =====================================================================
# Tab 03 UI Assembly
# =====================================================================
def build_tab03(shared_img_state):
    """建置 03 量化與預測頁（左控制、右畫布）。"""
    def _pull(shared):
        return (shared, "[OK] 已載入全域共用影像。") if shared is not None else (gr.update(), "全域共用區目前為空。")

    def _push(img):
        return (normalize_rgb(img), "[OK] 已設為全域共用影像。") if img is not None else (gr.update(), "目前無影像可推送。")

    with gr.Tabs():
        # ==================== 子頁 1: PCM 純量量化 ====================
        with gr.Tab("PCM 純量量化 (含 Lloyd-Max 收斂與理論 SNR)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    q_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=200)
                    with gr.Row():
                        q_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        q_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        q_pull_btn = gr.Button("讀取共用圖", size="sm")
                        q_push_btn = gr.Button("設為共用圖", size="sm")
                    q_sync_md = gr.Markdown("")

                    q_method = gr.Radio(
                        choices=["均勻量化 (Uniform PCM)", "Lloyd-Max 最佳非均勻量化", "μ-Law 非均勻壓擴量化"],
                        value="Lloyd-Max 最佳非均勻量化",
                        label="量化器類型",
                    )
                    q_bits = gr.Slider(1, 8, value=3, step=1, label="量化位元數 (Bits / Pixel)")
                    q_dither = gr.Checkbox(value=False, label="啟用 Floyd-Steinberg 誤差擴散抖動 (加速版)")
                    q_run_btn = gr.Button("執行純量量化", variant="primary")
                    q_export_btn = gr.Button("匯出本頁報告 (ZIP)", variant="secondary", size="sm")
                    q_export_file = gr.File(label="下載報告", interactive=False)

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    q_md = gr.Markdown("選擇量化器與位元數後執行，檢視量化轉移曲線、Lloyd-Max 收斂過程與理論 SNR 對照。")
                    with gr.Row():
                        q_orig_out = gr.Image(label="原圖 (8-bit)", interactive=False, format="png")
                        q_rec_out = gr.Image(label="量化重建圖", interactive=False, format="png")
                        q_err_out = gr.Image(label="量化誤差熱力圖 (6×)", interactive=False, format="png")
                    q_curve_out = gr.Image(label="量化轉移曲線 / 直方圖 與 Lloyd-Max 收斂曲線", interactive=False, format="png")

        # ==================== 子頁 2: DPCM 預測編碼 ====================
        with gr.Tab("DPCM 閉迴路預測編碼"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    dpcm_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=200)
                    with gr.Row():
                        dpcm_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        dpcm_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        dpcm_pull_btn = gr.Button("讀取共用圖", size="sm")
                        dpcm_push_btn = gr.Button("設為共用圖", size="sm")
                    dpcm_sync_md = gr.Markdown("")

                    dpcm_predictor = gr.Dropdown(
                        choices=[
                            "1D 左鄰像素 (A)",
                            "1D 上鄰像素 (B)",
                            "2D 平均預測 ((A+B)/2)",
                            "2D 平面預測 (A+B-C)",
                            "JPEG-LS 中值邊緣預測 (MED)",
                        ],
                        value="2D 平均預測 ((A+B)/2)",
                        label="預測器模型",
                    )
                    dpcm_bits = gr.Slider(1, 8, value=3, step=1, label="殘差量化位元數")
                    dpcm_step = gr.Slider(1, 32, value=8, step=1, label="量化步階 Δ")
                    dpcm_run_btn = gr.Button("執行閉迴路 DPCM", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    dpcm_md = gr.Markdown("比較不同空間預測器的殘差能量壓縮與拉普拉斯直方圖集中效果。")
                    with gr.Row():
                        dpcm_pred_out = gr.Image(label="預測影像", interactive=False, format="png")
                        dpcm_res_out = gr.Image(label="預測殘差 (×2 + 128)", interactive=False, format="png")
                        dpcm_rec_out = gr.Image(label="閉迴路重建圖", interactive=False, format="png")
                        dpcm_err_out = gr.Image(label="誤差熱力圖 (6×)", interactive=False, format="png")
                    dpcm_hist_out = gr.Image(label="原圖直方圖 (灰) vs. 殘差直方圖 (藍)", interactive=False, format="png")

        # ==================== 子頁 3: 真正 LBG / TSVQ 向量量化 ====================
        with gr.Tab("VQ 向量量化 (LBG 分裂 / 樹狀 TSVQ)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    vq_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=200)
                    with gr.Row():
                        vq_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        vq_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        vq_pull_btn = gr.Button("讀取共用圖", size="sm")
                        vq_push_btn = gr.Button("設為共用圖", size="sm")
                    vq_sync_md = gr.Markdown("")

                    vq_mode = gr.Radio(
                        choices=["標準 LBG 分裂 (Full-Search LBG)", "樹狀結構 VQ (TSVQ 二元樹搜尋)"],
                        value="標準 LBG 分裂 (Full-Search LBG)",
                        label="演算法模式",
                    )
                    vq_block_size = gr.Radio(choices=["2×2", "4×4"], value="4×4", label="區塊大小")
                    vq_codebook_size = gr.Radio(choices=["4", "8", "16", "32", "64", "128"], value="32", label="碼本大小 K (2 的冪次分裂)")
                    vq_run_btn = gr.Button("執行 LBG 分裂訓練與重建", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    vq_md = gr.Markdown("由 `K=1` 逐步倍增分裂碼本至目標大小，觀察每次分裂的 MSE 下降與 TSVQ 的搜尋加速。")
                    with gr.Row():
                        vq_rec_out = gr.Image(label="VQ 重建結果", interactive=False, format="png")
                        vq_cb_out = gr.Image(label="訓練出的碼本 (Codebook)", interactive=False, format="png")
                        vq_err_out = gr.Image(label="誤差熱力圖 (6×)", interactive=False, format="png")
                    vq_curve_out = gr.Image(label="LBG 每次分裂之失真下降曲線 (MSE & PSNR)", interactive=False, format="png")

        # ==================== 子頁 4: 位元平面切片 ====================
        with gr.Tab("位元平面切片 (Binary / Gray Code)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    bp_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=200)
                    with gr.Row():
                        bp_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        bp_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        bp_pull_btn = gr.Button("讀取共用圖", size="sm")
                        bp_push_btn = gr.Button("設為共用圖", size="sm")
                    bp_sync_md = gr.Markdown("")

                    bp_code_mode = gr.Radio(choices=["標準二進位碼 (Binary)", "格雷碼 (Gray Code)"], value="標準二進位碼 (Binary)", label="位元編碼")
                    bp_run_btn = gr.Button("展開 8 個位元平面", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    bp_md = gr.Markdown("檢視 Bit 7 (MSB) 至 Bit 0 (LSB) 的空間結構與各平面熵值。")
                    bp_grid_out = gr.Image(label="Bit 7 → Bit 0 切片總覽", interactive=False, format="png")

    # ==================== 事件綁定 ====================
    q_sample_btn.click(fn=generate_sample_image, inputs=[q_sample_dd], outputs=[q_img_in])
    q_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[q_img_in, q_sync_md])
    q_push_btn.click(fn=_push, inputs=[q_img_in], outputs=[shared_img_state, q_sync_md])
    q_run_btn.click(fn=run_scalar_quant, inputs=[q_img_in, q_method, q_bits, q_dither], outputs=[q_orig_out, q_rec_out, q_err_out, q_curve_out, q_md])
    q_export_btn.click(
        fn=lambda o, r, e, c, md: export_zip_report("tab03_pcm", {"orig": o, "quantized": r, "error": e, "curves": c}, md) if o is not None else None,
        inputs=[q_orig_out, q_rec_out, q_err_out, q_curve_out, q_md],
        outputs=[q_export_file],
    )

    dpcm_sample_btn.click(fn=generate_sample_image, inputs=[dpcm_sample_dd], outputs=[dpcm_img_in])
    dpcm_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[dpcm_img_in, dpcm_sync_md])
    dpcm_push_btn.click(fn=_push, inputs=[dpcm_img_in], outputs=[shared_img_state, dpcm_sync_md])
    dpcm_run_btn.click(fn=run_dpcm, inputs=[dpcm_img_in, dpcm_predictor, dpcm_bits, dpcm_step], outputs=[dpcm_pred_out, dpcm_res_out, dpcm_rec_out, dpcm_err_out, dpcm_hist_out, dpcm_md])

    vq_sample_btn.click(fn=generate_sample_image, inputs=[vq_sample_dd], outputs=[vq_img_in])
    vq_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[vq_img_in, vq_sync_md])
    vq_push_btn.click(fn=_push, inputs=[vq_img_in], outputs=[shared_img_state, vq_sync_md])
    vq_run_btn.click(fn=run_vq, inputs=[vq_img_in, vq_mode, vq_block_size, vq_codebook_size], outputs=[vq_rec_out, vq_cb_out, vq_err_out, vq_curve_out, vq_md])

    bp_sample_btn.click(fn=generate_sample_image, inputs=[bp_sample_dd], outputs=[bp_img_in])
    bp_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[bp_img_in, bp_sync_md])
    bp_push_btn.click(fn=_push, inputs=[bp_img_in], outputs=[shared_img_state, bp_sync_md])
    bp_run_btn.click(fn=run_bitplanes, inputs=[bp_img_in, bp_code_mode], outputs=[bp_grid_out, bp_md])
