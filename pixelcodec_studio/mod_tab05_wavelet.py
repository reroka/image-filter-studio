import math
import gradio as gr
import cv2
import numpy as np

from theme_ui import CHART_PALETTE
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
    generate_sample_image,
    export_zip_report,
)

# Johnston 8-tap QMF (Type-A) 原型低通濾波器（正規化使 sum(h0) = sqrt(2) 以維持能量守恆與精確混疊消除）
_JOHNSTON_8A_RAW = np.array([
    0.00938715, -0.07065183, 0.06942827, 0.48998080,
    0.48998080,  0.06942827, -0.07065183, 0.00938715,
], dtype=np.float64)
JOHNSTON_8A_H0 = _JOHNSTON_8A_RAW * (math.sqrt(2.0) / float(np.sum(_JOHNSTON_8A_RAW)))


def _shift_left_dup(a):
    return np.concatenate([a[1:], a[-1:]], axis=0)


def _shift_right_dup(a):
    return np.concatenate([a[:1], a[:-1]], axis=0)


def _qmf_freq_responses(n):
    h0_pad = np.zeros(n, dtype=np.float64)
    h0_pad[:len(JOHNSTON_8A_H0)] = JOHNSTON_8A_H0
    h0_pad = np.roll(h0_pad, -4)  # 將對稱中心對齊至 0/-1，消除空間位移
    h1_pad = h0_pad * ((-1.0) ** np.arange(n))
    H0 = np.fft.fft(h0_pad)[:, None]
    H1 = np.fft.fft(h1_pad)[:, None]
    return H0, H1


# =====================================================================
# 1D / 2D Multi-Level Wavelet & QMF Filter Bank (Reusable by Tab 06)
# =====================================================================
def dwt1d_fwd(x, wv_type):
    if wv_type == "Johnston 8-tap QMF (次頻帶濾波器組)":
        n = x.shape[0]
        H0, H1 = _qmf_freq_responses(n)
        X = np.fft.fft(x.astype(np.float64), axis=0)
        s = np.real(np.fft.ifft(X * H0, axis=0))[0::2]
        d = np.real(np.fft.ifft(X * H1, axis=0))[0::2]
        return np.concatenate([s, d], axis=0)

    even, odd = x[0::2].astype(np.float64), x[1::2].astype(np.float64)
    if wv_type == "Haar 小波":
        return np.concatenate([(even + odd) / math.sqrt(2.0), (odd - even) / math.sqrt(2.0)], axis=0)
    if wv_type == "CDF 5/3 (JPEG2000 無失真)":
        d = odd - 0.5 * (even + _shift_left_dup(even))
        s = even + 0.25 * (_shift_right_dup(d) + d)
        return np.concatenate([s * math.sqrt(2.0), d / math.sqrt(2.0)], axis=0)

    # CDF 9/7 (JPEG2000 有失真)
    alpha, beta, gamma, delta = -1.586134342, -0.05298011854, 0.8829110762, 0.4435068522
    scale = 1.1496043988602418
    d = odd + alpha * (even + _shift_left_dup(even))
    s = even + beta * (_shift_right_dup(d) + d)
    d = d + gamma * (s + _shift_left_dup(s))
    s = s + delta * (_shift_right_dup(d) + d)
    return np.concatenate([s * scale, d / scale], axis=0)


def dwt1d_inv(coeff, wv_type):
    n = coeff.shape[0]
    half = n // 2
    s, d = coeff[:half].astype(np.float64), coeff[half:].astype(np.float64)

    if wv_type == "Johnston 8-tap QMF (次頻帶濾波器組)":
        H0, H1 = _qmf_freq_responses(n)
        u0 = np.zeros_like(coeff, dtype=np.float64)
        u1 = np.zeros_like(coeff, dtype=np.float64)
        u0[0::2] = s
        u1[0::2] = d
        X_hat = np.fft.fft(u0, axis=0) * np.conj(H0) + np.fft.fft(u1, axis=0) * np.conj(H1)
        return np.real(np.fft.ifft(X_hat, axis=0))

    if wv_type == "Haar 小波":
        even, odd = (s - d) / math.sqrt(2.0), (s + d) / math.sqrt(2.0)
    elif wv_type == "CDF 5/3 (JPEG2000 無失真)":
        s, d = s / math.sqrt(2.0), d * math.sqrt(2.0)
        even = s - 0.25 * (_shift_right_dup(d) + d)
        odd = d + 0.5 * (even + _shift_left_dup(even))
    else:
        alpha, beta, gamma, delta = -1.586134342, -0.05298011854, 0.8829110762, 0.4435068522
        scale = 1.1496043988602418
        s, d = s / scale, d * scale
        s = s - delta * (_shift_right_dup(d) + d)
        d = d - gamma * (s + _shift_left_dup(s))
        even = s - beta * (_shift_right_dup(d) + d)
        odd = d - alpha * (even + _shift_left_dup(even))

    out = np.empty_like(coeff, dtype=np.float64)
    out[0::2], out[1::2] = even, odd
    return out


def dwt2d_fwd(img_f64, levels, wv_type):
    out = img_f64.copy()
    h, w = out.shape
    for _ in range(levels):
        tmp = dwt1d_fwd(out[:h, :w], wv_type)
        out[:h, :w] = dwt1d_fwd(tmp.T, wv_type).T
        h //= 2
        w //= 2
    return out


def dwt2d_inv(coeff_f64, levels, wv_type):
    out = coeff_f64.copy()
    h0, w0 = out.shape
    for h, w in [(h0 // (1 << lv), w0 // (1 << lv)) for lv in range(levels - 1, -1, -1)]:
        tmp = dwt1d_inv(out[:h, :w].T, wv_type).T
        out[:h, :w] = dwt1d_inv(tmp, wv_type)
    return out


# =====================================================================
# Subband Helpers, Reverse Water-Filling & Bit-Plane Progressive Coding
# =====================================================================
def get_subband_slices(h, w, levels):
    """回傳所有子帶 (名稱, slice_r, slice_c, 面積權重)。"""
    total = float(h * w)
    bands = []
    ll_h, ll_w = h // (1 << levels), w // (1 << levels)
    bands.append((f"LL{levels}", slice(0, ll_h), slice(0, ll_w), (ll_h * ll_w) / total))

    for lv in range(levels, 0, -1):
        bh, bw = h // (1 << lv), w // (1 << lv)
        weight = (bh * bw) / total
        bands.append((f"HL{lv}", slice(0, bh), slice(bw, bw * 2), weight))
        bands.append((f"LH{lv}", slice(bh, bh * 2), slice(0, bw), weight))
        bands.append((f"HH{lv}", slice(bh, bh * 2), slice(bw, bw * 2), weight))
    return bands


def reverse_water_filling_bits(variances, weights, target_bpp, max_bits=10.0):
    """依各子帶變異數執行非負 Reverse Water-Filling 最佳位元配置。"""
    n = len(variances)
    bits = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    v = np.maximum(np.array(variances, dtype=np.float64), 1e-4)
    w = np.array(weights, dtype=np.float64)

    for _ in range(n + 2):
        if not np.any(active):
            break
        w_a = w[active]
        v_a = v[active]
        w_sum = float(np.sum(w_a))
        r_avg = float(target_bpp) / w_sum
        log2_v = np.log2(v_a)
        log2_g = float(np.sum(w_a * log2_v) / w_sum)
        cand = r_avg + 0.5 * (log2_v - log2_g)

        if np.all(cand >= 0.0):
            bits[active] = np.clip(cand, 0.0, max_bits)
            break
        neg_idx = np.where(active)[0][cand <= 0.0]
        active[neg_idx] = False
        bits[neg_idx] = 0.0
    return bits


def quantize_subband_by_bits(arr, r_bits, is_ll=False):
    if r_bits <= 0.05:
        val = float(np.mean(arr)) if is_ll else 0.0
        return np.full_like(arr, val), np.zeros(arr.shape, dtype=np.int32)

    levels = max(2, int(round(2.0 ** min(r_bits, 10.0))))
    if is_ll:
        lo, hi = float(np.min(arr)), float(np.max(arr))
    else:
        std = float(np.std(arr))
        bound = max(3.5 * std, 1.0)
        lo, hi = -bound, bound

    span = max(hi - lo, 1e-6)
    step = span / levels
    idx = np.clip(np.floor((arr - lo) / step), 0, levels - 1).astype(np.int32)
    rec = lo + (idx.astype(np.float64) + 0.5) * step
    return rec, idx


def bitplane_progressive_coding(coeffs, num_passes):
    """真正的位元平面漸進編碼（EZW / SPIHT 連續逼近 Pass）。"""
    abs_c = np.abs(coeffs)
    max_val = float(np.max(abs_c))
    if max_val < 1e-6:
        return np.zeros_like(coeffs), [(0, 0.0, 0.0)]

    t0 = 2.0 ** math.floor(math.log2(max_val))
    sign_c = np.sign(coeffs)
    rec = np.zeros_like(coeffs, dtype=np.float64)
    sig_mask = np.zeros(coeffs.shape, dtype=bool)
    history = []

    for p in range(int(num_passes)):
        T = t0 / (2.0 ** p)
        # 1. 細化掃描 (Refinement Pass)：針對先前已顯著係數更新下一位元
        if np.any(sig_mask):
            prev_mag = np.abs(rec[sig_mask])
            true_mag = abs_c[sig_mask]
            # 判斷真值高於或低於目前重建中心點，加減 0.5 * T
            ref_dir = np.where(true_mag >= prev_mag, 1.0, -1.0)
            rec[sig_mask] = sign_c[sig_mask] * (prev_mag + 0.5 * T * ref_dir)

        # 2. 顯著性掃描 (Significance Pass)：找出新跨過門檻 T 的係數
        newly_sig = (~sig_mask) & (abs_c >= T)
        rec[newly_sig] = sign_c[newly_sig] * (1.5 * T)
        sig_mask |= newly_sig

        # 估算累計位元率（顯著係數位置熵 + 符號位元 + 細化位元）
        sig_frac = float(np.mean(sig_mask))
        # 以零階二元熵估計顯著圖 + 每個顯著係數 1 bit 符號 + 細化位元
        pos_ent = calc_entropy(sig_mask.astype(np.uint8))
        est_bpp = pos_ent + sig_frac * (1.0 + 0.5 * p)
        history.append((p + 1, T, est_bpp, rec.copy()))

    return rec, history


# =====================================================================
# Light-Theme Visualizations
# =====================================================================
def visualize_dwt_pyramid(coeff, levels):
    h, w = coeff.shape
    vis = np.zeros((h, w), dtype=np.uint8)
    ll_h, ll_w = h // (1 << levels), w // (1 << levels)
    ll = coeff[:ll_h, :ll_w]
    lmin, lmax = float(ll.min()), float(ll.max())
    vis[:ll_h, :ll_w] = np.clip((ll - lmin) / max(lmax - lmin, 1e-6) * 255.0, 0, 255).astype(np.uint8)

    ch, cw = h, w
    for _ in range(levels):
        hh, hw = ch // 2, cw // 2
        for sl in ((slice(0, hh), slice(hw, cw)), (slice(hh, ch), slice(0, hw)), (slice(hh, ch), slice(hw, cw))):
            band = np.log1p(np.abs(coeff[sl]))
            vis[sl] = np.clip(band / (float(band.max()) or 1.0) * 255.0, 0, 255).astype(np.uint8)
        ch, cw = hh, hw

    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_GRAY2RGB)
    ch, cw = h, w
    for _ in range(levels):
        hh, hw = ch // 2, cw // 2
        cv2.line(vis_rgb, (hw, 0), (hw, ch), CHART_PALETTE["primary"], 1)
        cv2.line(vis_rgb, (0, hh), (cw, hh), CHART_PALETTE["primary"], 1)
        ch, cw = hh, hw
    return vis_rgb


def draw_subband_allocation_chart(band_names, variances, alloc_bits, target_bpp):
    h, w = 230, 580
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 46, 18, 34, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    n = len(band_names)
    max_b = max(float(np.max(alloc_bits)), target_bpp, 2.0) * 1.15
    bar_slot = pw / max(n, 1)
    bar_w = max(10, int(bar_slot * 0.56))

    # 目標平均 bpp 參考線
    ref_y = pad_t + ph - int((target_bpp / max_b) * ph)
    cv2.line(canvas, (pad_l, ref_y), (pad_l + pw, ref_y), CHART_PALETTE["danger"], 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Avg={target_bpp:.2f}", (pad_l + pw - 62, max(pad_t + 12, ref_y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["danger"], 1)

    for i, (name, b_val) in enumerate(zip(band_names, alloc_bits)):
        cx = pad_l + int((i + 0.5) * bar_slot)
        bh = int((b_val / max_b) * (ph - 8))
        col = CHART_PALETTE["primary"] if name.startswith("LL") else CHART_PALETTE["accent"]
        cv2.rectangle(canvas, (cx - bar_w // 2, pad_t + ph - bh), (cx + bar_w // 2, pad_t + ph - 1), col, -1)
        cv2.putText(canvas, f"{b_val:.1f}", (cx - 10, max(pad_t + 12, pad_t + ph - bh - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, CHART_PALETTE["text"], 1)
        cv2.putText(canvas, name, (cx - 12, pad_t + ph + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)

    cv2.putText(canvas, "Subband Bit Allocation (Reverse Water-Filling, bits/coeff)", (pad_l, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{max_b:.1f}b", (6, pad_t + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
    cv2.putText(canvas, "0", (20, pad_t + ph), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
    return canvas


def draw_bitplane_progress_chart(pass_psnrs):
    h, w = 230, 580
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 50, 20, 34, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    min_y, max_y = 10.0, 55.0
    for gy in range(15, 55, 10):
        py = pad_t + ph - int((gy - min_y) / (max_y - min_y) * ph)
        cv2.line(canvas, (pad_l, py), (pad_l + pw, py), CHART_PALETTE["grid"], 1)
        cv2.putText(canvas, f"{gy}dB", (6, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)

    n = len(pass_psnrs)
    pts = []
    for i, (p_idx, est_bpp, p_db) in enumerate(pass_psnrs):
        cx = pad_l + int(i / max(n - 1, 1) * (pw - 20)) + 10
        pv = max_y if math.isinf(p_db) else float(np.clip(p_db, min_y, max_y))
        cy = pad_t + ph - int((pv - min_y) / (max_y - min_y) * ph)
        pts.append([cx, cy])
        cv2.circle(canvas, (cx, cy), 4, CHART_PALETTE["primary"], -1, cv2.LINE_AA)
        cv2.putText(canvas, f"P{p_idx}", (cx - 8, pad_t + ph + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)
        cv2.putText(canvas, f"{pv:.1f}", (cx - 10, max(pad_t + 12, cy - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, CHART_PALETTE["accent"], 1)

    if len(pts) >= 2:
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, CHART_PALETTE["primary"], 2, cv2.LINE_AA)
    cv2.putText(canvas, "Bit-Plane Progressive Coding (PSNR Growth per Pass)", (pad_l, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    return canvas


# =====================================================================
# Main Runner for Tab 05
# =====================================================================
def run_wavelet_coding(image, wv_filter, levels, mode, target_bpp, bit_passes, thresh, q_step):
    if image is None:
        return (None,) * 4 + ("請先上傳圖片或載入測試圖。",)

    gray = to_gray_u8(image, size=256)
    lv = int(levels)
    coeffs = dwt2d_fwd(gray.astype(np.float64), lv, wv_filter)
    h, w = coeffs.shape
    bands = get_subband_slices(h, w, lv)

    extra_chart = None
    extra_md = ""

    if mode == "子帶最佳位元配置 (Reverse Water-Filling)":
        names = [b[0] for b in bands]
        weights = [b[3] for b in bands]
        variances = [float(np.var(coeffs[b[1], b[2]])) for b in bands]
        alloc_bits = reverse_water_filling_bits(variances, weights, float(target_bpp))

        # 依最佳配置量化各子帶
        mod = np.zeros_like(coeffs)
        est_ent = 0.0
        for (name, sr, sc, wt), r_b in zip(bands, alloc_bits):
            sub_rec, sub_idx = quantize_subband_by_bits(coeffs[sr, sc], r_b, is_ll=name.startswith("LL"))
            mod[sr, sc] = sub_rec
            est_ent += wt * calc_entropy(sub_idx)

        # 對照組：相同 target_bpp 採「所有子帶均勻配置」
        mod_unif = np.zeros_like(coeffs)
        for name, sr, sc, _ in bands:
            sub_u, _ = quantize_subband_by_bits(coeffs[sr, sc], float(target_bpp), is_ll=name.startswith("LL"))
            mod_unif[sr, sc] = sub_u
        rec_unif = np.clip(np.round(dwt2d_inv(mod_unif, lv, wv_filter)), 0, 255).astype(np.uint8)
        psnr_unif = calc_psnr(gray, rec_unif)

        extra_chart = draw_subband_allocation_chart(names, variances, alloc_bits, float(target_bpp))
        est_bpp = float(np.sum(np.array(weights) * alloc_bits))
        rows = [
            "\n#### 各子帶變異數與 Reverse Water-Filling 配置表",
            "| 子帶 | 面積權重 | 變異數 $\\sigma^2$ | 最佳配置位元 $R_k$ |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for name, var_v, wt, r_b in zip(names, variances, weights, alloc_bits):
            rows.append(f"| **{name}** | `{wt * 100:.2f}%` | `{var_v:.1f}` | **`{r_b:.2f} bits`** |")
        extra_md = f"\n- **同位元率對照**：均勻配置每子帶 `{float(target_bpp):.2f} bpp` 時 PSNR 為 `{fmt_psnr(psnr_unif)}`（最佳水填充配置可將位元集中至高變異數低頻子帶）。\n" + "\n".join(rows)

    elif mode == "位元平面漸進編碼 (EZW / SPIHT 連續逼近)":
        mod, hist = bitplane_progressive_coding(coeffs, int(bit_passes))
        pass_stats = []
        for p_idx, T_val, e_bpp, rec_c in hist:
            rec_p = np.clip(np.round(dwt2d_inv(rec_c, lv, wv_filter)), 0, 255).astype(np.uint8)
            pass_stats.append((p_idx, e_bpp, calc_psnr(gray, rec_p)))
        extra_chart = draw_bitplane_progress_chart(pass_stats)
        est_bpp = pass_stats[-1][1] if pass_stats else 0.0
        extra_md = f"\n- **漸進掃描歷程**：完成 `{int(bit_passes)}` 層位元平面掃描（門檻由 `T0` 每次減半），最終門檻 `T={hist[-1][1]:.2f}`。"

    elif mode == "Dead-Zone 均勻量化 (JPEG2000)":
        step = max(1.0, float(q_step))
        q_sym = np.trunc(coeffs / step).astype(np.int32)
        mod = np.where(q_sym != 0, (q_sym + 0.5 * np.sign(q_sym)) * step, 0.0)
        est_bpp = calc_entropy(q_sym)
        # 繪製子帶能量長條作為輔助視覺
        names = [b[0] for b in bands]
        variances = [float(np.var(coeffs[b[1], b[2]])) for b in bands]
        alloc_ref = reverse_water_filling_bits(variances, [b[3] for b in bands], max(0.5, est_bpp))
        extra_chart = draw_subband_allocation_chart(names, variances, alloc_ref, max(0.5, est_bpp))

    else:
        t = float(thresh)
        if mode == "硬門檻值修剪 (Hard Threshold)":
            mod = np.where(np.abs(coeffs) >= t, coeffs, 0.0)
        else:
            mod = np.sign(coeffs) * np.maximum(np.abs(coeffs) - t, 0.0)
        q_sym = np.round(mod / max(1.0, t / 2.0)).astype(np.int32)
        est_bpp = calc_entropy(q_sym)
        names = [b[0] for b in bands]
        variances = [float(np.var(coeffs[b[1], b[2]])) for b in bands]
        alloc_ref = reverse_water_filling_bits(variances, [b[3] for b in bands], max(0.5, est_bpp))
        extra_chart = draw_subband_allocation_chart(names, variances, alloc_ref, max(0.5, est_bpp))

    rec = np.clip(np.round(dwt2d_inv(mod, lv, wv_filter)), 0, 255).astype(np.uint8)
    pyr_vis = visualize_dwt_pyramid(mod, lv)
    err_map = make_error_heatmap(gray, rec, gain=6.0)
    nz_ratio = float(np.count_nonzero(mod)) / mod.size
    psnr, ssim, mae = calc_psnr(gray, rec), calc_ssim(gray, rec), calc_mae(gray, rec)
    ll_h = h // (1 << lv)
    ll_e = float(np.sum(coeffs[:ll_h, :ll_h] ** 2)) / (float(np.sum(coeffs ** 2)) or 1.0) * 100.0

    md = (
        f"### 小波 / 次頻帶編碼結果（`{wv_filter}`，{lv} 層，{mode}）\n"
        f"- **LL 子帶能量佔比**：`{ll_e:.2f}%` ｜ **非零係數**：`{nz_ratio * 100:.2f}%` ｜ **估計位元率**：**`{est_bpp:.3f} bpp`**\n"
        f"- **重建品質**：PSNR **`{fmt_psnr(psnr)}`** ｜ SSIM `{ssim:.4f}` ｜ MAE `{mae:.2f}`"
        f"{extra_md}"
    )
    return pyr_vis, rec, err_map, extra_chart, md


# =====================================================================
# Tab 05 UI Assembly
# =====================================================================
def build_tab05(shared_img_state):
    """建置 05 小波與次頻帶編碼頁（左控制、右畫布）。"""
    def _pull(shared):
        return (shared, "[OK] 已載入全域共用影像。") if shared is not None else (gr.update(), "全域共用區目前為空。")

    def _push(img):
        return (normalize_rgb(img), "[OK] 已設為全域共用影像。") if img is not None else (gr.update(), "目前無影像可推送。")

    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
            wv_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=190)
            with gr.Row():
                wv_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                wv_sample_btn = gr.Button("載入", size="sm", scale=1)
            with gr.Row():
                wv_pull_btn = gr.Button("讀取共用圖", size="sm")
                wv_push_btn = gr.Button("設為共用圖", size="sm")
            wv_sync_md = gr.Markdown("")

            wv_filter = gr.Radio(
                choices=[
                    "CDF 9/7 (JPEG2000 有失真)",
                    "CDF 5/3 (JPEG2000 無失真)",
                    "Haar 小波",
                    "Johnston 8-tap QMF (次頻帶濾波器組)",
                ],
                value="CDF 9/7 (JPEG2000 有失真)",
                label="小波 / QMF 濾波器組",
            )
            wv_levels = gr.Slider(1, 4, value=3, step=1, label="分解層數 (Levels)")
            wv_mode = gr.Radio(
                choices=[
                    "子帶最佳位元配置 (Reverse Water-Filling)",
                    "位元平面漸進編碼 (EZW / SPIHT 連續逼近)",
                    "Dead-Zone 均勻量化 (JPEG2000)",
                    "硬門檻值修剪 (Hard Threshold)",
                    "軟門檻值去噪 (Soft Threshold)",
                ],
                value="子帶最佳位元配置 (Reverse Water-Filling)",
                label="子帶量化與編碼策略",
            )
            with gr.Row():
                wv_target_bpp = gr.Slider(0.25, 5.0, value=1.5, step=0.25, label="目標位元率 bpp (水填充)")
                wv_bit_passes = gr.Slider(1, 10, value=6, step=1, label="位元平面掃描層數 (EZW)")
            with gr.Row():
                wv_step = gr.Slider(1, 120, value=20, step=1, label="Dead-Zone 步階 Δ")
                wv_thresh = gr.Slider(0, 120, value=15, step=1, label="門檻值 T")

            wv_run_btn = gr.Button("執行多層小波 / 次頻帶編碼", variant="primary")
            wv_export_btn = gr.Button("匯出本頁報告 (ZIP)", variant="secondary", size="sm")
            wv_export_file = gr.File(label="下載報告", interactive=False)

        with gr.Column(scale=7, elem_classes=["canvas-panel"]):
            wv_md = gr.Markdown("選擇濾波器組與子帶編碼策略，可檢視 QMF／小波金字塔、Reverse Water-Filling 位元配置與位元平面漸進重建。")
            with gr.Row():
                wv_pyramid_out = gr.Image(label="多層子帶金字塔", interactive=False, format="png")
                wv_rec_out = gr.Image(label="反轉換重建圖 (IDWT / IQMF)", interactive=False, format="png")
                wv_err_out = gr.Image(label="誤差熱力圖 (6×)", interactive=False, format="png")
            wv_chart_out = gr.Image(label="子帶位元配置分布 / 位元平面漸進 PSNR 曲線", interactive=False, format="png")

    wv_sample_btn.click(fn=generate_sample_image, inputs=[wv_sample_dd], outputs=[wv_img_in])
    wv_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[wv_img_in, wv_sync_md])
    wv_push_btn.click(fn=_push, inputs=[wv_img_in], outputs=[shared_img_state, wv_sync_md])
    wv_run_btn.click(
        fn=run_wavelet_coding,
        inputs=[wv_img_in, wv_filter, wv_levels, wv_mode, wv_target_bpp, wv_bit_passes, wv_thresh, wv_step],
        outputs=[wv_pyramid_out, wv_rec_out, wv_err_out, wv_chart_out, wv_md],
    )
    wv_export_btn.click(
        fn=lambda p, r, e, c, md: export_zip_report("tab05_wavelet", {"pyramid": p, "reconstructed": r, "error": e, "analysis_chart": c}, md) if r is not None else None,
        inputs=[wv_pyramid_out, wv_rec_out, wv_err_out, wv_chart_out, wv_md],
        outputs=[wv_export_file],
    )
