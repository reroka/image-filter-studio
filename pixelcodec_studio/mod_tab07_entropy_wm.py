import heapq
import math
import gradio as gr
import cv2
import numpy as np

from theme_ui import CHART_PALETTE
from core_utils import (
    SAMPLE_IMAGE_CHOICES,
    JPEG_Q_LUMA,
    normalize_rgb,
    to_gray_u8,
    calc_psnr,
    calc_ssim,
    calc_entropy,
    fmt_psnr,
    generate_sample_image,
    export_zip_report,
)
from mod_tab03_quant import apply_scalar_quant_core, dpcm_core
from mod_tab04_transform import build_transform_matrix, jpeg_scaled_qtable, transform_plane, zigzag_indices
from mod_tab05_wavelet import dwt2d_fwd, dwt2d_inv

MID_FREQ_POS = [
    (0, 3), (1, 2), (2, 1), (3, 0),
    (4, 0), (3, 1), (2, 2), (1, 3),
    (0, 4), (0, 5), (1, 4), (2, 3),
    (3, 2), (4, 1), (5, 0), (4, 2),
]

WM_ALGO_CHOICES = [
    "DCT 中頻極性法 (投影片標準)",
    "DWT 子帶法 (1 層 Haar LH1)",
    "QIM 量化索引調變 (DCT 中頻)",
]

ATTACK_CHOICES = [
    "無攻擊（直接擷取）",
    "JPEG 壓縮 (品質 80)",
    "JPEG 壓縮 (品質 50)",
    "JPEG 壓縮 (品質 30)",
    "重複 JPEG 壓縮 (Q=70 × 3 次)",
    "高斯模糊 (3×3)",
    "中值濾波 (3×3)",
    "輕微高斯雜訊 (σ=5)",
    "中度高斯雜訊 (σ=12)",
    "亮度微調 (+15)",
    "局部遮擋攻擊 (中心 64×64 塗黑)",
    "縮放攻擊 (縮小 50% 再還原)",
    "微幅旋轉攻擊 (旋轉 2° 再轉回)",
]


# =====================================================================
# Part 1: Entropy Coding (Huffman / RLC / Golomb-Rice / Arithmetic / JPEG)
# =====================================================================
def build_huffman_codes(arr):
    vals, counts = np.unique(arr, return_counts=True)
    if len(vals) == 1:
        return {int(vals[0]): "0"}, {int(vals[0]): int(counts[0])}
    heap = [[int(cnt), [int(val), ""]] for val, cnt in zip(vals, counts)]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo, hi = heapq.heappop(heap), heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] = "0" + pair[1]
        for pair in hi[1:]:
            pair[1] = "1" + pair[1]
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    return {val: code for val, code in heap[0][1:]}, {int(v): int(c) for v, c in zip(vals, counts)}


def huffman_avg_bits(arr):
    codes, freq = build_huffman_codes(arr)
    total = sum(freq.values()) or 1
    return sum(freq[v] * len(codes[v]) for v in freq) / total, codes, freq


def golomb_rice_best_bpp(signed_arr):
    """對有號殘差做交錯非負映射並自動搜尋最佳 Rice 參數 k (0..6)。"""
    flat = signed_arr.astype(np.int64).ravel()
    mapped = np.where(flat >= 0, 2 * flat, -2 * flat - 1)
    best_k, best_bpp = 0, float("inf")
    for k in range(7):
        q = mapped >> k
        bpp = float(np.mean(q + 1 + k))
        if bpp < best_bpp:
            best_bpp, best_k = bpp, k
    return best_bpp, best_k


def rlc_bitplane_stats(gray_u8):
    """對最高有效位元平面 (Gray Code Bit-7) 執行 Run-Length Coding 統計。"""
    gray_code = gray_u8 ^ (gray_u8 >> 1)
    msb = ((gray_code >> 7) & 1).ravel()
    changes = np.nonzero(msb[1:] != msb[:-1])[0] + 1
    run_starts = np.concatenate(([0], changes))
    run_ends = np.concatenate((changes, [msb.size]))
    runs = run_ends - run_starts
    # 以 8-bit 儲存每個 run（超過 255 拆分）
    n_tokens = int(np.sum(np.ceil(runs / 255.0)))
    raw_bits = msb.size
    rlc_bits = n_tokens * 8
    rlc_huff_bpp, _, _ = huffman_avg_bits(np.minimum(runs, 255))
    rlc_huff_bits = n_tokens * rlc_huff_bpp
    return len(runs), raw_bits / max(rlc_bits, 1), raw_bits / max(rlc_huff_bits, 1)


def arithmetic_coding_trace(seq_vals, freq_map, total_n):
    """計算靜態算術編碼精確區間縮小歷程（取前 8 個像素示範）與整圖理論位元數。"""
    syms = sorted(freq_map.keys())
    cum = {}
    acc = 0.0
    for s in syms:
        p = freq_map[s] / total_n
        cum[s] = (acc, acc + p)
        acc += p

    lo, hi = 0.0, 1.0
    trace_rows = []
    for idx, sym in enumerate(seq_vals[:8]):
        rng = hi - lo
        c_lo, c_hi = cum[int(sym)]
        hi = lo + rng * c_hi
        lo = lo + rng * c_lo
        trace_rows.append((idx + 1, int(sym), c_hi - c_lo, lo, hi, hi - lo))

    # 整圖靜態算術編碼實際碼長（含 +2 bit 結束位元開銷）
    neg_log2_sum = sum(cnt * (-math.log2(cnt / total_n)) for cnt in freq_map.values())
    arith_bpp = (neg_log2_sum + 2.0) / total_n
    return arith_bpp, trace_rows


def jpeg_baseline_entropy_stats(gray_u8, jpeg_q):
    """實際執行 JPEG 8×8 DCT 量化 -> DC 差分編碼 + AC Zigzag (run, size) + EOB 熵編碼。"""
    T8 = build_transform_matrix("2D-DCT (離散餘弦轉換)", 8)
    qt = jpeg_scaled_qtable(JPEG_Q_LUMA, jpeg_q)
    bh, bw = gray_u8.shape[0] // 8, gray_u8.shape[1] // 8
    src = gray_u8[:bh * 8, :bw * 8].astype(np.float32) - 128.0
    blocks = src.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    q_blocks = np.round((T8 @ blocks @ T8.T) / qt).astype(np.int32).reshape(-1, 8, 8)

    zz = zigzag_indices(8)
    dc_sizes = []
    dc_vli_bits = 0
    ac_tokens = []  # (run, size) 編碼成 run*16 + size，EOB=(0,0), ZRL=(15,0)
    ac_vli_bits = 0
    prev_dc = 0
    eob_cnt = 0

    for blk in q_blocks:
        # 1. DC 差分編碼
        dc_val = int(blk[0, 0])
        diff = dc_val - prev_dc
        prev_dc = dc_val
        s_dc = int(abs(diff)).bit_length()
        dc_sizes.append(s_dc)
        dc_vli_bits += s_dc

        # 2. AC Zigzag (run, size) + ZRL + EOB
        ac_seq = [int(blk[r, c]) for (r, c) in zz[1:]]
        last_nz = -1
        for i in range(62, -1, -1):
            if ac_seq[i] != 0:
                last_nz = i
                break

        zero_run = 0
        for i in range(last_nz + 1):
            v = ac_seq[i]
            if v == 0:
                zero_run += 1
                if zero_run == 16:
                    ac_tokens.append(15 * 16 + 0)  # ZRL (15, 0)
                    zero_run = 0
            else:
                sz = int(abs(v)).bit_length()
                ac_tokens.append(zero_run * 16 + sz)
                ac_vli_bits += sz
                zero_run = 0
        if last_nz < 62:
            ac_tokens.append(0)  # EOB (0, 0)
            eob_cnt += 1

    dc_huff_avg, _, _ = huffman_avg_bits(np.array(dc_sizes, dtype=np.int32))
    ac_huff_avg, _, _ = huffman_avg_bits(np.array(ac_tokens, dtype=np.int32))
    total_bits = len(dc_sizes) * dc_huff_avg + dc_vli_bits + len(ac_tokens) * ac_huff_avg + ac_vli_bits
    total_px = bh * bw * 64
    jpeg_sym_bpp = total_bits / total_px
    naive_ent_bpp = calc_entropy(q_blocks)

    rec = (T8.T @ (q_blocks.reshape(bh, bw, 8, 8).astype(np.float32) * qt) @ T8).transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
    rec_u8 = np.clip(np.round(rec + 128.0), 0, 255).astype(np.uint8)
    psnr = calc_psnr(gray_u8, rec_u8)
    return jpeg_sym_bpp, naive_ent_bpp, len(ac_tokens), eob_cnt, psnr


def run_entropy_lab(image, jpeg_q):
    if image is None:
        return None, "請先上傳圖片或載入測試圖。", ""
    gray = to_gray_u8(image, size=256)
    total_px = gray.size

    h_raw = calc_entropy(gray)
    l_raw, codes_raw, freq_raw = huffman_avg_bits(gray)
    arith_raw_bpp, arith_trace = arithmetic_coding_trace(gray[128, 120:128], freq_raw, total_px)

    # DPCM 殘差編碼比較
    _, raw_err, _, _ = dpcm_core(gray, "2D 平均預測 ((A+B)/2)", 8, 1.0)
    err_int = np.round(raw_err).astype(np.int32)
    h_err = calc_entropy(err_int)
    l_err, _, freq_err = huffman_avg_bits(err_int)
    arith_err_bpp, _ = arithmetic_coding_trace(err_int[128, 120:128], freq_err, total_px)
    gr_bpp, best_k = golomb_rice_best_bpp(err_int)

    # Bit-Plane RLC 與 JPEG (run, size) + DC 差分
    n_runs, rlc_cr, rlc_huff_cr = rlc_bitplane_stats(gray)
    jp_bpp, jp_naive_ent, n_ac_tok, eob_cnt, jp_psnr = jpeg_baseline_entropy_stats(gray, int(jpeg_q))

    # 淺色 PMF 圖表
    h, w = 205, 580
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 22, 16, 28, 22
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten() / total_px
    mx = float(np.max(hist)) or 1.0
    xs = np.linspace(pad_l + 2, pad_l + pw - 2, 256).astype(np.int32)
    for i in range(256):
        bh = int((hist[i] / mx) * (ph - 10))
        cv2.line(canvas, (xs[i], pad_t + ph - 1), (xs[i], pad_t + ph - 1 - bh), CHART_PALETTE["primary"], 1)
    cv2.putText(canvas, f"Pixel PMF | H={h_raw:.3f} | Huffman={l_raw:.3f} | Arith={arith_raw_bpp:.3f} bpp", (pad_l, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, CHART_PALETTE["text"], 1, cv2.LINE_AA)

    summary_md = (
        f"### 熵編碼與壓縮流程全方位比較（256×256 灰階）\n"
        f"| 編碼方法 | 理論熵 H | 實際平均碼長 | 壓縮比 | 備註 |\n"
        f"| :--- | :---: | :---: | :---: | :--- |\n"
        f"| **原始像素 + Huffman** | `{h_raw:.3f}` | `{l_raw:.3f} bpp` | `{8.0 / l_raw:.2f} : 1` | 編碼效率 `{h_raw / l_raw * 100:.2f}%` |\n"
        f"| **原始像素 + 算術編碼 (Arithmetic)** | `{h_raw:.3f}` | `{arith_raw_bpp:.3f} bpp` | `{8.0 / arith_raw_bpp:.2f} : 1` | 突破整數位元限制，貼近理論熵 |\n"
        f"| **DPCM 殘差 + Huffman** | `{h_err:.3f}` | `{l_err:.3f} bpp` | `{8.0 / l_err:.2f} : 1` | 無失真殘差壓縮 |\n"
        f"| **DPCM 殘差 + 算術編碼** | `{h_err:.3f}` | **`{arith_err_bpp:.3f} bpp`** | **`{8.0 / arith_err_bpp:.2f} : 1`** | 無失真最佳 |\n"
        f"| **DPCM 殘差 + Golomb-Rice** | `{h_err:.3f}` | `{gr_bpp:.3f} bpp` | `{8.0 / gr_bpp:.2f} : 1` | 免碼表，自動最佳 `k={best_k}` |\n"
        f"| **Gray 位元平面 Bit-7 + RLC** | — | 總游程數 `{n_runs:,}` | `{rlc_cr:.2f} : 1` (含霍夫曼 `{rlc_huff_cr:.2f} : 1`) | 僅針對 MSB 1-bit 平面 |\n"
        f"| **JPEG `(run,size)+DC差分+EOB` (`Q={int(jpeg_q)}`)** | `{jp_naive_ent:.3f}` (係數零階熵) | **`{jp_bpp:.3f} bpp`** | **`{8.0 / max(jp_bpp, 1e-4):.2f} : 1`** | 有失真 PSNR `{fmt_psnr(jp_psnr)}`，AC Token `{n_ac_tok:,}` / EOB `{eob_cnt}` |"
    )

    top_syms = sorted(freq_raw.items(), key=lambda kv: kv[1], reverse=True)[:10]
    detail_lines = [
        "#### 1. 算術編碼區間縮小示範（影像中心列前 8 像素 `[128, 120:128]`）",
        "| 步驟 | 像素值 | 符號機率 P(x) | 區間下界 Low | 區間上界 High | 區間寬度 Width |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for st, sym, prob, lo, hi, wid in arith_trace:
        detail_lines.append(f"| {st} | `{sym}` | `{prob:.4f}` | `{lo:.8f}` | `{hi:.8f}` | `{wid:.2e}` |")

    detail_lines.extend([
        "",
        "#### 2. 高頻前 10 名灰階符號之 Huffman 碼表",
        "| 灰階值 | 出現次數 | 機率 P(x) | Huffman 碼字 | 碼長 (bits) |",
        "| :---: | :---: | :---: | :--- | :---: |",
    ])
    for val, cnt in top_syms:
        detail_lines.append(f"| `{val}` | {cnt} | `{cnt / total_px:.4f}` | `{codes_raw[val]}` | {len(codes_raw[val])} |")

    return canvas, summary_md, "\n".join(detail_lines)


# =====================================================================
# Part 2: Four-Algorithm R-D Curve (Light Theme + Benchmark Caveat)
# =====================================================================
def run_rd_curve(image):
    if image is None:
        return None, "請先上傳圖片或載入測試圖。"
    gray = to_gray_u8(image, size=256)

    pcm_pts = [(float(b), calc_psnr(gray, apply_scalar_quant_core(gray, "均勻量化 (Uniform PCM)", b, False)[0])) for b in (1, 2, 3, 4, 5, 6, 7)]
    lm_pts = [(float(b), calc_psnr(gray, apply_scalar_quant_core(gray, "Lloyd-Max 最佳非均勻量化", b, False)[0])) for b in (1, 2, 3, 4, 5, 6)]

    T_dct = build_transform_matrix("2D-DCT (離散餘弦轉換)", 8)
    dct_pts = []
    for q in (5, 10, 20, 35, 50, 70, 85, 95):
        rec, _, _, _, bpp = transform_plane(gray, T_dct, 8, "JPEG 量化表模式", 16, 10, jpeg_scaled_qtable(JPEG_Q_LUMA, q))
        dct_pts.append((bpp, calc_psnr(gray, rec)))
    dct_pts.sort(key=lambda x: x[0])

    coeffs = dwt2d_fwd(gray.astype(np.float64), 3, "CDF 9/7 (JPEG2000 有失真)")
    wv_pts = []
    for step in (120.0, 80.0, 50.0, 30.0, 18.0, 10.0, 5.0, 2.0):
        q_sym = np.trunc(coeffs / step).astype(np.int32)
        mod = np.where(q_sym != 0, (q_sym + 0.5 * np.sign(q_sym)) * step, 0.0)
        rec = np.clip(np.round(dwt2d_inv(mod, 3, "CDF 9/7 (JPEG2000 有失真)")), 0, 255).astype(np.uint8)
        wv_pts.append((calc_entropy(q_sym), calc_psnr(gray, rec)))
    wv_pts.sort(key=lambda x: x[0])

    h, w = 360, 620
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 58, 22, 44, 42
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_x, min_y, max_y = 7.0, 10.0, 55.0

    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["plot_bg"], -1)
    for gx in range(0, 8):
        px = pad_l + int(gx / max_x * pw)
        cv2.line(canvas, (px, pad_t), (px, pad_t + ph), CHART_PALETTE["grid"], 1)
        cv2.putText(canvas, f"{gx}", (px - 4, pad_t + ph + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, CHART_PALETTE["muted"], 1)
    for gy in range(10, 60, 5):
        py = pad_t + ph - int((gy - min_y) / (max_y - min_y) * ph)
        cv2.line(canvas, (pad_l, py), (pad_l + pw, py), CHART_PALETTE["grid"], 1)
        cv2.putText(canvas, f"{gy}", (pad_l - 30, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, CHART_PALETTE["muted"], 1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), CHART_PALETTE["border"], 1)

    series = [
        ("Uniform PCM", pcm_pts, CHART_PALETTE["muted"]),
        ("Lloyd-Max", lm_pts, CHART_PALETTE["warn"]),
        ("8x8 DCT (JPEG)", dct_pts, CHART_PALETTE["primary"]),
        ("Wavelet CDF 9/7", wv_pts, CHART_PALETTE["green"]),
    ]
    for idx, (label, pts, color) in enumerate(series):
        pix_pts = []
        for bx, py_db in pts:
            pv = max_y if math.isinf(py_db) else py_db
            cx = pad_l + int(np.clip(bx / max_x, 0.0, 1.0) * pw)
            cy = pad_t + ph - int(np.clip((pv - min_y) / (max_y - min_y), 0.0, 1.0) * ph)
            pix_pts.append((cx, cy))
            cv2.circle(canvas, (cx, cy), 4, color, -1, cv2.LINE_AA)
        if len(pix_pts) >= 2:
            cv2.polylines(canvas, [np.array(pix_pts, dtype=np.int32).reshape((-1, 1, 2))], False, color, 2, cv2.LINE_AA)
        lx = pad_l + idx * 135
        cv2.line(canvas, (lx, 26), (lx + 15, 26), color, 3)
        cv2.putText(canvas, label, (lx + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    cv2.putText(canvas, "Rate-Distortion (R-D) Curve: PSNR (dB) vs. Estimated Bitrate (bpp)", (pad_l, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "Estimated Bitrate (bpp)", (pad_l + pw // 2 - 64, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, CHART_PALETTE["muted"], 1)

    def nearest_psnr(pts, target_bpp):
        best = min(pts, key=lambda p: abs(p[0] - target_bpp))
        return f"`{best[1]:.2f} dB` (@ `{best[0]:.2f} bpp`)"

    md = (
        "### R-D 率失真基準比較（曲線越靠左上角代表壓縮效率越高）\n"
        "| 演算法 | 約 1.0 bpp | 約 2.0 bpp | 約 4.0 bpp |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| **Uniform PCM** | {nearest_psnr(pcm_pts, 1.0)} | {nearest_psnr(pcm_pts, 2.0)} | {nearest_psnr(pcm_pts, 4.0)} |\n"
        f"| **Lloyd-Max** | {nearest_psnr(lm_pts, 1.0)} | {nearest_psnr(lm_pts, 2.0)} | {nearest_psnr(lm_pts, 4.0)} |\n"
        f"| **8×8 DCT (JPEG Q)** | {nearest_psnr(dct_pts, 1.0)} | {nearest_psnr(dct_pts, 2.0)} | {nearest_psnr(dct_pts, 4.0)} |\n"
        f"| **Wavelet CDF 9/7** | {nearest_psnr(wv_pts, 1.0)} | {nearest_psnr(wv_pts, 2.0)} | {nearest_psnr(wv_pts, 4.0)} |\n\n"
        "> **取點基準說明**：PCM / Lloyd-Max 橫軸為固定位元數；8×8 DCT 掃描 JPEG 品質表 `Q` 並計算量化係數零階熵；Wavelet 掃描 Dead-Zone 步階 `Δ` 並計算係數零階熵。三類橫軸定義略有差異，主要用於呈現轉換編碼與純量量化間的趨勢差距。"
    )
    return canvas, md


# =====================================================================
# Part 3: Digital Watermarking (DCT Polarity / DWT LH1 / QIM + Sweep)
# =====================================================================
def generate_default_logo():
    canvas = np.full((128, 128), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (6, 6), (121, 121), 0, 4)
    cv2.circle(canvas, (64, 46), 22, 0, -1)
    cv2.circle(canvas, (64, 46), 10, 255, -1)
    cv2.putText(canvas, "DIP", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 0, 4, cv2.LINE_AA)
    return canvas


def prepare_host_safe(image, color_mode):
    """防呆處理：即使輸入為 2D 灰階圖且使用者選了彩色模式，仍先安全正規化為 RGB 再轉 YCrCb。"""
    if color_mode == "彩色保留模式（於 Y 明度層嵌入）":
        img_rgb = normalize_rgb(image)
        img_256 = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(img_256, cv2.COLOR_RGB2YCrCb)
        return ycrcb[:, :, 0], (ycrcb[:, :, 1], ycrcb[:, :, 2])
    return to_gray_u8(image, size=256), None


def prepare_watermark(wm_img):
    gray = generate_default_logo() if wm_img is None else to_gray_u8(wm_img, size=128)
    _, binary = cv2.threshold(gray, 127, 1, cv2.THRESH_BINARY)
    return binary.astype(np.uint8)


def permute_2d(mat, key, inverse=False):
    h, w = mat.shape
    flat = mat.reshape(-1)
    idx = np.random.default_rng(int(key)).permutation(h * w)
    if not inverse:
        return flat[idx].reshape(h, w)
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
            B[br * 4:(br + 1) * 4, bc * 4:(bc + 1) * 4] = np.array([blk[u, v] for (u, v) in MID_FREQ_POS], dtype=np.float32).reshape(4, 4)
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


def _embed_plane_core(plane_u8, wp, alpha, wm_algo):
    """對單一 256x256 明度平面依所選演算法嵌入 128x128 置亂浮水印。"""
    a = float(alpha)
    if wm_algo == "DWT 子帶法 (1 層 Haar LH1)":
        F = dwt2d_fwd(plane_u8.astype(np.float64), 1, "Haar 小波")
        B = F[128:256, 0:128].copy()  # LH1 子帶 (128x128)
        B_mod = np.where(wp > 0, np.maximum(B, a), np.minimum(B, -a))
        G = F.copy()
        G[128:256, 0:128] = B_mod
        g_plane = np.clip(np.round(dwt2d_inv(G, 1, "Haar 小波")), 0, 255).astype(np.uint8)
        return g_plane, F, B, B_mod, G

    F = block_dct_256(plane_u8)
    B = reduce_coeffs(F)
    if wm_algo == "QIM 量化索引調變 (DCT 中頻)":
        step = max(4.0, 2.0 * a)
        q1 = np.round((B - 0.25 * step) / step) * step + 0.25 * step
        q0 = np.round((B + 0.25 * step) / step) * step - 0.25 * step
        B_mod = np.where(wp > 0, q1, q0).astype(np.float32)
    else:
        B_mod = np.where(wp > 0, np.maximum(B, a), np.minimum(B, -a)).astype(np.float32)

    G = embed_coeffs(F, B_mod)
    g_plane = block_idct_256(G)
    return g_plane, F, B, B_mod, G


def _extract_plane_core(plane_u8, alpha, wm_algo):
    a = float(alpha)
    if wm_algo == "DWT 子帶法 (1 層 Haar LH1)":
        G = dwt2d_fwd(plane_u8.astype(np.float64), 1, "Haar 小波")
        B_ext = G[128:256, 0:128]
        wp_ext = (B_ext >= 0).astype(np.uint8)
        fr_plane = np.clip(np.round(dwt2d_inv(G, 1, "Haar 小波")), 0, 255).astype(np.uint8)
        return wp_ext, B_ext, G, fr_plane

    G = block_dct_256(plane_u8)
    B_ext = reduce_coeffs(G)
    if wm_algo == "QIM 量化索引調變 (DCT 中頻)":
        step = max(4.0, 2.0 * a)
        q1 = np.round((B_ext - 0.25 * step) / step) * step + 0.25 * step
        q0 = np.round((B_ext + 0.25 * step) / step) * step - 0.25 * step
        wp_ext = (np.abs(B_ext - q1) <= np.abs(B_ext - q0)).astype(np.uint8)
    else:
        wp_ext = (B_ext >= 0).astype(np.uint8)
    fr_plane = block_idct_256(G)
    return wp_ext, B_ext, G, fr_plane


def calc_nc_and_acc(orig_bin, ext_bin):
    acc = float(np.mean(ext_bin == orig_bin)) * 100.0
    a_f = orig_bin.astype(np.float64) * 2.0 - 1.0
    b_f = ext_bin.astype(np.float64) * 2.0 - 1.0
    denom = np.linalg.norm(a_f) * np.linalg.norm(b_f)
    nc = float(np.sum(a_f * b_f) / denom) if denom > 0 else 0.0
    return nc, acc


def apply_attack(img, attack_type):
    if attack_type == "無攻擊（直接擷取）":
        return img
    if attack_type in ("JPEG 壓縮 (品質 80)", "JPEG 壓縮 (品質 50)", "JPEG 壓縮 (品質 30)"):
        q = 80 if "80" in attack_type else (50 if "50" in attack_type else 30)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE) if ok else img
    if attack_type == "重複 JPEG 壓縮 (Q=70 × 3 次)":
        out = img.copy()
        for _ in range(3):
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                out = cv2.imdecode(enc, cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE)
        return out
    if attack_type == "高斯模糊 (3×3)":
        return cv2.GaussianBlur(img, (3, 3), 0)
    if attack_type == "中值濾波 (3×3)":
        return cv2.medianBlur(img, 3)
    if attack_type in ("輕微高斯雜訊 (σ=5)", "中度高斯雜訊 (σ=12)"):
        sig = 5.0 if "5" in attack_type else 12.0
        noise = np.random.default_rng(42).normal(0.0, sig, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if attack_type == "亮度微調 (+15)":
        return np.clip(img.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    if attack_type == "局部遮擋攻擊 (中心 64×64 塗黑)":
        out = img.copy()
        h, w = out.shape[:2]
        out[h // 2 - 32:h // 2 + 32, w // 2 - 32:w // 2 + 32] = 0
        return out
    if attack_type == "縮放攻擊 (縮小 50% 再還原)":
        h, w = img.shape[:2]
        small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if attack_type == "微幅旋轉攻擊 (旋轉 2° 再轉回)":
        h, w = img.shape[:2]
        M1 = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 2.0, 1.0)
        M2 = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -2.0, 1.0)
        rot = cv2.warpAffine(img, M1, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return cv2.warpAffine(rot, M2, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return img


def run_embed(host_img, wm_img, wm_algo, key, alpha, color_mode):
    if host_img is None:
        return (None,) * 8 + ("請先上傳原圖 f(x,y) 或載入測試圖。", None)

    plane, chroma = prepare_host_safe(host_img, color_mode)
    w_bin = prepare_watermark(wm_img)
    wp = permute_2d(w_bin, key, inverse=False)
    g_plane, F, B, B_mod, G = _embed_plane_core(plane, wp, alpha, wm_algo)

    if chroma is not None:
        cr, cb = chroma
        g_out = cv2.cvtColor(cv2.merge([g_plane, cr, cb]), cv2.COLOR_YCrCb2RGB)
        orig_ref = cv2.cvtColor(cv2.merge([plane, cr, cb]), cv2.COLOR_YCrCb2RGB)
    else:
        g_out, orig_ref = g_plane, plane

    psnr = calc_psnr(orig_ref, g_out)
    ssim = calc_ssim(orig_ref, g_out)
    info = f"**嵌入完成（{wm_algo}）** ｜ **PSNR**：`{psnr:.2f} dB` ｜ **SSIM**：`{ssim:.4f}` ｜ **Key**：`{int(key)}` ｜ **強度 α**：`{float(alpha):.1f}`"
    return g_out, w_bin * 255, wp * 255, vis_spectrum(F), vis_spectrum(B), vis_spectrum(B_mod), vis_spectrum(G), orig_ref, info, w_bin


def run_extract(wm_host_img, wm_algo, key, alpha, color_mode, attack_type, orig_w_bin):
    if wm_host_img is None:
        return (None,) * 5 + ("請先上傳含浮水印圖片 g(x,y)，或從嵌入頁傳送。",)

    attacked = apply_attack(wm_host_img.copy(), attack_type)
    plane, chroma = prepare_host_safe(attacked, color_mode)
    wp_ext, B_ext, G, fr_plane = _extract_plane_core(plane, alpha, wm_algo)
    wr_ext = permute_2d(wp_ext, key, inverse=True)
    fr_out = cv2.cvtColor(cv2.merge([fr_plane, chroma[0], chroma[1]]), cv2.COLOR_YCrCb2RGB) if chroma is not None else fr_plane

    status = f"**擷取完成（{wm_algo}）** ｜ 攻擊：`{attack_type}` ｜ Key：`{int(key)}`"
    if orig_w_bin is not None:
        nc, acc = calc_nc_and_acc(orig_w_bin, wr_ext)
        status += f" ｜ **位元還原率**：`{acc:.2f}%` ｜ **相關係數 NC**：**`{nc:.4f}`**"
    return wr_ext * 255, wp_ext * 255, vis_spectrum(B_ext), vis_spectrum(G), fr_out, status


def run_robustness_sweep(host_img, wm_img, key, alpha):
    """比較 DCT 極性法、DWT LH1 法、QIM 法在 JPEG 壓縮與高斯雜訊下的「攻擊強度 vs. NC」曲線。"""
    if host_img is None:
        return None, "請先上傳原圖或載入測試圖。"
    plane = to_gray_u8(host_img, size=256)
    w_bin = prepare_watermark(wm_img)
    wp = permute_2d(w_bin, key, inverse=False)

    jpeg_qs = [90, 75, 60, 45, 30, 15]
    noise_sigs = [0, 3, 6, 10, 15, 22]

    colors = [CHART_PALETTE["primary"], CHART_PALETTE["accent"], CHART_PALETTE["danger"]]
    short_names = ["DCT Polarity", "DWT LH1", "QIM (DCT)"]
    results_jpeg = {}
    results_noise = {}
    psnr_map = {}

    for algo in WM_ALGO_CHOICES:
        g_plane, *_ = _embed_plane_core(plane, wp, alpha, algo)
        psnr_map[algo] = calc_psnr(plane, g_plane)

        j_ncs = []
        for q in jpeg_qs:
            ok, enc = cv2.imencode(".jpg", g_plane, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            att = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else g_plane
            wp_e, *_ = _extract_plane_core(att, alpha, algo)
            nc, _ = calc_nc_and_acc(w_bin, permute_2d(wp_e, key, inverse=True))
            j_ncs.append(nc)
        results_jpeg[algo] = j_ncs

        n_ncs = []
        for sig in noise_sigs:
            if sig == 0:
                att = g_plane
            else:
                att = np.clip(g_plane.astype(np.float32) + np.random.default_rng(42).normal(0, sig, g_plane.shape), 0, 255).astype(np.uint8)
            wp_e, *_ = _extract_plane_core(att, alpha, algo)
            nc, _ = calc_nc_and_acc(w_bin, permute_2d(wp_e, key, inverse=True))
            n_ncs.append(nc)
        results_noise[algo] = n_ncs

    # 繪製左右雙圖（淺色高對比）
    ch, cw = 280, 640
    canvas = np.full((ch, cw, 3), CHART_PALETTE["bg"], dtype=np.uint8)

    def _draw_panel(x0, title, x_labels, data_dict):
        y0, pw, ph = 48, 255, 190
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), CHART_PALETTE["plot_bg"], -1)
        for gv in (0.0, 0.25, 0.5, 0.75, 1.0):
            py = y0 + ph - int(gv * ph)
            cv2.line(canvas, (x0, py), (x0 + pw, py), CHART_PALETTE["grid"], 1)
            cv2.putText(canvas, f"{gv:.2f}", (x0 - 34, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, CHART_PALETTE["muted"], 1)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), CHART_PALETTE["border"], 1)

        m = len(x_labels)
        xs = [x0 + int(i / max(m - 1, 1) * (pw - 20)) + 10 for i in range(m)]
        for i, xl in enumerate(x_labels):
            cv2.putText(canvas, str(xl), (xs[i] - 8, y0 + ph + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1)

        for algo, col in zip(WM_ALGO_CHOICES, colors):
            pts = []
            for cx, nc_v in zip(xs, data_dict[algo]):
                cy = y0 + ph - int(np.clip(nc_v, 0.0, 1.0) * ph)
                pts.append([cx, cy])
                cv2.circle(canvas, (cx, cy), 3, col, -1, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, col, 2, cv2.LINE_AA)
        cv2.putText(canvas, title, (x0, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, CHART_PALETTE["text"], 1, cv2.LINE_AA)

    for idx, (sn, col) in enumerate(zip(short_names, colors)):
        lx = 46 + idx * 185
        cv2.line(canvas, (lx, 16), (lx + 16, 16), col, 3)
        cv2.putText(canvas, sn, (lx + 21, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.41, col, 1, cv2.LINE_AA)

    _draw_panel(46, "JPEG Quality Q vs. NC", jpeg_qs, results_jpeg)
    _draw_panel(362, "Gaussian Noise sigma vs. NC", noise_sigs, results_noise)

    lines = [
        f"### 浮水印三演算法強健度自動掃描（嵌入強度 `α={float(alpha):.1f}`，Key=`{int(key)}`）",
        "| 演算法 | 嵌入後畫質 PSNR | JPEG Q=50 NC | JPEG Q=30 NC | 高斯雜訊 σ=10 NC | 高斯雜訊 σ=22 NC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for algo in WM_ALGO_CHOICES:
        lines.append(
            f"| **{algo}** | `{psnr_map[algo]:.2f} dB` | `{results_jpeg[algo][3]:.4f}` | `{results_jpeg[algo][4]:.4f}` | `{results_noise[algo][3]:.4f}` | `{results_noise[algo][5]:.4f}` |"
        )
    return canvas, "\n".join(lines)


# =====================================================================
# Part 4: UI Builders for Tab 07 (Entropy & R-D) and Tab 08 (Watermark)
# =====================================================================
def build_tab07_entropy_rd(shared_img_state):
    """建置 07 熵編碼與 R-D 率失真曲線頁。"""
    def _pull(shared):
        return (shared, "[OK] 已載入全域共用影像。") if shared is not None else (gr.update(), "全域共用區目前為空。")

    def _push(img):
        return (normalize_rgb(img), "[OK] 已設為全域共用影像。") if img is not None else (gr.update(), "目前無影像可推送。")

    with gr.Tabs():
        with gr.Tab("熵編碼實驗室 (Huffman / 算術 / Golomb-Rice / RLC / JPEG)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    ent_img_in = gr.Image(label="輸入影像 (256×256 灰階)", type="numpy", height=200)
                    with gr.Row():
                        ent_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        ent_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        ent_pull_btn = gr.Button("讀取共用圖", size="sm")
                        ent_push_btn = gr.Button("設為共用圖", size="sm")
                    ent_sync_md = gr.Markdown("")

                    ent_jpeg_q = gr.Slider(5, 95, value=50, step=5, label="JPEG (run, size) 模擬品質 Q")
                    ent_run_btn = gr.Button("執行全方位熵編碼比較", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    ent_plot_out = gr.Image(label="像素機率分布 PMF", interactive=False, format="png")
                    ent_summary_md = gr.Markdown("比較原始像素與 DPCM 殘差在 Huffman、算術編碼、Golomb-Rice、RLC 與 JPEG `(run, size)` 的實際位元率。")
                    ent_table_md = gr.Markdown("")

        with gr.Tab("R-D 率失真曲線比較 (PCM / Lloyd-Max / DCT / Wavelet)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    rd_img_in = gr.Image(label="輸入影像 (256×256)", type="numpy", height=210)
                    with gr.Row():
                        rd_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        rd_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        rd_pull_btn = gr.Button("讀取共用圖", size="sm")
                        rd_push_btn = gr.Button("設為共用圖", size="sm")
                    rd_sync_md = gr.Markdown("")
                    rd_run_btn = gr.Button("生成四演算法 R-D 率失真曲線", variant="primary")
                    rd_export_btn = gr.Button("匯出 R-D 報告 (ZIP)", variant="secondary", size="sm")
                    rd_export_file = gr.File(label="下載報告", interactive=False)

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    rd_plot_out = gr.Image(label="PSNR (dB) vs. Estimated Bitrate (bpp)", interactive=False, format="png")
                    rd_table_md = gr.Markdown("自動掃描 Uniform PCM、Lloyd-Max、8×8 DCT (JPEG) 與 3 層 Wavelet CDF 9/7。")

    ent_sample_btn.click(fn=generate_sample_image, inputs=[ent_sample_dd], outputs=[ent_img_in])
    ent_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[ent_img_in, ent_sync_md])
    ent_push_btn.click(fn=_push, inputs=[ent_img_in], outputs=[shared_img_state, ent_sync_md])
    ent_run_btn.click(fn=run_entropy_lab, inputs=[ent_img_in, ent_jpeg_q], outputs=[ent_plot_out, ent_summary_md, ent_table_md])

    rd_sample_btn.click(fn=generate_sample_image, inputs=[rd_sample_dd], outputs=[rd_img_in])
    rd_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[rd_img_in, rd_sync_md])
    rd_push_btn.click(fn=_push, inputs=[rd_img_in], outputs=[shared_img_state, rd_sync_md])
    rd_run_btn.click(fn=run_rd_curve, inputs=[rd_img_in], outputs=[rd_plot_out, rd_table_md])
    rd_export_btn.click(
        fn=lambda p, md: export_zip_report("tab07_rd", {"rd_curve": p}, md) if p is not None else None,
        inputs=[rd_plot_out, rd_table_md],
        outputs=[rd_export_file],
    )


def build_tab08_watermark(shared_img_state):
    """建置 08 數位浮水印頁（DCT / DWT / QIM 嵌入、盲擷取與強健度曲線掃描）。"""
    orig_w_state = gr.State(None)

    def _pull(shared):
        return (shared, "[OK] 已載入全域共用影像。") if shared is not None else (gr.update(), "全域共用區目前為空。")

    def _push(img):
        return (normalize_rgb(img), "[OK] 已設為全域共用影像。") if img is not None else (gr.update(), "目前無影像可推送。")

    with gr.Tabs():
        # ==================== 子頁 1: 浮水印嵌入 ====================
        with gr.Tab("1. 浮水印嵌入 (Embedding)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    host_in = gr.Image(label="原圖 f(x,y)（自動縮放 256×256）", type="numpy", height=185)
                    with gr.Row():
                        wm_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        wm_sample_btn = gr.Button("載入", size="sm", scale=1)
                    with gr.Row():
                        wm_pull_btn = gr.Button("讀取共用圖", size="sm")
                        wm_push_btn = gr.Button("設為共用圖", size="sm")
                    wm_sync_md = gr.Markdown("")

                    wm_in = gr.Image(label="浮水印 Logo w(x,y)（選填，預設內建 128×128 DIP Logo）", type="numpy", height=130)
                    wm_algo_embed = gr.Radio(choices=WM_ALGO_CHOICES, value=WM_ALGO_CHOICES[0], label="浮水印演算法")
                    with gr.Row():
                        key_embed = gr.Number(value=2026, precision=0, label="置亂密鑰 Key")
                        alpha_slider = gr.Slider(2, 50, value=15, step=1, label="嵌入強度 α")
                    mode_embed = gr.Radio(
                        choices=["灰階（投影片標準 256×256）", "彩色保留模式（於 Y 明度層嵌入）"],
                        value="灰階（投影片標準 256×256）",
                        label="色彩模式",
                    )
                    embed_btn = gr.Button("執行浮水印嵌入", variant="primary")
                    send_btn = gr.Button("傳送結果圖 g(x,y) 與設定至擷取頁", variant="secondary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    embed_info = gr.Markdown("上傳原圖或載入測試圖後，點擊「執行浮水印嵌入」。")
                    with gr.Row():
                        f_resized_out = gr.Image(label="原圖 f(x,y) (256×256)", interactive=False, format="png")
                        g_out = gr.Image(label="含浮水印結果 g(x,y)（建議下載 PNG）", interactive=False, format="png")
                    with gr.Accordion("查看各步驟中間圖（Permute / Transform / Reduce / Adjust / Embed）", open=True):
                        with gr.Row():
                            w_vis = gr.Image(label="w(x,y) 二值 Logo", interactive=False, format="png")
                            wp_vis = gr.Image(label="1. Permute -> wp", interactive=False, format="png")
                            F_vis = gr.Image(label="2. F(u,v) 頻譜", interactive=False, format="png")
                        with gr.Row():
                            B_vis = gr.Image(label="3. 目標係數 B", interactive=False, format="png")
                            Bmod_vis = gr.Image(label="4. 調變後 B'", interactive=False, format="png")
                            G_vis = gr.Image(label="5. 嵌入後 G(u,v)", interactive=False, format="png")

        # ==================== 子頁 2: 浮水印盲擷取與攻擊測試 ====================
        with gr.Tab("2. 盲擷取與多攻擊測試 (Extracting)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    g_in = gr.Image(label="含浮水印圖片 g(x,y)（盲擷取，無需原圖）", type="numpy", height=200)
                    wm_algo_extract = gr.Radio(choices=WM_ALGO_CHOICES, value=WM_ALGO_CHOICES[0], label="對應演算法")
                    with gr.Row():
                        key_extract = gr.Number(value=2026, precision=0, label="還原密鑰 Key")
                        alpha_extract = gr.Slider(2, 50, value=15, step=1, label="強度 α (QIM 需一致)")
                    mode_extract = gr.Radio(
                        choices=["灰階（投影片標準 256×256）", "彩色保留模式（於 Y 明度層嵌入）"],
                        value="灰階（投影片標準 256×256）",
                        label="色彩模式",
                    )
                    attack_dd = gr.Dropdown(choices=ATTACK_CHOICES, value="無攻擊（直接擷取）", label="強健度攻擊模擬")
                    extract_btn = gr.Button("執行浮水印盲擷取", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    extract_info = gr.Markdown("上傳含浮水印圖片，或從嵌入頁一鍵傳送後執行。")
                    with gr.Row():
                        wr_out = gr.Image(label="反置亂還原 Logo -> Wr(x,y)", interactive=False, format="png")
                        fr_out = gr.Image(label="攻擊後重建宿主圖 fr(x,y)", interactive=False, format="png")
                    with gr.Accordion("查看擷取中間步驟（Transform / Extract / Polarity）", open=True):
                        with gr.Row():
                            G_ext_vis = gr.Image(label="1. 轉換頻譜 G(u,v)", interactive=False, format="png")
                            B_ext_vis = gr.Image(label="2. 擷取係數 B'", interactive=False, format="png")
                            wp_ext_vis = gr.Image(label="3. 偵測位元 Wp'", interactive=False, format="png")

        # ==================== 子頁 3: 強健度自動掃描曲線 ====================
        with gr.Tab("3. 三演算法強健度曲線掃描 (Attack vs. NC)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320, elem_classes=["ctrl-panel"]):
                    sw_host_in = gr.Image(label="測試原圖 (256×256)", type="numpy", height=195)
                    with gr.Row():
                        sw_sample_dd = gr.Dropdown(choices=SAMPLE_IMAGE_CHOICES, value="綜合測試圖", label="標準測試圖", scale=3)
                        sw_sample_btn = gr.Button("載入", size="sm", scale=1)
                    sw_pull_btn = gr.Button("讀取全域共用圖", size="sm")
                    sw_sync_md = gr.Markdown("")
                    with gr.Row():
                        sw_key = gr.Number(value=2026, precision=0, label="密鑰 Key")
                        sw_alpha = gr.Slider(4, 40, value=15, step=1, label="統一嵌入強度 α")
                    sw_run_btn = gr.Button("自動掃描 JPEG 與雜訊強健度曲線", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    sw_chart_out = gr.Image(label="DCT 極性法 vs. DWT LH1 vs. QIM：攻擊強度對 NC 曲線", interactive=False, format="png")
                    sw_md = gr.Markdown("一鍵比較三種浮水印演算法在不同 JPEG 壓縮品質與高斯雜訊強度下的抗攻擊能力。")

    # ==================== 事件綁定 ====================
    wm_sample_btn.click(fn=generate_sample_image, inputs=[wm_sample_dd], outputs=[host_in])
    wm_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[host_in, wm_sync_md])
    wm_push_btn.click(fn=_push, inputs=[host_in], outputs=[shared_img_state, wm_sync_md])
    embed_btn.click(
        fn=run_embed,
        inputs=[host_in, wm_in, wm_algo_embed, key_embed, alpha_slider, mode_embed],
        outputs=[g_out, w_vis, wp_vis, F_vis, B_vis, Bmod_vis, G_vis, f_resized_out, embed_info, orig_w_state],
    )
    send_btn.click(
        fn=lambda g, a, k, al, m: (g, a, k, al, m),
        inputs=[g_out, wm_algo_embed, key_embed, alpha_slider, mode_embed],
        outputs=[g_in, wm_algo_extract, key_extract, alpha_extract, mode_extract],
    )
    extract_btn.click(
        fn=run_extract,
        inputs=[g_in, wm_algo_extract, key_extract, alpha_extract, mode_extract, attack_dd, orig_w_state],
        outputs=[wr_out, wp_ext_vis, B_ext_vis, G_ext_vis, fr_out, extract_info],
    )

    sw_sample_btn.click(fn=generate_sample_image, inputs=[sw_sample_dd], outputs=[sw_host_in])
    sw_pull_btn.click(fn=_pull, inputs=[shared_img_state], outputs=[sw_host_in, sw_sync_md])
    sw_run_btn.click(
        fn=run_robustness_sweep,
        inputs=[sw_host_in, wm_in, sw_key, sw_alpha],
        outputs=[sw_chart_out, sw_md],
    )
