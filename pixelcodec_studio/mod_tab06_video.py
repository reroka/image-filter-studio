import math
import gradio as gr
import cv2
import numpy as np

from theme_ui import CHART_PALETTE
from core_utils import (
    MAX_VIDEO_MB,
    MAX_VIDEO_FRAMES,
    VIDEO_PROC_W,
    VIDEO_PROC_H,
    DEMO_VIDEO_CHOICES,
    JPEG_Q_LUMA,
    JPEG_Q_CHROMA,
    to_gray_u8,
    calc_psnr,
    calc_ssim,
    calc_entropy,
    fmt_psnr,
    make_error_heatmap,
    save_frames_to_video,
    generate_demo_video,
    get_video_frame_count,
    load_video_frames_safe,
)
from mod_tab04_transform import build_transform_matrix, jpeg_scaled_qtable

ME_ALGO_CHOICES = [
    "全域搜尋 (Full Search)",
    "三步搜尋 (TSS)",
    "菱形搜尋 (Diamond Search)",
    "六角搜尋 (Hexagon Search)",
]

GOP_PATTERN_CHOICES = [
    "IPPP... (無 B 影格)",
    "IBPBP... (1 個 B 影格)",
    "IBBPBBP... (2 個 B 影格)",
    "All-I (僅 I 影格)",
]


# =====================================================================
# Part 1: Motion Estimation (FS / TSS / DS / HEXBS) + Half-Pel + MC
# =====================================================================
def _eval_block_cost(cur_blk, ref_pad, p, r0, c0, b, dy, dx, use_sad):
    ref_blk = ref_pad[p + r0 + dy:p + r0 + dy + b, p + c0 + dx:p + c0 + dx + b]
    diff = cur_blk - ref_blk
    return float(np.sum(np.abs(diff))) if use_sad else float(np.mean(diff * diff))


def _search_single_block_fast(cur_blk, ref_pad, p, r0, c0, b, algo, use_sad, record_path=False):
    """單一區塊之快速搜尋（TSS / DS / HEXBS），含已存取點去重快取與軌跡紀錄。"""
    cache = {}
    path = [(0, 0)] if record_path else None

    def get_cost(dy, dx):
        key = (dy, dx)
        if key in cache:
            return cache[key]
        val = _eval_block_cost(cur_blk, ref_pad, p, r0, c0, b, dy, dx, use_sad)
        cache[key] = val
        return val

    cy, cx = 0, 0
    best_c = get_cost(0, 0)

    if algo == "三步搜尋 (TSS)":
        # 標準 TSS：初始步長為 floor(p/2)（向下對齊 2 的冪次，例如 p=7->4, p=10->4）
        step = max(1, 1 << max(0, int(math.floor(math.log2(max(2, p // 2))))))
        while step >= 1:
            by, bx = cy, cx
            for oy in (-step, 0, step):
                for ox in (-step, 0, step):
                    ny, nx = cy + oy, cx + ox
                    if abs(ny) <= p and abs(nx) <= p:
                        c_val = get_cost(ny, nx)
                        if c_val < best_c:
                            best_c, by, bx = c_val, ny, nx
            cy, cx = by, bx
            if record_path and path[-1] != (cy, cx):
                path.append((cy, cx))
            step //= 2

    elif algo == "菱形搜尋 (Diamond Search)":
        ldsp = [(-2, 0), (-1, -1), (-1, 1), (0, -2), (0, 2), (1, -1), (1, 1), (2, 0)]
        sdsp = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for _ in range(p * 2):
            by, bx = cy, cx
            for oy, ox in ldsp:
                ny, nx = cy + oy, cx + ox
                if abs(ny) <= p and abs(nx) <= p:
                    c_val = get_cost(ny, nx)
                    if c_val < best_c:
                        best_c, by, bx = c_val, ny, nx
            if by == cy and bx == cx:
                break
            cy, cx = by, bx
            if record_path:
                path.append((cy, cx))
        # 最終小菱形精細搜尋 (SDSP)
        by, bx = cy, cx
        for oy, ox in sdsp:
            ny, nx = cy + oy, cx + ox
            if abs(ny) <= p and abs(nx) <= p:
                c_val = get_cost(ny, nx)
                if c_val < best_c:
                    best_c, by, bx = c_val, ny, nx
        cy, cx = by, bx
        if record_path and path[-1] != (cy, cx):
            path.append((cy, cx))

    else:
        # 六角搜尋 (HEXBS)：大六角 6 點迭代 -> 小菱形 4 點精細收斂
        lhex = [(-2, -1), (-2, 1), (0, -2), (0, 2), (2, -1), (2, 1)]
        shex = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for _ in range(p * 2):
            by, bx = cy, cx
            for oy, ox in lhex:
                ny, nx = cy + oy, cx + ox
                if abs(ny) <= p and abs(nx) <= p:
                    c_val = get_cost(ny, nx)
                    if c_val < best_c:
                        best_c, by, bx = c_val, ny, nx
            if by == cy and bx == cx:
                break
            cy, cx = by, bx
            if record_path:
                path.append((cy, cx))
        by, bx = cy, cx
        for oy, ox in shex:
            ny, nx = cy + oy, cx + ox
            if abs(ny) <= p and abs(nx) <= p:
                c_val = get_cost(ny, nx)
                if c_val < best_c:
                    best_c, by, bx = c_val, ny, nx
        cy, cx = by, bx
        if record_path and path[-1] != (cy, cx):
            path.append((cy, cx))

    return cy, cx, len(cache), path


def compensate_plane(ref_u8, mv_y, mv_x, block_size, half_pel=False, mv_scale=1.0):
    """依據浮點 MV 對亮度或色度平面執行整數／半像素動態補償。"""
    h, w = ref_u8.shape
    b = int(block_size)
    bh, bw = mv_y.shape
    H, W = bh * b, bw * b
    ref = ref_u8[:H, :W].astype(np.float32)

    max_mv = int(math.ceil(max(float(np.max(np.abs(mv_y))) * mv_scale, float(np.max(np.abs(mv_x))) * mv_scale, 1.0))) + 2

    if not half_pel:
        pad = max_mv
        ref_pad = cv2.copyMakeBorder(ref, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        pred = np.zeros((H, W), dtype=np.float32)
        for br in range(bh):
            r0 = br * b
            for bc in range(bw):
                c0 = bc * b
                dy = int(round(float(mv_y[br, bc]) * mv_scale))
                dx = int(round(float(mv_x[br, bc]) * mv_scale))
                pred[r0:r0 + b, c0:c0 + b] = ref_pad[pad + r0 + dy:pad + r0 + dy + b, pad + c0 + dx:pad + c0 + dx + b]
        return np.clip(np.round(pred), 0, 255).astype(np.uint8)

    # 半像素雙線性內插：先對參考平面做 2x 放大，再以步距 2 取樣
    ref_2x = cv2.resize(ref, (W * 2, H * 2), interpolation=cv2.INTER_LINEAR)
    pad2 = max_mv * 2 + 2
    ref_2x_pad = cv2.copyMakeBorder(ref_2x, pad2, pad2, pad2, pad2, cv2.BORDER_REPLICATE)
    pred = np.zeros((H, W), dtype=np.float32)
    for br in range(bh):
        r0 = br * b
        for bc in range(bw):
            c0 = bc * b
            dy2 = int(round(float(mv_y[br, bc]) * mv_scale * 2.0))
            dx2 = int(round(float(mv_x[br, bc]) * mv_scale * 2.0))
            sy = pad2 + 2 * r0 + dy2
            sx = pad2 + 2 * c0 + dx2
            pred[r0:r0 + b, c0:c0 + b] = ref_2x_pad[sy:sy + 2 * b:2, sx:sx + 2 * b:2]
    return np.clip(np.round(pred), 0, 255).astype(np.uint8)


def block_matching_me(ref_u8, cur_u8, algo, block_size, search_range, metric="SAD (絕對差和)", half_pel=False, track_block=None):
    """
    執行區塊比對動態估測，支援 FS / TSS / DS / HEXBS 與半像素精細化。
    若提供 track_block=(br, bc)，額外回傳該區塊之搜尋路徑與完整 SAD 曲面。
    """
    h, w = ref_u8.shape
    b, p = int(block_size), int(search_range)
    bh, bw = h // b, w // b
    H, W = bh * b, bw * b
    ref = ref_u8[:H, :W].astype(np.float32)
    cur = cur_u8[:H, :W].astype(np.float32)
    ref_pad = cv2.copyMakeBorder(ref, p, p, p, p, cv2.BORDER_REPLICATE)
    use_sad = metric.startswith("SAD")

    mv_y = np.zeros((bh, bw), dtype=np.float32)
    mv_x = np.zeros((bh, bw), dtype=np.float32)
    ops = 0
    track_info = None

    t_br, t_bc = None, None
    if track_block is not None:
        t_br = int(np.clip(track_block[0], 0, bh - 1))
        t_bc = int(np.clip(track_block[1], 0, bw - 1))

    if algo == "全域搜尋 (Full Search)":
        best_cost = np.full((bh, bw), np.inf, dtype=np.float32)
        for dy in range(-p, p + 1):
            for dx in range(-p, p + 1):
                shifted = ref_pad[p + dy:p + dy + H, p + dx:p + dx + W]
                diff = cur - shifted
                cost_map = (
                    np.abs(diff).reshape(bh, b, bw, b).sum(axis=(1, 3))
                    if use_sad
                    else (diff * diff).reshape(bh, b, bw, b).mean(axis=(1, 3))
                )
                better = cost_map < best_cost
                best_cost[better] = cost_map[better]
                mv_y[better] = float(dy)
                mv_x[better] = float(dx)
                ops += bh * bw
        if t_br is not None:
            track_info = {"path": [(0, 0), (int(mv_y[t_br, t_bc]), int(mv_x[t_br, t_bc]))]}
    else:
        for br in range(bh):
            r0 = br * b
            for bc in range(bw):
                c0 = bc * b
                cur_blk = cur[r0:r0 + b, c0:c0 + b]
                rec_flag = (t_br == br and t_bc == bc)
                cy, cx, blk_ops, path = _search_single_block_fast(cur_blk, ref_pad, p, r0, c0, b, algo, use_sad, record_path=rec_flag)
                mv_y[br, bc], mv_x[br, bc] = float(cy), float(cx)
                ops += blk_ops
                if rec_flag:
                    track_info = {"path": path}

    # 若啟用半像素精度，針對每個區塊在最佳整數 MV 周圍 8 個半像素偏移進行雙線性精細化
    if half_pel:
        ref_2x = cv2.resize(ref, (W * 2, H * 2), interpolation=cv2.INTER_LINEAR)
        pad2 = 2 * p + 2
        ref_2x_pad = cv2.copyMakeBorder(ref_2x, pad2, pad2, pad2, pad2, cv2.BORDER_REPLICATE)
        for br in range(bh):
            r0 = br * b
            for bc in range(bw):
                c0 = bc * b
                cur_blk = cur[r0:r0 + b, c0:c0 + b]
                by2 = int(round(mv_y[br, bc] * 2.0))
                bx2 = int(round(mv_x[br, bc] * 2.0))
                best_c = np.inf
                best_dy2, best_dx2 = by2, bx2
                for oy2 in (-1, 0, 1):
                    for ox2 in (-1, 0, 1):
                        ny2, nx2 = by2 + oy2, bx2 + ox2
                        sy, sx = pad2 + 2 * r0 + ny2, pad2 + 2 * c0 + nx2
                        cand = ref_2x_pad[sy:sy + 2 * b:2, sx:sx + 2 * b:2]
                        diff = cur_blk - cand
                        c_val = float(np.sum(np.abs(diff))) if use_sad else float(np.mean(diff * diff))
                        ops += 1
                        if c_val < best_c:
                            best_c, best_dy2, best_dx2 = c_val, ny2, nx2
                mv_y[br, bc] = best_dy2 / 2.0
                mv_x[br, bc] = best_dx2 / 2.0

    # 若有指定追蹤區塊，計算該區塊完整 (2p+1)x(2p+1) SAD 曲面以對照全域最小值
    if t_br is not None:
        r0, c0 = t_br * b, t_bc * b
        cur_blk = cur[r0:r0 + b, c0:c0 + b]
        surf = np.zeros((2 * p + 1, 2 * p + 1), dtype=np.float32)
        for dy in range(-p, p + 1):
            for dx in range(-p, p + 1):
                surf[dy + p, dx + p] = _eval_block_cost(cur_blk, ref_pad, p, r0, c0, b, dy, dx, use_sad)
        g_idx = np.unravel_index(int(np.argmin(surf)), surf.shape)
        track_info["surface"] = surf
        track_info["global_min"] = (g_idx[0] - p, g_idx[1] - p)
        track_info["final_mv"] = (float(mv_y[t_br, t_bc]), float(mv_x[t_br, t_bc]))
        track_info["block_rc"] = (t_br, t_bc)
        track_info["p"] = p

    pred = compensate_plane(ref_u8, mv_y, mv_x, b, half_pel=half_pel, mv_scale=1.0)
    return mv_y, mv_x, pred, ops, track_info


def draw_motion_vectors(base_img, mv_y, mv_x, block_size, label_text=None, highlight_rc=None, arrow_color=None):
    vis = cv2.cvtColor(base_img, cv2.COLOR_GRAY2RGB) if base_img.ndim == 2 else base_img.copy()
    b = int(block_size)
    bh, bw = mv_y.shape
    col = arrow_color if arrow_color is not None else CHART_PALETTE["warn"]

    for br in range(bh):
        for bc in range(bw):
            cy, cx = br * b + b // 2, bc * b + b // 2
            dy, dx = float(mv_y[br, bc]), float(mv_x[br, bc])
            if abs(dx) < 1e-3 and abs(dy) < 1e-3:
                cv2.circle(vis, (cx, cy), 1, (148, 163, 184), -1)
            else:
                ex = int(round(cx - dx))
                ey = int(round(cy - dy))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), col, 1, tipLength=0.35, line_type=cv2.LINE_AA)

    if highlight_rc is not None:
        hbr, hbc = highlight_rc
        cv2.rectangle(vis, (hbc * b, hbr * b), ((hbc + 1) * b - 1, (hbr + 1) * b - 1), CHART_PALETTE["danger"], 2)

    if label_text:
        cv2.rectangle(vis, (4, 4), (138, 22), (255, 255, 255), -1)
        cv2.rectangle(vis, (4, 4), (138, 22), CHART_PALETTE["border"], 1)
        cv2.putText(vis, label_text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, CHART_PALETTE["primary"], 1, cv2.LINE_AA)
    return vis


def draw_sad_surface_and_path(track_info, algo):
    """繪製單一區塊的 2D SAD 地形圖，疊加演算法搜尋軌跡與全域最佳點。"""
    if not track_info or "surface" not in track_info:
        return None
    surf = track_info["surface"]
    p = track_info["p"]
    path = track_info["path"]
    g_dy, g_dx = track_info["global_min"]
    f_dy, f_dx = track_info["final_mv"]

    s_min, s_max = float(surf.min()), float(surf.max())
    norm = np.clip((surf - s_min) / max(s_max - s_min, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)

    sz = 256
    vis = cv2.resize(heat, (sz, sz), interpolation=cv2.INTER_NEAREST)
    grid_n = 2 * p + 1
    cell = sz / grid_n

    def to_px(dy, dx):
        return (int(round((dx + p + 0.5) * cell)), int(round((dy + p + 0.5) * cell)))

    # 中心十字線 (0, 0)
    cx0, cy0 = to_px(0, 0)
    cv2.line(vis, (cx0, 0), (cx0, sz), (255, 255, 255), 1)
    cv2.line(vis, (0, cy0), (sz, cy0), (255, 255, 255), 1)

    # 搜尋路徑箭頭
    for i in range(len(path) - 1):
        p1 = to_px(path[i][0], path[i][1])
        p2 = to_px(path[i + 1][0], path[i + 1][1])
        cv2.arrowedLine(vis, p1, p2, (255, 255, 255), 2, tipLength=0.28, line_type=cv2.LINE_AA)
        cv2.circle(vis, p1, 3, (245, 158, 11), -1)

    # 全域最佳點（綠色方框）與演算法終點（紅點）
    gx, gy = to_px(g_dy, g_dx)
    cv2.rectangle(vis, (gx - 6, gy - 6), (gx + 6, gy + 6), (34, 197, 94), 2)
    fx, fy = to_px(f_dy, f_dx)
    cv2.circle(vis, (fx, fy), 5, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.circle(vis, (fx, fy), 5, (255, 255, 255), 1, cv2.LINE_AA)

    # 淺色圖例條
    bar = np.full((38, sz, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    cv2.line(bar, (0, 0), (sz, 0), CHART_PALETTE["border"], 1)
    cv2.putText(bar, f"Red=Algo({f_dx:.1f},{f_dy:.1f}) | Grn=Global({g_dx},{g_dy})", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(bar, f"Steps={len(path)-1} | Dark=Low Cost (Best)", (6, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["muted"], 1, cv2.LINE_AA)
    return np.vstack([vis, bar])


# =====================================================================
# Part 2: GOP Video Codec (I / P / B + Half-Pel + Chroma MC + CBR RC)
# =====================================================================
def _dct_quant_residual(res_f32, T8, qt):
    h, w = res_f32.shape
    bh, bw = h // 8, w // 8
    blocks = res_f32[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)
    q = np.round((T8 @ blocks @ T8.T) / qt)
    rec = (T8.T @ (q * qt) @ T8).transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
    return rec, calc_entropy(q.astype(np.int32))


def draw_gop_stats_chart_light(psnrs, bpps, frame_types, q_hist, buf_hist, enable_rc):
    """淺色講義風 GOP 雙面板圖表：上方 PSNR + I/P/B 碼率長條；下方 Q 值與緩衝區水位。"""
    h, w = (330 if enable_rc else 235), 620
    canvas = np.full((h, w, 3), CHART_PALETTE["bg"], dtype=np.uint8)
    n = len(psnrs)
    if n < 2:
        return canvas

    pad_l, pad_r, pad_t = 48, 48, 34
    pw, ph1 = w - pad_l - pad_r, 165
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph1), CHART_PALETTE["plot_bg"], -1)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph1), CHART_PALETTE["border"], 1)

    max_bpp = max(max(bpps), 1.0)
    min_p, max_p = 18.0, 48.0
    xs = [pad_l + int(i / (n - 1) * (pw - 16)) + 8 for i in range(n)]
    bar_w = max(4, pw // (n * 2))

    type_colors = {
        "I": CHART_PALETTE["danger"],
        "P": CHART_PALETTE["primary"],
        "B": CHART_PALETTE["accent"],
    }
    for x, bpp, ft in zip(xs, bpps, frame_types):
        bh = int(np.clip(bpp / max_bpp, 0.0, 1.0) * (ph1 * 0.84))
        cv2.rectangle(canvas, (x - bar_w // 2, pad_t + ph1 - bh), (x + bar_w // 2, pad_t + ph1 - 1), type_colors.get(ft, CHART_PALETTE["muted"]), -1)

    pts = []
    for x, pv in zip(xs, psnrs):
        v = max_p if math.isinf(pv) else pv
        py = pad_t + ph1 - int(np.clip((v - min_p) / (max_p - min_p), 0.0, 1.0) * ph1)
        pts.append([x, py])
        cv2.circle(canvas, (x, py), 2, CHART_PALETTE["text"], -1)
    cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, CHART_PALETTE["text"], 2, cv2.LINE_AA)

    cv2.putText(canvas, "Per-Frame PSNR (Dark Line) & Est. bpp (Red=I, Blue=P, Teal=B)", (pad_l, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{max_p:.0f}dB", (4, pad_t + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["text"], 1)
    cv2.putText(canvas, f"{min_p:.0f}dB", (4, pad_t + ph1), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["text"], 1)
    cv2.putText(canvas, f"{max_bpp:.1f}", (pad_l + pw + 6, pad_t + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["primary"], 1)
    cv2.putText(canvas, "bpp", (pad_l + pw + 6, pad_t + ph1), cv2.FONT_HERSHEY_SIMPLEX, 0.34, CHART_PALETTE["primary"], 1)

    if not enable_rc:
        cv2.putText(canvas, f"Display Frame 0 .. {n - 1}", (pad_l + pw // 2 - 52, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, CHART_PALETTE["muted"], 1)
        return canvas

    # 下方子圖：碼率控制 Buffer 水位 (%) 與動態調整 Q
    y2 = pad_t + ph1 + 32
    ph2 = 76
    cv2.rectangle(canvas, (pad_l, y2), (pad_l + pw, y2 + ph2), CHART_PALETTE["plot_bg"], -1)
    cv2.line(canvas, (pad_l, y2 + ph2 // 2), (pad_l + pw, y2 + ph2 // 2), CHART_PALETTE["grid"], 1)
    cv2.rectangle(canvas, (pad_l, y2), (pad_l + pw, y2 + ph2), CHART_PALETTE["border"], 1)

    q_pts, b_pts = [], []
    for x, qv, bv in zip(xs, q_hist, buf_hist):
        q_pts.append([x, y2 + ph2 - int(np.clip(qv / 100.0, 0.0, 1.0) * ph2)])
        b_pts.append([x, y2 + ph2 - int(np.clip(bv / 100.0, 0.0, 1.0) * ph2)])
    cv2.polylines(canvas, [np.array(q_pts, dtype=np.int32).reshape((-1, 1, 2))], False, CHART_PALETTE["warn"], 2, cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(b_pts, dtype=np.int32).reshape((-1, 1, 2))], False, CHART_PALETTE["purple"], 2, cv2.LINE_AA)

    cv2.putText(canvas, "Rate Control: Dynamic Q (Amber) & Virtual Buffer % (Purple)", (pad_l, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, CHART_PALETTE["text"], 1, cv2.LINE_AA)
    cv2.putText(canvas, "100%", (6, y2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, CHART_PALETTE["purple"], 1)
    cv2.putText(canvas, "0%", (14, y2 + ph2), cv2.FONT_HERSHEY_SIMPLEX, 0.33, CHART_PALETTE["purple"], 1)
    cv2.putText(canvas, f"Display Frame 0 .. {n - 1}", (pad_l + pw // 2 - 52, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, CHART_PALETTE["muted"], 1)
    return canvas


def run_video_gop_codec(
    video_val, start_frame, max_frames, gop_pattern, gop_size, quality,
    algo, search_range, half_pel, chroma_mc, scene_cut_en, enable_rc, target_kbps,
):
    frames, fps, err = load_video_frames_safe(video_val, start_frame=start_frame, max_frames=max_frames)
    if err:
        return None, None, None, f"[ERROR] {err}"

    n = len(frames)
    T8 = build_transform_matrix("2D-DCT (離散餘弦轉換)", 8)
    gop = max(1, int(gop_size))
    sr = int(search_range)
    b_cnt = 0
    if gop_pattern.startswith("IBPBP"):
        b_cnt = 1
    elif gop_pattern.startswith("IBBPBBP"):
        b_cnt = 2

    # 步驟 1：決定每個顯示影格的類型（I / P / B）與場景切換偵測
    yuv_frames = [cv2.split(cv2.cvtColor(fr, cv2.COLOR_RGB2YCrCb)) for fr in frames]
    ftypes = ["P"] * n
    scene_cuts = []

    if gop_pattern.startswith("All-I") or gop == 1:
        ftypes = ["I"] * n
    else:
        step = b_cnt + 1
        for i in range(n):
            if i == 0 or (i % gop == 0):
                ftypes[i] = "I"
            elif i == n - 1:
                ftypes[i] = "P"
            elif b_cnt > 0 and (i % step != 0):
                ftypes[i] = "B"
            else:
                ftypes[i] = "P"

            if scene_cut_en and i > 0:
                sad_avg = float(np.mean(np.abs(yuv_frames[i][0].astype(np.float32) - yuv_frames[i - 1][0].astype(np.float32))))
                if sad_avg > 34.0:
                    ftypes[i] = "I"
                    scene_cuts.append(i)
                    # 確保場景切換前一格不是懸空的 B 影格
                    if ftypes[i - 1] == "B":
                        ftypes[i - 1] = "P"

    # 步驟 2：建立編碼順序（先編 Anchor I/P，再編夾在兩 Anchor 間的 B 影格）
    coding_schedule = []
    anchors = [i for i, ft in enumerate(ftypes) if ft in ("I", "P")]
    prev_a = None
    for a_idx in anchors:
        coding_schedule.append((a_idx, ftypes[a_idx], prev_a, None))
        if prev_a is not None:
            for b_idx in range(prev_a + 1, a_idx):
                coding_schedule.append((b_idx, "B", prev_a, a_idx))
        prev_a = a_idx

    # 虛擬碼率控制狀態
    target_bpp = float(target_kbps) * 1000.0 / max(VIDEO_PROC_W * VIDEO_PROC_H * fps, 1.0)
    buf_cap = max(target_bpp * 4.0, 1.0)
    buf_level = buf_cap * 0.5
    cur_q = float(quality)

    rec_yuv = [None] * n
    rec_frames = [None] * n
    mv_frames = [None] * n
    psnrs = [0.0] * n
    bpps = [0.0] * n
    q_hist = [float(quality)] * n
    buf_hist = [50.0] * n
    hw, hh = VIDEO_PROC_W // 2, VIDEO_PROC_H // 2

    for idx, ftype, past_ref, fut_ref in coding_schedule:
        y_cur, cr_cur, cb_cur = yuv_frames[idx]

        # CBR 動態調整 Q
        if enable_rc:
            fill_ratio = buf_level / buf_cap  # 0.5 為理想平衡點
            delta_q = (0.5 - fill_ratio) * 28.0
            cur_q = float(np.clip(cur_q + delta_q, 6.0, 95.0))
            eff_q = cur_q
        else:
            eff_q = float(quality)

        ql = jpeg_scaled_qtable(JPEG_Q_LUMA, eff_q)
        qc = jpeg_scaled_qtable(JPEG_Q_CHROMA, eff_q)

        if ftype == "I":
            y_r, bpp_y = _dct_quant_residual(y_cur.astype(np.float32) - 128.0, T8, ql)
            y_rec = np.clip(np.round(y_r + 128.0), 0, 255).astype(np.uint8)
            cr_h = cv2.resize(cr_cur, (hw, hh), interpolation=cv2.INTER_AREA)
            cb_h = cv2.resize(cb_cur, (hw, hh), interpolation=cv2.INTER_AREA)
            cr_r, bpp_cr = _dct_quant_residual(cr_h.astype(np.float32) - 128.0, T8, qc)
            cb_r, bpp_cb = _dct_quant_residual(cb_h.astype(np.float32) - 128.0, T8, qc)
            cr_rec = cv2.resize(np.clip(np.round(cr_r + 128.0), 0, 255).astype(np.uint8), (VIDEO_PROC_W, VIDEO_PROC_H))
            cb_rec = cv2.resize(np.clip(np.round(cb_r + 128.0), 0, 255).astype(np.uint8), (VIDEO_PROC_W, VIDEO_PROC_H))
            frame_bpp = bpp_y + 0.25 * bpp_cr + 0.25 * bpp_cb
            mv_vis = frames[idx].copy()
            cv2.rectangle(mv_vis, (4, 4), (138, 22), (255, 255, 255), -1)
            cv2.putText(mv_vis, f"F{idx:02d} I-FRAME Q={int(eff_q)}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, CHART_PALETTE["danger"], 1, cv2.LINE_AA)

        elif ftype == "P":
            py_ref, pcr_ref, pcb_ref = rec_yuv[past_ref]
            mv_y, mv_x, y_pred, _, _ = block_matching_me(py_ref, y_cur, algo, 16, sr, "SAD (絕對差和)", half_pel=half_pel)
            res_y = y_cur.astype(np.float32) - y_pred.astype(np.float32)
            res_r, bpp_res = _dct_quant_residual(res_y, T8, ql * 1.15)
            y_rec = np.clip(np.round(y_pred.astype(np.float32) + res_r), 0, 255).astype(np.uint8)

            # 色度預測：可選沿用亮度 MV 縮半做色度動態補償，或直接做影格差
            pcr_h = cv2.resize(pcr_ref, (hw, hh), interpolation=cv2.INTER_AREA)
            pcb_h = cv2.resize(pcb_ref, (hw, hh), interpolation=cv2.INTER_AREA)
            if chroma_mc:
                cr_pred_h = compensate_plane(pcr_h, mv_y, mv_x, 8, half_pel=True, mv_scale=0.5)
                cb_pred_h = compensate_plane(pcb_h, mv_y, mv_x, 8, half_pel=True, mv_scale=0.5)
            else:
                cr_pred_h, cb_pred_h = pcr_h, pcb_h

            cr_h_cur = cv2.resize(cr_cur, (hw, hh), interpolation=cv2.INTER_AREA)
            cb_h_cur = cv2.resize(cb_cur, (hw, hh), interpolation=cv2.INTER_AREA)
            cr_rr, bpp_cr = _dct_quant_residual(cr_h_cur.astype(np.float32) - cr_pred_h.astype(np.float32), T8, qc * 1.2)
            cb_rr, bpp_cb = _dct_quant_residual(cb_h_cur.astype(np.float32) - cb_pred_h.astype(np.float32), T8, qc * 1.2)
            cr_rec = cv2.resize(np.clip(np.round(cr_pred_h.astype(np.float32) + cr_rr), 0, 255).astype(np.uint8), (VIDEO_PROC_W, VIDEO_PROC_H))
            cb_rec = cv2.resize(np.clip(np.round(cb_pred_h.astype(np.float32) + cb_rr), 0, 255).astype(np.uint8), (VIDEO_PROC_W, VIDEO_PROC_H))

            mv_bpp = (calc_entropy(np.round(mv_x * 2).astype(np.int32)) + calc_entropy(np.round(mv_y * 2).astype(np.int32))) / 256.0
            frame_bpp = bpp_res + 0.25 * bpp_cr + 0.25 * bpp_cb + mv_bpp
            mv_vis = draw_motion_vectors(frames[idx], mv_y, mv_x, 16, f"F{idx:02d} P-FRAME Q={int(eff_q)}", arrow_color=CHART_PALETTE["primary"])

        else:
            # B-Frame：雙向預測（逐宏區塊挑選 Forward / Backward / Bi-Average 最低 SAD）
            py_ref, pcr_ref, pcb_ref = rec_yuv[past_ref]
            fy_ref, fcr_ref, fcb_ref = rec_yuv[fut_ref]
            mvy_f, mvx_f, pred_f, _, _ = block_matching_me(py_ref, y_cur, algo, 16, sr, "SAD (絕對差和)", half_pel=half_pel)
            mvy_b, mvx_b, pred_b, _, _ = block_matching_me(fy_ref, y_cur, algo, 16, sr, "SAD (絕對差和)", half_pel=half_pel)
            pred_bi = np.clip(np.round(0.5 * pred_f.astype(np.float32) + 0.5 * pred_b.astype(np.float32)), 0, 255).astype(np.uint8)

            y_pred = np.zeros_like(y_cur)
            bh, bw = VIDEO_PROC_H // 16, VIDEO_PROC_W // 16
            mode_map = np.zeros((bh, bw), dtype=np.int32)  # 0=fwd, 1=bwd, 2=bi
            cur_f = y_cur.astype(np.float32)
            for br in range(bh):
                r0 = br * 16
                for bc in range(bw):
                    c0 = bc * 16
                    cb_blk = cur_f[r0:r0 + 16, c0:c0 + 16]
                    cf = float(np.sum(np.abs(cb_blk - pred_f[r0:r0 + 16, c0:c0 + 16])))
                    cb_v = float(np.sum(np.abs(cb_blk - pred_b[r0:r0 + 16, c0:c0 + 16])))
                    cbi = float(np.sum(np.abs(cb_blk - pred_bi[r0:r0 + 16, c0:c0 + 16])))
                    if cbi <= cf and cbi <= cb_v:
                        y_pred[r0:r0 + 16, c0:c0 + 16] = pred_bi[r0:r0 + 16, c0:c0 + 16]
                        mode_map[br, bc] = 2
                    elif cf <= cb_v:
                        y_pred[r0:r0 + 16, c0:c0 + 16] = pred_f[r0:r0 + 16, c0:c0 + 16]
                        mode_map[br, bc] = 0
                    else:
                        y_pred[r0:r0 + 16, c0:c0 + 16] = pred_b[r0:r0 + 16, c0:c0 + 16]
                        mode_map[br, bc] = 1

            res_y = y_cur.astype(np.float32) - y_pred.astype(np.float32)
            res_r, bpp_res = _dct_quant_residual(res_y, T8, ql * 1.30)
            y_rec = np.clip(np.round(y_pred.astype(np.float32) + res_r), 0, 255).astype(np.uint8)

            # B 影格色度雙向平均補償
            pcr_h, pcb_h = cv2.resize(pcr_ref, (hw, hh), interpolation=cv2.INTER_AREA), cv2.resize(pcb_ref, (hw, hh), interpolation=cv2.INTER_AREA)
            fcr_h, fcb_h = cv2.resize(fcr_ref, (hw, hh), interpolation=cv2.INTER_AREA), cv2.resize(fcb_ref, (hw, hh), interpolation=cv2.INTER_AREA)
            if chroma_mc:
                cr_pred_h = 0.5 * compensate_plane(pcr_h, mvy_f, mvx_f, 8, True, 0.5).astype(np.float32) + 0.5 * compensate_plane(fcr_h, mvy_b, mvx_b, 8, True, 0.5).astype(np.float32)
                cb_pred_h = 0.5 * compensate_plane(pcb_h, mvy_f, mvx_f, 8, True, 0.5).astype(np.float32) + 0.5 * compensate_plane(fcb_h, mvy_b, mvx_b, 8, True, 0.5).astype(np.float32)
            else:
                cr_pred_h = 0.5 * pcr_h.astype(np.float32) + 0.5 * fcr_h.astype(np.float32)
                cb_pred_h = 0.5 * pcb_h.astype(np.float32) + 0.5 * fcb_h.astype(np.float32)

            cr_h_cur, cb_h_cur = cv2.resize(cr_cur, (hw, hh), interpolation=cv2.INTER_AREA), cv2.resize(cb_cur, (hw, hh), interpolation=cv2.INTER_AREA)
            cr_rr, bpp_cr = _dct_quant_residual(cr_h_cur.astype(np.float32) - cr_pred_h, T8, qc * 1.35)
            cb_rr, bpp_cb = _dct_quant_residual(cb_h_cur.astype(np.float32) - cb_pred_h, T8, qc * 1.35)
            cr_rec = cv2.resize(np.clip(np.round(cr_pred_h + cr_rr), 0, 255).astype(np.uint8), (VIDEO_PROC_W, VIDEO_PROC_H))
            cb_rec = cv2.resize(np.clip(np.round(cb_pred_h + cb_rr), 0, 255).astype(np.uint8), (VIDEO_PROC_W, VIDEO_PROC_H))

            mv_bpp = (
                calc_entropy(np.round(mvx_f * 2).astype(np.int32))
                + calc_entropy(np.round(mvy_f * 2).astype(np.int32))
                + calc_entropy(np.round(mvx_b * 2).astype(np.int32))
                + calc_entropy(np.round(mvy_b * 2).astype(np.int32))
                + calc_entropy(mode_map)
            ) / 256.0
            frame_bpp = bpp_res + 0.25 * bpp_cr + 0.25 * bpp_cb + mv_bpp
            mv_vis = draw_motion_vectors(frames[idx], mvy_f, mvx_f, 16, None, arrow_color=CHART_PALETTE["accent"])
            mv_vis = draw_motion_vectors(mv_vis, mvy_b, mvx_b, 16, f"F{idx:02d} B-FRAME Q={int(eff_q)}", arrow_color=CHART_PALETTE["purple"])

        rec_yuv[idx] = (y_rec, cr_rec, cb_rec)
        rec_rgb = cv2.cvtColor(cv2.merge([y_rec, cr_rec, cb_rec]), cv2.COLOR_YCrCb2RGB)
        rec_frames[idx] = rec_rgb
        mv_frames[idx] = mv_vis
        psnrs[idx] = calc_psnr(frames[idx], rec_rgb)
        bpps[idx] = frame_bpp
        q_hist[idx] = eff_q

        if enable_rc:
            buf_level = float(np.clip(buf_level + (frame_bpp - target_bpp), 0.0, buf_cap))
            buf_hist[idx] = (buf_level / buf_cap) * 100.0

    rec_vid = save_frames_to_video(rec_frames, fps=fps, prefix="pixelcodec_gop_rec")
    mv_vid = save_frames_to_video(mv_frames, fps=fps, prefix="pixelcodec_gop_mv")
    chart = draw_gop_stats_chart_light(psnrs, bpps, ftypes, q_hist, buf_hist, enable_rc)

    avg_psnr = float(np.mean([p for p in psnrs if not math.isinf(p)])) if psnrs else 0.0
    avg_bpp = float(np.mean(bpps))
    est_kbps = avg_bpp * VIDEO_PROC_W * VIDEO_PROC_H * fps / 1000.0
    raw_kbps = 24.0 * VIDEO_PROC_W * VIDEO_PROC_H * fps / 1000.0
    gop_str = "".join(ftypes)
    sc_txt = f"（偵測到場景切換自動插 I 影格：`{scene_cuts}`）" if scene_cuts else ""
    rc_txt = f"啟用 CBR（目標 `{int(target_kbps)} kbps`，實測估計 `{est_kbps:.1f} kbps`）" if enable_rc else f"固定品質 `Q={int(quality)}`"

    md = (
        f"### 視訊 GOP 編解碼結果（起始第 `{int(start_frame)}` 格，共 `{n}` 影格，`{VIDEO_PROC_W}×{VIDEO_PROC_H}` @ `{fps:.1f} fps`）\n"
        f"- **GOP 顯示結構**：`{gop_str}` （`I:{ftypes.count('I')}` / `P:{ftypes.count('P')}` / `B:{ftypes.count('B')}`）{sc_txt}\n"
        f"- **編碼選項**：`{algo}` ｜ 半像素 ME：`{'開啟' if half_pel else '關閉'}` ｜ 色度動態補償：`{'開啟' if chroma_mc else '關閉'}` ｜ 碼率模式：{rc_txt}\n"
        f"- **平均畫質與理論位元率**：PSNR **`{avg_psnr:.2f} dB`** ｜ **`{avg_bpp:.3f} bpp`**（`{est_kbps:.1f} kbps`，相較未壓縮壓縮比 `{raw_kbps / max(est_kbps, 1e-3):.1f} : 1`）\n"
        f"> **註記**：位元率採殘差係數與 MV 之零階熵作**理論下界估計**（未計入實際標準之 MV 差分預測、CBP/EOB 與封包標頭開銷），主要用於比較不同 GOP / B 影格 / 半像素設定之相對效率。"
    )
    return rec_vid, mv_vid, chart, md


# =====================================================================
# Part 3: Single-Pair ME / MC + Search Path & MV Statistics
# =====================================================================
def run_video_frame_me(video_val, frame_idx, ref_offset, algo, block_size_str, search_range, metric, half_pel, blk_r, blk_c):
    k = max(1, int(ref_offset))
    idx = max(k, int(frame_idx))
    frames, fps, err = load_video_frames_safe(video_val, start_frame=idx - k, max_frames=k + 1)
    if err:
        return (None,) * 5 + (f"[ERROR] {err}",)

    ref = to_gray_u8(frames[0])
    cur = to_gray_u8(frames[-1])
    b = int(block_size_str.split("×")[0])
    bh, bw = ref.shape[0] // b, ref.shape[1] // b
    t_rc = (int(np.clip(blk_r, 0, bh - 1)), int(np.clip(blk_c, 0, bw - 1)))

    mv_y, mv_x, pred, ops, track_info = block_matching_me(
        ref, cur, algo, b, int(search_range), metric, half_pel=bool(half_pel), track_block=t_rc
    )

    mv_vis = draw_motion_vectors(cur, mv_y, mv_x, b, f"T={idx-k}->{idx} ({'0.5px' if half_pel else '1px'})", highlight_rc=t_rc)
    raw_diff = make_error_heatmap(cur, ref, gain=4.0)
    dfd_diff = make_error_heatmap(cur, pred, gain=4.0)
    surf_vis = draw_sad_surface_and_path(track_info, algo)

    # MV 統計：零向量比例、越界比例、平均長度
    mag = np.sqrt(mv_x ** 2 + mv_y ** 2)
    zero_pct = float(np.mean(mag < 1e-3)) * 100.0
    avg_mag = float(np.mean(mag))
    # 計算指向畫面外（使用到複製填充邊界）的區塊比例
    oob_cnt = 0
    for br in range(bh):
        for bc in range(bw):
            ny = br * b + mv_y[br, bc]
            nx = bc * b + mv_x[br, bc]
            if ny < 0 or ny + b > ref.shape[0] or nx < 0 or nx + b > ref.shape[1]:
                oob_cnt += 1
    oob_pct = oob_cnt / max(bh * bw, 1) * 100.0

    psnr_no_mc, psnr_mc = calc_psnr(cur, ref), calc_psnr(cur, pred)
    ent_no_mc = calc_entropy(cur.astype(np.int16) - ref.astype(np.int16))
    ent_mc = calc_entropy(cur.astype(np.int16) - pred.astype(np.int16))
    fs_ops = bh * bw * ((2 * int(search_range) + 1) ** 2)
    g_mv = track_info["global_min"]
    f_mv = track_info["final_mv"]
    hit_txt = "命中全域最佳" if (abs(f_mv[0] - g_mv[0]) <= 0.5 and abs(f_mv[1] - g_mv[1]) <= 0.5) else "落入局部最小值 (Local Min)"

    md = (
        f"### 單組影格動態估測分析（參考 `t-{k}={idx-k}` → 目標 `t={idx}`，{algo}，區塊 `{b}×{b}`）\n"
        f"| 項目 | 無補償直接影格差 | 動態補償後 (MC / DFD) |\n"
        f"| :--- | :---: | :---: |\n"
        f"| **預測 PSNR / 殘差熵** | `{fmt_psnr(psnr_no_mc)}` / `{ent_no_mc:.3f} bpp` | **`{fmt_psnr(psnr_mc)}`** / **`{ent_mc:.3f} bpp`** |\n"
        f"| **搜尋運算量 / 加速比** | — | `{ops:,}` 次比對（較整數全域搜尋加速 **`{fs_ops / max(ops, 1):.1f}x`**，已做重複點去重） |\n"
        f"| **MV 場統計** | 零向量比例：`{zero_pct:.1f}%` ｜ 平均向量長度：`{avg_mag:.2f} px` | 越界填充比例：`{oob_pct:.1f}%` ｜ 追蹤區塊 `({t_rc[0]},{t_rc[1]})`：**{hit_txt}** |"
    )
    return mv_vis, pred, raw_diff, dfd_diff, surf_vis, md


# =====================================================================
# Part 4: Temporal Processing (Frame Rate Conversion & Temporal Denoising)
# =====================================================================
def run_temporal_processing(video_val, tp_mode, noise_sigma):
    frames, fps, err = load_video_frames_safe(video_val, start_frame=0, max_frames=24)
    if err:
        return None, None, f"[ERROR] {err}"

    n = len(frames)
    if n < 4:
        return None, None, "[ERROR] 至少需要 4 張影格才能進行時間域處理。"

    if tp_mode == "幀率轉換比較 (Repeat / Blend / MCFI)":
        # 丟棄奇數影格模擬 1/2 幀率，再以三種方式重建奇數影格並與真實奇數影格對比
        rep_frames, blend_frames, mcfi_frames = [], [], []
        p_rep, p_blend, p_mcfi = [], [], []
        mid_vis = None

        for i in range(n):
            if i % 2 == 0 or i == n - 1:
                rep_frames.append(frames[i])
                blend_frames.append(frames[i])
                mcfi_frames.append(frames[i])
            else:
                prev_f, next_f = frames[i - 1], frames[i + 1]
                # 1. Repeat
                f_rep = prev_f.copy()
                # 2. Frame Blending
                f_blend = np.clip(np.round(0.5 * prev_f.astype(np.float32) + 0.5 * next_f.astype(np.float32)), 0, 255).astype(np.uint8)
                # 3. MCFI (動態補償中點內插：由 prev->next 估測 MV，取 0.5*MV 雙向補償平均)
                y_prev, y_next = to_gray_u8(prev_f), to_gray_u8(next_f)
                mvy, mvx, _, _, _ = block_matching_me(y_prev, y_next, "菱形搜尋 (Diamond Search)", 16, 10, "SAD (絕對差和)", half_pel=False)
                # 逐色通道做前向 +0.5*MV 與後向 -0.5*MV 補償平均
                ch_mcfi = []
                for c in range(3):
                    fwd_c = compensate_plane(prev_f[:, :, c], -mvy, -mvx, 16, half_pel=True, mv_scale=0.5)
                    bwd_c = compensate_plane(next_f[:, :, c], mvy, mvx, 16, half_pel=True, mv_scale=0.5)
                    ch_mcfi.append(np.clip(np.round(0.5 * fwd_c.astype(np.float32) + 0.5 * bwd_c.astype(np.float32)), 0, 255).astype(np.uint8))
                f_mcfi = cv2.merge(ch_mcfi)

                rep_frames.append(f_rep)
                blend_frames.append(f_blend)
                mcfi_frames.append(f_mcfi)
                p_rep.append(calc_psnr(frames[i], f_rep))
                p_blend.append(calc_psnr(frames[i], f_blend))
                p_mcfi.append(calc_psnr(frames[i], f_mcfi))

                if mid_vis is None and i >= n // 2 - 1:
                    strip = np.hstack([f_rep, f_blend, f_mcfi])
                    for x0, lbl in ((6, "Repeat (Judder)"), (VIDEO_PROC_W + 6, "Blend (Ghosting)"), (VIDEO_PROC_W * 2 + 6, "MCFI (Motion-Comp)")):
                        cv2.rectangle(strip, (x0, 6), (x0 + 165, 25), (255, 255, 255), -1)
                        cv2.putText(strip, lbl, (x0 + 6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, CHART_PALETTE["primary"], 1, cv2.LINE_AA)
                    mid_vis = strip

        out_vid = save_frames_to_video(mcfi_frames, fps=fps, prefix="pixelcodec_mcfi")
        md = (
            f"### 時間次取樣與幀率轉換比較（丟棄 50% 奇數影格後重建，共 `{len(p_mcfi)}` 張內插影格）\n"
            f"| 重建方式 | 平均 PSNR | 視覺特性 |\n"
            f"| :--- | :---: | :--- |\n"
            f"| **影格重複 (Frame Repeat)** | `{np.mean(p_rep):.2f} dB` | 畫面銳利但動態卡頓抖動 (Judder) |\n"
            f"| **線性混合 (Frame Blending)** | `{np.mean(p_blend):.2f} dB` | 移動物體產生重影與模糊 (Ghosting) |\n"
            f"| **動態補償內插 (MCFI)** | **`{np.mean(p_mcfi):.2f} dB`** | 沿動態向量軌跡內插，顯著減少重影（下方影片為 MCFI 結果） |"
        )
        return out_vid, mid_vis, md

    # Mode 2: Temporal Denoising (Spatial vs Temporal Avg vs MCTF)
    rng = np.random.default_rng(2026)
    sig = max(1.0, float(noise_sigma))
    noisy = [np.clip(fr.astype(np.float32) + rng.normal(0.0, sig, fr.shape), 0, 255).astype(np.uint8) for fr in frames]

    sp_frames, ta_frames, mctf_frames = [], [], []
    p_noisy, p_sp, p_ta, p_mctf = [], [], [], []
    mid_vis = None

    for i in range(n):
        f_sp = cv2.GaussianBlur(noisy[i], (5, 5), 1.1)
        if i == 0 or i == n - 1:
            f_ta = noisy[i]
            f_mctf = noisy[i]
        else:
            f_ta = np.clip(np.round((noisy[i - 1].astype(np.float32) + noisy[i].astype(np.float32) + noisy[i + 1].astype(np.float32)) / 3.0), 0, 255).astype(np.uint8)
            y_cur = to_gray_u8(noisy[i])
            mvy_p, mvx_p, _, _, _ = block_matching_me(to_gray_u8(noisy[i - 1]), y_cur, "菱形搜尋 (Diamond Search)", 16, 8, "SAD (絕對差和)")
            mvy_n, mvx_n, _, _, _ = block_matching_me(to_gray_u8(noisy[i + 1]), y_cur, "菱形搜尋 (Diamond Search)", 16, 8, "SAD (絕對差和)")
            ch_out = []
            for c in range(3):
                cp = compensate_plane(noisy[i - 1][:, :, c], mvy_p, mvx_p, 16, half_pel=False).astype(np.float32)
                cn = compensate_plane(noisy[i + 1][:, :, c], mvy_n, mvx_n, 16, half_pel=False).astype(np.float32)
                cc = noisy[i][:, :, c].astype(np.float32)
                ch_out.append(np.clip(np.round(0.25 * cp + 0.50 * cc + 0.25 * cn), 0, 255).astype(np.uint8))
            f_mctf = cv2.merge(ch_out)

            p_noisy.append(calc_psnr(frames[i], noisy[i]))
            p_sp.append(calc_psnr(frames[i], f_sp))
            p_ta.append(calc_psnr(frames[i], f_ta))
            p_mctf.append(calc_psnr(frames[i], f_mctf))

            if mid_vis is None and i == n // 2:
                strip = np.hstack([noisy[i], f_sp, f_ta, f_mctf])
                for x0, lbl in ((6, f"Noisy s={int(sig)}"), (VIDEO_PROC_W + 6, "Spatial Blur"), (VIDEO_PROC_W * 2 + 6, "Temporal Avg"), (VIDEO_PROC_W * 3 + 6, "MCTF (Motion-Comp)")):
                    cv2.rectangle(strip, (x0, 6), (x0 + 165, 25), (255, 255, 255), -1)
                    cv2.putText(strip, lbl, (x0 + 6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, CHART_PALETTE["primary"], 1, cv2.LINE_AA)
                mid_vis = strip

        sp_frames.append(f_sp)
        ta_frames.append(f_ta)
        mctf_frames.append(f_mctf)

    out_vid = save_frames_to_video(mctf_frames, fps=fps, prefix="pixelcodec_mctf")
    md = (
        f"### 時間域去雜訊比較（加入高斯雜訊 `σ={int(sig)}`，3 影格滑動視窗）\n"
        f"| 去雜訊方式 | 平均 PSNR | 說明 |\n"
        f"| :--- | :---: | :--- |\n"
        f"| **加噪原片 (Noisy)** | `{np.mean(p_noisy):.2f} dB` | 基準雜訊品質 |\n"
        f"| **純空間高斯濾波 (5×5)** | `{np.mean(p_sp):.2f} dB` | 雜訊下降但邊緣與靜態背景變模糊 |\n"
        f"| **直接時間平均 (Temporal Avg)** | `{np.mean(p_ta):.2f} dB` | 靜態背景清晰，但移動物體嚴重拖影 |\n"
        f"| **動態補償時間濾波 (MCTF)** | **`{np.mean(p_mctf):.2f} dB`** | 先對齊移動物體再跨影格平均，兼顧去噪與清晰度（下方影片為 MCTF 結果） |"
    )
    return out_vid, mid_vis, md


# =====================================================================
# Part 5: Tab 06 UI Assembly (Left Controls, Right Canvas)
# =====================================================================
def build_tab06_video():
    """建置 06 視訊壓縮、動態估測與時間域處理頁。"""
    def _update_me_slider(video_val):
        cnt = get_video_frame_count(video_val)
        max_idx = max(2, cnt - 1)
        return gr.update(maximum=max_idx, value=min(5, max_idx))

    def _update_start_slider(video_val):
        cnt = get_video_frame_count(video_val)
        max_start = max(0, cnt - 4)
        return gr.update(maximum=max_start, value=0)

    with gr.Tabs():
        # ==================== 子頁 1: 視訊 GOP 編解碼 (I/P/B + RC) ====================
        with gr.Tab("視訊 GOP 編解碼 (I/P/B、半像素、碼率控制)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=330, elem_classes=["ctrl-panel"]):
                    vid_in = gr.Video(label=f"輸入影片 (上限 {MAX_VIDEO_MB:.0f} MB，自動縮放 {VIDEO_PROC_W}×{VIDEO_PROC_H})", sources=["upload"], height=210)
                    with gr.Row():
                        vid_demo_dd = gr.Dropdown(choices=DEMO_VIDEO_CHOICES, value=DEMO_VIDEO_CHOICES[0], label="內建測試影片", scale=3)
                        vid_demo_btn = gr.Button("載入", size="sm", scale=1)

                    vid_pattern = gr.Radio(choices=GOP_PATTERN_CHOICES, value="IBBPBBP... (2 個 B 影格)", label="GOP 結構 (含 B 影格雙向預測)")
                    with gr.Row():
                        vid_gop = gr.Slider(1, 18, value=9, step=1, label="GOP 間隔 (I 影格週期)")
                        vid_q = gr.Slider(5, 95, value=35, step=5, label="初始量化品質 Q")
                    with gr.Row():
                        vid_start = gr.Slider(0, 30, value=0, step=1, label="起始影格")
                        vid_max_frames = gr.Slider(8, MAX_VIDEO_FRAMES, value=24, step=2, label="處理影格數")

                    vid_algo = gr.Dropdown(choices=ME_ALGO_CHOICES, value="菱形搜尋 (Diamond Search)", label="動態估測演算法")
                    vid_sr = gr.Slider(4, 14, value=8, step=2, label="搜尋半徑 p")
                    with gr.Row():
                        vid_half_pel = gr.Checkbox(value=True, label="半像素 (1/2-pel) ME")
                        vid_chroma_mc = gr.Checkbox(value=True, label="色度動態補償")
                    vid_scene_cut = gr.Checkbox(value=True, label="場景切換自動插入 I 影格")

                    with gr.Row():
                        vid_rc_en = gr.Checkbox(value=False, label="啟用碼率控制 (CBR)")
                        vid_target_kbps = gr.Slider(150, 2500, value=600, step=50, label="目標碼率 (kbps)")

                    vid_run_btn = gr.Button("執行視訊 GOP 編解碼", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    vid_md = gr.Markdown("選擇 GOP 結構（含 `IBBPBBP` B 影格）、半像素動態補償或啟用 CBR 碼率控制後點擊執行。")
                    with gr.Row():
                        vid_rec_out = gr.Video(label="壓縮重建影片 (I/P/B 解碼結果)", interactive=False)
                        vid_mv_out = gr.Video(label="動態向量場影片 (藍=P前向, 青/紫=B雙向)", interactive=False)
                    vid_chart_out = gr.Image(label="逐格 PSNR、I/P/B 理論位元率與碼率控制 Buffer 曲線", interactive=False, format="png")

        # ==================== 子頁 2: 單組影格 ME / MC 與搜尋路徑視覺化 ====================
        with gr.Tab("動態估測比較與搜尋路徑視覺化 (ME / SAD 曲面)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=330, elem_classes=["ctrl-panel"]):
                    me_vid_in = gr.Video(label="輸入影片 (上限 10 MB)", sources=["upload"], height=200)
                    with gr.Row():
                        me_demo_dd = gr.Dropdown(choices=DEMO_VIDEO_CHOICES, value=DEMO_VIDEO_CHOICES[0], label="內建測試影片", scale=3)
                        me_demo_btn = gr.Button("載入", size="sm", scale=1)

                    with gr.Row():
                        me_frame_idx = gr.Slider(1, 29, value=6, step=1, label="目標影格 t (依影片長度動態調整)")
                        me_ref_offset = gr.Slider(1, 5, value=1, step=1, label="參考距離 k (比對 t-k)")
                    me_algo = gr.Radio(choices=ME_ALGO_CHOICES, value="三步搜尋 (TSS)", label="區塊比對搜尋演算法")
                    with gr.Row():
                        me_block_size = gr.Radio(choices=["8×8", "16×16"], value="16×16", label="區塊大小")
                        me_metric = gr.Radio(choices=["SAD (絕對差和)", "MSE (均方誤差)"], value="SAD (絕對差和)", label="比對準則")
                    with gr.Row():
                        me_sr = gr.Slider(4, 16, value=10, step=2, label="搜尋半徑 p")
                        me_half_pel = gr.Checkbox(value=False, label="半像素精細化 (1/2-pel)")
                    with gr.Row():
                        me_blk_r = gr.Slider(0, 11, value=4, step=1, label="追蹤區塊列 (Row)")
                        me_blk_c = gr.Slider(0, 15, value=5, step=1, label="追蹤區塊行 (Col)")

                    me_run_btn = gr.Button("執行 ME / MC 與搜尋路徑分析", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    me_md = gr.Markdown("紅框標示追蹤區塊；右下圖顯示該區塊完整 2D SAD 曲面，可觀察快速搜尋是否落入局部最小值陷阱。")
                    with gr.Row():
                        me_mv_out = gr.Image(label="動態向量場 (紅框為追蹤區塊)", interactive=False, format="png")
                        me_pred_out = gr.Image(label="動態補償預測影格", interactive=False, format="png")
                        me_surf_out = gr.Image(label="追蹤區塊 2D SAD 曲面與搜尋路徑", interactive=False, format="png")
                    with gr.Row():
                        me_raw_diff_out = gr.Image(label="無補償直接影格差 (4×)", interactive=False, format="png")
                        me_dfd_out = gr.Image(label="補償後殘差 DFD (4×)", interactive=False, format="png")

        # ==================== 子頁 3: 時間濾波與幀率轉換 (VcDemo 風格) ====================
        with gr.Tab("時間濾波與幀率轉換 (MCFI / MCTF)"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=330, elem_classes=["ctrl-panel"]):
                    tp_vid_in = gr.Video(label="輸入影片 (上限 10 MB)", sources=["upload"], height=200)
                    with gr.Row():
                        tp_demo_dd = gr.Dropdown(choices=DEMO_VIDEO_CHOICES, value=DEMO_VIDEO_CHOICES[0], label="內建測試影片", scale=3)
                        tp_demo_btn = gr.Button("載入", size="sm", scale=1)

                    tp_mode = gr.Radio(
                        choices=[
                            "幀率轉換比較 (Repeat / Blend / MCFI)",
                            "時間域去雜訊比較 (Spatial / Temporal Avg / MCTF)",
                        ],
                        value="幀率轉換比較 (Repeat / Blend / MCFI)",
                        label="時間域實驗模式",
                    )
                    tp_noise = gr.Slider(5, 35, value=18, step=1, label="合成雜訊標準差 σ（僅去雜訊模式生效）")
                    tp_run_btn = gr.Button("執行時間域處理實驗", variant="primary")

                with gr.Column(scale=7, elem_classes=["canvas-panel"]):
                    tp_md = gr.Markdown("比較傳統無動態補償與加入動態補償（MCFI／MCTF）在幀率內插與去雜訊上的畫質差異。")
                    tp_compare_out = gr.Image(label="中間影格並排對照（視覺比較重影、模糊與去噪）", interactive=False, format="png")
                    tp_vid_out = gr.Video(label="動態補償處理後輸出影片 (MCFI / MCTF)", interactive=False)

    # ==================== 事件綁定 ====================
    vid_demo_btn.click(fn=generate_demo_video, inputs=[vid_demo_dd], outputs=[vid_in])
    vid_in.change(fn=_update_start_slider, inputs=[vid_in], outputs=[vid_start])
    vid_run_btn.click(
        fn=run_video_gop_codec,
        inputs=[
            vid_in, vid_start, vid_max_frames, vid_pattern, vid_gop, vid_q,
            vid_algo, vid_sr, vid_half_pel, vid_chroma_mc, vid_scene_cut, vid_rc_en, vid_target_kbps,
        ],
        outputs=[vid_rec_out, vid_mv_out, vid_chart_out, vid_md],
    )

    me_demo_btn.click(fn=generate_demo_video, inputs=[me_demo_dd], outputs=[me_vid_in])
    me_vid_in.change(fn=_update_me_slider, inputs=[me_vid_in], outputs=[me_frame_idx])
    me_run_btn.click(
        fn=run_video_frame_me,
        inputs=[me_vid_in, me_frame_idx, me_ref_offset, me_algo, me_block_size, me_sr, me_metric, me_half_pel, me_blk_r, me_blk_c],
        outputs=[me_mv_out, me_pred_out, me_raw_diff_out, me_dfd_out, me_surf_out, me_md],
    )

    tp_demo_btn.click(fn=generate_demo_video, inputs=[tp_demo_dd], outputs=[tp_vid_in])
    tp_run_btn.click(
        fn=run_temporal_processing,
        inputs=[tp_vid_in, tp_mode, tp_noise],
        outputs=[tp_vid_out, tp_compare_out, tp_md],
    )
