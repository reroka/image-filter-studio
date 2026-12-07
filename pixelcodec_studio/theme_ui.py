import gradio as gr

# 供 OpenCV 繪圖使用的淺色講義風色票 (RGB 格式)
CHART_PALETTE = {
    "bg": (255, 255, 255),
    "plot_bg": (248, 250, 252),
    "grid": (226, 232, 240),
    "border": (148, 163, 184),
    "text": (15, 23, 42),
    "muted": (100, 116, 139),
    "primary": (29, 78, 216),     # Cobalt Blue
    "accent": (15, 118, 110),     # Teal
    "warn": (217, 119, 6),        # Amber
    "danger": (220, 38, 38),      # Red
    "green": (22, 163, 74),
    "purple": (124, 58, 237),
}

# 強制鎖定淺色高對比色票（light 與 dark token 同步，避免系統深色模式造成字體不清楚）
LECTURE_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_sm,
    spacing_size=gr.themes.sizes.spacing_sm,
    font=[gr.themes.GoogleFont("Inter"), "Noto Sans TC", "Microsoft JhengHei", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
).set(
    body_background_fill="#F4F6F9",
    body_background_fill_dark="#F4F6F9",
    body_text_color="#0F172A",
    body_text_color_dark="#0F172A",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#475569",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#F8FAFC",
    background_fill_secondary_dark="#F8FAFC",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    block_border_color="#CBD5E1",
    block_border_color_dark="#CBD5E1",
    block_border_width="1px",
    block_label_background_fill="#F1F5F9",
    block_label_background_fill_dark="#F1F5F9",
    block_label_text_color="#1E293B",
    block_label_text_color_dark="#1E293B",
    block_title_text_color="#0F172A",
    block_title_text_color_dark="#0F172A",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#FFFFFF",
    input_border_color="#CBD5E1",
    input_border_color_dark="#CBD5E1",
    button_primary_background_fill="#1D4ED8",
    button_primary_background_fill_dark="#1D4ED8",
    button_primary_background_fill_hover="#1E40AF",
    button_primary_background_fill_hover_dark="#1E40AF",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_background_fill_dark="#FFFFFF",
    button_secondary_background_fill_hover="#F1F5F9",
    button_secondary_background_fill_hover_dark="#F1F5F9",
    button_secondary_border_color="#94A3B8",
    button_secondary_border_color_dark="#94A3B8",
    button_secondary_text_color="#0F172A",
    button_secondary_text_color_dark="#0F172A",
    border_color_primary="#CBD5E1",
    border_color_primary_dark="#CBD5E1",
    table_even_background_fill="#F8FAFC",
    table_even_background_fill_dark="#F8FAFC",
    table_odd_background_fill="#FFFFFF",
    table_odd_background_fill_dark="#FFFFFF",
)

LECTURE_CSS = """
:root, .dark {
    color-scheme: light !important;
    --body-background-fill: #F4F6F9 !important;
    --body-text-color: #0F172A !important;
    --block-background-fill: #FFFFFF !important;
}

.gradio-container {
    max-width: 1480px !important;
    background: #F4F6F9 !important;
    color: #0F172A !important;
}

/* 講義風格頁首 */
.lecture-header {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #1D4ED8;
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
}
.lecture-title-group h1 {
    margin: 0 !important;
    font-size: 1.32rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
    letter-spacing: -0.015em;
}
.lecture-subtitle {
    margin: 3px 0 0 0;
    font-size: 0.84rem;
    color: #475569;
}
.lecture-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    color: #1D4ED8;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    padding: 4px 10px;
    border-radius: 4px;
}

/* 側邊欄導覽樣式 */
.sidebar-nav-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #475569;
    margin: 8px 0 4px 2px;
}
.nav-radio .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 5px !important;
}
.nav-radio label {
    width: 100% !important;
    padding: 8px 11px !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 5px !important;
    background: #FFFFFF !important;
    color: #1E293B !important;
    font-weight: 500 !important;
    transition: all 0.15s ease;
}
.nav-radio label:hover {
    background: #F1F5F9 !important;
    border-color: #94A3B8 !important;
}
.nav-radio label.selected {
    background: #EFF6FF !important;
    border-color: #1D4ED8 !important;
    color: #1D4ED8 !important;
    font-weight: 700 !important;
}

/* 左控右畫布卡片區分 */
.ctrl-panel {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    padding: 12px !important;
}
.canvas-panel {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    padding: 12px !important;
}

/* 強制提高文字、標籤、Markdown 表格可讀性 */
.prose, .prose p, .prose li, .prose strong, .prose h1, .prose h2, .prose h3, .prose h4 {
    color: #0F172A !important;
}
.prose code {
    background: #F1F5F9 !important;
    color: #1E3A8A !important;
    border: 1px solid #E2E8F0;
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 0.86em;
}
.prose table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    margin: 6px 0;
}
.prose th {
    background: #F1F5F9 !important;
    color: #0F172A !important;
    font-weight: 700 !important;
    border: 1px solid #CBD5E1 !important;
    padding: 6px 8px !important;
}
.prose td {
    color: #1E293B !important;
    border: 1px solid #E2E8F0 !important;
    padding: 5px 8px !important;
}
label span, .label-wrap span {
    color: #1E293B !important;
    font-weight: 500 !important;
}
.tab-nav button {
    color: #475569 !important;
    font-weight: 600 !important;
}
.tab-nav button.selected {
    color: #1D4ED8 !important;
    border-bottom: 2px solid #1D4ED8 !important;
}
"""

HEADER_HTML = """
<div class="lecture-header">
  <div class="lecture-title-group">
    <h1>PixelCodec Studio</h1>
    <p class="lecture-subtitle">數位影像處理、訊號壓縮、視訊編碼與浮水印互動實驗室</p>
  </div>
  <span class="lecture-badge">DIP / VCDEMO / VIDEO / WATERMARK</span>
</div>
"""
