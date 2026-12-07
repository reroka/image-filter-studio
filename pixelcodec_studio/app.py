import os
import cv2
import gradio as gr

# 關閉 OpenCV 內部多執行緒池，減少 Linux 容器記憶體碎片化
cv2.setNumThreads(1)

from theme_ui import LECTURE_THEME, LECTURE_CSS, HEADER_HTML
from core_utils import SAMPLE_IMAGE_CHOICES, normalize_rgb, generate_sample_image
from mod_tab01_spatial import build_tab01
from mod_tab02_freq import build_tab02
from mod_tab03_quant import build_tab03
from mod_tab04_transform import build_tab04
from mod_tab05_wavelet import build_tab05
from mod_tab06_video import build_tab06_video
from mod_tab07_entropy_wm import build_tab07_entropy_rd, build_tab08_watermark

NAV_ITEMS = [
    "01 影像處理與點運算",
    "02 頻譜、頻域濾波與次取樣",
    "03 量化、LBG 與 DPCM",
    "04 轉換編碼、KLT 與 JPEG",
    "05 小波與次頻帶編碼",
    "06 視訊壓縮與動態估測",
    "07 熵編碼與 R-D 曲線",
    "08 數位浮水印與強健度",
]

_INIT_SAMPLE = generate_sample_image("綜合測試圖")

with gr.Blocks(title="VCDemo Studio") as demo:
    # 跨分頁共用的全域影像狀態
    shared_img_state = gr.State(_INIT_SAMPLE)

    # ==================== 左側講義風導覽側邊欄 ====================
    with gr.Sidebar(open=True, width=265):
        gr.HTML('<div class="sidebar-nav-title">實驗模組導覽</div>')
        nav_radio = gr.Radio(
            choices=NAV_ITEMS,
            value=NAV_ITEMS[0],
            show_label=False,
            elem_classes=["nav-radio"],
        )

        gr.HTML('<div class="sidebar-nav-title" style="margin-top:14px;">全域共用測試影像</div>')
        sidebar_preview = gr.Image(
            value=_INIT_SAMPLE,
            label="目前共用圖（可直接上傳覆蓋）",
            type="numpy",
            height=155,
        )
        sidebar_sample_dd = gr.Dropdown(
            choices=SAMPLE_IMAGE_CHOICES,
            value=SAMPLE_IMAGE_CHOICES[0],
            show_label=False,
        )
        sidebar_load_btn = gr.Button("切換共用標準測試圖", size="sm", variant="secondary")
        gr.Markdown("在任一實驗分頁點擊 **「讀取共用圖」** 即可直接使用此影像，無需重複上傳。")

    # ==================== 主工作區 ====================
    gr.HTML(HEADER_HTML)

    with gr.Group(visible=True) as page_01:
        build_tab01(shared_img_state)

    with gr.Group(visible=False) as page_02:
        build_tab02(shared_img_state)

    with gr.Group(visible=False) as page_03:
        build_tab03(shared_img_state)

    with gr.Group(visible=False) as page_04:
        build_tab04(shared_img_state)

    with gr.Group(visible=False) as page_05:
        build_tab05(shared_img_state)

    with gr.Group(visible=False) as page_06:
        build_tab06_video()

    with gr.Group(visible=False) as page_07:
        build_tab07_entropy_rd(shared_img_state)

    with gr.Group(visible=False) as page_08:
        build_tab08_watermark(shared_img_state)

    all_pages = [page_01, page_02, page_03, page_04, page_05, page_06, page_07, page_08]

    def switch_module(selected):
        return [gr.update(visible=(selected == name)) for name in NAV_ITEMS]

    nav_radio.change(fn=switch_module, inputs=[nav_radio], outputs=all_pages)

    # 側邊欄與全域狀態雙向同步
    sidebar_load_btn.click(
        fn=lambda name: (generate_sample_image(name), generate_sample_image(name)),
        inputs=[sidebar_sample_dd],
        outputs=[sidebar_preview, shared_img_state],
    )
    sidebar_preview.upload(
        fn=lambda img: normalize_rgb(img) if img is not None else gr.update(),
        inputs=[sidebar_preview],
        outputs=[shared_img_state],
    )
    shared_img_state.change(
        fn=lambda img: img,
        inputs=[shared_img_state],
        outputs=[sidebar_preview],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(default_concurrency_limit=1, max_size=4)
    demo.launch(
        theme=LECTURE_THEME,
        css=LECTURE_CSS,
        max_file_size="6mb",
        server_name="0.0.0.0",
        server_port=port,
    )
