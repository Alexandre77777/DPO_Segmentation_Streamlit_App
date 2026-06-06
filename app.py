import hashlib
import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from config import (
    DEFAULT_NUM_CLASSES,
    DEFAULT_PATCH_SIZE,
    DEFAULT_SUBDIVISIONS,
    SEGMENTATION_CLASSES,
    USE_SIMPLE_ALGORITHM,
)
from utils.image_processing import create_response_image, label_to_rgb, load_image_from_bytes
from utils.model_loader import load_model
from utils.prediction import predict_img_simple_tiling, predict_img_with_smooth_windowing


st.set_page_config(
    page_title="Semantic Satellite Segmentation",
    layout="wide",
)


@st.cache_resource(show_spinner="Загрузка модели...")
def get_predictor():
    return load_model()


def calculate_statistics(mask: np.ndarray) -> list[dict]:
    total = mask.size
    values, counts = np.unique(mask, return_counts=True)
    rows = []

    for value, count in zip(values, counts):
        class_id = int(value)
        class_info = SEGMENTATION_CLASSES[class_id]
        rows.append(
            {
                "Класс": class_info["name"],
                "Пиксели": int(count),
                "Доля": f"{count / total * 100:.2f}%",
            }
        )

    return rows


def run_segmentation(image_bytes: bytes, subdivisions: int) -> tuple[Image.Image, list[dict]]:
    image = load_image_from_bytes(image_bytes)
    _, predictor = get_predictor()

    if USE_SIMPLE_ALGORITHM:
        overlap = 0 if subdivisions == 1 else DEFAULT_PATCH_SIZE // subdivisions
        prediction = predict_img_simple_tiling(
            image,
            window_size=DEFAULT_PATCH_SIZE,
            overlap=overlap,
            nb_classes=DEFAULT_NUM_CLASSES,
            pred_func=predictor,
        )
    else:
        prediction = predict_img_with_smooth_windowing(
            image,
            window_size=DEFAULT_PATCH_SIZE,
            subdivisions=subdivisions,
            nb_classes=DEFAULT_NUM_CLASSES,
            pred_func=predictor,
        )

    mask = np.argmax(prediction, axis=2)
    result_rgb = label_to_rgb(mask)
    return Image.fromarray(result_rgb), calculate_statistics(mask)


def render_legend() -> None:
    st.sidebar.header("Легенда классов")
    for item in SEGMENTATION_CLASSES:
        st.sidebar.markdown(
            f"""
            <div class="legend-row">
                <span class="legend-color" style="background:{item['hex']};"></span>
                <span>{item['name']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; }
        .stButton > button { width: 100%; }
        .legend-row {
            align-items: center;
            display: flex;
            font-size: 0.94rem;
            gap: 0.55rem;
            margin: 0.45rem 0;
        }
        .legend-color {
            border: 1px solid rgba(49, 51, 63, 0.18);
            border-radius: 3px;
            display: inline-block;
            flex: 0 0 1rem;
            height: 1rem;
            width: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

render_legend()

with st.sidebar:
    st.header("Параметры")
    st.caption(f"Размер патча модели: {DEFAULT_PATCH_SIZE} x {DEFAULT_PATCH_SIZE} px")
    subdivisions = st.slider("Подразделений", 1, 4, DEFAULT_SUBDIVISIONS)

st.title("Semantic Satellite Segmentation")
st.caption("Семантическая сегментация спутниковых снимков в Streamlit")

uploaded_file = st.file_uploader(
    "Выберите снимок",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is None:
    st.info("Загрузите изображение, чтобы начать сегментацию.")
    st.stop()

file_bytes = uploaded_file.getvalue()
file_hash = hashlib.sha256(file_bytes).hexdigest()
source_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")

if "result_key" not in st.session_state:
    st.session_state.result_key = None
if "result_image" not in st.session_state:
    st.session_state.result_image = None
if "result_statistics" not in st.session_state:
    st.session_state.result_statistics = []

result_key = f"{uploaded_file.name}:{len(file_bytes)}:{file_hash}:{subdivisions}"

if st.session_state.result_key != result_key:
    st.session_state.result_image = None
    st.session_state.result_statistics = []

source_column, result_column = st.columns(2)

with source_column:
    st.subheader("Исходное изображение")
    st.image(source_image, use_container_width=True)
    st.caption(f"Размер: {source_image.width} x {source_image.height} px")

with result_column:
    st.subheader("Результат сегментации")
    if st.session_state.result_image is not None:
        st.image(st.session_state.result_image, use_container_width=True)

if st.button("Сегментировать", type="primary", use_container_width=True):
    with st.spinner("Выполняется сегментация..."):
        try:
            result_image, statistics = run_segmentation(file_bytes, subdivisions)
            st.session_state.result_key = result_key
            st.session_state.result_image = result_image
            st.session_state.result_statistics = statistics
            st.rerun()
        except Exception as exc:
            st.error(f"Ошибка сегментации: {exc}")

if st.session_state.result_image is None:
    st.stop()

st.divider()
st.subheader("Доля классов")
st.dataframe(st.session_state.result_statistics, use_container_width=True, hide_index=True)

result_bytes = create_response_image(np.array(st.session_state.result_image)).getvalue()
st.download_button(
    "Скачать PNG",
    data=result_bytes,
    file_name=f"{Path(uploaded_file.name).stem}_segmentation.png",
    mime="image/png",
    use_container_width=True,
)
