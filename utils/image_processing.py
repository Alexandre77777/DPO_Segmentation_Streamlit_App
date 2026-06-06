import io

import numpy as np
from PIL import Image

from config import SEGMENTATION_CLASSES


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.array(image)


def label_to_rgb(predicted_image: np.ndarray) -> np.ndarray:
    colors = np.array([item["rgb"] for item in SEGMENTATION_CLASSES], dtype=np.uint8)
    return colors[predicted_image]


def create_response_image(prediction_rgb: np.ndarray) -> io.BytesIO:
    result_img = Image.fromarray(prediction_rgb.astype(np.uint8))
    img_byte_arr = io.BytesIO()
    result_img.save(img_byte_arr, format="PNG")
    img_byte_arr.seek(0)
    return img_byte_arr
