DEFAULT_MODEL_PATH = "model_f16.tflite"

SEGMENTATION_CLASSES = [
    {"name": "Здания", "hex": "#3C1098", "rgb": [60, 16, 152]},
    {"name": "Земля", "hex": "#8429F6", "rgb": [132, 41, 246]},
    {"name": "Дороги", "hex": "#6EC1E4", "rgb": [110, 193, 228]},
    {"name": "Растительность", "hex": "#FEDD3A", "rgb": [254, 221, 58]},
    {"name": "Вода", "hex": "#E2A929", "rgb": [226, 169, 41]},
    {"name": "Неразмеченное", "hex": "#9B9B9B", "rgb": [155, 155, 155]},
]

DEFAULT_PATCH_SIZE = 256
DEFAULT_SUBDIVISIONS = 2
DEFAULT_NUM_CLASSES = len(SEGMENTATION_CLASSES)
USE_SIMPLE_ALGORITHM = True
