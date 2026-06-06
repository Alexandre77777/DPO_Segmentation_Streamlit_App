import os
import warnings

import numpy as np

from config import DEFAULT_MODEL_PATH


_interpreter = None
_input_details = None
_output_details = None
_model = None
_predictor_function = None


def load_tflite_model(path: str):
    import tensorflow as tf

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")
        interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter


def create_predictor(interpreter):
    global _input_details, _output_details

    _input_details = interpreter.get_input_details()[0]
    _output_details = interpreter.get_output_details()[0]
    input_shape = _input_details["shape"]
    input_height, input_width = int(input_shape[1]), int(input_shape[2])

    def predict_fn(patches):
        x = np.asarray(patches, dtype=np.float32)
        if x.ndim == 3:
            x = x[None, ...]

        if x.shape[1] != input_height or x.shape[2] != input_width:
            raise ValueError(f"Модель ожидает патчи {input_width} x {input_height} px")

        x = x / 255.0
        batch = x.shape[0]

        interpreter.resize_tensor_input(
            _input_details["index"],
            [batch, input_height, input_width, x.shape[3]],
            strict=False,
        )
        interpreter.allocate_tensors()
        interpreter.set_tensor(_input_details["index"], x.astype(_input_details["dtype"]))
        interpreter.invoke()

        return interpreter.get_tensor(_output_details["index"]).astype(np.float32)

    return predict_fn


def load_model(model_path: str = DEFAULT_MODEL_PATH):
    global _model, _predictor_function

    if _model is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Файл модели не найден: {model_path}")

        _model = load_tflite_model(model_path)
        _predictor_function = create_predictor(_model)

    return _model, _predictor_function
