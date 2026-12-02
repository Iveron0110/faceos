import os
from onnxruntime.quantization import quantize_dynamic, QuantType
SRC = r"D:\AndroidProject\app\src\main\assets\models"
quantize_dynamic(os.path.join(SRC,"edgeface_xxs.onnx"),
                 os.path.join(SRC,"int8","edgeface_xxs_int8.onnx"),
                 weight_type=QuantType.QInt8, per_channel=True)
print("edgeface int8 重导完成")
