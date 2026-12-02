import os, numpy as np
from PIL import Image
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

SRC = r"D:\AndroidProject\app\src\main\assets\models"
fp = os.path.join(SRC, "edgeface_xxs.onnx")
img = Image.open(r"D:\AndroidProject\app\src\main\assets\bench\bench_aligned.png").convert("RGB")
x = np.asarray(img, dtype=np.float32)
x = np.transpose(x, (2,0,1))[None,...]
x = (x - 127.5)/127.5

def emb(path):
    so = ort.SessionOptions(); so.log_severity_level = 3
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: x})[0].ravel()

e0 = emb(fp)
print("fp32 norm", np.linalg.norm(e0))

for tag, kw in [
    ("QUInt8-perchan", dict(weight_type=QuantType.QUInt8, per_channel=True)),
    ("QInt8-perchan",  dict(weight_type=QuantType.QInt8,  per_channel=True)),
    ("QInt8-perchan-excl-head", dict(weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=["head.norm","head.fc","/head/fc/Gemm","Gemm_"]))
]:
    out = os.path.join(SRC, "int8", "tmp_%s.onnx" % tag)
    try:
        quantize_dynamic(fp, out, **kw)
        e = emb(out)
        cos = float(np.dot(e0,e)/ (np.linalg.norm(e0)*np.linalg.norm(e)+1e-12))
        print("%-28s size=%6.0fKB cos=%.6f" % (tag, os.path.getsize(out)/1024, cos))
    except Exception as ex:
        print(tag, "FAILED", type(ex).__name__, ex)
