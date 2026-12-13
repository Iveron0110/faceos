"""活体模型可用性验证：多张真人/纸质/屏幕样本 × FP32/INT8 × 归一化方案。"""
import numpy as np
from PIL import Image
import onnxruntime as ort

FP32 = r"D:\AndroidProject\app\src\main\assets\models\minifasnet_v2.onnx"
INT8 = r"D:\AndroidProject\app\src\main\assets\models\int8\minifasnet_v2_int8.onnx"

def crop(path, box):
    im = Image.open(path).convert("RGB").crop(box)
    return np.asarray(im.resize((80, 80), Image.BILINEAR), np.float32) / 255.0

S = r"D:\AndroidProject\cap4"
samples = {
    "REAL 座位自拍":     ("real",   crop(f"{S}\\live_real.png", (680, 500, 1170, 1000))),
    "REAL 基准图":       ("real",   crop(r"D:\AndroidProject\app\src\main\assets\bench\bench_face.png", (0, 0, 640, 480))),
    "CARD 学生证证件照": ("print",  crop(f"{S}\\live_screen.png", (470, 790, 600, 970))),
    "SCREEN 回放A":      ("screen", crop(f"{S}\\live_screenplay.png", (480, 1120, 700, 1380))),
    "SCREEN 回放B":      ("screen", crop(f"{S}\\live_real.png", (100, 1055, 215, 1200))),
}

def sm(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

for tag, model in (("FP32", FP32), ("INT8", INT8)):
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    print(f"\n=== {tag} ===")
    print(f"{'样本':18s} {'真实类':6s} {'p0':>7s} {'p1':>7s} {'p2':>7s}")
    for label, (truth, a) in samples.items():
        x = (a.transpose(2, 0, 1)[None] * 255.0).astype(np.float32)   # 0-255 RGB
        out = sess.run(None, {name: x})[0][0].astype(np.float64)
        p = sm(out)
        print(f"{label:18s} {truth:6s} {p[0]:7.4f} {p[1]:7.4f} {p[2]:7.4f}")