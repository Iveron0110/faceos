"""扫描预处理约定（尺度×通道序×归一化），找出能同时区分 真人/纸质/屏幕 的组合。"""
import numpy as np
from PIL import Image
import onnxruntime as ort

FP32 = r"D:\AndroidProject\app\src\main\assets\models\minifasnet_v2.onnx"
S = r"D:\AndroidProject\cap4"

def crop(path, box):
    im = Image.open(path).convert("RGB").crop(box)
    return np.asarray(im.resize((80, 80), Image.BILINEAR), np.float32) / 255.0

samples = {
    "real_seat":   ("REAL",   crop(f"{S}\\live_real.png", (680, 500, 1170, 1000))),
    "real_bench":  ("REAL",   crop(r"D:\AndroidProject\app\src\main\assets\bench\bench_face.png", (0, 0, 640, 480))),
    "card_id":     ("PRINT",  crop(f"{S}\\live_screen.png", (470, 790, 600, 970))),
    "screen_a":    ("SCREEN", crop(f"{S}\\live_screenplay.png", (480, 1120, 700, 1380))),
    "screen_b":    ("SCREEN", crop(f"{S}\\live_real.png", (100, 1055, 215, 1200))),
}

def variants(a):
    chw = a.transpose(2, 0, 1)
    rgb, bgr = chw, chw[::-1]
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]
    return {
        "rgb 0-1": rgb, "rgb 0-255": rgb * 255, "bgr 0-1": bgr, "bgr 0-255": bgr * 255,
        "rgb 0-255 mean.5": (rgb - 0.5) * 255, "rgb imagenet": (rgb - mean) / std,
    }

sess = ort.InferenceSession(FP32, providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name
print(f"{'约定':20s} " + " ".join(f"{k:>10s}" for k in samples))
print(f"{'':20s} " + " ".join(f"{v[0]:>10s}" for v in samples.values()))
for vname in variants(next(iter(samples.values()))[1]).keys():
    row = []
    for _, a in samples.values():
        x = variants(a)[vname][None].astype(np.float32)
        out = sess.run(None, {name: x})[0][0].astype(np.float64)
        e = np.exp(out - out.max()); p = e / e.sum()
        row.append(f"{p[1]:10.3f}")   # 统一看"1 类"的分数
    print(f"{vname:20s} " + " ".join(row))
print("\n（表内数字 = 第 1 类概率，越大越偏真人）")