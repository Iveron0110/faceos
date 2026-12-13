"""在设备真实裁剪 + 官方样例上扫描输入归一化方案，寻找能稳定分开真人/翻拍的约定。"""
import numpy as np
from PIL import Image
import onnxruntime as ort

R = r"D:\AndroidProject\tools\liveness_ref"
S = r"D:\AndroidProject\cap4"
sess = ort.InferenceSession(rf"{R}\minifasnet_v2_official.onnx", providers=["CPUExecutionProvider"])

def crop(path, box=None, rotate=0):
    im = Image.open(path).convert("RGB")
    if rotate:
        im = im.rotate(rotate, expand=True)
    if box:
        im = im.crop(box)
    return np.asarray(im.resize((80, 80), Image.BILINEAR), np.float32) / 255.0

samples = {
    "T1 真人(官方)":  ("REAL",  crop(f"{R}\\image_T1.jpg", (120, 170, 380, 420), -90)),
    "设备 真人":      ("REAL",  crop(r"D:\AndroidProject\bench\dev_live_real.png")),
    "F1 翻拍(官方)":  ("FAKE",  crop(f"{R}\\image_F1.jpg", (90, 90, 430, 400))),
    "F2 翻拍(官方)":  ("FAKE",  crop(f"{R}\\image_F2.jpg", (0, 0, 640, 480))),
    "屏幕回放":       ("SCREEN", crop(f"{S}\\live_screenplay.png", (480, 1120, 700, 1380))),
    "证件照":         ("PRINT",  crop(f"{S}\\live_screen.png", (470, 790, 600, 970))),
}

def sm(x):
    x = x - x.max(); e = np.exp(x); return e / e.sum()

def stats(a):
    m, s = a.mean(), a.std()
    return m, s

T1m, T1s = stats(samples["T1 真人(官方)"][1])

def feats(a):
    chw = a.transpose(2, 0, 1)
    m, s = a.mean(), a.std()
    yield "raw 0-255 BGR", (chw[::-1] * 255)
    for k, base in ((30, 128), (60, 128), (90, 128)):
        yield f"标准化×{k}+{base} BGR", ((chw - m) / (s + 1e-6) * k + base)[::-1]
    # 把每张图的均值和方差对齐到 T1（直方图匹配的线性近似）
    a2 = (a - m) / (s + 1e-6) * T1s + T1m
    yield "均值方差对齐T1 BGR", (a2.transpose(2, 0, 1)[::-1] * 255)

names = None
for name, v in feats(samples["T1 真人(官方)"][1]):
    names = name
rows = {}
for label, (truth, a) in samples.items():
    for fname, arr in feats(a):
        x = arr[None].astype(np.float32)
        p = sm(sess.run(None, {"input": x})[0][0].astype(np.float64))
        rows.setdefault(fname, []).append(f"{p[1]:.3f}")

print(f"{'方案':22s} " + " ".join(f"{k:>12s}" for k in samples))
for fname, vals in rows.items():
    print(f"{fname:22s} " + " ".join(f"{v:>12s}" for v in vals))
print("\n数字 = 第1类(真人)概率；REAL 应高、FAKE/SCREEN 应低")