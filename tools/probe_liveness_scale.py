"""确定正确输入尺度：扫描 scale × 通道序，看在 真实/翻拍 样例上能否分开。"""
import numpy as np
from PIL import Image
import onnxruntime as ort

R = r"D:\AndroidProject\tools\liveness_ref"
S = r"D:\AndroidProject\cap4"
sess = ort.InferenceSession(rf"{R}\minifasnet_v2_official.onnx", providers=["CPUExecutionProvider"])

def crop(path, box, rotate=0):
    im = Image.open(path).convert("RGB")
    if rotate:
        im = im.rotate(rotate, expand=True)
    return np.asarray(im.crop(box).resize((80, 80), Image.BILINEAR), np.float32) / 255.0

samples = {
    "T1 真人":        ("REAL",   crop(f"{R}\\image_T1.jpg", (120, 170, 380, 420), -90)),
    "T1 真人(另一框)": ("REAL",   crop(f"{R}\\image_T1.jpg", (100, 150, 400, 450), -90)),
    "F1 翻拍":        ("FAKE",   crop(f"{R}\\image_F1.jpg", (90, 90, 430, 400))),
    "F2 翻拍":        ("FAKE",   crop(f"{R}\\image_F2.jpg", (0, 0, 640, 480))),
    "卡片证件照":      ("PRINT",  crop(f"{S}\\live_screen.png", (470, 790, 600, 970))),
    "屏幕回放A":       ("SCREEN", crop(f"{S}\\live_screenplay.png", (480, 1120, 700, 1380))),
}

def sm(x):
    x = x - x.max(); e = np.exp(x); return e / e.sum()

print(f"{'scale/通道':22s} " + " ".join(f"{k:>14s}" for k in samples))
for scale in (1.0, 2.0, 32.0, 64.0, 127.5, 255.0):
    for order in ("rgb", "bgr"):
        row = []
        for _, a in samples.values():
            chw = a.transpose(2, 0, 1)[::-1] if order == "bgr" else a.transpose(2, 0, 1)
            x = (chw * scale)[None].astype(np.float32)
            p = sm(sess.run(None, {"input": x})[0][0].astype(np.float64))
            row.append(f"{p[1]:6.3f}/{p[2]:6.3f}")
        print(f"×{scale:<6.1f} {order:8s}       " + " ".join(f"{c:>14s}" for c in row))
print("\n格式：p1/p2 = 第1类(真人)概率 / 第2类概率")