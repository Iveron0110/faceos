"""用官方样例图（真/假）验证权重本身是否具备区分力，并扫描预处理约定。"""
import numpy as np
from PIL import Image
import onnxruntime as ort

R = r"D:\AndroidProject\tools\liveness_ref"
MODELS = {
    "官方导出": f"{R}\\minifasnet_v2_official.onnx",
    "现有asset": r"D:\AndroidProject\app\src\main\assets\models\minifasnet_v2.onnx",
}

def prep(path, box, rotate=0):
    im = Image.open(path).convert("RGB")
    if rotate:
        im = im.rotate(rotate, expand=True)
    im = im.crop(box).resize((80, 80), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255.0

# 官方样例：T=真人自拍，F=翻拍攻击
samples = {
    "T1 真人":   ("REAL",  prep(f"{R}\\image_T1.jpg", (150, 130, 400, 400))),
    "T1 真人(转正)": ("REAL", prep(f"{R}\\image_T1.jpg", (120, 170, 380, 420), rotate=-90)),
    "F1 翻拍":   ("FAKE",  prep(f"{R}\\image_F1.jpg", (90, 90, 430, 400))),
    "F2 翻拍":   ("FAKE",  prep(f"{R}\\image_F2.jpg", (0, 0, 640, 480))),
}

def sm(x):
    x = x - x.max(); e = np.exp(x); return e / e.sum()

conv = {
    "toTensor 0-1":  lambda a: a.transpose(2, 0, 1),
    "normalize pm1": lambda a: (a.transpose(2, 0, 1) - 0.5) * 2,
    "0-255":         lambda a: a.transpose(2, 0, 1) * 255,
}

for mname, mp in MODELS.items():
    sess = ort.InferenceSession(mp, providers=["CPUExecutionProvider"])
    print(f"\n===== {mname} =====")
    for cname, fn in conv.items():
        print(f"-- {cname}")
        for label, (truth, a) in samples.items():
            x = fn(a)[None].astype(np.float32)
            out = sess.run(None, {"input": x})[0][0].astype(np.float64)
            p = sm(out)
            print(f"   {label:14s} {truth:5s} p=[{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}] argmax={int(p.argmax())}")