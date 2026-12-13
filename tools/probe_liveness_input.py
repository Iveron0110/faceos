"""探查 MiniFASNet ONNX 的输入约定：换尺度/换通道序/换归一化，看是否有任何一种预处理能产生区分度。"""
import numpy as np
from PIL import Image
import onnxruntime as ort

MODEL = r"D:\AndroidProject\app\src\main\assets\models\minifasnet_v2.onnx"
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
print("input:", inp.name, inp.shape, inp.type)
print("outputs:", [(o.name, o.shape) for o in sess.get_outputs()])

def load(p):
    im = Image.open(p).convert("RGB").resize((80, 80), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0

real = load(r"D:\AndroidProject\app\src\main\assets\bench\bench_face.png")
sp = Image.open(r"D:\AndroidProject\cap4\live_screenplay.png").convert("RGB")
screen = np.asarray(sp.crop((480, 1120, 700, 1380)).resize((80, 80), Image.BILINEAR), np.float32) / 255.0

def variants(a):
    hwc = a
    rgb_chw = hwc.transpose(2, 0, 1)
    bgr_chw = rgb_chw[::-1, :, :]
    return {
        "0-1 rgb":     rgb_chw,
        "0-255 rgb":   rgb_chw * 255.0,
        "0-1 bgr":     bgr_chw,
        "0-255 bgr":   bgr_chw * 255.0,
        "imagenet rgb": (rgb_chw - np.array([0.485, 0.456, 0.406])[:, None, None]) / np.array([0.229, 0.224, 0.225])[:, None, None],
        "pm1 rgb":     (rgb_chw - 0.5) * 2.0,
    }

def sm(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

for vname in variants(real).keys():
    row = []
    for tag, a in (("real", real), ("screen", screen)):
        x = variants(a)[vname][None].astype(np.float32)
        out = sess.run(None, {inp.name: x})[0][0].astype(np.float64)
        p = sm(out)
        row.append(f"{tag}: p=[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}] logits={np.round(out,2)}")
    print(f"{vname:14s} | " + " || ".join(row))