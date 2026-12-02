import numpy as np, onnxruntime as ort
from PIL import Image

img = Image.open(r"D:\AndroidProject\app\src\main\assets\bench\bench_face.png").convert("RGB")
p = r"D:\AndroidProject\app\src\main\assets\models\scrfd_500m_kps.onnx"
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
iname = s.get_inputs()[0].name

def letterbox(im, size):
    w, h = im.size
    sc = min(size / w, size / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    c = Image.new("RGB", (size, size), (0, 0, 0))
    c.paste(im.resize((nw, nh), Image.BILINEAR), (0, 0))
    return np.asarray(c, np.float32), sc, nw, nh

for size in (320, 640):
    a, sc, nw, nh = letterbox(img, size)
    x = np.transpose(a, (2,0,1))[None,...]
    x = (x - 127.5) / 128.0
    outs = s.run(None, {iname: x})
    strides = [8,16,32]
    best = 0.0
    cnt = 0
    for i, st in enumerate(strides):
        grid = size // st
        sc_ = outs[i].reshape(-1,1)[:,0]
        m = sc_ > 0.5
        cnt += int(m.sum())
        if m.any(): best = max(best, float(sc_[m].max()))
    print(f"size={size} scale={sc:.3f} resized={nw}x{nh} 候选数={cnt} 最高分={best:.4f} shape0={outs[0].shape}")
