import numpy as np, onnxruntime as ort
from PIL import Image
img = Image.open(r"D:\AndroidProject\app\src\main\assets\bench\bench_face.png").convert("RGB")
p = r"D:\AndroidProject\app\src\main\assets\models\scrfd_500m_kps.onnx"
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
iname = s.get_inputs()[0].name

def run(size):
    w, h = img.size
    sc = min(size / w, size / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    c = Image.new("RGB", (size, size), (0, 0, 0))
    c.paste(img.resize((nw, nh), Image.BILINEAR), (0, 0))
    a = np.asarray(c, np.float32)
    x = np.transpose(a, (2,0,1))[None,...]
    x = (x - 127.5) / 128.0
    outs = s.run(None, {iname: x})
    best = 0.0
    for i, st in enumerate([8,16,32]):
        v = outs[i].reshape(-1,1)[:,0]
        if v.size: best = max(best, float(v.max()))
    return best, outs[0].shape[0]

for size in (128,160,192,224,256,288,320,352,384,448,512,640):
    if size % 32: continue
    b, n = run(size)
    print(f"size={size:3d} 最高置信度={b:.4f} anchors={n}")
