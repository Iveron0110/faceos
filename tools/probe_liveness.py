"""离线复现活体模型行为：对真人裁剪 / 纸质证件照 / 屏幕回放 / 常数图分别推理，看是否真的有区分力。"""
import sys, numpy as np
from PIL import Image
import onnxruntime as ort

MODEL = r"D:\AndroidProject\app\src\main\assets\models\minifasnet_v2.onnx"

def prep(img, size=80):
    im = img.convert("RGB").resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name

cases = {}
# 1) 常数图 / 噪声，用于测"输入敏感度"
cases["zeros"] = np.zeros((1, 3, 80, 80), np.float32)
cases["gray"] = np.full((1, 3, 80, 80), 0.5, np.float32)
rng = np.random.default_rng(0)
cases["noise"] = rng.random((1, 3, 80, 80), dtype=np.float32)

# 2) 真实人脸（工程内基准对齐图）
cases["real_aligned"] = prep(Image.open(r"D:\AndroidProject\app\src\main\assets\bench\bench_aligned.png"))
# 3) 真实人脸（基准图里按整幅缩放的宽松裁剪近似）
cases["real_bench"] = prep(Image.open(r"D:\AndroidProject\app\src\main\assets\bench\bench_face.png"))

# 4) 纸质证件照（学生证截图里抠出证件照人脸区域）
card = Image.open(r"D:\AndroidProject\cap4\live_screen.png").convert("RGB")
cases["card_id_photo"] = prep(card.crop((470, 790, 600, 970)))

# 5) 屏幕回放（另一台手机屏幕上播放的人脸）
sp = Image.open(r"D:\AndroidProject\cap4\live_screenplay.png").convert("RGB")
cases["screen_replay"] = prep(sp.crop((480, 1120, 700, 1380)))

print(f"{'case':16s} {'p0':>8s} {'p1':>8s} {'p2':>8s}  {'argmax':>6s}")
for name, x in cases.items():
    out = sess.run(None, {iname: x})[0][0]
    p = softmax(out.astype(np.float64))
    print(f"{name:16s} {p[0]:8.4f} {p[1]:8.4f} {p[2]:8.4f}  {int(p.argmax()):6d}   logits={np.round(out,3)}")