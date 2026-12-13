"""把官方 2.7_80x80_MiniFASNetV2.pth 导出为 ONNX（输入 1x3x80x80，RGB 0-1），并离线验证三类样本。"""
import sys, os
import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\AndroidProject\tools\liveness_ref")
import torch
from MiniFASNet import MiniFASNetV2

PTH = r"D:\AndroidProject\tools\liveness_ref\MiniFASNetV2.pth"
OUT = r"D:\AndroidProject\tools\liveness_ref\minifasnet_v2_official.onnx"
S = r"D:\AndroidProject\cap4"

net = MiniFASNetV2(conv6_kernel=(5, 5))
sd = torch.load(PTH, map_location="cpu")
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
# 官方权重是 DataParallel 存的，键名带 module. 前缀
sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
missing, unexpected = net.load_state_dict(sd, strict=False)
print("权重加载完成：missing=%d unexpected=%d" % (len(missing), len(unexpected)))
assert not [m for m in missing if not m.endswith("num_batches_tracked")], missing
net.eval()

# 导出
dummy = torch.rand(1, 3, 80, 80)
torch.onnx.export(
    net, dummy, OUT,
    input_names=["input"], output_names=["output"],
    opset_version=11, dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
)
print("导出完成", os.path.getsize(OUT), "字节")

# 离线验证
import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])

def crop(path, box):
    im = Image.open(path).convert("RGB").crop(box)
    return np.asarray(im.resize((80, 80), Image.BILINEAR), np.float32) / 255.0

samples = {
    "REAL 座位自拍":   ("REAL",   crop(f"{S}\\live_real.png", (680, 500, 1170, 1000))),
    "REAL 基准图":     ("REAL",   crop(r"D:\AndroidProject\app\src\main\assets\bench\bench_face.png", (0, 0, 640, 480))),
    "PRINT 学生证":    ("PRINT",  crop(f"{S}\\live_screen.png", (470, 790, 600, 970))),
    "SCREEN 回放A":    ("SCREEN", crop(f"{S}\\live_screenplay.png", (480, 1120, 700, 1380))),
    "SCREEN 回放B":    ("SCREEN", crop(f"{S}\\live_real.png", (100, 1055, 215, 1200))),
}

def sm(x):
    x = x - x.max(); e = np.exp(x); return e / e.sum()

print(f"\n{'样本':16s} {'真值':7s} {'p0':>7s} {'p1':>7s} {'p2':>7s} {'判定':>6s}")
for label, (truth, a) in samples.items():
    x = a.transpose(2, 0, 1)[None].astype(np.float32)
    out = sess.run(None, {"input": x})[0][0].astype(np.float64)
    p = sm(out)
    verdict = "真人" if p[1] >= 0.5 else "假体"
    ok = "√" if (truth == "REAL") == (p[1] >= 0.5) else "×"
    print(f"{label:16s} {truth:7s} {p[0]:7.4f} {p[1]:7.4f} {p[2]:7.4f} {verdict:>6s} {ok}")