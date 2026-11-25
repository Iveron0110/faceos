"""把 EdgeFace-XXS 的 .pt 权重导出成 ONNX（112×112 输入，512 维嵌入）。

权重来源：https://hf-mirror.com/0x3/EdgeFace-XXS/resolve/main/edgeface_xxs.pt
结构：timm 的 edgenext_xx_small（1.245M 参数），head.fc 输出 512 维。
预处理约定：BGR→RGB 后 (px/255 - 0.5) / 0.5，即归一化到 [-1, 1]。
"""
import sys
import torch
import timm

PT = sys.argv[1]
OUT = sys.argv[2]
SIZE = 112

ck = torch.load(PT, map_location="cpu", weights_only=False)
sd = {k.replace("model.", "", 1): v for k, v in ck.items()}

model = timm.create_model("edgenext_xx_small", num_classes=512, pretrained=False)
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not missing and not unexpected, (missing, unexpected)
model.eval()

dummy = torch.randn(1, 3, SIZE, SIZE)
with torch.no_grad():
    emb = model(dummy)
print("PyTorch 输出:", tuple(emb.shape), "L2范数:", emb.norm().item())

torch.onnx.export(
    model,
    dummy,
    OUT,
    input_names=["input"],
    output_names=["embedding"],
    opset_version=12,
    do_constant_folding=True,
    # torch 2.15 默认走 dynamo 导出（需要 onnxscript），这里强制用传统 TorchScript 导出
    dynamo=False,
)

# 用 onnxruntime 复核
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
out = sess.get_outputs()[0]
print("ONNX 输入:", inp.name, inp.shape, inp.type)
print("ONNX 输出:", out.name, out.shape, out.type)
y = sess.run(None, {inp.name: np.random.randn(1, 3, SIZE, SIZE).astype(np.float32)})[0]
print("ORT 输出:", y.shape, "范数:", float(np.linalg.norm(y)))
