# -*- coding: utf-8 -*-
"""
三模型 INT8 动态量化 + 一致性校验。

为什么用"动态量化"（quantize_dynamic）而不是静态量化：
  1. 静态量化需要校准数据集（我们只有零散几张真机图，代表性不够）；
  2. 动态量化只量化权重（Conv/MatMul 的 W 变 int8），激活在推理时动态定标，
     且【模型输入输出仍是 float32】—— 这意味着 Android 侧推理代码一行都不用改，
     只要换 assets 里的 onnx 文件即可。这是本次做对照实验的关键前提。
"""
import os
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

SRC = r"D:\AndroidProject\app\src\main\assets\models"
OUT = os.path.join(SRC, "int8")
os.makedirs(OUT, exist_ok=True)

MODELS = [
    # (文件名, 输入尺寸 HxW, 输入名提示)
    ("scrfd_500m_kps.onnx", "scrfd_500m_kps_int8.onnx", 320, 320),
    ("edgeface_xxs.onnx", "edgeface_xxs_int8.onnx", 112, 112),
    ("minifasnet_v2.onnx", "minifasnet_v2_int8.onnx", 80, 80),
]


def run(model_path, x):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    outs = sess.run(None, {iname: x})
    return sess, outs


def compare(a, b):
    """逐输出比较：余弦相似度 / 最大绝对误差 / 相对误差"""
    rows = []
    for i, (x, y) in enumerate(zip(a, b)):
        x = np.asarray(x).ravel().astype(np.float64)
        y = np.asarray(y).ravel().astype(np.float64)
        if x.size != y.size:
            rows.append((i, "size_differ", x.size, y.size, None, None, None))
            continue
        cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        mad = float(np.max(np.abs(x - y)))
        denom = float(np.max(np.abs(x))) + 1e-12
        rows.append((i, "ok", x.size, x.size, cos, mad, mad / denom))
    return rows


def main():
    rng = np.random.default_rng(20261202)
    report = []
    for src_name, dst_name, h, w in MODELS:
        src = os.path.join(SRC, src_name)
        dst = os.path.join(OUT, dst_name)
        print("=" * 70)
        print(f"[量化] {src_name} -> {dst_name}")
        quantize_dynamic(src, dst, weight_type=QuantType.QUInt8)
        s_fp = os.path.getsize(src)
        s_q = os.path.getsize(dst)
        print(f"  体积 {s_fp/1024:.0f} KB -> {s_q/1024:.0f} KB  (压缩到 {s_q/s_fp*100:.1f}%)")

        # 用"接近真实分布"的输入：0..255 的均匀像素，再按各自归一化
        x = rng.uniform(0, 255, size=(1, 3, h, w)).astype(np.float32)
        if "scrfd" in src_name:
            x = (x - 127.5) / 128.0
        elif "edgeface" in src_name:
            x = (x - 127.5) / 127.5
        else:
            x = x / 255.0

        _, out_fp = run(src, x)
        _, out_q = run(dst, x)
        print(f"  输出个数 fp32={len(out_fp)} int8={len(out_q)}")
        worst_cos, worst_mad = 1.0, 0.0
        for i, tag, n1, n2, cos, mad, rel in compare(out_fp, out_q):
            if tag != "ok":
                print(f"  out[{i}] 形状不一致 fp={n1} q={n2}")
                continue
            if i < 4 or cos < 0.99:
                print(f"  out[{i}] n={n1:<7} cos={cos:.6f} maxabs={mad:.6f} rel={rel:.4f}")
            worst_cos = min(worst_cos, cos)
            worst_mad = max(worst_mad, mad)
        print(f"  >>> 最差余弦 {worst_cos:.6f} / 最大绝对误差 {worst_mad:.6f}")
        report.append((src_name, s_fp, s_q, worst_cos, worst_mad))

    print("\n" + "=" * 70)
    print("汇总")
    for name, a, b, cos, mad in report:
        print(f"  {name:<28} {a/1024:7.0f}KB -> {b/1024:6.0f}KB  最差cos={cos:.6f}  maxabs={mad:.6f}")


if __name__ == "__main__":
    main()
