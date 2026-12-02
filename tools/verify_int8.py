# -*- coding: utf-8 -*-
"""
用真实人脸图验证 INT8 量化是否影响三项功能，顺带产出一张固定的 benchmark 输入图。

判定标准（比"看起来差不多"更硬）：
  - 检测：人脸数一致、最高分框 IoU > 0.9、置信度差 < 0.05
  - 识别：同一张脸的 embedding 余弦 > 0.99（低于这个值就不是"同一个特征"了）
  - 活体：真人 softmax 值差 < 0.05
"""
import os
import numpy as np
from PIL import Image
import onnxruntime as ort

SRC = r"D:\AndroidProject\app\src\main\assets\models"
OUT_IMG = r"D:\AndroidProject\app\src\main\assets\bench"
os.makedirs(OUT_IMG, exist_ok=True)

DET_FP = os.path.join(SRC, "scrfd_500m_kps.onnx")
DET_Q = os.path.join(SRC, "int8", "scrfd_500m_kps_int8.onnx")
REC_FP = os.path.join(SRC, "edgeface_xxs.onnx")
REC_Q = os.path.join(SRC, "int8", "edgeface_xxs_int8.onnx")
LIV_FP = os.path.join(SRC, "minifasnet_v2.onnx")
LIV_Q = os.path.join(SRC, "int8", "minifasnet_v2_int8.onnx")

# ArcFace 112x112 标准 5 点中的 3 点（左眼、右眼、鼻尖）
ARCFACE_3 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366]], dtype=np.float64)


def sess(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def letterbox(img: Image.Image, size: int):
    """等比缩放后左上角对齐，输出 CHW(1,3,S,S) 与 scale"""
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (0, 0))
    a = np.asarray(canvas, dtype=np.float32)
    chw = np.transpose(a, (2, 0, 1))[None, ...]
    chw = (chw - 127.5) / 128.0
    return chw, scale


def detect(s, path, img, size=320):
    x, scale = letterbox(img, size)
    iname = s.get_inputs()[0].name
    outs = s.run(None, {iname: x})
    strides = [8, 16, 32]
    cands = []
    for i, st in enumerate(strides):
        grid = size // st
        scores = outs[i].reshape(-1, 1)
        bboxes = outs[i + 3].reshape(-1, 4)
        kpss = outs[i + 6].reshape(-1, 10)
        n = grid * grid
        apc = scores.shape[0] // n
        for y in range(grid):
            for xx in range(grid):
                cx, cy = xx * st, y * st
                for a in range(apc):
                    idx = (y * grid + xx) * apc + a
                    sc = float(scores[idx][0])
                    if sc < 0.5:
                        continue
                    bd, kp = bboxes[idx], kpss[idx]
                    cands.append(dict(
                        x1=(cx - bd[0] * st) / scale, y1=(cy - bd[1] * st) / scale,
                        x2=(cx + bd[2] * st) / scale, y2=(cy + bd[3] * st) / scale,
                        score=sc,
                        kps=[((cx + kp[k * 2] * st) / scale, (cy + kp[k * 2 + 1] * st) / scale) for k in range(5)],
                    ))
    cands.sort(key=lambda d: -d["score"])
    kept = []
    for c in cands:
        if all(iou(c, k) <= 0.4 for k in kept):
            kept.append(c)
        if len(kept) >= 5:
            break
    return kept


def iou(a, b):
    x1, y1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    x2, y2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua


def affine_from_3pts(src, dst):
    """由 3 对点解 2x3 仿射矩阵（与 Android Matrix.setPolyToPoly 等价）"""
    A = np.zeros((6, 6), dtype=np.float64)
    b = np.zeros(6, dtype=np.float64)
    for i in range(3):
        sx, sy = src[i]
        dx, dy = dst[i]
        A[i * 2] = [sx, sy, 1, 0, 0, 0]
        A[i * 2 + 1] = [0, 0, 0, sx, sy, 1]
        b[i * 2] = dx
        b[i * 2 + 1] = dy
    return np.linalg.solve(A, b)


def align(img: Image.Image, kps):
    """用 5 点里的 左眼(0) 右眼(1) 鼻尖(2) 做仿射到 112"""
    src = np.array([kps[0], kps[1], kps[2]], dtype=np.float64)
    coeffs = affine_from_3pts(src, ARCFACE_3)
    data = tuple(coeffs.tolist())
    return img.transform((112, 112), Image.AFFINE, data, resample=Image.BILINEAR)


def crop_liveness(img: Image.Image, face, scale=2.7):
    cx, cy = (face["x1"] + face["x2"]) / 2, (face["y1"] + face["y2"]) / 2
    half = (face["x2"] - face["x1"]) * scale / 2
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (0, 0, 0))
    canvas.paste(img.crop((max(0, box[0]), max(0, box[1]), min(img.width, box[2]), min(img.height, box[3]))),
                 (max(0, -box[0]), max(0, -box[1])))
    return canvas.resize((80, 80), Image.BILINEAR)


def main():
    src_img = r"D:\AndroidProject\cap2\c8.png"
    img = Image.open(src_img).convert("RGB")
    print(f"源图 {src_img}  {img.size}")

    det_fp, det_q = sess(DET_FP), sess(DET_Q)
    f_fp = detect(det_fp, DET_FP, img)
    f_q = detect(det_q, DET_Q, img)
    print(f"\n[检测] fp32 人脸数={len(f_fp)}  int8 人脸数={len(f_q)}")
    if f_fp and f_q:
        a, b = f_fp[0], f_q[0]
        print(f"  fp32 最高分={a['score']:.4f} 框=({a['x1']:.0f},{a['y1']:.0f},{a['x2']:.0f},{a['y2']:.0f})")
        print(f"  int8 最高分={b['score']:.4f} 框=({b['x1']:.0f},{b['y1']:.0f},{b['x2']:.0f},{b['y2']:.0f})")
        print(f"  IoU={iou(a, b):.4f}  置信度差={abs(a['score'] - b['score']):.4f}")

    if not f_fp:
        print("源图没检出脸，改用 w4-align.png 继续后续比对")
        return

    face = f_fp[0]
    # 产出固定基准图：以脸为中心取 640x480
    cx, cy = (face["x1"] + face["x2"]) / 2, (face["y1"] + face["y2"]) / 2
    bw, bh = 640, 480
    box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
    canvas = Image.new("RGB", (bw, bh), (0, 0, 0))
    canvas.paste(img.crop((max(0, box[0]), max(0, box[1]), min(img.width, box[2]), min(img.height, box[3]))),
                 (max(0, -box[0]), max(0, -box[1])))
    bench_path = os.path.join(OUT_IMG, "bench_face.png")
    canvas.save(bench_path)
    print(f"\n[基准图] 已保存 {bench_path}  {canvas.size}")

    # 用基准图重跑检测
    bimg = canvas
    bf = detect(det_fp, DET_FP, bimg)
    print(f"[基准图检测] fp32 检出 {len(bf)} 张")
    if not bf:
        return
    face = bf[0]

    rec_fp, rec_q = sess(REC_FP), sess(REC_Q)
    aligned = align(bimg, face["kps"])
    aligned.save(os.path.join(OUT_IMG, "bench_aligned.png"))

    def embed(s, path):
        x = np.asarray(aligned, dtype=np.float32)
        x = np.transpose(x, (2, 0, 1))[None, ...]
        x = (x - 127.5) / 127.5
        o = s.run(None, {s.get_inputs()[0].name: x})[0].ravel()
        return o

    e1, e2 = embed(rec_fp, REC_FP), embed(rec_q, REC_Q)
    cos = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))
    print(f"\n[识别] fp32 vs int8 embedding 余弦 = {cos:.6f}")
    print(f"  fp32 norm={np.linalg.norm(e1):.4f}  int8 norm={np.linalg.norm(e2):.4f}")

    liv_fp, liv_q = sess(LIV_FP), sess(LIV_Q)
    crop = crop_liveness(bimg, face)

    def live(s):
        x = np.asarray(crop, dtype=np.float32)
        x = np.transpose(x, (2, 0, 1))[None, ...] / 255.0
        o = s.run(None, {s.get_inputs()[0].name: x})[0].ravel()
        e = np.exp(o - o.max())
        return e / e.sum(), o

    p1, l1 = live(liv_fp)
    p2, l2 = live(liv_q)
    print(f"\n[活体] fp32 softmax={np.round(p1, 4)}  real={p1[2]:.4f}")
    print(f"        int8 softmax={np.round(p2, 4)}  real={p2[2]:.4f}")
    print(f"        真人置信度差 = {abs(p1[2]-p2[2])*100:.2f} 个百分点")


if __name__ == "__main__":
    main()
