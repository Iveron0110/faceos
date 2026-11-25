import sys
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

MODEL = sys.argv[1]
IMG = sys.argv[2]
OUT = sys.argv[3]
SIZE = 320
CONF = 0.5
NMS_IOU = 0.4

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    w = x2 - x1; h = y2 - y1
    if w <= 0 or h <= 0: return 0.0
    inter = w * h
    aa = (a[2]-a[0])*(a[3]-a[1]); bb = (b[2]-b[0])*(b[3]-b[1])
    return inter / (aa + bb - inter)

def nms(boxes, scores):
    order = np.argsort(-scores)
    keep = []
    suppressed = np.zeros(len(order), dtype=bool)
    for i, oi in enumerate(order):
        if suppressed[i]: continue
        keep.append(oi)
        for j in range(i+1, len(order)):
            if not suppressed[j] and iou(boxes[oi], boxes[order[j]]) > NMS_IOU:
                suppressed[j] = True
    return keep

img = Image.open(IMG).convert("RGB")
W, H = img.size
scale = SIZE / max(W, H)
newW, newH = max(1, int(round(W*scale))), max(1, int(round(H*scale)))
resized = img.resize((newW, newH), Image.BILINEAR)

canvas = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
canvas[:newH, :newW, :] = np.asarray(resized, dtype=np.float32)
blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None, ...].astype(np.float32)

sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
outs = sess.run(None, {sess.get_inputs()[0].name: blob})

strides = [8, 16, 32]
cands = []
for i, stride in enumerate(strides):
    scores = outs[i][:, 0]
    bbox = outs[i+3]
    kps = outs[i+6]
    grid = SIZE // stride
    cells = grid * grid
    anchors = scores.shape[0] // cells
    for y in range(grid):
        for x in range(grid):
            cx, cy = x*stride, y*stride
            for a in range(anchors):
                idx = (y*grid + x)*anchors + a
                s = float(scores[idx])
                if s < CONF: continue
                bd = bbox[idx]
                cands.append((
                    (cx - bd[0]*stride)/scale, (cy - bd[1]*stride)/scale,
                    (cx + bd[2]*stride)/scale, (cy + bd[3]*stride)/scale,
                    s,
                    [(cx + kps[idx][k*2]*stride)/scale for k in range(5)],
                    [(cy + kps[idx][k*2+1]*stride)/scale for k in range(5)],
                ))

print(f"图像 {W}x{H} → 输入 {newW}x{newH} 填充到 {SIZE}x{SIZE}, scale={scale:.4f}")
print(f"通过阈值 {CONF} 的候选框: {len(cands)}")

if cands:
    boxes = [c[:4] for c in cands]
    scores = np.array([c[4] for c in cands])
    keep = nms(boxes, scores)
    keep = keep[:5]
    draw = ImageDraw.Draw(img)
    for k in keep:
        c = cands[k]
        draw.rectangle(c[:4], outline=(0, 230, 118), width=max(2, int(min(W, H)*0.01)))
        print(f"  人脸 score={c[4]:.3f} 框=({c[0]:.0f},{c[1]:.0f})-({c[2]:.0f},{c[3]:.0f})")
label = f"candidates={len(cands)}"
draw.text((8, 8), label, fill=(255, 235, 59))
img.save(OUT)
print("已输出:", OUT)
