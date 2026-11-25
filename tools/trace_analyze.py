import re
import sys
import statistics
from PIL import Image, ImageDraw, ImageFont

TRACE = sys.argv[1]
OUT_PNG = sys.argv[2]
OUT_CSV = sys.argv[3]

EV = re.compile(
    r"^\s*(?P<comm>.*)-(?P<tid>\d+)\s+\(\s*(?P<pid>\d+)\)\s+\[\d+\]\s+\S+\s+"
    r"(?P<ts>\d+\.\d+):\s+tracing_mark_write:\s+(?P<ev>[BE])\|(?P<epid>\d+)(\|(?P<name>.*))?"
)

stacks = {}   # tid -> list of (name, start, line)
durations = {}  # name -> [(tid, comm, start, dur)]
frames = []   # (tid, comm, start, dur)

with open(TRACE, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if "FaceOS/" not in line and "tracing_mark_write: E|" not in line:
            continue
        m = EV.match(line)
        if not m:
            continue
        tid = m.group("tid")
        ts = float(m.group("ts"))
        if m.group("ev") == "B":
            stacks.setdefault(tid, []).append((m.group("name").strip(), ts, m.group("comm")))
        else:
            st = stacks.get(tid)
            if not st:
                continue
            name, start, comm = st.pop()
            dur = (ts - start) * 1000.0
            durations.setdefault(name, []).append((tid, comm.strip(), start, dur))
            if name == "FaceOS/cam-frame":
                frames.append((tid, comm.strip(), start, dur))

print("=== 各段耗时（ms）===")
print(f"{'段':<24}{'次数':>6}{'平均':>9}{'P50':>9}{'P95':>9}{'最大':>9}")
rows = []
for name, items in sorted(durations.items(), key=lambda kv: -len(kv[1])):
    d = [x[3] for x in items]
    avg = sum(d) / len(d)
    p50 = statistics.median(d)
    d_sorted = sorted(d)
    p95 = d_sorted[min(len(d_sorted) - 1, int(len(d_sorted) * 0.95))]
    rows.append((name, len(d), avg, p50, p95, max(d)))
    print(f"{name:<24}{len(d):>6}{avg:>9.2f}{p50:>9.1f}{p95:>9.1f}{max(d):>9.1f}")

with open(OUT_CSV, "w", encoding="utf-8-sig") as f:
    f.write("段,次数,平均ms,P50ms,P95ms,最大ms\n")
    for r in rows:
        f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.1f},{r[4]:.1f},{r[5]:.1f}\n")

# 选一帧：cam-frame 的持续时间接近中位数，避免挑极端样本
if not frames:
    print("没有 cam-frame 事件")
    sys.exit(1)
frame = sorted(frames, key=lambda x: x[3])[len(frames) // 2]
f_tid, f_comm, f_start, f_dur = frame
print(f"\n代表帧：t={f_start:.3f}s 线程 {f_comm}-{f_tid} 时长 {f_dur:.1f}ms")

W, H = 1500, 520
img = Image.new("RGB", (W, H), (18, 20, 24))
dr = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("consola.ttf", 18)
    font_s = ImageFont.truetype("consola.ttf", 15)
except Exception:
    font = ImageFont.load_default()
    font_s = font

COLORS = {
    "FaceOS/cam-frame": (255, 179, 0),
    "FaceOS/preprocess": (0, 176, 255),
    "FaceOS/binder-call": (255, 82, 82),
    "FaceOS/infer-service": (0, 200, 83),
    "FaceOS/ort-run": (156, 39, 176),
    "FaceOS/overlay": (120, 144, 156),
}

lane_items = []  # (lane, name, t0, t1)
for name, items in durations.items():
    for tid, comm, start, dur in items:
        t0, t1 = start, start + dur / 1000.0
        if t0 > f_start + 0.35 or t1 < f_start - 0.05:
            continue
        lane_items.append((comm, name, t0, t1))

lanes = sorted({x[0] for x in lane_items})
t_min = min([x[2] for x in lane_items] + [f_start])
t_max = max([x[3] for x in lane_items])
span = max(t_max - t_min, 0.001)
LEFT, RIGHT = 260, 60
top = 120
lane_h = 74

dr.text((30, 24), "FaceOS 单帧事件链（atrace 实测，单位 ms）", font=font, fill=(236, 239, 241))
dr.text((30, 60), f"代表帧起点 t={f_start:.3f}s  线程 {f_comm}-{f_tid}", font=font_s, fill=(150, 160, 170))

for i, lane in enumerate(lanes):
    y = top + i * lane_h
    dr.text((30, y + 18), lane[:34], font=font_s, fill=(200, 210, 220))
    dr.line([(LEFT, y + 30), (W - RIGHT, y + 30)], fill=(45, 50, 58))
    for comm, name, t0, t1 in lane_items:
        if comm != lane:
            continue
        x0 = LEFT + (t0 - t_min) / span * (W - LEFT - RIGHT)
        x1 = LEFT + (t1 - t_min) / span * (W - LEFT - RIGHT)
        w = max(x1 - x0, 2)
        color = COLORS.get(name, (200, 200, 200))
        dr.rectangle([x0, y + 8, x0 + w, y + 52], fill=color)
        label = f"{name.replace('FaceOS/','')} {(t1-t0)*1000:.1f}"
        if w > 90:
            dr.text((x0 + 6, y + 18), label, font=font_s, fill=(12, 14, 18))
        else:
            dr.text((x0 + w + 4, y + 18), label, font=font_s, fill=color)

# 时间刻度
for k in range(0, 6):
    x = LEFT + (W - LEFT - RIGHT) * k / 5
    dr.line([(x, top - 12), (x, top + len(lanes) * lane_h - 40)], fill=(38, 42, 48))
    dr.text((x - 26, top - 34), f"{(t_min + span * k / 5 - f_start)*1000:.0f}ms", font=font_s,
            fill=(120, 130, 140))
img.save(OUT_PNG)
print("时间线已生成:", OUT_PNG)
