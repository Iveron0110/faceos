import re
import sys
import statistics
from PIL import Image, ImageDraw, ImageFont

MAIN_TRACE = sys.argv[1]
AI_TRACE = sys.argv[2]
OUT_PNG = sys.argv[3]
OUT_CSV = sys.argv[4]

EV = re.compile(
    r"^\s*(?P<comm>.*)-(?P<tid>\d+)\s+\(\s*(?P<pid>\d+)\)\s+\[\d+\]\s+\S+\s+"
    r"(?P<ts>\d+\.\d+):\s+tracing_mark_write:\s+(?P<ev>[BE])\|(?P<epid>\d+)(\|(?P<name>.*))?"
)


def parse(path):
    stacks, out = {}, {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "tracing_mark_write" not in line:
                continue
            m = EV.match(line)
            if not m:
                continue
            key = m.group("tid")
            ts = float(m.group("ts"))
            if m.group("ev") == "B":
                stacks.setdefault(key, []).append((m.group("name").strip(), ts, m.group("comm").strip()))
            else:
                st = stacks.get(key)
                if not st:
                    continue
                name, start, comm = st.pop()
                if name.startswith("FaceOS/"):
                    out.setdefault(name, []).append((comm, key, start, (ts - start) * 1000.0))
    return out


main_ev = parse(MAIN_TRACE)
ai_ev = parse(AI_TRACE)

rows = []


def report(title, ev):
    print(f"=== {title} ===")
    for name, items in sorted(ev.items(), key=lambda kv: -len(kv[1])):
        d = [x[3] for x in items]
        p50 = statistics.median(d)
        p95 = sorted(d)[min(len(d) - 1, int(len(d) * 0.95))]
        rows.append((title, name, len(d), sum(d) / len(d), p50, p95, max(d)))
        print(f"{name:<24}{len(d):>5} 次  平均 {sum(d)/len(d):6.2f}ms  P50 {p50:6.1f}  P95 {p95:6.1f}")


report("主进程", main_ev)
report("AI 进程", ai_ev)

with open(OUT_CSV, "w", encoding="utf-8-sig") as f:
    f.write("进程,段,次数,平均ms,P50ms,P95ms,最大ms\n")
    for r in rows:
        f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.2f},{r[4]:.1f},{r[5]:.1f},{r[6]:.1f}\n")

COLORS = {
    "FaceOS/cam-frame": (255, 179, 0),
    "FaceOS/preprocess": (0, 176, 255),
    "FaceOS/binder-call": (255, 82, 82),
    "FaceOS/infer-service": (0, 200, 83),
    "FaceOS/ort-run": (156, 39, 176),
}

W, H = 1560, 540
TOP = 150
LEFT, RIGHT = 250, 60
LANE_H = 88
img = Image.new("RGB", (W, H), (17, 19, 23))
dr = ImageDraw.Draw(img)
try:
    title_f = ImageFont.truetype("msyh.ttc", 22)
    font = ImageFont.truetype("msyh.ttc", 16)
    small = ImageFont.truetype("msyh.ttc", 14)
except Exception:
    title_f = font = small = ImageFont.load_default()

dr.text((32, 20), "FaceOS 单帧推理事件链（atrace 实测）", font=title_f, fill=(236, 239, 241))
dr.text((32, 54), "两次独立抓取：左=主进程 :main，右=推理进程 :ai（同一构建、同一负载）",
        font=small, fill=(148, 160, 172))


def panel(x_off, width, anchor, span_ms, lanes, caption, notes):
    top = TOP
    dr.text((x_off + 10, top - 64), caption, font=font, fill=(220, 228, 236))
    dr.text((x_off + 10, top - 36), notes, font=small, fill=(150, 165, 180))
    for i, lane in enumerate(lanes):
        y = top + i * LANE_H
        dr.text((x_off + 10, y + 20), lane, font=small, fill=(176, 190, 202))
        dr.line([(x_off + LEFT, y + 40), (x_off + width - RIGHT, y + 40)], fill=(44, 50, 58))


def bar(x_off, width, anchor, span_ms, lane_index, t_start, t_dur, name, nested=False):
    y = TOP + lane_index * LANE_H
    x0 = x_off + LEFT + (t_start - anchor) * 1000.0 / span_ms * (width - LEFT - RIGHT)
    x1 = x0 + max(t_dur, 0.4) / span_ms * (width - LEFT - RIGHT)
    color = COLORS.get(name, (205, 205, 205))
    dr.rectangle([x0, y + 12 + (9 if nested else 0), max(x1, x0 + 4), y + 62 - (15 if nested else 0)],
                 fill=color)


def ticks(x_off, width, span_ms):
    for k in range(0, 5):
        x = x_off + LEFT + (width - LEFT - RIGHT) * k / 4
        dr.text((x - 14, TOP + 2 * LANE_H + 6), f"{span_ms * k / 4:.0f}ms", font=small, fill=(116, 128, 140))


# ---------- 左：主进程 ----------
f_comm, f_tid, f_start, f_dur = sorted(main_ev["FaceOS/cam-frame"], key=lambda x: x[3])[
    len(main_ev["FaceOS/cam-frame"]) // 2]

binder = next(((t0, d) for comm, tid, t0, d in main_ev["FaceOS/binder-call"] if t0 >= f_start - 0.001), None)
span_main = max(((binder[0] - f_start) * 1000.0 + binder[1]) if binder else 40.0, 40.0)

panel(0, 760, f_start, span_main, ["CameraX 分析线程", "infer-ipc 线程"], "主进程 :main",
      f"cam-frame {f_dur:.1f}ms（内含 preprocess）   binder-call {binder[1]:.1f}ms" if binder else "")
bar(0, 760, f_start, span_main, 0, f_start, f_dur, "FaceOS/cam-frame")
prep = next(((t0, d) for comm, tid, t0, d in main_ev["FaceOS/preprocess"]
             if f_start <= t0 <= f_start + f_dur / 1000.0 + 0.02), None)
if prep:
    bar(0, 760, f_start, span_main, 0, prep[0], prep[1], "FaceOS/preprocess", nested=True)
if binder:
    bar(0, 760, f_start, span_main, 1, binder[0], binder[1], "FaceOS/binder-call")
ticks(0, 760, span_main)

# ---------- 右：:ai 进程 ----------
s_comm, s_tid, s_start, s_dur = sorted(ai_ev["FaceOS/infer-service"], key=lambda x: x[3])[
    len(ai_ev["FaceOS/infer-service"]) // 2]
ort = next(((t0, d) for comm, tid, t0, d in ai_ev["FaceOS/ort-run"]
            if s_start <= t0 <= s_start + s_dur / 1000.0), None)
span_ai = s_dur * 1.45

panel(800, 720, s_start, span_ai, [":ai Binder 线程"], ":ai 推理进程",
      f"infer-service {s_dur:.1f}ms（内含 ort-run {ort[1]:.1f}ms）" if ort else "")
bar(800, 720, s_start, span_ai, 0, s_start, s_dur, "FaceOS/infer-service")
if ort:
    bar(800, 720, s_start, span_ai, 0, ort[0], ort[1], "FaceOS/ort-run", nested=True)
ticks(800, 720, span_ai)

dr.line([(770, 80), (770, TOP + LANE_H + 70)], fill=(40, 44, 52))

dr.text((32, H - 96), "读数：主进程一帧只花 ~13ms（取帧 + 摆正 + letterbox），之后阻塞在 binder-call 等 :ai 回包；",
        font=small, fill=(150, 162, 174))
dr.text((32, H - 72), "　　　:ai 侧 infer-service 内部再嵌 ort-run（session.run 本体），解码/NMS 也在这一侧完成。",
        font=small, fill=(150, 162, 174))
dr.text((32, H - 44), f"代表帧：主进程 {f_comm}-{f_tid}（{f_dur:.1f}ms）；AI 进程 {s_comm}-{s_tid}（{s_dur:.1f}ms）",
        font=small, fill=(116, 128, 140))

img.save(OUT_PNG)
print("已生成:", OUT_PNG)
