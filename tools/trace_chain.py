"""把 atrace 文本里的 FaceOS/* 区间配成"采集 → 投递 → 推理 → 上屏"的一次完整时序。

用法：
    python tools/trace_chain.py trace-app.txt out.csv

输出每个检测帧的关键时间点（ms）：
    cam       分析线程把 ImageProxy 转成正向位图（FaceOS/cam-frame）
    queue     位图投递给 frame-worker 之后等待工作线程真正开始处理（排队/调度等待）
    infer     该帧在工作线程上的总处理时间（FaceOS/infer-frame）
    pre       其中预处理（letterbox → CHW）
    binder    其中跨进程检测（FaceOS/binder-call）
    draw      推理结束到 UI 线程画出这一帧的叠加层（FaceOS/overlay）的间隔

这一列就是答辩要的"关键回调时间、等待时间"：queue 是调度等待，draw 是上屏等待。
"""
import re
import statistics
import sys

TRACE = sys.argv[1]
OUT = sys.argv[2]

PREFIX = re.compile(
    r"^\s*(?P<comm>.*?)-(?P<tid>\d+)\s+\(\s*(?P<pid>\d+)\)\s+\[\d+\]\s+\S+\s+"
    r"(?P<ts>\d+\.\d+):\s+tracing_mark_write:\s+(?P<ev>[BE])\|(?P<epid>\d+)(\|(?P<name>.*))?"
)

stacks = {}
events = {}  # name -> [(comm, start, end)]

with open(TRACE, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        # 结束事件（E|pid）里没有区间名，不能只靠 "FaceOS/" 关键字过滤
        if "FaceOS/" not in line and "tracing_mark_write: E|" not in line:
            continue
        m = PREFIX.match(line)
        if not m:
            continue
        tid = m.group("tid")
        ts = float(m.group("ts"))
        if m.group("ev") == "B":
            stacks.setdefault(tid, []).append((m.group("name").strip(), ts, m.group("comm").strip()))
        else:
            st = stacks.get(tid)
            if not st:
                continue
            name, start, comm = st.pop()
            events.setdefault(name, []).append((comm, start, ts))

cams = sorted(events.get("FaceOS/cam-frame", []), key=lambda x: x[1])
infers = sorted(events.get("FaceOS/infer-frame", []), key=lambda x: x[1])
pres = sorted(events.get("FaceOS/preprocess", []), key=lambda x: x[1])
binders = sorted(events.get("FaceOS/binder-call", []), key=lambda x: x[1])
overlays = sorted(events.get("FaceOS/overlay", []), key=lambda x: x[1])

rows = []
for comm, cs, ce in cams:
    # 该帧对应的 infer-frame：起点不早于 cam-frame 结束，取最近的一个
    cand = [x for x in infers if x[1] >= ce - 0.0005]
    if not cand:
        continue
    _, is_, ie = cand[0]
    pre = [p for p in pres if is_ - 0.0005 <= p[1] <= ie]
    bind = [b for b in binders if is_ - 0.0005 <= b[1] <= ie]
    draw = [o for o in overlays if o[1] >= ie - 0.0005]
    rows.append(
        dict(
            cam=(ce - cs) * 1000,
            queue=(is_ - ce) * 1000,
            infer=(ie - is_) * 1000,
            pre=sum((p[2] - p[1]) for p in pre) * 1000,
            binder=sum((b[2] - b[1]) for b in bind) * 1000,
            draw=(draw[0][1] - ie) * 1000 if draw else float("nan"),
        )
    )

if not rows:
    print("没有可配对的帧")
    sys.exit(1)


def stat(key):
    v = sorted(r[key] for r in rows if r[key] == r[key])
    if not v:
        return "—"
    return f"{statistics.median(v):.1f} / {v[min(len(v) - 1, int(len(v) * 0.95))]:.1f} / {v[-1]:.1f}"


print(f"配对帧数 {len(rows)}（cam-frame {len(cams)} / infer-frame {len(infers)}）")
print(f"{'阶段':<8}{'P50/P95/max (ms)'}")
for k, label in [
    ("cam", "转位图"),
    ("queue", "投递等待"),
    ("infer", "工作线程总"),
    ("pre", "预处理"),
    ("binder", "Binder检测"),
    ("draw", "上屏等待"),
]:
    print(f"{label:<8}{stat(k)}")

with open(OUT, "w", encoding="utf-8-sig") as f:
    f.write("帧号,转位图ms,投递等待ms,工作线程ms,预处理ms,Binder检测ms,上屏等待ms\n")
    for i, r in enumerate(rows, 1):
        f.write(
            f"{i},{r['cam']:.2f},{r['queue']:.2f},{r['infer']:.2f},{r['pre']:.2f},"
            f"{r['binder']:.2f},{r['draw']:.2f}\n"
        )
print("明细已写入", OUT)
