# -*- coding: utf-8 -*-
"""把 bench_summary.csv 画成报告用的对照图（中文字体走 Windows 自带微软雅黑）。"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

CSV = r"D:\AndroidProject\bench\bench_summary.csv"
OUT = r"D:\AndroidProject\figs"
os.makedirs(OUT, exist_ok=True)


def load():
    with open(CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("detP50", "detP95", "embP50", "livP50", "cpuPct",
                  "rssMainKB", "rssAiKB", "loadMs", "detSize"):
            r[k] = float(r.get(k) or 0)
    return rows


def short(tag):
    q = "int8" if tag.startswith("int8") else "fp32"
    t = [p for p in tag.split("_") if p.startswith("t") and p[1:].isdigit()][0]
    be = "NNAPI" if "nnapi" in tag else "CPU"
    pr = "单进程" if "1proc" in tag else "双进程"
    sz = "640" if "det640" in tag else ("160" if "det160" in tag else "320")
    return f"{q}·{t}·{be}·{pr}·{sz}"


rows = load()

# 图1：检测 P50 / 识别 P50 / 活体 P50 三联横向条形（按配置）
fig, axes = plt.subplots(1, 3, figsize=(15, 6.4), sharey=True)
labels = [short(r["tag"]) for r in rows]
y = list(range(len(rows)))[::-1]
for ax, key, title, color in zip(
    axes,
    ("detP50", "embP50", "livP50"),
    ("检测 P50（ms）", "识别 P50（ms）", "活体 P50（ms）"),
    ("#2b6cb0", "#2f855a", "#b7791f"),
):
    vals = [r[key] for r in rows]
    bars = ax.barh(y, vals, color=color, height=0.62)
    ax.set_title(title, fontsize=13)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.0f}", va="center",
                fontsize=8)
    ax.set_xlim(0, max(vals) * 1.22)
axes[0].set_yticks(y)
axes[0].set_yticklabels(labels, fontsize=8.5)
fig.suptitle("11 组参数配置的三模型单次推理延迟（OPPO Reno12，INT8/FP32 × 线程 × 后端 × 进程形态 × 输入尺寸）",
             fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_latency_matrix.png"), dpi=170)
plt.close(fig)

# 图2：线程数与后端的权衡（fp32 双进程 320）
sel = [r for r in rows if "det320" in r["tag"] and "fp32" in r["tag"] and "2proc" in r["tag"] and "_cpu_" in r["tag"]]
sel.sort(key=lambda r: (r["detSize"], r["tag"]))
fig, ax = plt.subplots(figsize=(7.6, 4.4))
names = [("1 线程", r) for r in sel if "_t1_" in r["tag"]] + \
        [("2 线程", r) for r in sel if "_t2_" in r["tag"]] + \
        [("4 线程", r) for r in sel if "_t4_" in r["tag"]]
ax.plot([n for n, _ in names], [r["detP50"] for _, r in names], "o-",
        color="#2b6cb0", label="检测 P50")
ax.set_ylabel("检测 P50（ms）")
ax2 = ax.twinx()
ax2.bar([n for n, _ in names], [r["cpuPct"] for _, r in names], alpha=0.25,
        color="#c53030", width=0.45, label="进程 CPU%")
ax2.set_ylabel("进程 CPU 占用（%）")
ax.set_title("线程数 1→2→4：延迟与 CPU 的边际收益（FP32/CPU/双进程/320）", fontsize=11)
ax.set_ylim(0, max(r["detP50"] for _, r in names) * 1.45)
ax2.set_ylim(0, max(r["cpuPct"] for _, r in names) * 1.45)
for x0, (_, r) in enumerate(names):
    ax.annotate(f'{r["detP50"]:.0f}ms / {r["cpuPct"]:.0f}%',
                (x0, r["detP50"]), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=9, color="#2b6cb0")
ax.grid(axis="y", alpha=0.25, linestyle="--")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_threads.png"), dpi=170)
plt.close(fig)

# 图3：单进程 vs 双进程（延迟 / 内存）
pair = [r for r in rows if "det320" in r["tag"] and "fp32" in r["tag"] and "_t4_" in r["tag"] and "_cpu_" in r["tag"]]
pair.sort(key=lambda r: "1proc" in r["tag"])
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
ax = axes[0]
xs = ["双进程\n(Binder IPC)", "单进程\n(本地直调)"]
det = [r["detP50"] for r in pair]
emb = [r["embP50"] for r in pair]
ax.bar([i - 0.18 for i in range(2)], det, width=0.34, label="检测 P50", color="#2b6cb0")
ax.bar([i + 0.18 for i in range(2)], emb, width=0.34, label="识别 P50", color="#2f855a")
ax.set_xticks(range(2))
ax.set_xticklabels(xs)
ax.set_ylabel("单次推理延迟（ms）")
ax.set_title("延迟：省掉一次 Binder 往返")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.25, linestyle="--")
for i, (d, e) in enumerate(zip(det, emb)):
    ax.text(i - 0.18, d, f"{d:.0f}", ha="center", va="bottom", fontsize=9)
    ax.text(i + 0.18, e, f"{e:.0f}", ha="center", va="bottom", fontsize=9)

ax = axes[1]
main = [r["rssMainKB"] / 1024 for r in pair]
ai = [max(r["rssAiKB"], 0) / 1024 for r in pair]
ax.bar(xs, main, label="主进程 RSS", color="#2b6cb0")
ax.bar(xs, ai, bottom=main, label=":ai 进程 RSS", color="#b7791f")
ax.set_ylabel("常驻内存（MB）")
ax.set_title("内存：合并进程后主进程独自承担")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.25, linestyle="--")
for i, (m_, a_) in enumerate(zip(main, ai)):
    ax.text(i, m_ + a_ + 8, f"{m_ + a_:.0f}MB", ha="center", fontsize=9)
fig.suptitle("单进程 vs 双进程：延迟与内存的取舍（FP32/4 线程/CPU/320）", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_proc.png"), dpi=170)
plt.close(fig)

# 图4：NNAPI 的真实代价（对数坐标）
fig, ax = plt.subplots(figsize=(7.8, 4.4))
nn = [r for r in rows if "nnapi" in r["tag"]]
cp = [r for r in rows if "_cpu_" in r["tag"] and "2proc" in r["tag"] and "det320" in r["tag"]]
items = []
for q in ("fp32", "int8"):
    c = [r for r in cp if r["tag"].startswith(q)][0]
    n = [r for r in nn if r["tag"].startswith(q)][0]
    items.append((f"{q} CPU", c["detP50"], c["embP50"]))
    items.append((f"{q} NNAPI", n["detP50"], n["embP50"]))
import numpy as np
xx = np.arange(len(items))
ax.bar(xx - 0.19, [i[1] for i in items], width=0.38, label="检测（SCRFD）",
       color="#2b6cb0")
ax.bar(xx + 0.19, [i[2] for i in items], width=0.38, label="识别（EdgeFace）",
       color="#2f855a")
ax.set_yscale("log")
ax.set_xticks(xx)
ax.set_xticklabels([i[0] for i in items], fontsize=9)
ax.set_ylabel("P50 延迟（ms，对数轴）")
ax.set_title("NNAPI 的代价：检测略快，识别慢 20~35 倍（算子回落 + 跨 EP 搬运）", fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.25, linestyle="--", which="both")
for x0, it in enumerate(items):
    ax.text(x0 - 0.19, it[1] * 1.06, f"{it[1]:.0f}", ha="center", fontsize=8)
    ax.text(x0 + 0.19, it[2] * 1.06, f"{it[2]:.0f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_nnapi.png"), dpi=170)
plt.close(fig)

# 图5：输入尺寸与量化的收益
fig, ax = plt.subplots(figsize=(7.6, 4.2))
sizes = []
for q in ("fp32", "int8"):
    for sz, tag in (("160", f"{q}_t4_cpu_2proc_q1_det160_skip2"),
                    ("320", f"{q}_t4_cpu_2proc_q1_det320_skip2")):
        r = [x for x in rows if x["tag"] == tag][0]
        sizes.append((f"{q}\n{sz}×{sz}", r["detP50"], float(r["topScore"])))
xx = np.arange(len(sizes))
bars = ax.bar(xx, [s[1] for s in sizes], color=["#90cdf4", "#2b6cb0", "#9ae6b4", "#2f855a"],
              width=0.55)
ax.set_xticks(xx)
ax.set_xticklabels([s[0] for s in sizes])
ax.set_ylabel("检测 P50（ms）")
ax.set_title("输入尺寸 320→160 带来 3.8 倍加速，动态量化反而变慢", fontsize=11)
for b, s in zip(bars, sizes):
    ax.text(b.get_x() + b.get_width() / 2, s[1], f"{s[1]:.0f}ms\n置信度 {s[2]:.3f}",
            ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, max(s[1] for s in sizes) * 1.45)
ax.grid(axis="y", alpha=0.25, linestyle="--")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_size_quant.png"), dpi=170)
plt.close(fig)

print("生成：")
for f in sorted(os.listdir(OUT)):
    print(" ", f)

