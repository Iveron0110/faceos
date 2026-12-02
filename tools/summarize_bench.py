# -*- coding: utf-8 -*-
"""把 bench_summary.csv 变成人能看的对照表（Markdown），并算出每组相对基线的变化。"""
import csv
import os
import sys
from collections import OrderedDict

DEFAULT = r"D:\AndroidProject\bench\bench_summary.csv"


def load(path):
    if not os.path.exists(path):
        print(f"找不到 {path}")
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def fmt(v, nd=1):
    return f"{v:.{nd}f}"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    rows = load(path)
    if not rows:
        return

    cols = ["tag", "provider", "detP50", "detP95", "embP50", "livP50",
            "cpuPct", "rssMainKB", "rssAiKB", "loadMs", "topScore", "realScore"]
    print("| 配置 | 后端 | 检测P50 | 检测P95 | 识别P50 | 活体P50 | CPU% | 主RSS | AI RSS | 加载ms | 最高分 | 真人 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        rss_a = r.get("rssAiKB", "-1")
        rss_a_s = "-" if num(rss_a, -1) < 0 else f"{num(rss_a)/1024:.0f}MB"
        print("| `{tag}` | {prov} | {d50}ms | {d95}ms | {e50}ms | {l50}ms | {cpu}% | {rm:.0f}MB | {ra} | {lm} | {ts} | {rs} |".format(
            tag=r["tag"], prov=r.get("provider", "?"),
            d50=fmt(num(r["detP50"])), d95=fmt(num(r["detP95"])),
            e50=fmt(num(r["embP50"])), l50=fmt(num(r["livP50"])),
            cpu=fmt(num(r["cpuPct"])),
            rm=num(r["rssMainKB"]) / 1024, ra=rss_a_s,
            lm=int(num(r["loadMs"])),
            ts=r.get("topScore", ""), rs=r.get("realScore", ""),
        ))

    # 相对基线的变化（以第一条为准）
    base = rows[0]
    print("\n相对基线 `%s` 的变化：" % base["tag"])
    print("| 配置 | 检测P50 | 识别P50 | CPU | AI进程RSS |")
    print("|---|---|---|---|---|")
    for r in rows[1:]:
        d = (num(r["detP50"]) - num(base["detP50"])) / max(num(base["detP50"]), 1e-6) * 100
        e = (num(r["embP50"]) - num(base["embP50"])) / max(num(base["embP50"]), 1e-6) * 100
        c = num(r["cpuPct"]) - num(base["cpuPct"])
        ra, rb = num(r["rssAiKB"], -1), num(base["rssAiKB"], -1)
        dr = "-" if (ra < 0 or rb < 0) else f"{(ra-rb)/1024:+.0f}MB"
        print(f"| `{r['tag']}` | {d:+.1f}% | {e:+.1f}% | {c:+.0f}pp | {dr} |")

    # 分组最优
    print("\n各类最优：")
    for key, label in [("detP50", "检测 P50"), ("embP50", "识别 P50"), ("livP50", "活体 P50"), ("cpuPct", "CPU")]:
        best = min(rows, key=lambda r: num(r[key]) if (key != "cpuPct" or num(r[key]) > 0) else 1e9)
        print(f"  {label:<8} {num(best[key]):8.1f}  ← {best['tag']}")


if __name__ == "__main__":
    main()
