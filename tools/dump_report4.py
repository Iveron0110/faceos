import docx
p = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统第四次实验报告.docx"
d = docx.Document(p)
print("=== 段落 (style | text) ===")
for i, par in enumerate(d.paragraphs[:70]):
    t = par.text.strip()
    if not t: continue
    print(f"{i:3d} [{par.style.name}] {t[:80]}")
print("\n=== 表格 ===")
for ti, tb in enumerate(d.tables):
    print(f"表{ti}: {len(tb.rows)}行 x {len(tb.columns)}列  style={tb.style.name if tb.style else None}")
    for r in tb.rows[:3]:
        print("   | " + " | ".join(c.text.strip()[:24] for c in r.cells))
    print()
print("=== 节 ===")
for s in d.sections:
    print(s.page_width.cm, s.page_height.cm, s.left_margin.cm, s.right_margin.cm, s.top_margin.cm, s.bottom_margin.cm)
