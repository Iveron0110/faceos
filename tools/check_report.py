import docx
p = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统综合实验报告.docx"
d = docx.Document(p)
for ti, tb in enumerate(d.tables[:3]):
    print(f"表{ti}:")
    for r in tb.rows:
        print("  ", [c.text.strip()[:40] for c in r.cells])
print("\n标题段：")
for i, par in enumerate(d.paragraphs[:20]):
    if par.text.strip():
        print(i, par.text.strip()[:60])
