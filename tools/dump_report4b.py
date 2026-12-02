import docx
p = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统第四次实验报告.docx"
d = docx.Document(p)
for ti, tb in enumerate(d.tables):
    print(f"--- 表{ti} {len(tb.rows)}x{len(tb.columns)} ---")
    for ri, r in enumerate(tb.rows):
        cells = []
        for c in r.cells:
            t = c.text.strip().replace("\n", "/")
            cells.append(t)
        print(ri, cells)
print("\n--- 前17段 ---")
for i, par in enumerate(d.paragraphs[:18]):
    print(i, repr(par.text), par.style.name, par.alignment,
          [(run.font.name, run.font.size.pt if run.font.size else None, run.bold) for run in par.runs][:3])
