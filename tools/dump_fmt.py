import docx
from docx.shared import Pt
p = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统第四次实验报告.docx"
d = docx.Document(p)
for i in (19, 33, 44, 46, 47):
    par = d.paragraphs[i]
    pf = par.paragraph_format
    print(f"--- 段{i} style={par.style.name} align={par.alignment} "
          f"first_line={pf.first_line_indent} line={pf.line_spacing} before={pf.space_before} after={pf.space_after}")
    for run in par.runs[:2]:
        print("   run:", repr(run.text[:20]), run.font.name, run.font.size,
              "bold=", run.bold, "east=", run._element.rPr.rFonts.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia') if run._element.rPr is not None and run._element.rPr.rFonts is not None else None)
st = d.styles["Normal"]
print("Normal:", st.font.name, st.font.size, st.paragraph_format.line_spacing)
