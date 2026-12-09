import docx, zipfile
p = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统综合实验报告.docx"
d = docx.Document(p)
print("inline_shapes:", len(d.inline_shapes))
for s in d.inline_shapes:
    print("  ", s.width.cm.__round__(1), "x", s.height.cm.__round__(1))
with zipfile.ZipFile(p) as z:
    media = [n for n in z.namelist() if n.startswith("word/media/")]
    print("media files:", len(media))
print("总字数约：", sum(len(x.text) for x in d.paragraphs))
