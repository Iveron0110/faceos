# -*- coding: utf-8 -*-
"""生成《操作系统》综合实验报告（沿用第四次实验报告的封面与正文样式）。

封面与样式直接从第四次报告复制，正文全部重写：清空模板正文段落，再按同样字体
（正文仿宋小四、1.5 倍行距、首行缩进 2 字符；一级标题宋体四号加粗）追加内容。
"""
import os
import shutil

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

SRC = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统第四次实验报告.docx"
DST = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统综合实验报告.docx"

FIG = r"D:\AndroidProject\figs"
CAP = r"D:\AndroidProject\cap4"
ROOT = r"D:\AndroidProject"

BODY_FONT = "仿宋"
HEAD_FONT = "宋体"
BODY_SIZE = 12          # 小四
CAP_SIZE = 10.5         # 五号


def style_run(run, size=BODY_SIZE, bold=False, font=BODY_FONT):
    run.font.size = Pt(size)
    run.bold = bold
    run.font.name = font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), font)
    rfonts.set(qn("w:ascii"), font)
    rfonts.set(qn("w:hAnsi"), font)


def para(doc, text, indent=True, align=None, size=BODY_SIZE, bold=False,
         font=BODY_FONT, space_after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    style_run(run, size=size, bold=bold, font=font)
    return p


def h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    style_run(run, size=14, bold=True, font=HEAD_FONT)
    return p


def h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(4)
    run = p.add_run(text)
    style_run(run, size=12, bold=True, font=BODY_FONT)
    return p


def figure(doc, path, caption, width_cm=14.5):
    doc.add_picture(path, width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(caption)
    style_run(run, size=CAP_SIZE)


def table(doc, header, rows, caption=None, widths=None, font_size=9):
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.5
        run = p.add_run(caption)
        style_run(run, size=CAP_SIZE)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        style_run(r, size=font_size, bold=True, font=HEAD_FONT)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            style_run(r, size=font_size, font=BODY_FONT)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


# ---------- 1. 复制模板，清空正文 ----------
shutil.copyfile(SRC, DST)
doc = docx.Document(DST)

# 封面表格改文字
t0 = doc.tables[0]
t0.rows[0].cells[1].paragraphs[0].runs[0].text = "综合"
t0.rows[0].cells[3].paragraphs[0].runs[0].text = (
    "进程与IPC、线程调度、信号量与背压、I/O事件链——"
    "Android 端人脸检测/识别/活体系统的操作系统机制实现"
)
t2 = doc.tables[2]
for cell, txt in zip(t2.rows[0].cells, ["2026", "年", "12", "月", "2", "日"]):
    # 直接改 cell.text 会重建 run，避免原单元格里多个 run 拼接出 "20266" 这种串
    cell.text = txt

# 删除正文段落（保留封面 18 段与三张表）
body = doc.element.body
for p in list(doc.paragraphs[18:]):
    p._element.getparent().remove(p._element)

# ---------- 2. 正文 ----------
h1(doc, "一、实验目的")
para(doc, "（1）把课堂上讲的进程管理落到真实系统上：让推理服务跑在独立进程，用 Binder/AIDL 与 UI 进程通信，并用 PID 与日志证明两个进程确实隔离、互不拖累。")
para(doc, "（2）观察线程数量与 CPU 占用、单次延迟之间的关系，理解“并行度不是越大越好”，并用可复现的参数矩阵量化边际收益。")
para(doc, "（3）用信号量（Semaphore）在“相机生产者—推理消费者”之间建立有界缓冲，实测不同在途许可数下的排队延迟、丢帧率与帧率，理解背压的意义。")
para(doc, "（4）用 atrace 抓取一次“采集→预处理→跨进程推理→回传→绘制”的完整事件链，给出各段耗时占比。")
para(doc, "（5）从模型侧（INT8 量化、输入分辨率、执行后端）和系统侧（进程形态、线程配置、I/O 链路）做优化，并给出优化前后的对照数据。")

h1(doc, "二、实验原理")
h2(doc, "2.1 双进程与 Binder IPC")
para(doc, "Android 的应用进程是 Linux 进程，拥有独立的虚拟地址空间。把 ONNX Runtime 会话放在 android:process=\":ai\" 的 Service 里，UI 进程（:main）只负责采集与绘制，两者通过 Binder 通信。Binder 是内核里的一个字符设备驱动，一次调用由内核完成“把参数从发送方用户空间拷到内核缓冲区、再拷到接收方用户空间”的数据搬运，因此单次事务有固定开销（本机实测约 1~3ms），但换来的是地址空间隔离：推理侧抛异常、OOM 被回收，都不会直接把 UI 拖死。")
para(doc, "跨进程还有一条容易被忽略的约束：SharedPreferences 是“进程内对象 + 文件”的模型，两个进程各持一份内存副本，主进程 save() 之后 :ai 读到的仍是旧值。所以本实验把配置改成由主进程经 Binder 显式下发（configure(String)），服务端据此重建会话。")

h2(doc, "2.2 线程与 CPU 调度")
para(doc, "ONNX Runtime 的 intra-op 线程池决定单个算子内部的并行度。线程数增加会同时抬高两点：一是可并行的计算被切得更细，墙钟时间下降；二是线程创建/同步/上下文切换的固定成本上升，且更容易和 UI 线程、RenderThread 争抢同一组大核。因此存在一个“收益饱和点”，需要用数据找出来，而不是凭感觉设成 4 或 8。")

h2(doc, "2.3 信号量与生产者-消费者背压")
para(doc, "相机以约 30fps 产帧，推理单帧要 20~40ms，生产快于消费。若不加约束，任务会在队列里无限堆积：表面上“一帧都没丢”，实际端到端延迟越拉越长，内存也随队列增长。本实验用 Semaphore 做在途任务数上限：拿不到许可就丢弃当前帧（丢帧计数 +1），保证屏幕上看到的永远是最新的画面。许可在 finally 中释放，异常路径也不会泄漏。")

h2(doc, "2.4 摄像头 I/O 事件链与 atrace")
para(doc, "CameraX 的 ImageAnalysis 默认使用 STRATEGY_KEEP_ONLY_LATEST，等价于容量为 1 的环形缓冲：消费者没取走旧帧时新帧覆盖旧帧。一帧的完整路径是：sensor 出图→ImageReader 就绪→analyzer 线程回调→RGBA 拷贝成 Bitmap→缩放成模型输入→Binder 调用→推理→回传→Canvas 绘制。用 Trace.beginSection 在关键节点埋点，再用 atrace 抓取，就能把这条链的每一段量化。")

h2(doc, "2.5 动态量化的原理与局限")
para(doc, "PyTorch 的 quantize_dynamic 只把权重从 FP32 转成 INT8，激活值在运行时动态量化，输入输出仍是 float32，因此 Android 侧代码零改动。它的收益取决于目标平台是否有 int8 GEMM 的优化内核：x86 上有 VNNI/AVX512，ARM 上通用 CPU 往往没有对应内核，反而要多付“量化—反量化”的转换开销。这一点在本实验的真机数据里得到了直接验证。")

h1(doc, "三、实验设备")
para(doc, "真机：OPPO Reno12（PJV110），联发科天玑 8250 星速版（4×Cortex-A78 + 4×Cortex-A55，无独立 NPU 直通），Android 14 / ColorOS 14.1，8GB 内存。")
para(doc, "开发机：Windows 11，Android Studio（AGP 9.5.1、Gradle 9.6.0、Kotlin 2.2.10），JDK 21，Android SDK 37；CameraX 1.6.2、ONNX Runtime for Android 1.32.0。")
para(doc, "模型转换与校验：Python 3.13.18，PyTorch 2.15.0、torchvision 0.29.2、timm 1.0.31、onnxruntime、Pillow。")
para(doc, "调试：adb 无线调试（TCP），atrace/systrace 文本输出，/proc 采样（自写 ProcSampler 读 /proc/<pid>/stat 与 status）。")

h1(doc, "四、实验内容")
h2(doc, "4.1 三模型与工程结构")
para(doc, "检测用 SCRFD-500M-KPS（输入 320×320，输出 3 个 stride 的置信度、框偏移与 5 个关键点）；识别用 EdgeFace-XXS（112×112，输出 512 维嵌入，L2 归一化后点积比对，阈值 0.35）；活体用 MiniFASNetV2（80×80，3 类 softmax，本模型真人对应下标为 2，不是官方示例常写的 1——这一处若写错，真人会被判成攻击）。三个模型全部离线打包在 assets 里，不联网。")
para(doc, "工程分四层：camera（采集）、infer（预处理/三模型/对齐/比对）、ipc（AIDL 接口与两种引擎实现）、ui（Compose 界面与调试页）。推理侧既可以跑在 :ai 进程（RemoteEngine），也可以在同进程直调（LocalEngine），由配置决定，这是“进程与 IPC”对照实验的两组。")

h2(doc, "4.2 双进程架构与 AIDL 接口")
para(doc, "IFaceInfer 暴露五个方法：detect / embed / liveness / configure / servicePid / modelLoadMs / provider / crashForTest。三个推理方法的输入统一为“CHW 三平面字节”（长度 3·S·S，值域 0..255），归一化放到服务端与喂张量合并成一次遍历：byte[] 过 Binder 的体积只有 float[] 的四分之一，30fps 下这个差别直接决定事务是否超时。")
para(doc, "configure(String) 是这次实验里“踩出来”的接口。最初服务端用 by lazy 自己读 SharedPreferences，结果主进程把检测尺寸从 320 改成 640 后，:ai 仍按 320 建会话，主进程送来的 640 帧长度校验直接失败，函数返回空数组，界面表现为“画面里明明有脸却检测 0 张”。日志里能直接看到 Binder 大事务（1228892 字节）与长度校验失败的告警。改成主进程显式下发配置、服务端比对后重建会话，问题消失。")

h2(doc, "4.3 线程执行器与调度策略")
para(doc, "主进程的相机回调跑在单线程 Executor 上（不与 UI 线程共用），推理请求经 RemoteEngine 内的单线程 worker 发出，保证 Binder 调用的顺序性；:ai 进程内建模放在具名线程 infer-warmup 上，并把线程优先级提到 THREAD_PRIORITY_DISPLAY，避免在 binder 线程里建会话导致 ORT 的 worker 线程名全部变成 binder:xxx_n，调试页无法分辨是谁在算。")
para(doc, "ONNX Runtime 的 intra-op 线程数做成可配置（1/2/4），用于量化“线程数—延迟—CPU”的三角关系。")

h2(doc, "4.4 信号量限流与背压")
para(doc, "FrameGate 用公平模式的 Semaphore 限制在途推理数。tryEnter() 拿不到许可立即返回 false，调用方把该帧计为丢弃；exit() 在 finally 中调用，保证推理抛异常时许可也能归还。在途许可数做成配置项（0 表示不限流、1 表示严格串行、4 表示允许四个请求同时在途），用于对照。")
para(doc, "这里修掉了一个语义 bug：最初把“不限流”实现成 Semaphore(0)，结果一个许可都拿不到，所有帧被丢弃、界面完全不动——语义正好相反。正确做法是让 0 走“直通”分支，tryEnter 恒为 true、不计数。调试页对 -1 的许可数显示为“不限”。")

h2(doc, "4.5 摄像头 I/O 链路与 Trace 埋点")
para(doc, "分析流分辨率 1280×960，输出格式 RGBA_8888（省掉 YUV→RGB 的逐帧转换）。埋点五段：FaceOS/cam-frame（一帧回调全程）、FaceOS/preprocess（缩放+CHW 排布）、FaceOS/binder-call（跨进程往返）、FaceOS/infer-service（服务端全程）、FaceOS/ort-run（纯 Session.run）。抓取用 atrace 的文本输出，再用脚本解析成“次数/平均/P50/P95/最大”的表格与时间线图。")

h2(doc, "4.6 参数化配置与无人值守基准跑批")
para(doc, "把所有可变量收敛成一条配置串：{fp32|int8}_{t线程}_{cpu|nnapi}_{1proc|2proc}_q{在途许可}_det{尺寸}_skip{跳帧}，例如 int8_t4_cpu_2proc_q1_det320_skip2。配置从 SharedPreferences 读，可被 am start 的 intent 覆盖，因此同一份 APK 在同一台机器上就能跑完整张矩阵，不必反复编译安装。")
para(doc, "BenchRunner 用一张固定人脸图（640×480，真人正脸）各跑 50 次检测/识别/活体，预热 5 次，逐次写 CSV，并按 /proc 采样两进程的 CPU 与 VmRSS。这样单组数据可复现、可比较，也避免“换个场景数字就变”。")

h2(doc, "4.7 模型侧优化：INT8 动态量化")
para(doc, "用 quantize_dynamic 把三个模型量化成 INT8（EdgeFace 用 QInt8 per-channel，其余 per-tensor），体积从 9.4MB 降到 3.9MB。精度校验在 PC 上做：SCRFD 框 IoU 0.9799、置信度差 0.0015；MiniFASNet 真人概率 99.39%→99.72%；EdgeFace 的 embedding 与 FP32 余弦相似度 0.916（per-tensor 时只有 0.827）。0.916 意味着 INT8 与 FP32 的特征不能混用，切换量化档位必须重建人脸库——这条限制写进了 README 和界面提示。")

h2(doc, "4.8 系统侧优化：把帧旋转交给 CameraX")
para(doc, "最初每帧在主进程做三次全尺寸 Bitmap 操作：建 1280×960 位图并拷贝像素、按 rowStride 裁掉行填充、再按 sensor 角度旋转。实测“预处理”一项稳定在 30~40ms，比推理本身（19ms）还大，是端到端帧率的真正瓶颈。")
para(doc, "打开 ImageAnalysis 的 setOutputImageRotationEnabled(true) 之后，CameraX 在内部把帧转正，rotationDegrees 恒为 0，主进程只剩“裁剪 + 降采样到 320”两步，预处理降到 4~7ms。这一步不改任何算法、不影响检测坐标（人脸框仍然与预览严丝合缝），属于纯工程优化。")

h2(doc, "4.9 故障注入与自动重连")
para(doc, "非 root 的 shell 对 app 进程没有信号权限（实测 kill 报 Operation not permitted），因此增加一个 crashForTest() 接口，由服务自己执行 Process.killProcess(myPid)，精确模拟“:ai 被低内存杀手回收”。主进程侧用 IBinder.DeathRecipient 监听连接失效，300ms 后重新 bind，界面在此期间显示“推理服务未就绪（原因），正在重连…”。")

h1(doc, "五、实验结果及分析")
h2(doc, "5.1 三模型基线与 11 组参数矩阵")
para(doc, "以 fp32 / 4 线程 / CPU / 双进程 / 320 输入为基线，检测 P50 19ms、识别 6ms、活体 3ms，两进程合计常驻内存 472MB。11 组配置的完整结果见图1与表1。")
figure(doc, os.path.join(FIG, "fig1_latency_matrix.png"),
       "图1 11 组参数配置下三模型的单次推理延迟（P50）", 15.5)
table(doc,
      ["配置", "检测P50/P95", "识别P50", "活体P50", "CPU%", "主RSS", "AI RSS", "加载ms"],
      [
          ["fp32·4t·CPU·双·320", "19/31", "6", "3", "360.2", "242MB", "230MB", "43"],
          ["int8·4t·CPU·双·320", "26/32", "7", "6", "385.4", "238MB", "222MB", "56"],
          ["fp32·1t·CPU·双·320", "29/34", "18", "20", "111.5", "244MB", "221MB", "33"],
          ["fp32·2t·CPU·双·320", "20/26", "9", "4", "205.5", "239MB", "223MB", "38"],
          ["int8·2t·CPU·双·320", "27/33", "8", "6", "199.8", "241MB", "221MB", "48"],
          ["fp32·4t·NNAPI·双·320", "17/22", "139", "3", "296.6", "243MB", "239MB", "45"],
          ["int8·4t·NNAPI·双·320", "45/59", "244", "29", "334.5", "240MB", "226MB", "84"],
          ["fp32·4t·CPU·单·320", "14/22", "4", "2", "390.9", "319MB", "—", "192"],
          ["int8·4t·CPU·单·320", "21/26", "5", "5", "383.6", "412MB", "—", "239"],
          ["fp32·4t·CPU·双·160", "5/8", "6", "3", "364.7", "241MB", "313MB", "37"],
          ["int8·4t·CPU·双·160", "9/12", "7", "6", "371.8", "237MB", "289MB", "53"],
      ],
      caption="表1 11 组参数配置的三模型延迟与资源占用（单位：ms / % / MB）",
      font_size=8)

h2(doc, "5.2 线程数：1→2 收益巨大，2→4 基本饱和")
para(doc, "固定 FP32/CPU/双进程/320，只改 intra-op 线程数：1 线程检测 29ms、识别 18ms、活体 20ms，进程 CPU 111%；2 线程检测 20ms（-31%）、识别 9ms（-50%），CPU 206%；4 线程检测 19ms（相对 2 线程只再快 1ms，-5%），CPU 却涨到 360%。")
para(doc, "结论很清楚：这颗 8 核（4 大 + 4 小）的 SoC 上，检测模型的并行收益在第 2 个线程附近就吃满了，再往上加只是把 CPU 从 2 核烧到 3.6 核，换 1ms 的延迟。考虑到手机还要同时跑相机流、渲染和系统服务，生产配置取 2 线程更合理；这也是“参数要调，但要有数据支撑”的直接例子。")
figure(doc, os.path.join(FIG, "fig2_threads.png"),
       "图2 线程数对检测延迟与 CPU 占用的影响", 13.5)

h2(doc, "5.3 单进程 vs 双进程：省一次 Binder 往返，多背一份内存")
para(doc, "同样是 FP32/4 线程/320，单进程检测 14ms、识别 4ms，比双进程（19ms / 6ms）快 5ms 与 2ms，正好对上一次 Binder 往返的固定开销；端到端实时链路上单进程往返 37ms、13fps，双进程 53ms、9fps。")
para(doc, "代价在内存与隔离性：双进程是主 242MB + :ai 230MB，单进程把两者合并后主进程独自涨到 319MB（INT8 下更是 412MB），界面进程的堆压力明显变大；更关键的是失去了故障隔离——推理侧一旦 OOM，整个 App 一起死。所以最终选择双进程作为交付形态，单进程保留为对照配置（q1 单进程的加载耗时也从 43ms 涨到 192ms，因为要在 UI 进程里串行建三个会话）。")
figure(doc, os.path.join(FIG, "fig3_proc.png"),
       "图3 单进程与双进程的延迟、内存对照", 15)

h2(doc, "5.4 信号量与背压：许可不是越多越好")
para(doc, "在实时链路上固定 FP32/CPU/双进程/320，只改在途许可数，结果见表2。")
table(doc,
      ["在途许可", "Semaphore 剩余", "丢帧", "往返", "P50", "帧率", "主/AI 内存"],
      [
          ["0（不限流）", "不限", "0", "—", "—", "—", "293 / 223MB"],
          ["1（严格串行）", "1", "0", "53ms", "28ms", "9fps", "287 / 219MB"],
          ["4", "4", "0", "68ms", "32ms", "7fps", "300 / 220MB"],
      ],
      caption="表2 不同在途许可数下的实时链路表现（q0 组因系统通知遮挡未取到帧率）",
      font_size=9)
para(doc, "把许可从 1 放宽到 4，往返从 53ms 涨到 68ms、帧率反而从 9fps 掉到 7fps。原因在于四个请求会同时进入 :ai，抢同一个 ONNX Runtime 会话的内部线程池，锁竞争与上下文切换把并行收益吃掉了——这正说明“限流不是为了限制性能，而是为了让延迟可预期”。也说明无界（q0）在这个场景里没有收益：推理线程就一条，队列再长也只是把延迟推高、把内存吃掉，屏幕上看到的还是旧帧。")
para(doc, "由于相机侧本身是 STRATEGY_KEEP_ONLY_LATEST（容量 1），实际丢帧发生在“上一帧还在算、新帧已经到”的时刻。许可为 1 时丢帧数为 0，是因为 analyze 回调本身是串行的、且检测做了隔帧（skip2），生产速率已被压到消费能力之下。")

h2(doc, "5.5 执行后端：NNAPI 在这台机器上是负优化")
para(doc, "把检测会话切到 NNAPI，检测从 19ms 降到 17ms（-11%），看起来有效；但同一个会话切到识别模型后，识别从 6ms 涨到 139ms（23 倍），活体在 INT8 下也从 6ms 涨到 29ms。原因是 EdgeFace 的算子（大量 reshape/transpose/归一化）在 NNAPI 上没有对应实现，被拆成“NNAPI 算一段、CPU 算一段”，每次切换都要在两个执行提供者之间搬运整块张量。")
para(doc, "所以最终交付不启用 NNAPI，把它作为“已验证但不采用”的对照项写进报告：加速器的收益取决于算子覆盖率，不是“开了就快”。")
figure(doc, os.path.join(FIG, "fig4_nnapi.png"),
       "图4 NNAPI 与 CPU 的检测/识别延迟对比（对数轴）", 13.5)

h2(doc, "5.6 输入尺寸与量化：一个是真收益，一个是负结果")
para(doc, "检测输入从 320 降到 160，检测 P50 从 19ms 降到 5ms（3.8 倍），置信度从 0.886 只掉到 0.870；INT8 版本同样从 26ms 降到 9ms。这条优化在实际链路上同样成立：把 det160 + 双进程 + skip2 跑起来，端到端能到 30fps 以上。代价是小脸检出率下降，属于“看得清脸”与“看得见远处”的取舍。")
para(doc, "INT8 动态量化在 PC 上精度几乎无损，真机上却全面变慢：检测 19→26ms、识别 6→7ms、加载 43→56ms。原因是 ARM 通用核没有 int8 GEMM 的优化内核，动态量化只是把权重压小，运行时要额外做“反量化—计算—再量化”，反而多了一遍访存。这是一个很有价值的负结果：量化省的是体积和带宽，不等于省时间；要真正加速必须走 NNAPI/QNN 这类带 int8 内核的路径（而本机的 NNAPI 又因算子覆盖不足而不可用）。")
figure(doc, os.path.join(FIG, "fig5_size_quant.png"),
       "图5 输入尺寸与量化档位对检测延迟的影响", 13.5)
para(doc, "另外做了一次输入尺寸扫描（128~640，步长 32）：模型在 128~512 都能正常检出（置信度 0.70~0.89），唯独 640 退化到 0.19。原因是这张基准图在 640 输入下人脸已占约 250 像素，超出了这个 500M 小模型的 anchor 尺度上限——ONNX 的输入维度是动态的，但不代表任意尺寸都“有效”。这一点决定了后续不再尝试 640，改用 160 做分辨率对照。")

h2(doc, "5.7 端到端实时链路：预处理优化的前后对照")
para(doc, "在真机上让人正对镜头，读界面顶部的实时统计。优化前（FP32/4 线程/双进程/320/q1）每帧预处理 30ms、往返 53ms、约 9fps；把旋转交给 CameraX 之后，同样配置预处理 7ms、往返 43ms、约 11fps；在途许可放到 4 时预处理 4ms、往返 30ms、约 16fps。")
table(doc,
      ["配置", "预处理", "往返", "P50", "帧率"],
      [
          ["FP32/4t/双/320/q1（优化前）", "30ms", "53ms", "28ms", "9fps"],
          ["FP32/4t/双/320/q1（优化后）", "7ms", "43ms", "32ms", "11fps"],
          ["FP32/4t/双/320/q4（优化后）", "4ms", "30ms", "33ms", "16fps"],
      ],
      caption="表3 系统侧优化前后的端到端实时指标",
      font_size=9)
figure(doc, os.path.join(CAP, "e2e_2proc.png"),
       "图6 优化前的实时链路（预处理 30ms、9fps，双进程）", 5.6)
figure(doc, os.path.join(CAP, "opt3_q1_after.png"),
       "图7 优化后的同一配置（预处理 7ms、11fps）", 5.6)
para(doc, "优化后瓶颈已经转移：预处理只剩 4~7ms，而 :ai 服务端仍是 30ms 上下，说明下一步该动的是模型本身（det160）而不是 I/O 链路。这也解释了为什么 det160 组能把帧率推到 30fps 以上——它同时削掉了预处理和推理两头的开销。")

h2(doc, "5.8 I/O 事件链：一次完整采集到显示的时序")
para(doc, "用 atrace 抓取稳态运行时的 90 帧，解析结果见表4与图8。")
table(doc,
      ["进程", "埋点段", "次数", "平均", "P50", "P95", "最大"],
      [
          ["主进程", "FaceOS/cam-frame", "89", "13.33ms", "12.9ms", "17.5ms", "19.1ms"],
          ["主进程", "FaceOS/preprocess", "90", "3.66ms", "3.3ms", "5.5ms", "6.1ms"],
          ["主进程", "FaceOS/binder-call", "90", "35.75ms", "35.1ms", "49.7ms", "57.9ms"],
          ["主进程", "FaceOS/overlay", "241", "0.02ms", "0.0ms", "0.0ms", "0.1ms"],
          ["AI 进程", "FaceOS/infer-service", "75", "29.39ms", "28.0ms", "43.5ms", "57.3ms"],
          ["AI 进程", "FaceOS/ort-run", "75", "17.21ms", "15.6ms", "29.7ms", "48.2ms"],
      ],
      caption="表4 单帧事件链各段耗时（320 输入、FP32、4 线程、双进程）",
      font_size=8.5)
para(doc, "把这条链读通：binder-call 平均 35.75ms，其中服务端 infer-service 占 29.39ms，差出的 6ms 就是 IPC 与调度开销（含主进程等待被调度的时间）；服务端内部 ort-run 只占 17.21ms，另外约 12ms 花在解码、NMS 与坐标还原上——这部分是纯 Kotlin 代码，也是后续可优化的地方。预处理只有 3.66ms（这一段只包了缩放与 CHW 排布，位图转换在段外，属于 5.7 节优化掉的那 25ms）。")
figure(doc, os.path.join(ROOT, "trace-chain.png"),
       "图8 单帧从采集到绘制的事件链时间线（atrace 实测）", 15.5)

h2(doc, "5.9 异常恢复：杀掉 :ai 进程后自动重连")
para(doc, "通过 crashForTest() 让 :ai 自杀，前后各截一张图。崩溃前主进程 24709、AI 24709；崩溃后界面提示重连，300ms 内自动重新 bind，AI 进程变成 24996，而主进程 PID 始终是 24675，人脸框、识别与活体结果全部恢复。系统日志里能看到 ActivityManager 连续两次 Start proc ... :ai for service，说明服务被重新拉起。")
figure(doc, os.path.join(CAP, "c0_before.png"),
       "图9 故障注入前：主进程 24675 / AI 进程 24709", 5.6)
figure(doc, os.path.join(CAP, "c2_recovered.png"),
       "图10 自动重连后：主进程仍为 24675，AI 进程已换成 24996", 5.6)
para(doc, "这组截图已经把“进程隔离”讲清楚了：UI 进程全程没重启，推理进程死了一次又活过来，用户看到的只是一瞬间的“正在重连”。如果这是单进程形态，结果就是整个 App 闪退。")

h2(doc, "5.10 遇到的问题与修复")
table(doc,
      ["现象", "根因", "修复"],
      [
          ["CSV 里 modelLoadMs 恒为 0",
           "RemoteEngine 在 bind 时把服务端耗时缓存成字段，那时会话还没建",
           "改成动态 getter，每次现查 proxy.modelLoadMs()"],
          ["切到 det640 后画面有脸却检测 0 张",
           "服务端自己读 SharedPreferences，跨进程不同步，仍按 320 建会话；帧长度校验失败直接返回空",
           "AIDL 增加 configure(String)，由主进程下发；服务端比对后丢弃旧会话并用具名线程重建"],
          ["了 inFlight=0 时界面完全不动",
           "“不限流”被实现成 Semaphore(0)，一个许可都拿不到，全部帧被丢弃",
           "permits<=0 走直通分支，tryEnter 恒真、exit 不释放，调试页显示“不限”"],
          ["整机断网 / adb 端口失效",
           "无线调试端口每次重开都会变；电脑自动连回校园网导致扫不到手机热点",
           "脚本内 Ensure-Device 先 connect 再 mdns 探测，失败则提示重开无线调试"],
          ["am start 带 cfg 不生效",
           "Activity 已在前台，intent 被投递给现有实例，onCreate 不再执行",
           "改用 am start -S（先 force stop 再启动）"],
          ["BASE 库换成 FP32 后识别成“陌生人”",
           "INT8 与 FP32 的 embedding 余弦只有 0.916，特征空间不一致",
           "切换量化档位必须重建人脸库；README 与界面提示中注明"],
      ],
      caption="表5 实验过程中定位并修复的问题",
      font_size=8.5)

h1(doc, "六、实验总结")
para(doc, "这次实验把操作系统课上讲的几个机制真正落到了一个能跑的应用里：推理服务跑在独立进程，用 Binder 与 UI 通信，用 PID 与死亡重连证明进程隔离；用可配置的 intra-op 线程数测出“2 线程就够”的饱和点；用 Semaphore 建立有界缓冲，并用数据说明“许可放宽反而更慢”；用 atrace 把一帧 35ms 的往返拆成 IPC 6ms、推理 29ms（其中 Session.run 17ms、后处理 12ms）。")
para(doc, "优化上得到两个方向相反但同样有价值的结论：模型侧，INT8 动态量化在这台 ARM 手机上全面变慢（检测 +37%），因为缺少 int8 内核；而输入尺寸从 320 降到 160 带来 3.8 倍加速，置信度只掉 0.016。系统侧，把帧旋转交给 CameraX 让预处理从 30ms 降到 4~7ms，端到端从 9fps 提到 16fps，且完全不影响检测精度。这些都是“先测量、再动手”的直接收益。")
para(doc, "过程中最深刻的一次教训是 SharedPreferences 跨进程不同步：界面显示“检测到 0 张脸”，日志里却能看到完整的 Binder 大事务，真正的原因藏在“服务端还在用旧尺寸建会话”里。定位这个问题让我理解了 Android 的进程模型不是“把类放到另一个进程里”这么简单，任何进程内的缓存都可能变成两个进程之间的裂缝。")
para(doc, "仍存在的不足：活体对屏幕翻拍的判别只在 1280×960 下测过一轮，还没有形成“真人/打印照片/屏幕视频”的三类对照；单帧后处理（解码 + NMS）占 12ms，尚未做向量化或提前退出优化；人脸库与量化档位强绑定，切换时需要重新录入，工程上应该给库加上模型指纹。这些会作为后续工作继续完善。")

doc.save(DST)
print("已生成：", DST)
print("段落数：", len(doc.paragraphs), "表格数：", len(doc.tables))

