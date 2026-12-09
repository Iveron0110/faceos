# -*- coding: utf-8 -*-
"""生成第 8 周答辩 PPT（16:9，18 页）。"""
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from PIL import Image

FIG = r"D:\AndroidProject\figs"
CAP = r"D:\AndroidProject\cap4"
ROOT = r"D:\AndroidProject"
OUT = r"D:\OneDrive\桌面\操作系统实验报告\实验报告\222024335032044-24级人工智能二班-贾晋国-操作系统综合实验答辩.pptx"

NAVY = RGBColor(0x14, 0x2A, 0x4A)
BLUE = RGBColor(0x2B, 0x6C, 0xB0)
ORANGE = RGBColor(0xC0, 0x56, 0x21)
GREY = RGBColor(0x4A, 0x55, 0x68)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

W = 13.333


def set_font(run, size=18, bold=False, color=GREY, font=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
    if ea is None:
        from lxml import etree
        ea = etree.SubElement(rPr, "{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
    ea.set("typeface", font)


def textbox(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """lines: [(text, size, bold, color, space_before)]"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    for i, item in enumerate(lines):
        text, size, bold, color = item[0], item[1], item[2], item[3]
        space = item[4] if len(item) > 4 else 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space:
            p.space_before = Pt(space)
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = text
        set_font(r, size, bold, color)
    return tb


def page(title, kicker=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(W), Inches(0.09))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    y = 0.38
    if kicker:
        textbox(s, 0.75, y, 11, 0.32, [(kicker, 12, True, ORANGE)])
        y += 0.42
    textbox(s, 0.75, y, 11.8, 0.6, [(title, 26, True, NAVY)])
    line = s.shapes.add_shape(1, Inches(0.75), Inches(y + 0.78), Inches(1.4), Inches(0.045))
    line.fill.solid()
    line.fill.fore_color.rgb = ORANGE
    line.line.fill.background()
    return s


def bullets(s, items, x=0.78, y=1.95, w=11.7, size=17, gap=9):
    lines = []
    for it in items:
        if isinstance(it, tuple):
            txt, sub = it
            lines.append((txt, size, True, NAVY, gap))
            for sline in sub:
                lines.append(("· " + sline, size - 2, False, GREY, 3))
        else:
            lines.append(("· " + it, size, False, GREY, gap))
    return textbox(s, x, y, w, 4.9, lines)


def pic_fit(s, path, x, y, max_w, max_h, center=True):
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    px = x + (max_w - w) / 2 if center else x
    py = y + (max_h - h) / 2 if center else y
    return s.shapes.add_picture(path, Inches(px), Inches(py), Inches(w), Inches(h))


def kpi(s, x, y, w, value, label, color=BLUE):
    box = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(1.25))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = RGBColor(0xDD, 0xE3, 0xEC)
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_top = Pt(8)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = value
    set_font(r, 26, True, color)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    set_font(r2, 11.5, False, GREY)


# ---------------- 1 封面 ----------------
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(W), Inches(7.5))
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
accent = s.shapes.add_shape(1, Inches(0.9), Inches(2.05), Inches(0.09), Inches(2.5))
accent.fill.solid()
accent.fill.fore_color.rgb = ORANGE
accent.line.fill.background()
textbox(s, 1.35, 2.0, 10.6, 2.6, [
    ("《操作系统》综合实验 · 第 8 周答辩", 15, False, RGBColor(0x9F, 0xC5, 0xE8)),
    ("Android 端人脸检测 / 识别 / 活体系统", 38, True, WHITE, 10),
    ("进程与 IPC · 线程调度 · 信号量背压 · I/O 事件链", 22, False, RGBColor(0xC9, 0xD8, 0xE8), 8),
])
textbox(s, 1.35, 5.55, 10.6, 1.0, [
    ("贾晋国  222024335032044 ｜ 人工智能学院 人工智能二班", 14, False, RGBColor(0x9F, 0xC5, 0xE8)),
    ("2026 年 12 月 ｜ OPPO Reno12（天玑 8250）· Android 14 · 全离线", 13, False, RGBColor(0x7A, 0x9A, 0xBC), 6),
])

# ---------------- 2 要求对照 ----------------
s = page("五项机制要求，逐条有实现、有数据", "实验要求 → 交付")
rows = [
    ("独立进程 + Binder IPC", "主进程 + :ai 推理 Service，AIDL 8 个方法", "PID 截图 / 死亡重连"),
    ("线程与 CPU 调度", "intra-op 1/2/4 线程可配，具名预热线程", "延迟与 CPU 对照曲线"),
    ("Semaphore 生产者-消费者", "FrameGate 有界在途许可，finally 释放", "q0/q1/q4 实测"),
    ("摄像头 I/O 事件链 + Trace", "5 段 atrace 埋点，脚本解析", "各段 P50/P95 表"),
    ("系统状态调试页", "/proc 采样 PID/TID/CPU/RSS/许可/丢帧", "真机截图"),
]
y = 1.95
s.shapes.add_shape(1, Inches(0.78), Inches(y), Inches(11.7), Inches(0.42)).fill.background()
hdr = s.shapes.add_shape(1, Inches(0.78), Inches(y), Inches(11.7), Inches(0.42))
hdr.fill.solid()
hdr.fill.fore_color.rgb = NAVY
hdr.line.fill.background()
textbox(s, 0.95, y + 0.07, 3.2, 0.3, [("要求", 13, True, WHITE)])
textbox(s, 4.35, y + 0.07, 5.0, 0.3, [("实现方式", 13, True, WHITE)])
textbox(s, 9.75, y + 0.07, 2.6, 0.3, [("证据", 13, True, WHITE)])
y += 0.42
for i, (a, b, c) in enumerate(rows):
    bgc = LIGHT if i % 2 == 0 else WHITE
    r = s.shapes.add_shape(1, Inches(0.78), Inches(y), Inches(11.7), Inches(0.78))
    r.fill.solid()
    r.fill.fore_color.rgb = bgc
    r.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    r.line.width = Pt(0.5)
    textbox(s, 0.95, y + 0.2, 3.3, 0.5, [(a, 13.5, True, NAVY)])
    textbox(s, 4.35, y + 0.2, 5.2, 0.5, [(b, 12.5, False, GREY)])
    textbox(s, 9.75, y + 0.2, 2.6, 0.5, [(c, 12, False, ORANGE)])
    y += 0.78

# ---------------- 3 架构 ----------------
s = page("系统架构：一条帧的三次跨层", "总体设计")
layers = [
    ("采集层", "CameraX ImageAnalysis 1280×960 RGBA_8888\nSTRATEGY_KEEP_ONLY_LATEST（容量 1 的环形缓冲）", BLUE),
    ("主进程 :main", "预处理（letterbox → CHW 字节）→ Binder 调用 → 坐标还原 → Canvas 绘制\nFrameGate 限流 / 识别每 6 帧 / 活体每 4 帧", ORANGE),
    ("推理进程 :ai", "SCRFD-500M-KPS（320）+ EdgeFace-XXS（112）+ MiniFASNetV2（80）\nONNX Runtime 1.32 / intra-op 线程可配", RGBColor(0x2F, 0x85, 0x5A)),
]
y = 1.95
for name, desc, color in layers:
    box = s.shapes.add_shape(1, Inches(1.1), Inches(y), Inches(11.1), Inches(1.15))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = color
    box.line.width = Pt(1.5)
    box.shadow.inherit = False
    tag = s.shapes.add_textbox(Inches(1.3), Inches(y + 0.12), Inches(2.2), Inches(0.9))
    tf = tag.text_frame
    tf.word_wrap = True
    r = tf.paragraphs[0].add_run()
    r.text = name
    set_font(r, 15, True, color)
    textbox(s, 3.6, y + 0.16, 8.3, 0.9, [(desc, 13, False, GREY)])
    y += 1.32
textbox(s, 1.1, 6.35, 11.1, 0.5, [
    ("单帧预算：预处理 4~7ms ｜ Binder 往返 30~43ms（服务端 29~40ms）｜ 端到端 11~16fps", 13, True, NAVY)
])

# ---------------- 4 三模型 ----------------
s = page("三个模型各自的分工与输入规格", "模型侧")
bullets(s, [
    ("SCRFD-500M-KPS —— 找脸", ["输入 320×320，输出 3 个 stride（8/16/32）的置信度 + 框偏移 + 5 关键点",
                              "实测 P50 19ms（FP32/4 线程）；降到 160 输入可到 5ms"]),
    ("EdgeFace-XXS —— 认人", ["112×112 → 512 维嵌入，L2 归一化后点积，阈值 0.35",
                            "人脸库落盘到应用私有目录 facebank.bin，重启后仍能匹配 ID-1"]),
    ("MiniFASNetV2 —— 防翻拍", ["80×80 → 3 类 softmax；本模型真人对应下标是 2，不是官方示例的 1（写错会把真人判成攻击）",
                             "真机真人置信度稳定 99%"]),
], size=16.5)
textbox(s, 0.78, 6.45, 11.7, 0.5, [
    ("三个模型全部打包在 assets，推理不联网；人脸特征只存在于应用私有目录，不上传。", 13, True, ORANGE)
])

# ---------------- 5 进程与 IPC ----------------
s = page("为什么拆两个进程：隔离比省那 5ms 更值钱", "进程管理与 Binder IPC")
bullets(s, [
    ("接口用 AIDL 定死，数据用 byte[] 而不是 float[]", [
        "CHW 三平面字节（3·S·S，0..255），体积只有 float[] 的 1/4；归一化挪到服务端与喂张量合并",
        "1280×960 的大帧走 Binder 实测单次事务 1.2MB 级，float[] 会直接触发事务超时"]),
    ("configure(String) 是踩出来的接口", [
        "最初服务端用 by lazy 自己读 SharedPreferences → 主进程改成 640 后 :ai 仍按 320 建会话",
        "帧长度校验失败 → 直接返回空数组 → 界面“明明有脸却检测 0 张”",
        "改成主进程唯一持有配置、Binder 下发；服务端比对后丢弃旧会话，在具名线程 infer-warmup 重建"]),
    ("故障注入：crashForTest()", [
        "非 root 的 shell 没有 kill app 进程的权限（实测 Operation not permitted）",
        "由服务自己 killProcess(myPid)，精确模拟被低内存杀手回收"]),
], size=15.5, gap=8)

# ---------------- 6 进程证据 ----------------
s = page("证据：推理进程死了一次，UI 进程从头到尾没动", "进程隔离与自愈")
pic_fit(s, os.path.join(CAP, "c0_before.png"), 0.85, 1.95, 4.2, 4.6)
pic_fit(s, os.path.join(CAP, "c2_recovered.png"), 5.4, 1.95, 4.2, 4.6)
textbox(s, 0.85, 6.7, 4.2, 0.4, [("崩溃前：主 24675 / AI 24709", 12, False, GREY)], align=PP_ALIGN.CENTER)
textbox(s, 5.4, 6.7, 4.2, 0.4, [("重连后：主 24675 / AI 24996", 12, False, ORANGE)], align=PP_ALIGN.CENTER)
textbox(s, 9.9, 2.1, 2.9, 4.4, [
    ("关键点", 14, True, NAVY),
    ("", 6, False, GREY),
    ("主进程 PID", 12, True, BLUE),
    ("两次截图完全一致", 12, False, GREY, 2),
    ("", 6, False, GREY),
    ("AI 进程 PID", 12, True, BLUE),
    ("24709 → 24996", 12, False, GREY, 2),
    ("", 6, False, GREY),
    ("恢复时间", 12, True, BLUE),
    ("300ms 内自动重新 bind", 12, False, GREY, 2),
    ("", 6, False, GREY),
    ("单进程会怎样", 12, True, ORANGE),
    ("整个 App 一起闪退", 12, False, GREY, 2),
])

# ---------------- 7 线程策略 ----------------
s = page("线程怎么摆：不抢 UI 的核，也不叫错名字", "线程与 CPU 调度")
bullets(s, [
    ("三条独立的线程", [
        "相机分析：单线程 Executor（不与 UI 共用），保证帧序",
        "Binder 调用：RemoteEngine 内单线程 worker，保证请求顺序",
        "建模：具名线程 infer-warmup，优先级 THREAD_PRIORITY_DISPLAY"]),
    ("为什么必须具名", [
        "Linux 线程名由创建者继承。若在 binder 线程里建会话，ORT 的 worker 全叫 binder:xxxx_n，调试页分不清谁在算",
        "具名之后调试页能直接看到 infer-warmup 三个 worker 各占 21~23%"]),
    ("为什么不在 onCreate 预热", [
        "模型尺寸与量化档位要等 configure() 下发才知道；提前按默认值建会话，配置一变就得推倒重建，白付一次冷启动"]),
], size=16, gap=10)

# ---------------- 8 线程数据 ----------------
s = page("线程数 1→2 收益巨大，2→4 只剩 1ms", "实测：延迟与 CPU 的边际收益")
pic_fit(s, os.path.join(FIG, "fig2_threads.png"), 0.75, 1.9, 7.4, 4.6)
kpi(s, 8.6, 2.0, 3.9, "29 → 20ms", "1→2 线程，检测 −31%")
kpi(s, 8.6, 3.45, 3.9, "20 → 19ms", "2→4 线程，只再快 5%")
kpi(s, 8.6, 4.9, 3.9, "206% → 360%", "同样的 1ms，多烧 1.5 个核", ORANGE)
textbox(s, 8.6, 6.3, 3.9, 0.6, [("生产配置取 2 线程：给相机流和渲染留出余量", 11.5, True, NAVY)])

# ---------------- 9 背压 ----------------
s = page("信号量不是越大越好：许可能放宽，延迟会跑掉", "Semaphore 与背压")
bullets(s, [
    ("FrameGate：有界在途许可，tryEnter 拿不到就丢帧，exit 放在 finally 里", [
        "丢帧是为了让屏幕上永远是“最新”，而不是把旧帧排队算完"]),
    ("修掉的语义 bug：把“不限流”写成 Semaphore(0)", [
        "结果一个许可都拿不到、全帧被丢，界面完全不动 —— 语义正好相反",
        "改成 permits≤0 走直通分支，调试页把 −1 显示为“不限”"]),
], x=0.78, y=1.95, w=11.7, size=16, gap=8)
data = [("在途许可", "剩余", "丢帧", "往返", "帧率"),
        ("0（不限）", "不限", "0", "—", "—"),
        ("1（串行）", "1", "0", "53ms", "9fps"),
        ("4", "4", "0", "68ms", "7fps")]
y = 4.55
for i, row in enumerate(data):
    xx = 0.9
    widths = [1.9, 1.5, 1.2, 1.7, 1.5]
    for j, cell in enumerate(row):
        bgc = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)
        box = s.shapes.add_shape(1, Inches(xx), Inches(y), Inches(widths[j]), Inches(0.5))
        box.fill.solid()
        box.fill.fore_color.rgb = bgc
        box.line.color.rgb = RGBColor(0xDD, 0xE3, 0xEC)
        box.line.width = Pt(0.5)
        tf = box.text_frame
        tf.margin_top = Pt(0)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = cell
        set_font(r, 12.5, i == 0, WHITE if i == 0 else GREY)
        xx += widths[j]
    y += 0.5
textbox(s, 9.2, 4.5, 3.3, 1.6, [
    ("许可 1→4：", 12.5, True, NAVY),
    ("往返 53→68ms，帧率 9→7fps", 12.5, False, GREY, 2),
    ("4 个请求抢同一个 ORT 会话的线程池，锁竞争把并行收益吃掉了", 11.5, False, ORANGE, 6),
])

# ---------------- 10 I/O 事件链 ----------------
s = page("一帧 35ms 的往返，被拆成看得见的六段", "I/O 事件链与 atrace")
pic_fit(s, os.path.join(ROOT, "trace-chain.png"), 0.75, 1.85, 7.6, 4.7)
tb = [
    ("cam-frame", "13.3ms"),
    ("preprocess", "3.7ms"),
    ("binder-call", "35.8ms"),
    ("infer-service", "29.4ms"),
    ("ort-run", "17.2ms"),
]
yy = 2.0
for name, val in tb:
    textbox(s, 8.7, yy, 2.3, 0.35, [(name, 12.5, False, GREY)])
    textbox(s, 10.9, yy, 1.6, 0.35, [(val, 12.5, True, BLUE)])
    yy += 0.52
textbox(s, 8.7, 4.75, 4.0, 1.9, [
    ("读法", 13, True, NAVY),
    ("binder-call 35.8ms 里，服务端占 29.4ms，差出的 6ms 是 IPC 与调度", 11.5, False, GREY, 3),
    ("服务端内部 ort-run 只占 17.2ms，另外 12ms 是解码 / NMS / 坐标还原 —— 后续优化点", 11.5, False, ORANGE, 4),
])

# ---------------- 11 量化 ----------------
s = page("量化省的是体积，不是时间", "模型侧优化 ①：INT8 动态量化")
pic_fit(s, os.path.join(FIG, "fig4_nnapi.png"), 0.6, 1.95, 6.6, 4.3)
bullets(s, [
    ("PC 上精度几乎无损", ["SCRFD 框 IoU 0.9799；MiniFASNet 真人 99.39%→99.72%"]),
    ("真机上全面变慢", ["检测 19→26ms（+37%），识别 6→7ms，加载 43→56ms"]),
    ("原因", ["ARM 通用核没有 int8 GEMM 内核，动态量化反而多一遍反量化访存"]),
    ("顺带的坑", ["EdgeFace 的 INT8 与 FP32 embedding 余弦只有 0.916 → 换档必须重建人脸库"]),
], x=7.35, y=1.9, w=5.4, size=13.5, gap=7)

# ---------------- 12 量化体积 ----------------
s = page("NNAPI：检测快 2ms，识别慢 23 倍", "模型侧优化 ②：执行后端")
pic_fit(s, os.path.join(FIG, "fig4_nnapi.png"), 0.6, 1.95, 6.6, 4.3)
bullets(s, [
    ("检测：19 → 17ms（−11%）", ["看起来有效"]),
    ("识别：6 → 139ms（23 倍）", ["EdgeFace 的 reshape/transpose 在 NNAPI 无实现，被切成两段"]),
    ("活体：6 → 29ms", ["每次切 EP 都要搬运整块张量"]),
    ("结论", ["最终交付不启用 NNAPI，作为“已验证但不采用”的对照写进报告"]),
], x=7.35, y=1.9, w=5.4, size=13.5, gap=7)

# ---------------- 13 尺寸 ----------------
s = page("320 → 160：3.8 倍加速，置信度只掉 0.016", "模型侧优化 ③：输入分辨率")
pic_fit(s, os.path.join(FIG, "fig5_size_quant.png"), 0.62, 1.9, 6.5, 4.4)
bullets(s, [
    ("13 组尺寸扫描（128~640）", ["128~512 都能正常检出（0.70~0.89）"]),
    ("只有 640 崩了", ["置信度掉到 0.19：脸上占 250px，超出 500M 小模型的 anchor 尺度上限",
                    "ONNX 输入维度是动态的，但不代表任意尺寸都有效"]),
    ("取舍", ["160 输入小脸检出率下降 —— “看得清脸”与“看得见远处”的取舍"]),
], x=7.3, y=1.9, w=5.4, size=13.5, gap=7)

# ---------------- 14 系统侧优化 ----------------
s = page("预处理 30ms → 4ms：把旋转还给 CameraX", "系统侧优化：I/O 链路")
bullets(s, [
    ("原来的每帧三次全尺寸操作（1280×960，各 ≈4.9MB）", [
        "建位图并拷像素 → 按 rowStride 裁行填充 → 按 sensor 角度旋转"]),
    ("setOutputImageRotationEnabled(true) 之后", [
        "CameraX 内部转正，rotationDegrees 恒为 0，主进程只剩“裁剪 + 降采样”"]),
], x=0.78, y=1.9, w=11.7, size=15.5, gap=7)
kpi(s, 1.5, 3.9, 2.7, "30ms → 7ms", "同配置预处理")
kpi(s, 4.5, 3.9, 2.7, "9 → 11fps", "同配置端到端")
kpi(s, 7.5, 3.9, 2.7, "4ms / 16fps", "q4 配置")
kpi(s, 10.5, 3.9, 2.3, "0 改动", "不影响检测坐标", ORANGE)
textbox(s, 1.5, 5.45, 11.2, 1.2, [
    ("优化后瓶颈已经转移：预处理只剩 4~7ms，:ai 服务端仍是 30ms 上下 —— 下一步该动模型，而不是 I/O。", 13.5, True, NAVY),
    ("这也解释了 det160 为什么能把帧率推到 30fps 以上：它同时削掉了预处理和推理两头。", 13, False, GREY, 6),
])

# ---------------- 15 矩阵总览 ----------------
s = page("11 组参数矩阵：一张图看清每个变量的代价", "综合对照")
pic_fit(s, os.path.join(FIG, "fig1_latency_matrix.png"), 0.5, 1.85, 12.3, 4.9)
textbox(s, 0.6, 6.85, 12.2, 0.4, [
    ("同一份 APK、同一台机器、同一张基准图各 50 次，配置由 intent 下发 —— 控制变量的做法本身也是实验的一部分", 11.5, False, GREY)
])

# ---------------- 16 单双进程 ----------------
s = page("单进程快 5ms，多背 77MB，还丢了隔离", "进程形态的取舍")
pic_fit(s, os.path.join(FIG, "fig3_proc.png"), 0.6, 1.9, 7.6, 4.5)
bullets(s, [
    ("延迟", ["检测 19→14ms，识别 6→4ms，正好对上一次 Binder 往返"]),
    ("内存", ["双进程 242+230MB；单进程合并后 319MB（INT8 下 412MB）"]),
    ("加载", ["冷启动 43ms → 192ms（UI 进程里串行建三个会话）"]),
    ("结论", ["交付形态选双进程；单进程保留为对照配置"]),
], x=8.4, y=1.9, w=4.4, size=13, gap=6)

# ---------------- 17 踩坑 ----------------
s = page("六个坑，每一个都能在日志里找到证据", "问题定位与修复")
items = [
    ("CSV 里模型加载耗时恒为 0", "bind 时缓存了还没算出来的值", "改成动态 getter"),
    ("切 640 后画面有脸却检测 0 张", "跨进程 SharedPreferences 不同步", "AIDL 下发 configure()"),
    ("inFlight=0 界面完全不动", "Semaphore(0) 一个许可都拿不到", "≤0 走直通分支"),
    ("am start 带配置不生效", "Activity 已在前台，onCreate 不再执行", "改用 am start -S"),
    ("adb 端口莫名其妙失效", "无线调试端口每次重开都变 / 电脑连回校园网", "脚本内 mdns 自动探测"),
    ("换 FP32 后识别成陌生人", "INT8 与 FP32 特征空间不一致（0.916）", "换档必须重建人脸库"),
]
y = 1.95
for i, (a, b, c) in enumerate(items):
    bgc = LIGHT if i % 2 == 0 else WHITE
    r = s.shapes.add_shape(1, Inches(0.78), Inches(y), Inches(11.7), Inches(0.72))
    r.fill.solid()
    r.fill.fore_color.rgb = bgc
    r.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    r.line.width = Pt(0.5)
    textbox(s, 0.95, y + 0.17, 4.2, 0.45, [(a, 12.5, True, NAVY)])
    textbox(s, 5.25, y + 0.17, 4.3, 0.45, [(b, 12, False, GREY)])
    textbox(s, 9.7, y + 0.17, 2.7, 0.45, [(c, 12, False, ORANGE)])
    y += 0.72

# ---------------- 18 结论 ----------------
s = page("结论：三个正收益，一个负结果，一条教训", "总结")
bullets(s, [
    ("正收益", [
        "输入 320→160：检测 19→5ms（3.8 倍），置信度只掉 0.016",
        "旋转交给 CameraX：预处理 30→4~7ms，端到端 9→16fps",
        "线程 1→2：检测 −31%，CPU 从 111% 到 206%，仍在余量内"]),
    ("负结果", [
        "INT8 动态量化在 ARM 通用核上全面变慢（检测 +37%）；NNAPI 因算子覆盖不足识别慢 23 倍",
        "—— 加速器的收益取决于算子覆盖率，不是“开了就快”"]),
    ("一条教训", [
        "SharedPreferences 跨进程不同步，让“有脸却检测 0 张”查了很久；任何进程内缓存都可能变成两个进程之间的裂缝"]),
], size=15.5, gap=9)
textbox(s, 0.78, 6.55, 11.7, 0.55, [
    ("后续：活体三类样本（真人/打印/屏幕）对照、后处理 12ms 向量化、给人脸库加模型指纹", 12.5, True, ORANGE)
])

prs.save(OUT)
print("已生成：", OUT, "页数：", len(prs.slides))
