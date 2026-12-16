# FaceOS — Android 端侧人脸检测 / 识别 / 活体

《操作系统》综合实验（2026 秋）。一台 OPPO Reno12（天玑 8250 星速版，Android 14 / ColorOS 14.1）
上跑完整的三模型离线人脸流水线，并把进程、线程、信号量、IPC、I/O 事件链这些操作系统机制落到实处。

## 1. 环境

| 项 | 版本 / 路径 |
|---|---|
| Android Studio | Rabbit 2 · 2026.2.2.9（JBR = JDK 25） |
| Gradle / AGP / Kotlin | 9.6.0 / 9.5.1 / 2.2.10 |
| compileSdk / minSdk / targetSdk | 37 / 26 / 37 |
| ONNX Runtime Android | 1.32.0 |
| CameraX | 1.6.2 |
| 只打 ABI | arm64-v8a（包体 159.6MB → 60.9MB） |

SDK 在 `D:\AndroidSdk`，`GRADLE_USER_HOME=D:\AndroidCache\gradle`。
`settings.gradle.kts` 里把阿里云镜像排在 `google()` 前面（实测 dl.google.com 0.04MB/s，阿里云 2.88MB/s，约 70 倍差）。

## 2. 编译与安装

```bat
gradlew.bat -p D:\AndroidProject :app:assembleDebug --console=plain --no-configuration-cache
adb install -r --no-streaming app\build\outputs\apk\debug\app-debug.apk
```

两个必须注意的点（都是踩出来的）：

- 命令行构建必须带 `-p 工程根`，否则 Gradle 把当前工作目录当成工程根，报 `Task 'assembleDebug' not found`；
- `adb install` 必须加 `--no-streaming`。走流式传输时 61MB 的 APK 会把 WiFi adb 连接拖成 `device offline`，改成 push 模式则稳定（实测 4 MB/s）。

## 3. 运行

### 3.0 直接安装（免编译）

已构建好的调试包挂在 Release：`Releases → v1.0 → FaceOS-v1.0-debug.apk`（约 61MB，arm64-v8a）。
下载后直接点击安装，或 `adb install -r FaceOS-v1.0-debug.apk`。

包内只声明了相机权限，没有网络权限，装完拔网线也能跑。

### 3.1 正常演示

```bat
adb shell am start -n com.swu.ai.faceos/.MainActivity
```

界面自上而下：推理引擎状态与耗时统计、识别/活体结果、人脸库人数（可点重置）、实时框选叠加、
底部 `/proc` 采样面板（主进程与 `:ai` 进程的线程数、CPU 百分比、VmRSS、各线程占用）。

### 3.2 切换部署形态

配置存在 `SharedPreferences("engine")`，也可以启动时用参数覆盖（本次启动生效并落盘）：

```bat
REM 单进程直调（不 bind :ai，用于对照 IPC 开销）
adb shell am start -n com.swu.ai.faceos/.MainActivity --es cfg "fp32_t4_cpu_1proc_q1_det320"

REM INT8 量化 + 双进程 + 每帧检测（背压对照最明显的一组）
adb shell am start -n com.swu.ai.faceos/.MainActivity --es cfg "int8_t4_cpu_2proc_q1_det320_skip1"
```

配置串语法：`{fp32|int8}_{t线程数}_{cpu|nnapi}_{1proc|2proc}_q{在途许可}_det{输入尺寸}_skip{跳帧}`。
`q0` = 不限流（无界提交），`q1` = 只允许 1 帧在途，`q4` = 4 帧并行。
**切换配置必须带 `-S`**，否则 Activity 已在前台时 intent 只投递给现有实例、`onCreate` 不重跑、cfg 不生效。

### 3.3 无人值守基准

```bat
adb shell am start -n com.swu.ai.faceos/.MainActivity --ez bench true --es cfg "fp32_t4_cpu_2proc_q1" --ei rounds 50
adb pull /sdcard/Android/data/com.swu.ai.faceos/files/bench/. bench\
```

用 `assets/bench/bench_face.png` 这张固定人脸图反复推理，输出：

- `bench_summary.csv`：每个配置一行（P50/P95/均值、CPU 占用、双进程 RSS、模型加载耗时、实际后端）；
- `bench_<tag>_<时间>.csv`：逐次原始数据，用于复核分位数。

不用相机取数，是为了把姿态、光照、距离这些噪声排除掉，只留被测变量。

## 4. 模型来源与转换

| 模型 | 用途 | 输入 | 体积 | 来源 |
|---|---|---|---|---|
| SCRFD-500M-KPS | 人脸检测 + 5 点关键点 | 320×320 | 2.41MB | `gh-proxy.com` 代理的 uniface release |
| EdgeFace-XXS | 512 维人脸特征 | 112×112 | 4.89MB | `hf-mirror.com/0x3/EdgeFace-XXS`，自行由 `.pt` 导出 |
| MiniFASNetV2 | 静默活体 3 分类 | 80×80 | 1.66MB | `hf-mirror.com/garciafido/minifasnet-v2-anti-spoofing-onnx` |

EdgeFace 官方只发 PyTorch 权重，导出脚本 `tools/export_edgeface.py`：
权重 key 形如 `model.stem.0.weight`，去掉 `model.` 前缀后可以 **`strict=True` 无损载入**
`timm.create_model('edgenext_xx_small', num_classes=512)`；torch 2.15 默认走 dynamo 导出需要额外装
`onnxscript`，加 `dynamo=False` 走 TorchScript 老路径即可。

INT8 量化脚本 `tools/quantize_models.py`，用 `quantize_dynamic`（只量化权重，**输入输出仍是 float32**，
所以 Android 侧推理代码一行没改，只换了 assets 里的文件）：

| 模型 | FP32 | INT8 | 压缩 | 精度变化 |
|---|---|---|---|---|
| SCRFD | 2466KB | 692KB | 28% | 同一张脸 框 IoU 0.9799，置信度差 0.0015 |
| EdgeFace | 5003KB | 1558KB | 31% | 与 FP32 的 embedding 余弦 0.916 |
| MiniFASNet | 1703KB | 556KB | 33% | 真人概率中位 0.9967 → 0.9711，翻拍仍为 0 |

**重要限制**：EdgeFace 量化后特征空间有偏移（余弦 0.916），所以 INT8 模式下**建档与匹配必须用同一个模型**，
不能拿 FP32 建好的库去匹配 INT8 特征。

这一点已经由程序强制保证，不依赖人记：`facebank.bin` 里写了指纹
`<识别模型文件名>@<输入尺寸>`（例如 `edgeface_xxs_int8.onnx@112`）。
换档后旧库指纹不匹配，加载时直接作废并删除，界面用黄字提示"人脸库来自 X，当前是 Y，已作废"，
随后按 3 帧一致性门控自动重建。左下角常显当前库指纹，答辩可当场指着它解释。

### 4.1 活体模型的输入约定（踩过的坑，答辩必问）

MiniFASNetV2 的权重本身没问题，喂错预处理会让它**退化成常数函数**：三类样本全部输出同一类 0.994。
排查顺序与结论：

| 环节 | 旧实现 | 现象 | 结论 |
|---|---|---|---|
| 输入尺度/通道序 | `像素/255` → 0~1 的 **RGB** | 真人 / 纸质证件照 / 屏幕回放 输出全在 0.994 附近，判不出任何翻拍 | 该权重训练时吃 **0~255 的 BGR**（conv1 的 BN `running_var` 均值 923，激活量级按 0~255 标定）。改对后官方样张：真人 0.9996 / 翻拍 0.0115、0.0036 / 屏幕回放 0.0013 |
| "真人"类别下标 | 下标 2 | 两种约定下下标不同，混用就恒判真人或恒判翻拍 | 0~1 RGB → 下标 2；0~255 BGR → 下标 1。两个常量分开，`InferConfig.LIVENESS_REAL_INDEX{,_RAW}` |
| 活体裁剪 | 框宽×2.7，允许越界画黑边 | 自拍时框高 470px、画面高 960px，2.7 倍边长 1280px 全超界 → 输入四周一圈纯黑，真人判成翻拍 **0.0000** | 边长生出画面时按画面短边截断、并把正方形限制在画面内，同一张脸 **0.9996** |

`cfg` 串里用 `lv255` / `lv01` 切换两套约定，同一份 APK 就能现场演示"喂错预处理会怎样"。

### 4.2 活体三类样本对照（2026-12-13，OPPO Reno12，前置 1280×960）

采集方式：`adb logcat` 抓 `FaceOS/dbg: live scores=[...] face=...`，真人概率取对应类别下标；
每帧的检测框尺寸用来确认"被评估的是谁的脸"（真人框宽 300~420px，证件照约 60px，屏幕里成片约 130px）。
判定阈值沿用 0.5，界面再做 5 帧中位数 + 一致帧数。

| 输入约定 / 模型 | 样本 | 帧数 | 真人概率 min / 中位 / max | 判真人 |
|---|---|---|---|---|
| 0~1 RGB（旧）/ FP32 | 真人 | 110 | 0.9931 / 0.9942 / 0.9952 | 110/110 ❌ 无法区分 |
| 0~1 RGB（旧）/ FP32 | 纸质证件照 | 41 | 0.9945 / 0.9947 / 0.9949 | 41/41 ❌ 全漏检 |
| 0~1 RGB（旧）/ FP32 | 屏幕回放 | 48 | 0.9942 / 0.9946 / 0.9949 | 48/48 ❌ 全漏检 |
| 0~255 BGR / FP32 | 真人 | 67 | 0.5745 / 0.9967 / 0.9999 | **67/67 ✅** |
| 0~255 BGR / FP32 | 纸质证件照 | 56 | 0 / 0.0003 / 0.0073 | **0/56 ✅** |
| 0~255 BGR / FP32 | 屏幕回放 | 85 | 0 / 0 / 0.0005 | **0/85 ✅** |
| 0~255 BGR / INT8 | 真人 | 71 | 0.8180 / 0.9711 / 0.9986 | **71/71 ✅** |
| 0~255 BGR / INT8 | 纸质证件照 | 41 | 0 / 0.0002 / 0.0026 | **0/41 ✅** |
| 0~255 BGR / INT8 | 屏幕回放 | 70 | 0 / 0 / 0 | **0/70 ✅** |

INT8 屏幕回放那一组里同时混进了 4 帧本人真实人脸入镜（框在画面右下、宽 184~225px），
这 4 帧全部判真人（0.909~0.991）—— 同一段日志里两类输入被分开判对，不是靠整体偏置压制。

旧约定的三组数据是同一套前端、同一台机器采的，差别只在预处理 —— 这组对照说明"活体漏检"当初
不是模型能力问题，而是喂给模型的张量根本不在训练分布里。

### 4.3 活体判定的局限（点名要求的"误判样例 + 局限性分析"）

1. **旧实现就是最好的误判样例**：三组攻击样本 100% 判真人，界面还显示"真人 99%（5/5 帧一致）"——
   一致率高只说明模型很稳定地犯错，**时序投票不能挽救错误的单帧判定**，这条要主动讲。
2. **真人侧余量不大**：FP32 组最低帧 0.5745（运动模糊帧），离阈值 0.5 只差 0.07；
   INT8 组最低 0.8180。意味着剧烈运动或逆光时会出现"真人被判翻拍"的假拒绝。
3. **对高质量平整打印件仍有漏检风险**：离线把证件照切正、抹掉摩尔纹后单独喂模型，真人概率能到 0.93；
   真机上因为反光/摩尔纹/透视才稳定判翻拍。换句话说当前判据里有一部分来自"拍摄痕迹"，
   而不是纯粹的材质特征 —— 翻拍手段升级（去摩尔纹、正对补光）就可能绕过。
4. **只做单帧外观 + 5 帧中位数，没有动作配合**（眨眼、转头）与深度/红外信息，属于静默活体的固有上限。

## 5. 架构

```
摄像头 (CameraX ImageAnalysis, RGBA_8888, 1280×960, 由 CameraX 转正)
  └─ 分析线程（生产者，单线程，30fps）
       ├─ 隔帧判断 (detectEvery)
       ├─ FrameGate.tryEnter()  ←—— Semaphore 在途许可，拿不到直接丢帧，位图都不建
       ├─ ImageProxy → 正方向 Bitmap（4.9MB）
       └─ 投递给 frame-worker 线程池（有界队列 8 + CallerRuns，满了让相机线程自己算）
            │
            ├─ [双进程] Binder → :ai 进程 IFaceInfer.detect() → ONNX Runtime（读写锁保护会话）
            └─ [单进程] 直接调用本进程内的 FaceDetector
            │
            ├─ letterbox 320×320 → CHW 字节 → 检测（框 + 5 关键点）
            ├─ 每 3 帧：3 点仿射对齐到 ArcFace 112 → EdgeFace → 512 维 → L2 归一 → 余弦比对
            └─ 每 2 帧：框宽×2.7（超出画面按短边截断）→ 80×80 → MiniFASNet → 真人概率 → 最近 5 帧取中位数 + 一致率
```

实时链路的三层分工（这是"线程与调度"这条要求的落点）：

| 角色 | 线程 | 职责 | 禁止事项 |
|---|---|---|---|
| 生产者 | CameraX 分析线程 | 取帧、转位图、投递 | 不做推理 |
| 缓冲 | Semaphore（`FrameGate`） | 限制在途帧数 | 不排队，拿不到许可就丢 |
| 消费者 | `frame-worker` 线程池 | 预处理 + 三模型推理 | 不碰 UI |
| 渲染 | Compose/UI 主线程 | 画框、刷文字 | 不做任何推理 |

**识别与活体的先后次序及依据**：两者互不依赖，因此不串行排队 —— 识别每 3 帧一次（EdgeFace 112×112，
约 24ms）、活体每 2 帧一次（MiniFASNet 80×80，约 21ms），活体排在识别之后只是代码顺序，
不构成数据依赖。依据是成本与用途不同：活体是"是否该认这个人"的前置门禁，必须每帧都新（防翻拍切换），
所以频率更高；识别是"这是谁"，有 3 帧一致性门控兜底，降频能省 1/3 的 EdgeFace 开销还不掉准确率。
真正的顺序约束只有两条：检测必须最先（没有框就没有对齐与裁剪），对齐必须早于活体裁剪与识别。

### 5.1 界面（iOS 风格重绘，2026-12-14）

外观层全部收在 `ui/theme/IosTheme.kt`，只改观感，不改任何数值来源：

| 元素 | 做法 |
|---|---|
| 配色 | 深色底 + `#1C1C1E` 毛玻璃卡（Alpha D9）、`#8E8E93` 次级文字、`#0A84FF` 主色、绿/橙/红三态色 |
| 卡片 | `GlassCard`：20dp 圆角 + 0.6dp 半透明发丝边框 |
| 分组 | `Divider` 发丝线替代 Material 的分割线，不用阴影 |
| 按钮 | `PillButton`：实心主按钮 + 半透明次要按钮，胶囊圆角 |
| 指标 | `StatCell`：大号数字 + 灰色单位 + 灰色标签，四格一行 |
| 标签 | `Chip`：右上角标"双进程/单进程""INT8/FP32" |
| 预览 | `PreviewView` 改 `FILL_CENTER` 铺满全屏（原来 `FIT_CENTER` 上下留黑边），叠加层同步改成 `max` 比例居中裁切，框才贴得住脸；预览与分析流强制同一 4:3 选型，避免两条流宽高比不同导致框偏移 |
| 布局 | 顶部只留一条 ~57dp 窄状态条（标题 + 模式胶囊 + 一行判定），指标与注册/删除放到底部控制条，中间画面不被挡；上下各一条黑色竖向渐变做过渡，替代硬边遮罩 |
| 系统状态面板 | 底部浮层，默认**收起**只留一行摘要（主/AI PID、队列、丢帧）；展开后面板限高 400dp、内部可滚动，不会把上面的指标和按钮顶出屏幕。内容含进程 / 线程 / Semaphore / IPC / 人脸库指纹与模板数 |

判定的颜色语义：真人 → 绿，陌生人/信息不全 → 橙，翻拍 → 红，未检测 → 灰。

## 6. 实测性能（2026-12-09 真机复测，Reno12 / 天玑8250）

界面上的 fps 是**实测值**（3 秒滑窗数完成帧数），不是拿单帧耗时倒推的估算。
同一相机、同一张人脸、FP32 + 4 线程 + 320 输入：

| 配置 | 往返 | P50 / P95 | 实测 fps | 丢帧 | 剩余许可 |
|---|---|---|---|---|---|
| q1 · skip2（推荐） | 22~39ms | 25 / 36ms | 13~14 | 8~101 | 0 |
| q0 不限流 · skip2 | 23ms | 30 / 37ms | 15 | 0 | 不限 |
| q4 四许可 · skip2 | 51ms | 26 / 45ms | 14 | 0 | 3 |
| q1 · skip1（每帧都算） | 32ms | 24 / 32ms | 18 | 119 | 0 |
| q0 不限流 · skip1 | 55ms | 79 / **170**ms | 27 | 0 | 不限 |

读法：限流不是省 CPU，是**让延迟可预期**。每帧都算时不限流吞吐更高（27fps），但 P95 到 170ms，
框会明显滞后；q1 主动丢掉 119 帧，换回 P95 32ms。q4 则是纯浪费——4 路并发把往返从 22ms 顶到 51ms，
帧率一点没涨（AI 进程 CPU 已经 179%）。

单进程 vs 双进程（fp32 / 4t / 320 / q1）：单进程往返 37ms、12fps、整机内存 371MB；
双进程往返 22~39ms、13~14fps、主 286MB + AI 209MB。单进程省掉一次 Binder 往返，但内存全压在一个进程里。

### 6.1 I/O 事件链（2026-12-13 异步流水线重抓，int8/4t/2proc/q1/det320/skip2）

抓取方式（应用级区间必须用 `-a` 指定包名，否则 atrace 不会打开 ATRACE_TAG_APP）：

```
adb shell "atrace --async_start -b 8192 -a com.swu.ai.faceos sched am view"
adb shell "am force-stop com.swu.ai.faceos"
adb shell "am start -n com.swu.ai.faceos/.MainActivity"
sleep 4
adb shell "atrace --async_dump -o /data/local/tmp/tr.txt"
adb shell "atrace --async_stop"
```

解析：`python tools/trace_analyze.py trace-app.txt trace-timeline-async.png trace-summary.csv`
（各区间 P50/P95）+ `python tools/trace_chain.py trace-app.txt bench/trace-chain-async.csv`（把一帧的
"采集→投递→推理→上屏"配成一条链，给出**等待时间**而不只是耗时）。168 帧统计：

| 阶段 | 区间 | P50 | P95 | max |
|---|---|---|---|---|
| 转位图（相机线程） | `FaceOS/cam-frame` | 6.2ms | 11.8ms | 18.9ms |
| 投递等待（排队 + 线程唤醒） | cam-frame 结束 → infer-frame 开始 | 0.3ms | 5.0ms | 11.8ms |
| 工作线程总处理 | `FaceOS/infer-frame` | 88.3ms | 150.7ms | 233.2ms |
| 其中预处理 | `FaceOS/preprocess` | 8.8ms | 17.4ms | 51.3ms |
| 其中跨进程检测 | `FaceOS/binder-call` | 59.8ms | 88.7ms | 150.4ms |
| 上屏等待（推理完 → 叠加层绘制） | infer-frame 结束 → `FaceOS/overlay` | 15.8ms | 26.9ms | 36.3ms |

读法：投递等待只有 0.3ms，说明 q1 限流把队列压住了 —— 相机线程投进去，工作线程立刻接住，
没有"帧在队列里等"。真正的大头是 Binder 检测（59.8ms，占工作线程 68%），
上屏等待 15.8ms 是 Compose 重组 + SurfaceFlinger 合成的固定成本。
另外 `FaceOS/overlay` 每次 0.75ms（779 次），画框本身不是瓶颈。

事件链示意图：`figs/trace_chain.png`（单帧：采集 → 投递 → 推理 → 上屏）、
`figs/trace_timeline_async.png`（异步流水线时间线，可直接看到相机线程与工作线程的交叠）。

**队列 ≠ 调度**：`投递等待` 量的是应用层——位图进了 `frame-worker` 的 `ArrayBlockingQueue` 之后，
等某个工作线程来取的时间；它变长说明我们自己的队列积压（q0 不限流时会涨到几十毫秒）。
而同一份 trace 里 `sched_wakeup / sched_switch` 记录的是内核把线程从 R 放到 CPU 上的动作，
两者不是一件事：线程可以进了任务队列却还没被调度到，也可以已被调度却在等 Binder 返回。

关键源文件：

| 文件 | 职责 |
|---|---|
| `ipc/IFaceInfer.aidl` | Binder 契约：detect / embed / liveness / servicePid / modelLoadMs / provider / crashForTest |
| `ipc/FaceInferService.kt` | `android:process=":ai"`，三会话懒加载 + `infer-warmup` 具名预热线程；`ReentrantReadWriteLock` 保护会话（推理持读锁、configure 持写锁） |
| `ipc/IInferEngine.kt` | `RemoteEngine`（Binder）与 `LocalEngine`（同进程）两种实现；断连自动重连，退避 300ms→3s、上限 20 次；每个事务记编号/发送接收时间/PID/结果，1s 看门狗计超时 |
| `infer/EngineConfig.kt` | 量化/线程/后端/单双进程/限流/跳帧/输入尺寸/活体输入约定，运行时从 SharedPreferences 读；`featureFingerprint()` 给库打指纹 |
| `infer/FaceDetector.kt` | SCRFD 解码：`anchor center = grid*stride`、`bbox = distance2bbox`、置信度阈值 + NMS IoU 0.4 |
| `infer/FaceAligner.kt` | 3 点仿射对齐 + 活体宽松裁剪（越界按画面短边截断） |
| `infer/FaceMatcher.kt` | L2 归一 + 余弦；人脸库落盘 `files/facebank.bin`（原子改名 + 模型指纹）；`enroll` 同 id 覆盖 = 重复注册处理，`delete/clear` = 模板删除 |
| `infer/Preprocessor.kt` | letterbox → CHW 字节；像素缓冲 ThreadLocal 复用 |
| `schedule/FrameGate.kt` | Semaphore 在途许可，`permits<=0` 表示不限流；同时计数在途/已进入/丢帧/许可总数 |
| `ui/CameraPreviewScreen.kt` | 实时链路：生产者/许可/线程池三层；叠加层画框+5 关键点+置信度；手动注册/删除模板；多脸提示；活体 5 帧中位数、识别 3 帧建档门控、实测 fps |
| `ui/SystemStatusPanel.kt` | 调试页：进程/线程/CPU/内存、Semaphore 与线程池队列、IPC 事务编号与收发时间 |
| `bench/FpsMeter.kt` | 3 秒滑窗实测帧率（不是 `1000/耗时` 估算） |
| `debug/ProcSampler.kt` | 直接读 `/proc/<pid>/{stat,status,task/*}`，1 秒刷新 |
| `bench/BenchRunner.kt` | 固定输入基准，输出 CSV |

## 7. 已知限制

1. **活体判据依赖"拍摄痕迹"**。2026-12-13 三类样本 × 两种精度共 6 组全部实测：真人 67/67（FP32）、71/71（INT8），
   纸质证件照 0/56、0/41，屏幕回放 0/85、0/70。漏检问题已修复 —— 根因是输入尺度/通道序喂错（见 4.1）。
   新的风险在反方向：片面清晰的平整打印件仍可能通过，详见 4.3。
2. **NNAPI 不一定可用**。它在部分机型上会因算子不支持静默回落 CPU，甚至导致设备异常。
   代码里做了 try-catch 回落，并用 `provider()` 如实上报真实后端，界面上不会假装"已加速"。
3. **INT8 与 FP32 的人脸库不通用**：已由指纹机制自动作废并重建，不需要人工点重置。
4. 无线调试端口每次重开都会变，重连要用 `adb mdns services` 现取。

## 8. 目录

```
app/src/main/
  aidl/             Binder 接口
  assets/models/    三个 FP32 模型
  assets/models/int8/ 三个 INT8 模型
  assets/bench/     基准用固定人脸图
  java/com/swu/ai/faceos/
    camera/ infer/ ipc/ schedule/ bench/ debug/ ui/
tools/              模型导出、量化、精度校验、Trace 解析、矩阵跑批脚本
```
