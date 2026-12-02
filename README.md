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
adb shell am start -n com.swu.ai.faceos/.MainActivity --es cfg "fp32_t4_cpu_1proc_q1"

REM INT8 量化 + 双进程
adb shell am start -n com.swu.ai.faceos/.MainActivity --es cfg "int8_t4_cpu_2proc_q1"
```

配置串语法：`{fp32|int8}_{t线程数}_{cpu|nnapi}_{1proc|2proc}_q{在途许可}_det{输入尺寸}_skip{跳帧}`。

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
| MiniFASNet | 1703KB | 556KB | 33% | 真人置信度 99.39% → 99.72% |

**重要限制**：EdgeFace 量化后特征空间有偏移（余弦 0.916），所以 INT8 模式下**建档与匹配必须用同一个模型**，
不能拿 FP32 建好的库去匹配 INT8 特征。切换量化开关后需要点一次「重置人脸库」。

## 5. 架构

```
摄像头 (CameraX ImageAnalysis, RGBA_8888)
  └─ :main 进程
       ImageProxy → 摆正 Bitmap → letterbox 成 CHW 字节
       ├─ [双进程] Binder → :ai 进程 IFaceInfer.detect() → ONNX Runtime
       └─ [单进程] 直接调用本进程内的 FaceDetector
       ↓ 人脸框 + 5 关键点
       对齐(3 点仿射到 ArcFace 112 模板) → EdgeFace → 512 维 → L2 归一 → 余弦比对
       裁剪(框宽×2.7 → 80×80) → MiniFASNet → 3 类 softmax → 真人概率
```

关键源文件：

| 文件 | 职责 |
|---|---|
| `ipc/IFaceInfer.aidl` | Binder 契约：detect / embed / liveness / servicePid / modelLoadMs / provider |
| `ipc/FaceInferService.kt` | `android:process=":ai"`，三会话懒加载 + `infer-warmup` 具名预热线程 |
| `ipc/IInferEngine.kt` | `RemoteEngine`（Binder）与 `LocalEngine`（同进程）两种实现，断连自动重连 |
| `infer/EngineConfig.kt` | 量化/线程/后端/单双进程/限流/跳帧/输入尺寸，运行时从 SharedPreferences 读 |
| `infer/FaceDetector.kt` | SCRFD 解码：`anchor center = grid*stride`、`bbox = distance2bbox`、NMS IoU 0.4 |
| `infer/FaceAligner.kt` | 3 点仿射对齐 + 活体宽松裁剪 |
| `infer/FaceMatcher.kt` | L2 归一 + 余弦；人脸库落盘 `files/facebank.bin`（原子改名） |
| `schedule/FrameGate.kt` | Semaphore 限流，拿不到许可直接丢帧而不是排队 |
| `debug/ProcSampler.kt` | 直接读 `/proc/<pid>/{stat,status,task/*}`，1 秒刷新 |
| `bench/BenchRunner.kt` | 固定输入基准，输出 CSV |

## 6. 已知限制

1. **活体对屏幕翻拍会漏检**。640×480 分析流时，脸只有约 120px，裁到 80×80 后屏幕摩尔纹被抹平，
   播放人脸视频的手机被判定为 99% 真人（有截图留证）。分析流已提到 1280×960，需要重测；
   若仍漏检，正确解法是加频域/摩尔纹特征或多模型集成，而不是调阈值。
2. **NNAPI 不一定可用**。它在部分机型上会因算子不支持静默回落 CPU，甚至导致设备异常。
   代码里做了 try-catch 回落，并用 `provider()` 如实上报真实后端，界面上不会假装"已加速"。
3. **INT8 与 FP32 的人脸库不通用**，切换后需重建。
4. 无线调试端口每次重开都会变，重连要用 `adb mdns services` 现取。

## 7. 目录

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
