package com.swu.ai.faceos.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Process
import android.os.SystemClock
import android.os.Trace
import android.util.Log
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageProxy
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.swu.ai.faceos.bench.FpsMeter
import com.swu.ai.faceos.bench.LatencyRecorder
import com.swu.ai.faceos.camera.CameraController
import com.swu.ai.faceos.infer.DetectedFace
import com.swu.ai.faceos.infer.FaceAligner
import com.swu.ai.faceos.infer.FaceMatcher
import com.swu.ai.faceos.infer.InferConfig
import com.swu.ai.faceos.infer.Preprocessor
import com.swu.ai.faceos.infer.EngineConfig
import com.swu.ai.faceos.infer.EngineSettings
import com.swu.ai.faceos.ipc.IInferEngine
import com.swu.ai.faceos.ipc.LocalEngine
import com.swu.ai.faceos.ipc.RemoteEngine
import com.swu.ai.faceos.schedule.FrameGate
import com.swu.ai.faceos.ui.theme.Chip
import com.swu.ai.faceos.ui.theme.Divider
import com.swu.ai.faceos.ui.theme.GlassCard
import com.swu.ai.faceos.ui.theme.Ios
import com.swu.ai.faceos.ui.theme.PillButton
import com.swu.ai.faceos.ui.theme.StatCell
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.min

/**
 * 前置预览 + 人脸检测叠加（第 2 周交付 / 第 3 周改为跨进程推理）。
 *
 * 数据流（跨进程）：
 *   CameraX(ImageAnalysis, RGBA_8888)
 *     → :main 进程：旋转摆正 → letterbox 到 320×320 并落成 CHW 字节
 *     → Binder（IFaceInfer.detect，一次内核拷贝）
 *     → :ai 进程：ONNX Runtime CPU(4 线程) 推理 + 解码 + NMS
 *     → 返回扁平 float[]（模型空间坐标）→ :main 按 scale 还原 → Compose Canvas 画框
 */
@Composable
fun CameraPreviewScreen(
    lifecycleOwner: LifecycleOwner,
    modifier: Modifier = Modifier,
    crashAiAfterMs: Long = -1L,
) {
    val context = LocalContext.current

    var granted by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { isGranted -> granted = isGranted }

    LaunchedEffect(Unit) {
        if (!granted) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Ios.cardBg.copy(alpha = 0.92f)),
        contentAlignment = Alignment.Center,
    ) {
        if (granted) {
            DetectionPreview(
                lifecycleOwner = lifecycleOwner,
                modifier = Modifier.fillMaxSize(),
                crashAiAfterMs = crashAiAfterMs,
            )
        } else {
            GlassCard(modifier = Modifier.padding(32.dp), padding = 22) {
                Text("需要相机权限", color = Ios.text, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                Text(
                    "前置摄像头用于实时人脸检测、识别与活体判定，画面与特征全程不出设备。",
                    color = Ios.label,
                    fontSize = 11.sp,
                    modifier = Modifier.padding(top = 6.dp),
                )
                Row(modifier = Modifier.padding(top = 14.dp)) {
                    PillButton(text = "去授权", filled = true) {
                        permissionLauncher.launch(Manifest.permission.CAMERA)
                    }
                }
            }
        }
    }
}

@Composable
private fun DetectionPreview(
    lifecycleOwner: LifecycleOwner,
    modifier: Modifier = Modifier,
    crashAiAfterMs: Long = -1L,
) {
    val context = LocalContext.current

    val previewView = remember {
        PreviewView(context).apply {
            // FILL_CENTER：预览铺满整屏并居中裁切（iPhone 相机观感）。叠加层用 max 比例同步裁切，
            // 保证框与人脸仍然一一对应；FIT_CENTER 会留黑边，界面不够"满"。
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    // 部署形态由配置决定：单进程直调 or 双进程 Binder（第 7 周"进程与 IPC"对照的两组配置）
    val cfg = remember { EngineSettings.load(context) }
    /**
     * 【流水线三件套：生产者 / 有界缓冲 / 消费者】
     * - 生产者：CameraX 的 ImageAnalysis 分析线程（单线程，30fps 出帧）
     * - 有界缓冲：gate（Semaphore 在途许可）。拿不到许可直接丢帧，绝不排队 ——
     *   排队只会让"看到的画面"和"算出来的框"差出好几帧，延迟不可预期
     * - 消费者：固定大小的推理线程池，真正干活的是它，UI 主线程一次都不参与
     *
     * q0（不限流）在这套结构下才真的会"积压"：许可无穷 → 帧一直提交 → 池子排队 →
     * 延迟越滚越大。这就是"背压"对照实验要展示的失败模式。
     */
    val gate = remember { FrameGate(cfg.inFlight) }
    val workers = remember {
        // 在途许可决定并发度：不限流时按 4 路并行（对齐 ORT 的 4 个 intra-op 线程）
        val n = if (cfg.inFlight <= 0) 4 else cfg.inFlight.coerceIn(1, 4)
        // 队列必须**有界**：一帧位图 1280×960 就是 4.9MB，无界队列在 q0+每帧检测时
        // 会以 ~150MB/s 的速度堆到 OOM。容量给 8，满了由 CallerRunsPolicy 让相机线程自己算 ——
        // 这是把背压直接传导回生产者，比静默丢帧或静默吃内存都诚实。
        ThreadPoolExecutor(
            n, n, 0L, TimeUnit.MILLISECONDS,
            ArrayBlockingQueue(QUEUE_CAPACITY),
            { r -> Thread(r, "frame-worker").apply { isDaemon = true } },
            ThreadPoolExecutor.CallerRunsPolicy(),
        )
    }
    val fpsMeter = remember { FpsMeter() }
    val client = remember<IInferEngine> {
        if (cfg.singleProcess) LocalEngine(context, cfg, gate) else RemoteEngine(context, cfg, gate)
    }
    // 人脸库落盘到应用私有目录：重启 App / 进程被回收都能恢复，且全程不出设备
    // 指纹绑定当前识别模型档位：换了量化档位旧库直接作废，不会拿 INT8 特征去比 FP32
    val matcher = remember {
        FaceMatcher(
            storeFile = java.io.File(context.filesDir, "facebank.bin"),
            fingerprint = cfg.featureFingerprint(),
        )
    }
    val latency = remember { LatencyRecorder(64) }
    val mainExecutor = remember { ContextCompat.getMainExecutor(context) }
    val counter = remember { AtomicInteger(0) }
    val recTick = remember { AtomicInteger(0) }
    val liveTick = remember { AtomicInteger(0) }
    val lastApplied = remember { AtomicInteger(0) }
    /**
     * 建档缓冲：最近的候选特征（已 L2 归一化）。
     * 自动建档必须有质量门控 —— 一张运动模糊/侧脸的特征就能把 ID-1 占住，
     * 之后本人反而永远被判"陌生人"，而用户根本不知道该点重置。
     * 规则：连续 3 帧两两余弦 > 0.55 才落库。
     */
    val enrollBuf = remember { ArrayList<FloatArray>() }
    /**
     * 活体时序窗口：最近 5 次单帧真人概率。
     * 单帧结论不稳 —— MiniFASNet 对光照突变、眨眼、手遮一下都会跳，
     * 界面上的"活体 99%"其实是某一帧的瞬时值。取中位数 + 一致帧数，
     * 既压掉抖动，也直接给出了"这个判定稳不稳"的量化依据（答辩问局限性就答这个）。
     */
    val liveHist = remember { ArrayList<Float>() }
    /** 最近一帧可用的识别特征（已 L2 归一化）—— 供"手动注册/覆盖"按钮使用 */
    val lastEmbRef = remember { java.util.concurrent.atomic.AtomicReference<FloatArray?>(null) }
    val dbgAlign = remember { java.util.concurrent.atomic.AtomicBoolean(false) }
    val dbgLive = remember { java.util.concurrent.atomic.AtomicBoolean(false) }

    var faces by remember { mutableStateOf<List<DetectedFace>>(emptyList()) }
    var frameSize by remember { mutableStateOf(IntSize.Zero) }
    var faceNote by remember { mutableStateOf("") }
    var stats by remember { mutableStateOf("绑定 :ai 推理进程…") }
    // 界面展示用的拆分指标（stats 仍是给调试页/日志看的整串文本）
    var mRt by remember { mutableStateOf(0) }
    var mSvc by remember { mutableStateOf(0) }
    var mPrep by remember { mutableStateOf(0L) }
    var mP50 by remember { mutableStateOf(0L) }
    var mP95 by remember { mutableStateOf(0L) }
    var mFps by remember { mutableStateOf(0) }
    var mDrop by remember { mutableStateOf(0) }
    var mFaces by remember { mutableStateOf(0) }
    var mCount by remember { mutableStateOf(0) }
    var notReady by remember { mutableStateOf("") }
    var verify by remember { mutableStateOf("识别：— ｜ 活体：—") }
    var verifyTs by remember { mutableStateOf(0L) }
    var bankCount by remember { mutableStateOf(matcher.enrolledCount()) }
    // 库因换档被作废时，启动就说清楚，别让人对着"陌生人 60%"怀疑模型
    var bankNote by remember { mutableStateOf(matcher.staleReason ?: "") }
    var nowTick by remember { mutableStateOf(0L) }
    LaunchedEffect(Unit) {
        while (true) {
            nowTick = SystemClock.elapsedRealtime()
            // 推理引擎未就绪时（典型场景：手动杀掉 :ai 进程），界面要明确告诉用户正在自愈，
            // 而不是留着上一帧的数字让人误判
            if (!client.ready) {
                val why = client.lastError ?: "模型加载中"
                notReady = "推理服务未就绪（$why），正在重连…"
                stats = "${client.modeName} · ${cfg.tag()} | $notReady"
            } else {
                notReady = ""
            }
            kotlinx.coroutines.delay(400)
        }
    }
    // 故障注入（答辩演示用）：等绑定就绪后再等 N 毫秒，让 :ai 进程自杀，
    // 观察主进程能否在 300ms 内发现连接失效并自动重连
    LaunchedEffect(crashAiAfterMs) {
        if (crashAiAfterMs <= 0L) return@LaunchedEffect
        var waited = 0L
        while (!client.ready && waited < 20_000L) {
            kotlinx.coroutines.delay(200)
            waited += 200
        }
        kotlinx.coroutines.delay(crashAiAfterMs)
        Log.i("FaceOS/CrashTest", "注入 :ai 崩溃，注入前 aiPid=${client.enginePid}")
        client.crashForTest()
    }

    // 结果保鲜：算出来的数值保留 60 秒，方便"举手机 3 秒后放下"再截屏取证；
    // 超过 3 秒没刷新会标注"（最近一次）"，避免把旧值当成当前帧的结论
    val ageMs = nowTick - verifyTs
    val shownVerify = when {
        ageMs < 3_000L -> verify
        ageMs < 60_000L && verifyTs > 0L -> "$verify（最近一次）"
        else -> "识别：未检测 ｜ 活体：—"
    }

    val controller = remember {
        CameraController(
            context = context,
            lifecycleOwner = lifecycleOwner,
            previewView = previewView,
        )
    }

    /**
     * 一帧的完整处理：预处理 → 检测 → （按节奏）识别 → （按节奏）活体。
     * 全程跑在 worker 线程上，结束时回收位图并释放一次在途许可。
     */
    fun processFrame(frameNo: Int, bitmap: Bitmap) {
        try {
            Trace.beginSection("FaceOS/infer-frame")
            val prepStart = SystemClock.elapsedRealtimeNanos()
            Trace.beginSection("FaceOS/preprocess")
            val prepared = runCatching {
                Preprocessor.letterboxChw(bitmap, cfg.detInputSize)
            }.getOrNull()
            Trace.endSection()
            val prepMs = (SystemClock.elapsedRealtimeNanos() - prepStart) / 1_000_000
            val imageW = bitmap.width
            val imageH = bitmap.height
            if (prepared == null) return

            val reply = client.detect(prepared.chw, cfg.detInputSize, prepared.scale)
            val face = FaceAligner.largest(reply.faces)

            var recMsg = verify.substringBefore(" ｜")
            var liveMsg = verify.substringAfter(" ｜")
            // 没脸时不要把上一次的旧数值留在屏幕上（截图取证会被误读）
            if (face == null) {
                recMsg = ""
                liveMsg = ""
                synchronized(liveHist) { liveHist.clear() }
            }
            // 只处理"整张脸都在画面内"的帧：半张脸对不齐模板，建出来的档是垃圾特征
            val fullyInside = face != null &&
                face.x1 > imageW * 0.06f && face.y1 > imageH * 0.06f &&
                face.x2 < imageW * 0.94f && face.y2 < imageH * 0.94f &&
                (face.x2 - face.x1) > 48f
            val recDue = recTick.incrementAndGet() % 3 == 0
            if (face != null && !fullyInside && recDue) {
                recMsg = "识别：人脸不完整，请正对镜头"
            }
            if (face != null && fullyInside && recDue) {
                val aligned = runCatching {
                    FaceAligner.alignForRecognition(bitmap, face)
                }.getOrNull()
                if (aligned != null) {
                    if (dbgAlign.getAndSet(true).not()) dumpPng(context, aligned, "align.png")
                    val chw = Preprocessor.letterboxChw(aligned, InferConfig.REC_INPUT_SIZE).chw
                    aligned.recycle()
                    val emb = client.embed(chw, InferConfig.REC_INPUT_SIZE)
                    val norm = kotlin.math.sqrt(emb.sumOf { (it * it).toDouble() }).toFloat()
                    Log.i("FaceOS/dbg", "emb norm=$norm head=${emb.take(4)}")
                    if (norm > 1e-3f) {
                        val q = unit(emb)
                        lastEmbRef.set(q)
                        if (matcher.enrolledCount() == 0) {
                            val consistent = enrollBuf.isNotEmpty() && enrollBuf.all { cos(it, q) > 0.55f }
                            if (enrollBuf.size >= 2 && consistent) {
                                matcher.enroll("ID-1", q)
                                enrollBuf.clear()
                                bankCount = matcher.enrolledCount()
                                bankNote = ""
                                recMsg = "识别：已建档 ID-1（3 帧一致，本地保存）"
                            } else {
                                if (enrollBuf.size >= 2) enrollBuf.removeAt(0)
                                enrollBuf.add(q)
                                recMsg = "识别：建档中 ${enrollBuf.size}/3（请正对镜头保持不动）"
                            }
                        } else {
                            val (id, sim) = matcher.match(emb)
                            val pct = (sim.coerceAtLeast(0f) * 100).toInt()
                            recMsg = if (id != null) "识别：$id 相似度 $pct%"
                            else "识别：陌生人 $pct%"
                        }
                    }
                }
            }
            // 活体：每 2 个处理完的帧跑一次
            if (face != null && liveTick.incrementAndGet() % 2 == 0) {
                val crop = runCatching {
                    FaceAligner.cropForLiveness(bitmap, face)
                }.getOrNull()
                if (crop != null) {
                    if (dbgLive.getAndSet(true).not()) dumpPng(context, crop, "live.png")
                    val chw = Preprocessor.letterboxChw(crop, InferConfig.LIVENESS_INPUT_SIZE).chw
                    crop.recycle()
                    val p = client.liveness(chw, InferConfig.LIVENESS_INPUT_SIZE)
                    Log.i("FaceOS/dbg", "live scores=${p.toList()} face=$face")
                    val real = p.getOrElse(if (cfg.livenessRaw) 1 else InferConfig.LIVENESS_REAL_INDEX) { 0f }
                    // 单帧 → 5 帧中位数 + 一致率：压抖动，同时给出"判定有多稳"
                    val (median, agree, n) = synchronized(liveHist) {
                        liveHist.add(real)
                        if (liveHist.size > 5) liveHist.removeAt(0)
                        val sorted = liveHist.sorted()
                        val med = sorted[sorted.size / 2]
                        val same = liveHist.count { (it >= 0.5f) == (med >= 0.5f) }
                        Triple(med, same, liveHist.size)
                    }
                    liveMsg = if (median >= 0.5f) {
                        "活体：真人 ${(median * 100).toInt()}%（$agree/$n 帧一致）"
                    } else {
                        "活体：疑似翻拍 ${((1f - median) * 100).toInt()}%（$agree/$n 帧一致）"
                    }
                }
            }

            fpsMeter.tick()
            latency.record(reply.roundTripMs.toLong())
            val snapshot = latency.snapshot()
            val fps = fpsMeter.fps()
            // 多路并行时结果可能乱序返回：只让"最新的那一帧"去刷新界面，
            // 否则旧帧的框会盖掉新帧的框，截图取证时看到的是过期位置
            val apply = frameNo >= lastApplied.get()
            if (apply) lastApplied.set(frameNo)
            mainExecutor.execute {
                if (!apply) return@execute
                frameSize = IntSize(imageW, imageH)
                faces = reply.faces
                // 多张人脸：本 App 明确只处理"面积最大的一张"（识别与活体都只吃一张脸），
                // 但必须让用户知道画面里还有别人，否则会误以为漏检
                faceNote = if (reply.faces.size > 1) {
                    "检测到 ${reply.faces.size} 张脸 → 仅对最大一张做活体/识别"
                } else ""
                // 只有真的算出结果才刷新文字；结果保持一段时间，方便停下来截图取证
                if (recMsg.isNotEmpty() || liveMsg.isNotEmpty()) {
                    verify = "$recMsg ｜ $liveMsg"
                    verifyTs = SystemClock.elapsedRealtime()
                }
                stats = "${client.modeName} · ${cfg.tag()} | 样本 ${snapshot.count} 次 | 预处理 ${prepMs}ms | " +
                    "往返 ${reply.roundTripMs.toInt()}ms(服务 ${reply.serviceMs.toInt()}ms) | " +
                    "P50 ${snapshot.p50Ms}ms | P95 ${snapshot.p95Ms}ms | " +
                    (if (fps > 0f) "实测 ${fps.toInt()}fps" else "实测 --fps") +
                    "（${fpsMeter.framesInWindow()}帧/3s） | 人脸 ${reply.faces.size} | " +
                    "主 ${Process.myPid()} / " +
                    (if (client.isRemote) "AI ${client.enginePid}" else "AI 同进程") +
                    " | 丢帧 ${gate.droppedCount()}"
                mRt = reply.roundTripMs.toInt()
                mSvc = reply.serviceMs.toInt()
                mPrep = prepMs
                mP50 = snapshot.p50Ms
                mP95 = snapshot.p95Ms
                mFps = fps.toInt()
                mDrop = gate.droppedCount()
                mFaces = reply.faces.size
                mCount = snapshot.count
            }
        } finally {
            Trace.endSection()
            bitmap.recycle()
        }
    }

    DisposableEffect(controller) {
        client.start()
        controller.start { image ->
            // 隔帧检测：相机 30fps，检测 15fps，避免分析线程被长时间占满
            if (counter.incrementAndGet() % cfg.detectEvery.coerceAtLeast(1) != 0) return@start
            // 【限流点】必须在建位图之前拿许可：拿不到就直接丢，连 4.9MB 的像素搬运都不做
            if (!gate.tryEnter()) {
                gate.onDrop()
                return@start
            }
            Trace.beginSection("FaceOS/cam-frame")
            val bitmap = try {
                image.toUprightBitmap()
            } catch (t: Throwable) {
                Log.w("FaceOS", "帧转位图失败", t)
                null
            } finally {
                Trace.endSection()
            }
            // 相机线程只做"采集 + 转位图 + 投递"，然后在 1ms 内返回，立刻去拿下一帧
            val frameNo = counter.get()
            if (bitmap == null) {
                gate.exit()
                return@start
            }
            try {
                workers.execute {
                    try {
                        processFrame(frameNo, bitmap)
                    } finally {
                        // 无论成功、失败还是提前 return，许可都要还回去
                        gate.exit()
                    }
                }
            } catch (t: Throwable) {
                // 线程池已关闭（界面正在销毁）：许可和位图都不能漏
                bitmap.recycle()
                gate.exit()
            }
        }
        onDispose {
            controller.stop()
            workers.shutdown()
            client.release()
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        val textMeasurer = rememberTextMeasurer()
        AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize(),
        )

        Canvas(modifier = Modifier.fillMaxSize()) {
            val iw = frameSize.width
            val ih = frameSize.height
            if (iw == 0 || ih == 0) return@Canvas
            Trace.beginSection("FaceOS/overlay")
            try {
            // 与 PreviewView.FILL_CENTER 一致：取 max 比例铺满后居中裁切，框才贴得住脸
            val scale = maxOf(size.width / iw.toFloat(), size.height / ih.toFloat())
            val dx = (size.width - iw * scale) / 2f
            val dy = (size.height - ih * scale) / 2f

            faces.forEach { face ->
                // 前置摄像头预览是镜像的，叠加层同步做水平翻转
                val left = dx + (iw - face.x2) * scale
                val right = dx + (iw - face.x1) * scale
                val top = dy + face.y1 * scale
                val bottom = dy + face.y2 * scale
                // 圆角描边：比直角框更像系统相机的人脸框
                drawRoundRect(
                    color = Color(0xFF30D158),
                    topLeft = Offset(left, top),
                    size = Size(right - left, bottom - top),
                    cornerRadius = CornerRadius(14f, 14f),
                    style = Stroke(width = 2.5f),
                )
                // 5 个关键点（左眼/右眼/鼻尖/左嘴角/右嘴角）：同时证明"关键点解码"
                // 与"对齐确实用了这 5 个点"，不是只画个框糊弄
                for (k in 0 until 5) {
                    val lx = dx + (iw - face.landmarks[k * 2]) * scale
                    val ly = dy + face.landmarks[k * 2 + 1] * scale
                    // 白点 + 深色描边，压在皮肤上也看得清（原来的红点太跳）
                    drawCircle(Color(0xCC000000), radius = 5f, center = Offset(lx, ly))
                    drawCircle(Color(0xEBFFFFFF), radius = 3f, center = Offset(lx, ly))
                }
                // 置信度做成框左上角的小胶囊
                val label = textMeasurer.measure(
                    androidx.compose.ui.text.AnnotatedString("%.2f".format(face.score)),
                    style = TextStyle(color = Color.White, fontSize = 9.sp),
                )
                val padH = 6f
                val padV = 3f
                val lw = label.size.width + padH * 2
                val lh = label.size.height + padV * 2
                val ly = (top - lh - 4f).coerceAtLeast(0f)
                drawRoundRect(
                    color = Color(0xE630D158),
                    topLeft = Offset(left, ly),
                    size = Size(lw, lh),
                    cornerRadius = CornerRadius(lh / 2f, lh / 2f),
                )
                drawText(label, topLeft = Offset(left + padH, ly + padV))
            }
            } finally {
                Trace.endSection()
            }
        }

        // 上下渐变暗角：让画面与浮层自然过渡（iPhone 相机的做法），不是硬压一块黑
        Box(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .height(150.dp)
                .background(
                    Brush.verticalGradient(
                        0f to Color.Black.copy(alpha = 0.42f),
                        1f to Color.Transparent,
                    )
                )
        )
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(230.dp)
                .background(
                    Brush.verticalGradient(
                        0f to Color.Transparent,
                        1f to Color.Black.copy(alpha = 0.5f),
                    )
                )
        )

        // ── 顶部窄状态条：只有标题/模式/判定两行，尽量把画面让出来 ──
        val recPair = shownVerify.split(" ｜ ")
        val recLine = recPair.getOrElse(0) { "" }.removePrefix("识别：")
        val liveLine = recPair.getOrElse(1) { "—" }.removePrefix("活体：")
        val recColor = when {
            recLine.contains("陌生人") -> Ios.warning
            recLine.contains("未检测") || recLine.startsWith("—") -> Ios.label
            recLine.contains("不完整") || recLine.contains("暂无可注册") -> Ios.warning
            else -> Ios.text
        }
        val liveColor = when {
            liveLine.contains("翻拍") -> Ios.danger
            liveLine.contains("真人") -> Ios.success
            else -> Ios.label
        }

        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(horizontal = 12.dp)
                .padding(top = 4.dp)
                .fillMaxWidth(),
        ) {
            GlassCard(modifier = Modifier.fillMaxWidth(), padding = 12) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        "FaceOS",
                        color = Ios.text,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.weight(1f),
                    )
                    Chip(
                        if (client.isRemote) "双进程" else "单进程",
                        tint = Ios.text.copy(alpha = 0.9f),
                        modifier = Modifier.padding(start = 8.dp),
                    )
                    Chip(
                        if (cfg.quantized) "INT8" else "FP32",
                        tint = Ios.text.copy(alpha = 0.9f),
                        modifier = Modifier.padding(start = 5.dp),
                    )
                }
                Row(
                    modifier = Modifier
                        .padding(top = 7.dp)
                        .fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("识别", color = Ios.label, fontSize = 9.sp)
                    // fill = false：判定短的时候不撑开，长了再压缩省略，保证两列贴在一起
                    Text(
                        recLine.ifEmpty { "—" },
                        color = recColor,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier
                            .weight(1f, fill = false)
                            .padding(start = 5.dp, end = 16.dp),
                    )
                    Text("活体", color = Ios.label, fontSize = 9.sp)
                    Text(
                        liveLine,
                        color = liveColor,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier
                            .weight(1f, fill = false)
                            .padding(start = 5.dp),
                    )
                }
                val hint = listOf(notReady, faceNote, bankNote).firstOrNull { it.isNotEmpty() }
                if (hint != null) {
                    Text(
                        hint,
                        color = Ios.warning,
                        fontSize = 8.5.sp,
                        maxLines = 2,
                        modifier = Modifier.padding(top = 5.dp),
                    )
                }
            }
        }

        // ── 底部控制条：指标 + 注册/删除，放在手边不挡脸 ──
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(horizontal = 12.dp)
                .padding(bottom = 8.dp)
                .fillMaxWidth(),
        ) {
            GlassCard(modifier = Modifier.fillMaxWidth(), padding = 12) {
                Row {
                    StatCell("往返", mRt.toString(), "ms", modifier = Modifier.weight(1f))
                    StatCell("P95", mP95.toString(), "ms", modifier = Modifier.weight(1f))
                    StatCell("实测", mFps.toString(), "fps", modifier = Modifier.weight(1f))
                    StatCell("丢弃", mDrop.toString(), "帧", tint = Ios.label, modifier = Modifier.weight(1f))
                }
                Row(modifier = Modifier.padding(top = 9.dp)) {
                    PillButton(
                        text = "注册 / 覆盖 ID-1",
                        filled = true,
                        modifier = Modifier.weight(1f),
                    ) {
                        val f = lastEmbRef.get()
                        verifyTs = SystemClock.elapsedRealtime()
                        if (f == null) {
                            verify = "识别：暂无可注册特征，请正对镜头 2 秒再点 ｜ 活体：—"
                        } else {
                            val existed = matcher.enrolledIds().contains("ID-1")
                            matcher.enroll("ID-1", f)
                            bankCount = matcher.enrolledCount()
                            bankNote = ""
                            verify = if (existed) {
                                "识别：已覆盖 ID-1（重复注册=更新模板） ｜ 活体：—"
                            } else {
                                "识别：已注册 ID-1（本地保存） ｜ 活体：—"
                            }
                        }
                    }
                    PillButton(
                        text = "删除模板（$bankCount）",
                        filled = false,
                        tint = Ios.danger,
                        modifier = Modifier
                            .padding(start = 8.dp)
                            .weight(0.72f),
                    ) {
                        matcher.clear()
                        bankCount = 0
                        bankNote = ""
                        verifyTs = 0L
                        verify = "识别：人脸库已清空，下一张脸将建档为 ID-1 ｜ 活体：—"
                    }
                }
            }
            SystemStatusPanel(
                mainPid = Process.myPid(),
                aiPid = client.enginePid,
                availablePermits = { gate.availablePermits() },
                totalPermits = { gate.totalPermits() },
                inFlight = { gate.inFlightCount() },
                acceptedFrames = { gate.acceptedCount() },
                droppedFrames = { gate.droppedCount() },
                queueSize = { workers.queue.size },
                poolSize = { workers.poolSize },
                activeWorkers = { workers.activeCount },
                ipcInfo = { client.ipcSnapshot() },
                libraryInfo = {
                    buildString {
                        append(cfg.featureFingerprint())
                        append(" · 模板 $bankCount 个")
                    }
                },
                modifier = Modifier.padding(top = 8.dp),
            )
        }
    }
}

/** 推理线程池的有界队列容量：一帧位图 4.9MB，8 帧≈39MB，再大就会在 q0 场景下顶到 OOM */
private const val QUEUE_CAPACITY = 8

/** L2 归一化：归一化之后余弦就等于点积，建档一致性检查只要点积即可 */
private fun unit(v: FloatArray): FloatArray {
    var n = 0f
    for (x in v) n += x * x
    n = kotlin.math.sqrt(n)
    if (n < 1e-6f) return v
    return FloatArray(v.size) { v[it] / n }
}

/** 两个已归一化向量的余弦相似度 */
private fun cos(a: FloatArray, b: FloatArray): Float {
    if (a.size != b.size) return 0f
    var s = 0f
    for (i in a.indices) s += a[i] * b[i]
    return s
}

/** 调试用：把中间图存到应用私有目录（adb 可直接 pull） */
private fun dumpPng(context: android.content.Context, bmp: Bitmap, name: String) {
    runCatching {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        java.io.FileOutputStream(java.io.File(dir, name)).use {
            bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
        }
        Log.i("FaceOS/dbg", "dump ${java.io.File(dir, name).absolutePath} ${bmp.width}x${bmp.height}")
    }.onFailure { Log.w("FaceOS/dbg", "dump 失败 $name", it) }
}

/**
 * ImageProxy(RGBA_8888) → 正方向 Bitmap（处理 rowStride 填充与 sensor 旋转）。
 *
 * 【优化点】裁剪和旋转合成一次 createBitmap：原来"先裁一次、再转一次"要做两遍全尺寸像素操作
 * （1280×960 每遍约 4.9MB 拷贝），合并后省掉一次分配+拷贝。像素结果与逐次操作完全一致。
 */
private fun ImageProxy.toUprightBitmap(): Bitmap {
    val plane = planes[0]
    val pixelStride = plane.pixelStride
    val rowStride = plane.rowStride
    val paddedWidth = width + (rowStride - pixelStride * width) / pixelStride

    val raw = Bitmap.createBitmap(paddedWidth, height, Bitmap.Config.ARGB_8888)
    raw.copyPixelsFromBuffer(plane.buffer)

    val degrees = imageInfo.rotationDegrees
    // 既没有行填充、也不用旋转，直接用
    if (paddedWidth == width && degrees == 0) return raw

    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    // 参数 (0,0,width,height) 表示先裁掉行填充，再按 matrix 变换 —— 一步出正方向图
    val out = Bitmap.createBitmap(raw, 0, 0, width, height, matrix, true)
    raw.recycle()
    return out
}
