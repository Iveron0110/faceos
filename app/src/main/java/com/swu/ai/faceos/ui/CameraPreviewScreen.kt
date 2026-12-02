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
import androidx.compose.foundation.layout.fillMaxSize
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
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

    Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        if (granted) {
            DetectionPreview(
                lifecycleOwner = lifecycleOwner,
                modifier = Modifier.fillMaxSize(),
                crashAiAfterMs = crashAiAfterMs,
            )
        } else {
            Text(
                text = "需要相机权限才能进行人脸检测",
                modifier = Modifier.padding(24.dp),
            )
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
            // FIT_CENTER：预览整幅显示不做裁切，叠加坐标系才能和图像一一对应
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    // 部署形态由配置决定：单进程直调 or 双进程 Binder（第 7 周"进程与 IPC"对照的两组配置）
    val cfg = remember { EngineSettings.load(context) }
    val client = remember<IInferEngine> {
        if (cfg.singleProcess) LocalEngine(context, cfg) else RemoteEngine(context, cfg)
    }
    // 人脸库落盘到应用私有目录：重启 App / 进程被回收都能恢复，且全程不出设备
    val matcher = remember {
        FaceMatcher(storeFile = java.io.File(context.filesDir, "facebank.bin"))
    }
    val latency = remember { LatencyRecorder(64) }
    val mainExecutor = remember { ContextCompat.getMainExecutor(context) }
    val counter = remember { AtomicInteger(0) }
    val dbgAlign = remember { java.util.concurrent.atomic.AtomicBoolean(false) }
    val dbgLive = remember { java.util.concurrent.atomic.AtomicBoolean(false) }

    var faces by remember { mutableStateOf<List<DetectedFace>>(emptyList()) }
    var frameSize by remember { mutableStateOf(IntSize.Zero) }
    var stats by remember { mutableStateOf("绑定 :ai 推理进程…") }
    var verify by remember { mutableStateOf("识别：— ｜ 活体：—") }
    var verifyTs by remember { mutableStateOf(0L) }
    var bankCount by remember { mutableStateOf(matcher.enrolledCount()) }
    var nowTick by remember { mutableStateOf(0L) }
    LaunchedEffect(Unit) {
        while (true) {
            nowTick = SystemClock.elapsedRealtime()
            // 推理引擎未就绪时（典型场景：手动杀掉 :ai 进程），界面要明确告诉用户正在自愈，
            // 而不是留着上一帧的数字让人误判
            if (!client.ready) {
                val why = (client as? RemoteEngine)?.lastError ?: "模型加载中"
                stats = "${client.modeName} · ${cfg.tag()} | 推理服务未就绪（$why），正在重连…"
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
        else -> "识别：未检测到人脸 ｜ 活体：—"
    }

    val controller = remember {
        CameraController(
            context = context,
            lifecycleOwner = lifecycleOwner,
            previewView = previewView,
        )
    }

    DisposableEffect(controller) {
        client.start()
        controller.start { image ->
            // 隔帧检测：相机 30fps，检测 15fps，避免分析线程被长时间占满
            if (counter.incrementAndGet() % cfg.detectEvery.coerceAtLeast(1) != 0) return@start
            Trace.beginSection("FaceOS/cam-frame")
            try {
                val prepStart = SystemClock.elapsedRealtimeNanos()
                val bitmap = image.toUprightBitmap()
                Trace.beginSection("FaceOS/preprocess")
                val prepared = runCatching {
                    Preprocessor.letterboxChw(bitmap, cfg.detInputSize)
                }.getOrNull()
                Trace.endSection()
                val prepMs = (SystemClock.elapsedRealtimeNanos() - prepStart) / 1_000_000
                val imageW = bitmap.width
                val imageH = bitmap.height
                if (prepared == null) {
                    bitmap.recycle()
                    return@start
                }

                // 检测（同步：后面还要拿这张 bitmap 做对齐裁剪）
                val reply = client.detect(prepared.chw, cfg.detInputSize, prepared.scale)
                val face = FaceAligner.largest(reply.faces)

                var recMsg = verify.substringBefore(" ｜")
                var liveMsg = verify.substringAfter(" ｜")
                // 没脸时不要把上一次的旧数值留在屏幕上（截图取证会被误读）
                if (face == null) {
                    recMsg = ""
                    liveMsg = ""
                }
                // 识别：每 3 次检测（约 6 帧）跑一次，低价值帧不浪费 CPU
                // 只处理"整张脸都在画面内"的帧：半张脸对不齐模板，建出来的档是垃圾特征
                val fullyInside = face != null &&
                    face.x1 > imageW * 0.06f && face.y1 > imageH * 0.06f &&
                    face.x2 < imageW * 0.94f && face.y2 < imageH * 0.94f &&
                    (face.x2 - face.x1) > 48f
                if (face != null && !fullyInside && counter.get() % 6 == 0) {
                    recMsg = "识别：人脸不完整，请正对镜头"
                }
                if (face != null && fullyInside && counter.get() % 6 == 0) {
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
                            if (matcher.enrolledCount() == 0) {
                                matcher.enroll("ID-1", emb)
                                bankCount = matcher.enrolledCount()
                                recMsg = "识别：已建档 ID-1（本地保存）"
                            } else {
                                val (id, sim) = matcher.match(emb)
                                val pct = (sim.coerceAtLeast(0f) * 100).toInt()
                                recMsg = if (id != null) "识别：$id 相似度 $pct%"
                                else "识别：陌生人 $pct%"
                            }
                        }
                    }
                }
                // 活体：每 2 次检测跑一次
                if (face != null && counter.get() % 4 == 0) {
                    val crop = runCatching {
                        FaceAligner.cropForLiveness(bitmap, face)
                    }.getOrNull()
                    if (crop != null) {
                        if (dbgLive.getAndSet(true).not()) dumpPng(context, crop, "live.png")
                        val chw = Preprocessor.letterboxChw(crop, InferConfig.LIVENESS_INPUT_SIZE).chw
                        crop.recycle()
                        val p = client.liveness(chw, InferConfig.LIVENESS_INPUT_SIZE)
                        Log.i("FaceOS/dbg", "live scores=${p.toList()} face=$face")
                        val real = p.getOrElse(InferConfig.LIVENESS_REAL_INDEX) { 0f }
                        liveMsg = "活体：真人置信度 ${(real * 100).toInt()}%"
                    }
                }

                bitmap.recycle()
                latency.record(reply.roundTripMs.toLong())
                val snapshot = latency.snapshot()
                val approxFps =
                    if (reply.roundTripMs > 0f) (1000 / (reply.roundTripMs * 2)).toInt() else 0
                mainExecutor.execute {
                    frameSize = IntSize(imageW, imageH)
                    faces = reply.faces
                    // 只有真的算出结果才刷新文字；结果保持 10 秒，方便停下来截图取证
                    if (recMsg.isNotEmpty() || liveMsg.isNotEmpty()) {
                        verify = "$recMsg ｜ $liveMsg"
                        verifyTs = SystemClock.elapsedRealtime()
                    }
                    stats = "${client.modeName} · ${cfg.tag()} | 样本 ${snapshot.count} 次 | 预处理 ${prepMs}ms | " +
                        "往返 ${reply.roundTripMs.toInt()}ms(服务 ${reply.serviceMs.toInt()}ms) | " +
                        "P50 ${snapshot.p50Ms}ms | P95 ${snapshot.p95Ms}ms | 约 ${approxFps}fps | " +
                        "人脸 ${reply.faces.size} | 主 ${Process.myPid()} / AI ${client.enginePid} | " +
                        "丢帧 ${client.droppedCount()}"
                }
            } finally {
                Trace.endSection()
            }
        }
        onDispose {
            controller.stop()
            client.release()
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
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
            val scale = min(size.width / iw.toFloat(), size.height / ih.toFloat())
            val dx = (size.width - iw * scale) / 2f
            val dy = (size.height - ih * scale) / 2f

            faces.forEach { face ->
                // 前置摄像头预览是镜像的，叠加层同步做水平翻转
                val left = dx + (iw - face.x2) * scale
                val right = dx + (iw - face.x1) * scale
                val top = dy + face.y1 * scale
                val bottom = dy + face.y2 * scale
                drawRect(
                    color = Color(0xFF00E676),
                    topLeft = Offset(left, top),
                    size = Size(right - left, bottom - top),
                    style = Stroke(width = 3f),
                )
            }
            } finally {
                Trace.endSection()
            }
        }

        Column(
            modifier = Modifier
                .align(Alignment.TopStart)
                .statusBarsPadding()
                .padding(8.dp)
        ) {
            Text(
                text = stats,
                color = Color(0xFFFFEB3B),
                fontSize = 9.sp,
                maxLines = 4,
                modifier = Modifier
                    .background(Color(0x99000000))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
            Text(
                text = shownVerify,
                color = Color(0xFF80D8FF),
                fontSize = 11.sp,
                maxLines = 2,
                modifier = Modifier
                    .padding(top = 4.dp)
                    .background(Color(0xCC000000))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
            Text(
                text = "重置人脸库（当前 ${bankCount} 人，本地保存）",
                color = Color(0xFFFF8A80),
                fontSize = 10.sp,
                modifier = Modifier
                    .padding(top = 4.dp)
                    .background(Color(0xCC000000))
                    .padding(horizontal = 8.dp, vertical = 5.dp)
                    .clickable {
                        matcher.clear()
                        bankCount = 0
                        verifyTs = 0L
                        verify = "识别：人脸库已清空，下一张脸将建档为 ID-1 ｜ 活体：—"
                    },
            )
        }

        // 第 3 周：系统状态调试页（进程/线程/CPU/Semaphore 观测）
        SystemStatusPanel(
            mainPid = Process.myPid(),
            aiPid = client.enginePid,
            availablePermits = { client.availablePermits() },
            droppedFrames = { client.droppedCount() },
            modifier = Modifier.align(Alignment.BottomCenter),
        )
    }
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
