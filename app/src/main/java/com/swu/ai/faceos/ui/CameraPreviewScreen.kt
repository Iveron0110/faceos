package com.swu.ai.faceos.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Process
import android.os.SystemClock
import android.os.Trace
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageProxy
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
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
import com.swu.ai.faceos.infer.InferConfig
import com.swu.ai.faceos.infer.Preprocessor
import com.swu.ai.faceos.ipc.InferClient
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
            DetectionPreview(lifecycleOwner = lifecycleOwner, modifier = Modifier.fillMaxSize())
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
) {
    val context = LocalContext.current

    val previewView = remember {
        PreviewView(context).apply {
            // FIT_CENTER：预览整幅显示不做裁切，叠加坐标系才能和图像一一对应
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    val client = remember { InferClient(context) }
    val latency = remember { LatencyRecorder(64) }
    val mainExecutor = remember { ContextCompat.getMainExecutor(context) }
    val counter = remember { AtomicInteger(0) }

    var faces by remember { mutableStateOf<List<DetectedFace>>(emptyList()) }
    var frameSize by remember { mutableStateOf(IntSize.Zero) }
    var stats by remember { mutableStateOf("绑定 :ai 推理进程…") }

    val controller = remember {
        CameraController(
            context = context,
            lifecycleOwner = lifecycleOwner,
            previewView = previewView,
        )
    }

    DisposableEffect(controller) {
        client.bind()
        controller.start { image ->
            // 隔帧检测：相机 30fps，检测 15fps，避免分析线程被长时间占满
            if (counter.incrementAndGet() % 2 != 0) return@start
            Trace.beginSection("FaceOS/cam-frame")
            try {
                val prepStart = SystemClock.elapsedRealtimeNanos()
                val bitmap = image.toUprightBitmap()
                Trace.beginSection("FaceOS/preprocess")
                val prepared = runCatching {
                    Preprocessor.letterboxChw(bitmap, InferConfig.DET_INPUT_SIZE)
                }.getOrNull()
                Trace.endSection()
                val prepMs = (SystemClock.elapsedRealtimeNanos() - prepStart) / 1_000_000
                val imageW = bitmap.width
                val imageH = bitmap.height
                bitmap.recycle()
                if (prepared == null) return@start

                mainExecutor.execute {
                    frameSize = IntSize(imageW, imageH)
                }

                client.submit(prepared, InferConfig.DET_INPUT_SIZE) { reply ->
                    latency.record(reply.roundTripMs.toLong())
                    val snapshot = latency.snapshot()
                    val approxFps =
                        if (reply.roundTripMs > 0f) (1000 / (reply.roundTripMs * 2)).toInt() else 0
                    mainExecutor.execute {
                        faces = reply.faces
                        stats = "样本 ${snapshot.count} 次 | 预处理 ${prepMs}ms | " +
                            "往返 ${reply.roundTripMs.toInt()}ms(服务 ${reply.serviceMs.toInt()}ms) | " +
                            "P50 ${snapshot.p50Ms}ms | P95 ${snapshot.p95Ms}ms | 约 ${approxFps}fps | " +
                            "人脸 ${reply.faces.size} | 主 ${Process.myPid()} / AI ${client.remotePid} | " +
                            "丢帧 ${client.droppedCount()}"
                    }
                }
            } finally {
                Trace.endSection()
            }
        }
        onDispose {
            controller.stop()
            client.unbind()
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

        Text(
            text = stats,
            color = Color(0xFFFFEB3B),
            fontSize = 9.sp,
            maxLines = 4,
            modifier = Modifier
                .align(Alignment.TopStart)
                .statusBarsPadding()
                .padding(8.dp)
                .background(Color(0x99000000))
                .padding(horizontal = 8.dp, vertical = 4.dp),
        )

        // 第 3 周：系统状态调试页（进程/线程/CPU/Semaphore 观测）
        SystemStatusPanel(
            mainPid = Process.myPid(),
            aiPid = client.remotePid,
            availablePermits = { client.availablePermits() },
            droppedFrames = { client.droppedCount() },
            modifier = Modifier.align(Alignment.BottomCenter),
        )
    }
}

/** ImageProxy(RGBA_8888) → 正方向 Bitmap（处理 rowStride 填充与 sensor 旋转） */
private fun ImageProxy.toUprightBitmap(): Bitmap {
    val plane = planes[0]
    val pixelStride = plane.pixelStride
    val rowStride = plane.rowStride
    val paddedWidth = width + (rowStride - pixelStride * width) / pixelStride

    val raw = Bitmap.createBitmap(paddedWidth, height, Bitmap.Config.ARGB_8888)
    raw.copyPixelsFromBuffer(plane.buffer)

    val cropped = if (paddedWidth != width) {
        Bitmap.createBitmap(raw, 0, 0, width, height).also { raw.recycle() }
    } else {
        raw
    }

    val degrees = imageInfo.rotationDegrees
    if (degrees == 0) return cropped

    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    val rotated = Bitmap.createBitmap(cropped, 0, 0, cropped.width, cropped.height, matrix, true)
    cropped.recycle()
    return rotated
}
