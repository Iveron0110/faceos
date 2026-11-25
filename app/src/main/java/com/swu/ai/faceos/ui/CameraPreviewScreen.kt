package com.swu.ai.faceos.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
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
import com.swu.ai.faceos.infer.FaceDetector
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.min

/**
 * 前置摄像头实时预览 + SCRFD 人脸检测叠加（第 2 周交付）。
 *
 * 数据流：CameraX(ImageAnalysis, RGBA_8888) → 旋转成正常方向 → 等比缩放进 320×320
 *        → ONNX Runtime(CPU, 4 线程) → 置信度过滤 + NMS → 叠加画框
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

    val detector = remember { runCatching { FaceDetector(context) }.getOrNull() }
    val latency = remember { LatencyRecorder(64) }
    val mainExecutor = remember { ContextCompat.getMainExecutor(context) }
    val counter = remember { AtomicInteger(0) }

    var faces by remember { mutableStateOf<List<DetectedFace>>(emptyList()) }
    var frameSize by remember { mutableStateOf(IntSize.Zero) }
    var stats by remember { mutableStateOf("模型加载中…") }

    val controller = remember {
        CameraController(
            context = context,
            lifecycleOwner = lifecycleOwner,
            previewView = previewView,
        )
    }

    DisposableEffect(controller) {
        controller.start { image ->
            val det = detector ?: return@start
            // 隔帧检测：相机 30fps，检测 15fps，避免分析线程被长时间占满
            if (counter.incrementAndGet() % 2 != 0) return@start

            val begin = SystemClock.elapsedRealtimeNanos()
            val bitmap = image.toUprightBitmap()
            val result = runCatching { det.detect(bitmap) }.getOrElse { emptyList() }
            val costMs = (SystemClock.elapsedRealtimeNanos() - begin) / 1_000_000
            val imageW = bitmap.width
            val imageH = bitmap.height
            bitmap.recycle()

            latency.record(costMs)
            val snapshot = latency.snapshot()
            val approxFps = if (costMs > 0) 1000 / (costMs * 2) else 0
            mainExecutor.execute {
                faces = result
                frameSize = IntSize(imageW, imageH)
                stats = "样本 ${snapshot.count} 次 | 单帧 ${costMs}ms | P50 ${snapshot.p50Ms}ms | " +
                    "P95 ${snapshot.p95Ms}ms | 约 ${approxFps}fps | 人脸 ${result.size}"
            }
        }
        onDispose {
            controller.stop()
            detector?.close()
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
        }

        Text(
            text = stats,
            color = Color(0xFFFFEB3B),
            fontSize = 10.sp,
            maxLines = 2,
            modifier = Modifier
                .align(Alignment.TopStart)
                .statusBarsPadding()
                .padding(8.dp)
                .background(Color(0x99000000))
                .padding(horizontal = 8.dp, vertical = 4.dp),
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
