package com.swu.ai.faceos.camera

import android.content.Context
import android.util.Log
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import android.util.Size
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * 前置摄像头采集控制：Preview 负责显示，ImageAnalysis 负责出帧。
 *
 * 【操作系统视角】
 * - ImageAnalysis 的 analyzer 跑在独立线程（executor），不在 UI 主线程，避免相机帧处理阻塞渲染；
 * - STRATEGY_KEEP_ONLY_LATEST 是"有界任务队列 + 丢旧帧"策略，等价于生产者-消费者里的容量=1 缓冲区；
 * - 输出格式设为 RGBA_8888，可直接喂给 ONNX 输入，省掉 YUV→RGB 的逐帧转换（第 7 周优化项）。
 */
class CameraController(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val previewView: PreviewView,
) {

    private var analysisExecutor: ExecutorService? = null

    fun start(onFrame: (ImageProxy) -> Unit = {}) {
        if (analysisExecutor != null) return
        val executor = Executors.newSingleThreadExecutor()
        analysisExecutor = executor

        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            val provider = providerFuture.get()

            // 分析流分辨率：人脸对齐/活体都需要足够的像素（默认 640×480 下脸只有 120px，
            // 翻拍到 80×80 后屏幕摩尔纹全丢，活体模型就分不出真人和屏幕照片）
            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(1280, 960),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                    )
                )
                .build()

            // 预览流用同一套 4:3 选型：预览与分析的宽高比必须一致，
            // 否则叠加层按 FILL_CENTER 计算出的框会和画面对不上（脸在框外）。
            val preview = Preview.Builder()
                .setResolutionSelector(resolutionSelector)
                .build()
                .also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                /*
                 * 让 CameraX 直接把帧转正，而不是我们在 Analyzer 里再拧一次。
                 * 1280×960 的 Bitmap 旋转要做约 4.9MB 的像素搬运 + 插值，实测占掉预处理的大头（约 10~20ms）；
                 * 交给 CameraX 之后 rotationDegrees 恒为 0，主进程只做裁剪和降采样。
                 */
                .setOutputImageRotationEnabled(true)
                .setResolutionSelector(resolutionSelector)
                .build()

            analysis.setAnalyzer(executor) { imageProxy ->
                try {
                    onFrame(imageProxy)
                } finally {
                    // 必须关闭，否则缓冲区不回收，相机停止出帧
                    imageProxy.close()
                }
            }

            provider.unbindAll()
            try {
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis,
                )
                Log.i(TAG, "前置摄像头绑定成功")
            } catch (e: Exception) {
                Log.e(TAG, "前置摄像头绑定失败", e)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun stop() {
        analysisExecutor?.shutdown()
        analysisExecutor = null
        try {
            ProcessCameraProvider.getInstance(context).get().unbindAll()
        } catch (e: Exception) {
            Log.e(TAG, "解绑失败", e)
        }
    }

    companion object {
        private const val TAG = "CameraController"
    }
}
