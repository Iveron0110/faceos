package com.swu.ai.faceos.infer

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.roundToInt

/** 一张人脸的检测结果，坐标已映射回输入位图（未镜像前的原图坐标） */
data class DetectedFace(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val landmarks: FloatArray,
)

/**
 * SCRFD-500M-KPS 端侧检测器（ONNX Runtime CPU EP）。
 *
 * 输入：1×3×S×S，RGB，(px-127.5)/128，S = InferConfig.DET_INPUT_SIZE
 * 输出：9 个张量 = 3 个 stride × {score[N,1], bbox[N,4], kps[N,10]}
 *       320 输入时 N = 3200 / 800 / 200（stride 8/16/32，每位置 2 个 anchor）
 *
 * 【操作系统视角】推理跑在 CameraX 的分析线程上，与 UI 主线程分离；
 * 线程数固定 4（对齐天玑 8250 的 4 个大核），避免 A55 参与 barrier 同步。
 */
class FaceDetector(
    context: Context,
    private val inputSize: Int = InferConfig.DET_INPUT_SIZE,
) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    init {
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(InferConfig.INTRA_OP_THREADS)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val modelBytes = context.assets.open(InferConfig.MODEL_DET).readBytes()
        session = env.createSession(modelBytes, options)
        inputName = session.inputNames.first()
    }

    /**
     * @param bitmap 已按 sensor 方向旋转好的 ARGB 位图（不镜像）
     * @return 过滤 + NMS 后人脸框，坐标对应 bitmap 像素
     */
    fun detect(bitmap: Bitmap): List<DetectedFace> {
        val srcW = bitmap.width
        val srcH = bitmap.height
        if (srcW == 0 || srcH == 0) return emptyList()

        // 等比缩放到 inputSize 内，左上角对齐，剩余区域补 0（等价于 letterbox，但无居中偏移）
        val scale = inputSize.toFloat() / max(srcW, srcH).toFloat()
        val newW = (srcW * scale).roundToInt().coerceIn(1, inputSize)
        val newH = (srcH * scale).roundToInt().coerceIn(1, inputSize)

        val scaled = if (newW == srcW && newH == srcH) bitmap
        else Bitmap.createScaledBitmap(bitmap, newW, newH, true)

        val pixels = IntArray(newW * newH)
        scaled.getPixels(pixels, 0, newW, 0, 0, newW, newH)
        if (scaled !== bitmap) scaled.recycle()

        // CHW + RGB 归一化
        val planeSize = inputSize * inputSize
        val buffer = FloatBuffer.allocate(3 * planeSize)
        for (y in 0 until newH) {
            val rowBase = y * newW
            val dstRow = y * inputSize
            for (x in 0 until newW) {
                val p = pixels[rowBase + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                buffer.put(dstRow + x, (r - 127.5f) / 128.0f)
                buffer.put(planeSize + dstRow + x, (g - 127.5f) / 128.0f)
                buffer.put(2 * planeSize + dstRow + x, (b - 127.5f) / 128.0f)
            }
        }
        buffer.rewind()

        val inputTensor = OnnxTensor.createTensor(
            env,
            buffer,
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()),
        )

        val candidates = ArrayList<DetectedFace>(32)
        try {
            val result = session.run(mapOf(inputName to inputTensor))
            try {
                // 输出顺序：score(3) → bbox(3) → kps(3)，按 stride 8/16/32 排列
                val strides = intArrayOf(8, 16, 32)
                for (i in 0 until 3) {
                    val stride = strides[i]
                    val grid = inputSize / stride
                    val cells = grid * grid

                    val scores = (result.get(i).value as Array<FloatArray>)
                    val bboxes = (result.get(i + 3).value as Array<FloatArray>)
                    val kpss = (result.get(i + 6).value as Array<FloatArray>)
                    val anchorsPerCell = scores.size / cells

                    for (y in 0 until grid) {
                        for (x in 0 until grid) {
                            val cx = (x * stride).toFloat()
                            val cy = (y * stride).toFloat()
                            for (a in 0 until anchorsPerCell) {
                                val idx = (y * grid + x) * anchorsPerCell + a
                                val s = scores[idx][0]
                                if (s < InferConfig.DET_SCORE_THRESHOLD) continue

                                val bd = bboxes[idx]
                                val x1 = cx - bd[0] * stride
                                val y1 = cy - bd[1] * stride
                                val x2 = cx + bd[2] * stride
                                val y2 = cy + bd[3] * stride

                                val kp = kpss[idx]
                                val lm = FloatArray(10)
                                for (k in 0 until 5) {
                                    lm[k * 2] = cx + kp[k * 2] * stride
                                    lm[k * 2 + 1] = cy + kp[k * 2 + 1] * stride
                                }

                                // 映射回源图坐标
                                candidates.add(
                                    DetectedFace(
                                        x1 = x1 / scale,
                                        y1 = y1 / scale,
                                        x2 = x2 / scale,
                                        y2 = y2 / scale,
                                        score = s,
                                        landmarks = lm.map { it / scale }.toFloatArray(),
                                    )
                                )
                            }
                        }
                    }
                }
            } finally {
                result.close()
            }
        } finally {
            inputTensor.close()
        }

        return nms(candidates, InferConfig.DET_NMS_THRESHOLD, maxResults = 5)
    }

    private fun nms(input: List<DetectedFace>, iouThreshold: Float, maxResults: Int): List<DetectedFace> {
        if (input.isEmpty()) return emptyList()
        val sorted = input.sortedByDescending { it.score }
        val kept = ArrayList<DetectedFace>(maxResults)
        val suppressed = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            kept.add(a)
            if (kept.size >= maxResults) break
            for (j in i + 1 until sorted.size) {
                if (!suppressed[j] && iou(a, sorted[j]) > iouThreshold) suppressed[j] = true
            }
        }
        return kept
    }

    private fun iou(a: DetectedFace, b: DetectedFace): Float {
        val xx1 = max(a.x1, b.x1)
        val yy1 = max(a.y1, b.y1)
        val xx2 = kotlin.math.min(a.x2, b.x2)
        val yy2 = kotlin.math.min(a.y2, b.y2)
        val w = xx2 - xx1
        val h = yy2 - yy1
        if (w <= 0f || h <= 0f) return 0f
        val inter = w * h
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        return inter / (areaA + areaB - inter)
    }

    fun close() {
        session.close()
    }
}
