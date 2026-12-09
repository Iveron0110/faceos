package com.swu.ai.faceos.infer

import android.content.Context
import android.graphics.Bitmap
import android.os.Trace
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
 * 【操作系统视角】本类现在只跑在 :ai 进程的推理 Service 里，
 * 会话在服务生命周期内常驻（不随 Activity 重建而重建），
 * 线程数固定 4（对齐天玑 8250 的 4 个大核），避免 A55 参与 barrier 同步。
 */
class FaceDetector(
    context: Context,
    private val inputSize: Int = InferConfig.DET_INPUT_SIZE,
    private val cfg: EngineConfig = EngineSettings.load(context),
) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    /** 模型加载耗时（ms），用于证明"会话常驻"的收益 */
    val loadMs: Long

    /** 实际生效的执行后端（NNAPI 申请失败会回落 CPU，要如实报告，不能假装用了 NNAPI） */
    var actualProvider: String = "CPU"
        private set

    init {
        val t0 = System.nanoTime()
        val modelBytes = context.assets.open(cfg.detModelPath()).readBytes()
        val (s, provider) = createSession(env, modelBytes, cfg)
        session = s
        actualProvider = provider
        inputName = session.inputNames.first()
        loadMs = (System.nanoTime() - t0) / 1_000_000
    }

    /**
     * 服务端入口：直接消费预处理好的 CHW 字节（来自主进程，已过 Binder）。
     *
     * @param scale 源图 → 模型输入的缩放比；返回坐标会按 1/scale 还原回源图
     */
    fun detectChw(chw: ByteArray, scale: Float = 1.0f): List<DetectedFace> {
        val planeSize = inputSize * inputSize
        if (chw.size != 3 * planeSize) return emptyList()

        // 一次遍历同时完成 byte→float 与归一化，避免两次内存往返
        // 注意：Byte 是有符号的，必须 and 0xFF 还原成 0..255，否则 >127 的像素会变负数
        val buffer = FloatBuffer.allocate(3 * planeSize)
        for (i in 0 until 3 * planeSize) {
            buffer.put(i, ((chw[i].toInt() and 0xFF) - 127.5f) / 128.0f)
        }
        buffer.rewind()

        val tensor = OnnxTensor.createTensor(
            env,
            buffer,
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()),
        )
        try {
            Trace.beginSection("FaceOS/ort-run")
            // 区间在 finally 收口：推理抛异常时也必须配对，否则该线程的 trace 栈错位
            val result = try {
                session.run(mapOf(inputName to tensor))
            } finally {
                Trace.endSection()
            }
            try {
                return decode(result, scale)
            } finally {
                result.close()
            }
        } finally {
            tensor.close()
        }
    }

    /**
     * 离线/调试入口：直接吃 Bitmap（相册照片验证、第 2 周的 Python 对照用）。
     * @param bitmap 已按 sensor 方向旋转好的 ARGB 位图（不镜像）
     */
    fun detect(bitmap: Bitmap): List<DetectedFace> {
        val prepared = Preprocessor.letterboxChw(bitmap, inputSize)
        return detectChw(prepared.chw, prepared.scale)
    }

    private fun decode(result: OrtSession.Result, scale: Float): List<DetectedFace> {
        val candidates = ArrayList<DetectedFace>(32)
        // 输出顺序：score(3) → bbox(3) → kps(3)，按 stride 8/16/32 排列
        val strides = intArrayOf(8, 16, 32)
        for (i in 0 until 3) {
            val stride = strides[i]
            val grid = inputSize / stride
            val cells = grid * grid

            val scores = result.get(i).value as Array<FloatArray>
            val bboxes = result.get(i + 3).value as Array<FloatArray>
            val kpss = result.get(i + 6).value as Array<FloatArray>
            val anchorsPerCell = scores.size / cells

            for (y in 0 until grid) {
                val cy = (y * stride).toFloat()
                for (x in 0 until grid) {
                    val cx = (x * stride).toFloat()
                    for (a in 0 until anchorsPerCell) {
                        val idx = (y * grid + x) * anchorsPerCell + a
                        val s = scores[idx][0]
                        if (s < InferConfig.DET_SCORE_THRESHOLD) continue

                        val bd = bboxes[idx]
                        val kp = kpss[idx]
                        val lm = FloatArray(10)
                        for (k in 0 until 5) {
                            lm[k * 2] = (cx + kp[k * 2] * stride) / scale
                            lm[k * 2 + 1] = (cy + kp[k * 2 + 1] * stride) / scale
                        }

                        candidates.add(
                            DetectedFace(
                                x1 = (cx - bd[0] * stride) / scale,
                                y1 = (cy - bd[1] * stride) / scale,
                                x2 = (cx + bd[2] * stride) / scale,
                                y2 = (cy + bd[3] * stride) / scale,
                                score = s,
                                landmarks = lm,
                            )
                        )
                    }
                }
            }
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
