package com.swu.ai.faceos.infer

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import kotlin.math.max
import kotlin.math.min

/**
 * 人脸对齐与裁剪。
 *
 * 【为什么必须对齐】SCRFD 给出的人脸可能带 ±30° 滚转、任意大小和位置；
 * EdgeFace 是在"两眼水平、固定构图"的 112×112 图上训练的，
 * 直接把检测框 resize 过去会让同一张脸在不同姿态下的特征差得很远（相似度掉 10~20 个百分点）。
 *
 * 做法：用 5 点关键点里的"双眼 + 鼻尖"3 点做仿射变换（Matrix.setPolyToPoly），
 * 把脸摆到 ArcFace 的标准 112 模板位置上，再裁剪。
 */
object FaceAligner {

    /** ArcFace 112×112 标准模板的 5 个关键点坐标 */
    private val ARC_TEMPLATE = floatArrayOf(
        38.2946f, 51.6963f,   // 左眼
        73.5318f, 51.5014f,   // 右眼
        56.0252f, 71.7366f,   // 鼻尖
        41.5493f, 92.3655f,   // 左嘴角
        70.7299f, 92.2041f,   // 右嘴角
    )

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

    /** 识别输入：对齐后的 112×112 */
    fun alignForRecognition(src: Bitmap, face: DetectedFace, size: Int = InferConfig.REC_INPUT_SIZE): Bitmap? {
        if (face.landmarks.size < 6) return null
        val srcPts = floatArrayOf(
            face.landmarks[0], face.landmarks[1],
            face.landmarks[2], face.landmarks[3],
            face.landmarks[4], face.landmarks[5],
        )
        val dstPts = floatArrayOf(
            ARC_TEMPLATE[0], ARC_TEMPLATE[1],
            ARC_TEMPLATE[2], ARC_TEMPLATE[3],
            ARC_TEMPLATE[4], ARC_TEMPLATE[5],
        )
        val matrix = Matrix()
        if (!matrix.setPolyToPoly(srcPts, 0, dstPts, 0, 3)) return null
        // 模板坐标是按 112 定义的，其它尺寸按比例缩放
        if (size != 112) {
            val s = size / 112f
            matrix.postScale(s, s)
        }
        return Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888).also { out ->
            Canvas(out).apply {
                drawColor(Color.BLACK)
                drawBitmap(src, matrix, paint)
            }
        }
    }

    /**
     * 活体输入：以人脸中心为心、边长 = 框宽 × cropScale 的正方形，缩放到 size×size。
     * MiniFASNet 训练时就是这个"宽松裁剪"，框贴太紧反而判不出翻拍。
     *
     * 【为什么要收缩】自拍场景里人脸几乎占满画面（框高 470px、画面高 960px），
     * 2.7 倍一放就是 1280px 的正方形，四周全是画出来的黑边。实测这种"人脸只占中间、
     * 周围一大圈纯黑"的输入会被判成翻拍（真人 p=0.0000）；把边长压到画面内、让脸
     * 真正填满输入后，同一张脸 p=0.9996。所以边长生出画面时按画面短边截断。
     */
    fun cropForLiveness(
        src: Bitmap,
        face: DetectedFace,
        size: Int = InferConfig.LIVENESS_INPUT_SIZE,
        cropScale: Float = InferConfig.LIVENESS_CROP_SCALE,
    ): Bitmap {
        val cx = (face.x1 + face.x2) / 2f
        val cy = (face.y1 + face.y2) / 2f
        val side = min(
            max(face.x2 - face.x1, face.y2 - face.y1) * cropScale,
            min(src.width, src.height).toFloat(),
        )
        // 正方形必须整块落在画面内：中心可以偏，但不许把黑边喂给模型
        val sx = (cx - side / 2f).coerceIn(0f, (src.width - side).coerceAtLeast(0f))
        val sy = (cy - side / 2f).coerceIn(0f, (src.height - side).coerceAtLeast(0f))
        val matrix = Matrix()
        matrix.postTranslate(-sx, -sy)
        matrix.postScale(size / side, size / side)
        return Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888).also { out ->
            Canvas(out).apply {
                drawColor(Color.BLACK)
                drawBitmap(src, matrix, paint)
            }
        }
    }

    /** 框裁剪范围（用于调试可视化），与 [cropForLiveness] 同一套截断规则 */
    fun livenessRect(
        face: DetectedFace,
        cropScale: Float = InferConfig.LIVENESS_CROP_SCALE,
        srcW: Int = Int.MAX_VALUE,
        srcH: Int = Int.MAX_VALUE,
    ): FloatArray {
        val cx = (face.x1 + face.x2) / 2f
        val cy = (face.y1 + face.y2) / 2f
        val side = min(max(face.x2 - face.x1, face.y2 - face.y1) * cropScale, min(srcW, srcH).toFloat())
        val sx = (cx - side / 2f).coerceIn(0f, (srcW - side).coerceAtLeast(0f))
        val sy = (cy - side / 2f).coerceIn(0f, (srcH - side).coerceAtLeast(0f))
        return floatArrayOf(sx, sy, sx + side, sy + side)
    }

    /** 取面积最大的人脸（识别只认最近的那个人） */
    fun largest(faces: List<DetectedFace>): DetectedFace? =
        faces.maxByOrNull { (it.x2 - it.x1) * (it.y2 - it.y1) }

    fun clampSize(v: Float, lo: Int, hi: Int): Int = min(hi, max(lo, v.toInt()))
}
