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
     */
    fun cropForLiveness(
        src: Bitmap,
        face: DetectedFace,
        size: Int = InferConfig.LIVENESS_INPUT_SIZE,
        cropScale: Float = InferConfig.LIVENESS_CROP_SCALE,
    ): Bitmap {
        val cx = (face.x1 + face.x2) / 2f
        val cy = (face.y1 + face.y2) / 2f
        val side = max(face.x2 - face.x1, face.y2 - face.y1) * cropScale
        val half = side / 2f
        // 方形区域允许越界：越界部分画成黑边，模型对黑边不敏感
        val sx = cx - half
        val sy = cy - half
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

    /** 框裁剪范围（用于调试可视化） */
    fun livenessRect(face: DetectedFace, cropScale: Float = InferConfig.LIVENESS_CROP_SCALE): FloatArray {
        val cx = (face.x1 + face.x2) / 2f
        val cy = (face.y1 + face.y2) / 2f
        val half = max(face.x2 - face.x1, face.y2 - face.y1) * cropScale / 2f
        return floatArrayOf(cx - half, cy - half, cx + half, cy + half)
    }

    /** 取面积最大的人脸（识别只认最近的那个人） */
    fun largest(faces: List<DetectedFace>): DetectedFace? =
        faces.maxByOrNull { (it.x2 - it.x1) * (it.y2 - it.y1) }

    fun clampSize(v: Float, lo: Int, hi: Int): Int = min(hi, max(lo, v.toInt()))
}
