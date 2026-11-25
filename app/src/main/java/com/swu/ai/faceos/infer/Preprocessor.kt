package com.swu.ai.faceos.infer

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.roundToInt

/** 预处理产物：CHW 字节 + letterbox 缩放比例（源图坐标 = 模型坐标 / scale） */
class PreparedFrame(
    /** 长度 3*S*S，布局 [R 平面][G 平面][B 平面]，值域 0..255，填充区为 127（归一化后≈0） */
    val chw: ByteArray,
    /** 源图最长边 → inputSize 的缩放比 */
    val scale: Float,
)

/**
 * 图像预处理：Bitmap → 模型可直接消费的 CHW 字节。
 *
 * 【关键设计】归一化 (px-127.5)/128 不在这里做，只搬运 0..255 的字节：
 *   1) byte[] 能直接过 Binder（float[] 体积是它的 4 倍，30fps 下事务开销不可接受）
 *   2) 归一化挪到 :ai 进程，和"喂给 ONNX 张量"合成一次遍历，主进程少算一遍
 */
object Preprocessor {

    fun letterboxChw(bitmap: Bitmap, inputSize: Int): PreparedFrame {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val scale = inputSize.toFloat() / max(srcW, srcH).toFloat()
        val newW = (srcW * scale).roundToInt().coerceIn(1, inputSize)
        val newH = (srcH * scale).roundToInt().coerceIn(1, inputSize)

        val scaled = if (newW == srcW && newH == srcH) bitmap
        else Bitmap.createScaledBitmap(bitmap, newW, newH, true)

        val pixels = IntArray(newW * newH)
        scaled.getPixels(pixels, 0, newW, 0, 0, newW, newH)
        if (scaled !== bitmap) scaled.recycle()

        val planeSize = inputSize * inputSize
        val chw = ByteArray(3 * planeSize) { 127.toByte() }
        for (y in 0 until newH) {
            val srcBase = y * newW
            val dstBase = y * inputSize
            for (x in 0 until newW) {
                val p = pixels[srcBase + x]
                chw[dstBase + x] = ((p shr 16) and 0xFF).toByte()
                chw[planeSize + dstBase + x] = ((p shr 8) and 0xFF).toByte()
                chw[2 * planeSize + dstBase + x] = (p and 0xFF).toByte()
            }
        }
        return PreparedFrame(chw, scale)
    }
}
