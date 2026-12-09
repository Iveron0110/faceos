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

    /**
     * 像素缓冲按线程复用。
     *
     * 原来每帧 `IntArray(newW * newH)`：320 输入下是 76.8KB/帧，跳帧检测时约 15 帧/秒，
     * 也就是每秒 1.1MB 的短期垃圾，再叠加每帧 4.9MB 的位图，GC 会被逼到每秒一次。
     * 复用之后分配只发生在尺寸变化时（一次运行里基本不会变）。
     * 用 ThreadLocal 而不是共享字段：流水线里有多条 worker 线程并行跑预处理，共享会串数据。
     */
    private val pixelBuf = ThreadLocal.withInitial { IntArray(0) }

    fun letterboxChw(bitmap: Bitmap, inputSize: Int): PreparedFrame {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val scale = inputSize.toFloat() / max(srcW, srcH).toFloat()
        val newW = (srcW * scale).roundToInt().coerceIn(1, inputSize)
        val newH = (srcH * scale).roundToInt().coerceIn(1, inputSize)

        val scaled = if (newW == srcW && newH == srcH) bitmap
        else Bitmap.createScaledBitmap(bitmap, newW, newH, true)

        val need = newW * newH
        var pixels = pixelBuf.get()
        if (pixels.size < need) {
            pixels = IntArray(need)
            pixelBuf.set(pixels)
        }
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
