package com.swu.ai.faceos.bench

import android.os.SystemClock

/**
 * 真实帧率测量：按"完成时间戳"数滑窗内的帧数，而不是拿单帧耗时倒推。
 *
 * 【为什么不能用 1000/(往返ms×2) 估】那个式子里有两个凭空假设：
 *   ① 两帧之间恰好有一段等长的空闲（实际上相机 30fps 出帧、处理完立刻来下一帧，
 *      空闲量由相机节拍决定，不是由推理耗时决定）；
 *   ② 处理能力和单帧耗时的倒数是线性关系（实际上一帧里还有对齐、活体、UI 刷新等固定开销）。
 * 估出来的数会系统性偏大，写进报告就是虚报性能。这里改成老老实实数窗口内的完成帧数：
 *   fps = (窗口内帧数 − 1) × 1000 / 窗口跨度(ms)
 * 窗口取最近 [windowMs]，跨度不足 [minSpanMs] 时返回 0（"刚启动，样本不够"），
 * 避免刚开机时用两三帧算出一个 60fps 的假峰值。
 */
class FpsMeter(
    private val windowMs: Long = 3_000L,
    private val minSpanMs: Long = 500L,
    capacity: Int = 256,
) {

    private val stamps = LongArray(capacity)
    private var size = 0
    private var cursor = 0

    @Synchronized
    fun tick(nowMs: Long = SystemClock.elapsedRealtime()) {
        stamps[cursor] = nowMs
        cursor = (cursor + 1) % stamps.size
        if (size < stamps.size) size++
    }

    @Synchronized
    fun reset() {
        size = 0
        cursor = 0
    }

    /** 最近 [windowMs] 内的帧数 */
    @Synchronized
    fun framesInWindow(nowMs: Long = SystemClock.elapsedRealtime()): Int {
        val from = nowMs - windowMs
        var n = 0
        var i = 0
        while (i < size) {
            val idx = (cursor - 1 - i + stamps.size * 2) % stamps.size
            if (stamps[idx] < from) break
            n++
            i++
        }
        return n
    }

    /** 实测帧率；样本不足时返回 0 */
    @Synchronized
    fun fps(nowMs: Long = SystemClock.elapsedRealtime()): Float {
        val from = nowMs - windowMs
        var newest = -1L
        var oldest = -1L
        var n = 0
        var i = 0
        while (i < size) {
            val idx = (cursor - 1 - i + stamps.size * 2) % stamps.size
            val t = stamps[idx]
            if (t < from) break
            if (newest < 0) newest = t
            oldest = t
            n++
            i++
        }
        if (n < 3) return 0f
        val span = newest - oldest
        if (span < minSpanMs) return 0f
        return (n - 1) * 1000f / span
    }
}