package com.swu.ai.faceos.bench

/**
 * 时延采样器：环形缓冲 + P50/P95 统计。
 *
 * 实验要求明确"至少记录每种配置的多次重复测试，报告样本数、平均值及 P50/P95"，
 * 这就是那个采集端。用环形缓冲避免长时间运行导致内存增长（O(1) 写入）。
 */
class LatencyRecorder(private val capacity: Int = 256) {

    private val samples = LongArray(capacity)
    private var size = 0
    private var cursor = 0
    private var total = 0L

    @Synchronized
    fun record(millis: Long) {
        samples[cursor] = millis
        cursor = (cursor + 1) % capacity
        if (size < capacity) size++
        total += millis
    }

    @Synchronized
    fun count(): Int = size

    @Synchronized
    fun average(): Double = if (size == 0) 0.0 else total.toDouble() / size

    @Synchronized
    fun percentile(p: Double): Long {
        if (size == 0) return 0L
        val copy = LongArray(size) { samples[it] }.sorted()
        val rank = ((p / 100.0) * (size - 1)).toInt().coerceIn(0, size - 1)
        return copy[rank]
    }

    @Synchronized
    fun snapshot(): Stats {
        if (size == 0) return Stats(0, 0.0, 0L, 0L, 0L)
        val copy = LongArray(size) { samples[it] }.sorted()
        return Stats(
            count = size,
            averageMs = total.toDouble() / size,
            p50Ms = copy[((size - 1) * 0.50).toInt()],
            p95Ms = copy[((size - 1) * 0.95).toInt()],
            maxMs = copy[size - 1],
        )
    }

    @Synchronized
    fun reset() {
        size = 0
        cursor = 0
        total = 0L
    }

    data class Stats(
        val count: Int,
        val averageMs: Double,
        val p50Ms: Long,
        val p95Ms: Long,
        val maxMs: Long,
    )
}
