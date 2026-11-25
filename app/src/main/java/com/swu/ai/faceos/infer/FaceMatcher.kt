package com.swu.ai.faceos.infer

import kotlin.math.sqrt

/**
 * 特征比对：L2 归一化 + 余弦相似度 + 内存人脸库。
 *
 * EdgeFace 输出的是 512 维嵌入（未归一化），比对的正确做法是先把两边都归一化，
 * 再点积 —— 这样余弦相似度就等于点积，省掉一次除法。
 * 阈值取 0.35（EdgeFace 官方在 LFW 上的 1:1 验证阈值约在 0.3~0.4 之间）；
 * 同一人在前置摄像头下通常能到 0.7 以上，陌生人一般低于 0.2。
 */
class FaceMatcher(private val threshold: Float = 0.35f) {

    data class Entry(val id: String, val feature: FloatArray)

    private val entries = ArrayList<Entry>()

    fun enroll(id: String, feature: FloatArray) {
        entries.add(Entry(id, l2(feature)))
    }

    fun enrolledCount(): Int = entries.size

    fun clear() = entries.clear()

    /** @return (命中的 id, 最高相似度)；库为空或低于阈值时 id 为 null */
    fun match(feature: FloatArray): Pair<String?, Float> {
        if (entries.isEmpty()) return null to 0f
        val q = l2(feature)
        var bestId: String? = null
        var best = -1f
        for (e in entries) {
            var dot = 0f
            for (i in q.indices) dot += q[i] * e.feature[i]
            if (dot > best) {
                best = dot
                bestId = e.id
            }
        }
        return if (best >= threshold) bestId to best else null to best
    }

    private fun l2(v: FloatArray): FloatArray {
        var n = 0f
        for (x in v) n += x * x
        n = sqrt(n)
        if (n < 1e-6f) return v
        return FloatArray(v.size) { v[it] / n }
    }
}
