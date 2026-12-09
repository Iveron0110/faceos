package com.swu.ai.faceos.infer

import android.util.Log
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import kotlin.math.sqrt

/**
 * 特征比对：L2 归一化 + 余弦相似度 + 本地人脸库。
 *
 * EdgeFace 输出的是 512 维嵌入（未归一化），比对的正确做法是先把两边都归一化，
 * 再点积 —— 这样余弦相似度就等于点积，省掉一次除法。
 * 阈值取 0.35（EdgeFace 官方在 LFW 上的 1:1 验证阈值约在 0.3~0.4 之间）；
 * 同一人在前置摄像头下通常能到 0.7 以上，陌生人一般低于 0.2。
 *
 * 【操作系统视角 · 数据落地】
 * 人脸特征只写在本应用的私有目录（/data/data/com.swu.ai.faceos/files/facebank.bin），
 * 不出进程、不出设备、不上传网络。理由：
 *   1. 512 float × 4B ≈ 2KB/人，纯本地文件足够，不必引入数据库；
 *   2. 私有目录受 Linux uid 权限保护，其他应用读不到；
 *   3. 进程被系统回收 / App 重启后仍能恢复，演示时不会"档案丢了"。
 */
class FaceMatcher(
    private val threshold: Float = 0.35f,
    /** 人脸库落盘位置；为 null 时退化为纯内存（仅调试用） */
    private val storeFile: File? = null,
    /**
     * 特征来源指纹：写清了"这批特征是哪一档模型、多大输入"算出来的。
     *
     * 【为什么必须有】INT8 量化模型和 FP32 模型输出的不是同一个特征空间 ——
     * 同一张脸在两边算出来的 512 维向量余弦只有 0.916，跨档比对会把本人判成陌生人。
     * 因此库文件必须绑定指纹：换档（量化/单双进程/输入尺寸）后旧库直接作废，
     * 而不是让用户对着"陌生人 37%"猜是不是模型坏了。
     */
    private val fingerprint: String = "",
) {

    data class Entry(val id: String, val feature: FloatArray)

    private val entries = ArrayList<Entry>()

    /** 非 null 表示磁盘上的旧库与当前模型档位不一致，已作废 */
    @Volatile
    var staleReason: String? = null
        private set

    init {
        load()
    }

    @Synchronized
    fun enroll(id: String, feature: FloatArray) {
        entries.removeAll { it.id == id }
        entries.add(Entry(id, l2(feature)))
        staleReason = null
        save()
    }

    @Synchronized
    fun enrolledCount(): Int = entries.size

    @Synchronized
    fun enrolledIds(): List<String> = entries.map { it.id }

    @Synchronized
    fun clear() {
        entries.clear()
        save()
    }

    @Synchronized
    fun delete(id: String): Boolean {
        val removed = entries.removeAll { it.id == id }
        if (removed) save()
        return removed
    }

    /** @return (命中的 id, 最高相似度)；库为空或低于阈值时 id 为 null */
    @Synchronized
    fun match(feature: FloatArray): Pair<String?, Float> {
        if (entries.isEmpty()) return null to 0f
        val q = l2(feature)
        var bestId: String? = null
        var best = -1f
        for (e in entries) {
            if (e.feature.size != q.size) continue
            var dot = 0f
            for (i in q.indices) dot += q[i] * e.feature[i]
            if (dot > best) {
                best = dot
                bestId = e.id
            }
        }
        return if (best >= threshold) bestId to best else null to best
    }

    // ---- 本地持久化：MAGIC + 指纹 + 条数 + [id + 维度 + floats] ----

    @Synchronized
    private fun save() {
        val f = storeFile ?: return
        runCatching {
            f.parentFile?.mkdirs()
            // 先写临时文件再改名，避免写到一半进程被杀导致人脸库损坏
            val tmp = File(f.parentFile, f.name + ".tmp")
            DataOutputStream(tmp.outputStream().buffered()).use { out ->
                out.writeInt(MAGIC)
                out.writeUTF(fingerprint)
                out.writeInt(entries.size)
                entries.forEach { e ->
                    out.writeUTF(e.id)
                    out.writeInt(e.feature.size)
                    e.feature.forEach { out.writeFloat(it) }
                }
            }
            if (!tmp.renameTo(f)) {
                f.delete()
                tmp.renameTo(f)
            }
            Log.i(TAG, "人脸库已保存 ${entries.size} 条 → ${f.absolutePath}（指纹 $fingerprint）")
        }.onFailure { Log.e(TAG, "人脸库保存失败", it) }
    }

    @Synchronized
    private fun load() {
        val f = storeFile ?: return
        if (!f.exists()) return
        runCatching {
            DataInputStream(f.inputStream().buffered()).use { input ->
                val magic = input.readInt()
                require(magic == MAGIC) { "人脸库文件格式不匹配" }
                val diskFingerprint = input.readUTF()
                // 指纹不一致：宁可空库重来，也不能拿旧特征去比对新模型
                if (diskFingerprint != fingerprint) {
                    staleReason = "人脸库来自 $diskFingerprint，当前是 $fingerprint，已作废"
                    Log.w(TAG, staleReason!!)
                    return@use
                }
                val n = input.readInt()
                repeat(n) {
                    val id = input.readUTF()
                    val dim = input.readInt()
                    val feat = FloatArray(dim) { input.readFloat() }
                    entries.add(Entry(id, feat))
                }
            }
            if (staleReason == null) {
                Log.i(TAG, "人脸库已载入 ${entries.size} 条 ← ${f.absolutePath}（指纹 $fingerprint）")
            }
        }.onFailure {
            entries.clear()
            staleReason = "人脸库格式已升级（新增模型指纹），旧库作废，需重新建档"
            Log.e(TAG, "人脸库载入失败，按空库处理", it)
        }
        // 作废的库立刻删掉：留着只会在下次启动时反复提示
        if (staleReason != null) {
            entries.clear()
            runCatching { f.delete() }
        }
    }

    private fun l2(v: FloatArray): FloatArray {
        var n = 0f
        for (x in v) n += x * x
        n = sqrt(n)
        if (n < 1e-6f) return v
        return FloatArray(v.size) { v[it] / n }
    }

    companion object {
        private const val TAG = "FaceMatcher"
        // "FAC2"：带模型指纹的二代格式；旧的无指纹库（"FACE"）会被判为不兼容并作废
        private const val MAGIC = 0x46414332
    }
}
