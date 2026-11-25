package com.swu.ai.faceos.debug

import java.io.File

/**
 * 直接读 /proc 的轻量采样器（不依赖任何系统 API 权限）。
 *
 * 【操作系统视角】这正是实验报告里"线程与调度观测"的证据来源：
 *   /proc/<pid>/stat   → utime/stime（用户态/内核态 CPU 节拍）
 *   /proc/<pid>/status → Threads / VmRSS
 *   /proc/<pid>/task/<tid>/stat → 每个线程的名字与 CPU 节拍，可以看出 ORT 的 worker 线程
 *
 * 主进程与 :ai 进程同 UID，因此彼此读 /proc 是允许的（跨 UID 才会被 SELinux 拦住）。
 */
object ProcSampler {

    /** Linux USER_HZ 在 Android 上固定为 100：1 秒 = 100 个节拍 */
    private const val HZ = 100.0

    data class ProcInfo(
        val pid: Int,
        val name: String,
        val threads: Int,
        val cpuTicks: Long,
        val rssKb: Long,
        val state: Char,
    )

    data class ThreadInfo(
        val tid: Int,
        val name: String,
        val cpuTicks: Long,
    )

    fun read(pid: Int): ProcInfo? {
        if (pid <= 0) return null
        val stat = runCatching { File("/proc/$pid/stat").readText() }.getOrNull() ?: return null
        val rpar = stat.lastIndexOf(')')
        if (rpar < 0) return null
        val name = stat.substring(stat.indexOf('(') + 1, rpar)
        // comm 之后从第 3 个字段（state）开始
        val rest = stat.substring(rpar + 2).split(' ')
        if (rest.size < 13) return null
        val state = rest[0].firstOrNull() ?: '?'
        val utime = rest[11].toLongOrNull() ?: 0L
        val stime = rest[12].toLongOrNull() ?: 0L

        var threads = 0
        var rssKb = 0L
        runCatching {
            File("/proc/$pid/status").forEachLine { line ->
                when {
                    line.startsWith("Threads:") -> threads = line.substringAfter(':').trim().toIntOrNull() ?: 0
                    line.startsWith("VmRSS:") -> rssKb = line.substringAfter(':').trim().substringBefore(' ').toLongOrNull() ?: 0L
                }
            }
        }
        return ProcInfo(pid, name, threads, utime + stime, rssKb, state)
    }

    /** 按 CPU 节拍倒序列出线程（最多 limit 个），用于观察 ORT worker 的分布 */
    fun threads(pid: Int, limit: Int = 5): List<ThreadInfo> {
        val taskDir = File("/proc/$pid/task")
        val tids = taskDir.list() ?: return emptyList()
        val out = ArrayList<ThreadInfo>(tids.size)
        for (tid in tids) {
            val stat = runCatching { File("/proc/$pid/task/$tid/stat").readText() }.getOrNull() ?: continue
            val rpar = stat.lastIndexOf(')')
            if (rpar < 0) continue
            val name = stat.substring(stat.indexOf('(') + 1, rpar)
            val rest = stat.substring(rpar + 2).split(' ')
            if (rest.size < 13) continue
            val ticks = (rest[11].toLongOrNull() ?: 0L) + (rest[12].toLongOrNull() ?: 0L)
            out.add(ThreadInfo(tid.toIntOrNull() ?: 0, name, ticks))
        }
        return out.sortedByDescending { it.cpuTicks }.take(limit)
    }

    /** 两拍之间的 CPU 使用率（0..N00%），dtMs 为采样间隔 */
    fun cpuPercent(prevTicks: Long, curTicks: Long, dtMs: Long): Double {
        if (dtMs <= 0) return 0.0
        val delta = (curTicks - prevTicks).coerceAtLeast(0)
        return delta / HZ / (dtMs / 1000.0) * 100.0
    }
}
