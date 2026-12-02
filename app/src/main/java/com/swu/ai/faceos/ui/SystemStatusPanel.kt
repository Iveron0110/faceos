package com.swu.ai.faceos.ui

import android.os.SystemClock
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.swu.ai.faceos.debug.ProcSampler
import kotlinx.coroutines.delay

/**
 * 系统状态调试页（叠加在预览底部，每秒刷新一次）。
 *
 * 观测项对应实验要求"系统状态调试页"：
 *   进程维度：PID / 线程数 / CPU 占用率 / 常驻内存（VmRSS）
 *   线程维度：:ai 进程内 CPU 占用最高的几个线程（能看到 ONNX Runtime 的 worker）
 *   调度维度：可用许可数（Semaphore 剩余）与累计丢帧数
 */
@Composable
fun SystemStatusPanel(
    mainPid: Int,
    aiPid: Int,
    availablePermits: () -> Int,
    droppedFrames: () -> Int,
    modifier: Modifier = Modifier,
) {
    var text by remember { mutableStateOf("采集 /proc 中…") }

    LaunchedEffect(aiPid) {
        var lastWall = SystemClock.elapsedRealtime()
        var lastMain = ProcSampler.read(mainPid)?.cpuTicks ?: 0L
        var lastAi = ProcSampler.read(aiPid)?.cpuTicks ?: 0L

        while (true) {
            val now = SystemClock.elapsedRealtime()
            val dt = now - lastWall
            val main = ProcSampler.read(mainPid)
            val ai = ProcSampler.read(aiPid)
            val mainCpu = ProcSampler.cpuPercent(lastMain, main?.cpuTicks ?: lastMain, dt)
            val aiCpu = ProcSampler.cpuPercent(lastAi, ai?.cpuTicks ?: lastAi, dt)
            lastWall = now
            lastMain = main?.cpuTicks ?: lastMain
            lastAi = ai?.cpuTicks ?: lastAi

            val topThreads = ProcSampler.threads(aiPid, limit = 6)
            val threadBase = topThreads.fold(0L) { acc, t -> acc + t.cpuTicks }

            text = buildString {
                appendLine("── 系统状态（/proc 采样，1s 刷新）──")
                appendLine(
                    "主进程 ${main?.pid ?: mainPid}  线程 ${main?.threads ?: 0}  " +
                        "CPU ${"%.0f".format(mainCpu)}%(累计)  内存 ${(main?.rssKb ?: 0L) / 1024} MB"
                )
                appendLine(
                    "AI 进程 ${ai?.pid ?: aiPid}  线程 ${ai?.threads ?: 0}  " +
                        "CPU ${"%.0f".format(aiCpu)}%(累计)  内存 ${(ai?.rssKb ?: 0L) / 1024} MB"
                )
                topThreads.forEach { t ->
                    val pct = if (threadBase > 0) t.cpuTicks * 100.0 / threadBase else 0.0
                    appendLine("  · ${t.name} tid ${t.tid}  占本进程 ${"%.0f".format(pct)}%")
                }
                val permits = availablePermits()
                append("Semaphore 剩余许可 ${if (permits < 0) "不限" else permits.toString()}  丢帧 ${droppedFrames()}")
            }
            delay(1000)
        }
    }

    Column(
        modifier = modifier
            .navigationBarsPadding()
            .padding(8.dp)
            .background(Color(0xCC000000))
            .padding(horizontal = 8.dp, vertical = 6.dp),
        horizontalAlignment = Alignment.Start,
    ) {
        Text(
            text = text,
            color = Color(0xFF80D8FF),
            fontSize = 9.sp,
            fontFamily = FontFamily.Monospace,
            lineHeight = 12.sp,
        )
    }
}
