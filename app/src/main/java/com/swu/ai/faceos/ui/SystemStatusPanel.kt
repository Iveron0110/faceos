package com.swu.ai.faceos.ui

import android.os.SystemClock
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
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
 * 观测项直接对应实验要求"操作系统机制展示界面"：
 *   进程维度：主进程 / :ai 进程的 PID、线程数、CPU 占用率、常驻内存（VmRSS）
 *   线程维度：:ai 进程内 CPU 占用最高的几个线程（能看到 ONNX Runtime 的 worker 与 binder 线程）
 *   IPC  维度：绑定状态、远端 PID、请求/成功/失败/超时/重连计数、最近一次事务的
 *             编号与发送→接收时间（要求里的"记录请求编号、发送/接收时间、PID、异常状态"）
 *   同步维度：Semaphore 许可（可用/总数）、在途任务、已进入流水线的帧数、丢帧数、
 *             推理线程池的线程数/活跃数/队列长度 —— 满足"至少三项动态状态"
 */
@Composable
fun SystemStatusPanel(
    mainPid: Int,
    aiPid: Int,
    availablePermits: () -> Int,
    totalPermits: () -> Int,
    inFlight: () -> Int,
    acceptedFrames: () -> Int,
    droppedFrames: () -> Int,
    workerInfo: () -> String,
    ipcInfo: () -> String,
    modifier: Modifier = Modifier,
) {
    var procText by remember { mutableStateOf("采集 /proc 中…") }
    var syncText by remember { mutableStateOf("") }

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

            procText = buildString {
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
                append("${ipcInfo()}")
            }
            syncText = "── 同步与队列（生产/消费）──\n" +
                "Semaphore ${if (availablePermits() < 0) "不限流" else "${availablePermits()}/${totalPermits()}"}" +
                " · 在途 ${inFlight()} · 已进入 ${acceptedFrames()} · 丢帧 ${droppedFrames()}\n" +
                workerInfo()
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
            text = procText + "\n" + syncText,
            color = Color(0xFF80D8FF),
            fontSize = 9.sp,
            fontFamily = FontFamily.Monospace,
            lineHeight = 12.sp,
        )
    }
}
