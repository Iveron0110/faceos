package com.swu.ai.faceos.ui

import android.os.SystemClock
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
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
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.swu.ai.faceos.debug.ProcSampler
import com.swu.ai.faceos.ui.theme.Chip
import com.swu.ai.faceos.ui.theme.Divider
import com.swu.ai.faceos.ui.theme.GlassCard
import com.swu.ai.faceos.ui.theme.Ios
import kotlinx.coroutines.delay

/**
 * 系统状态调试页（底部卡片，1 秒刷新，可收起）。
 *
 * 观测项对应实验要求"操作系统机制展示界面"：
 *   进程维度：主进程 / :ai 进程的 PID、线程数、CPU 占用、常驻内存（VmRSS）
 *   线程维度：:ai 进程内 CPU 占用最高的几个线程（ORT worker、binder、warmup 一目了然）
 *   IPC  维度：绑定状态、远端 PID、请求/成功/失败/超时/重连计数、最近一次事务的编号与收发时间
 *   同步维度：Semaphore 许可（可用/总数）、在途、已进入、丢帧，以及推理线程池的活跃数与队列长度
 *
 * 视觉上做成 iOS 的"底部面板"：标题栏常显摘要，点一下展开全部细节。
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
    queueSize: () -> Int,
    poolSize: () -> Int,
    activeWorkers: () -> Int,
    ipcInfo: () -> String,
    libraryInfo: () -> String = { "—" },
    modifier: Modifier = Modifier,
) {
    var expanded by remember { mutableStateOf(false) }
    var mainLine by remember { mutableStateOf("采集中…") }
    var aiLine by remember { mutableStateOf("采集中…") }
    var threadLines by remember { mutableStateOf(listOf<String>()) }
    var syncLine by remember { mutableStateOf("—") }
    var poolLine by remember { mutableStateOf("—") }
    var ipcText by remember { mutableStateOf("连接中…") }
    var summary by remember { mutableStateOf("采集中…") }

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

            val topThreads = ProcSampler.threads(aiPid, limit = 5)
            val threadBase = topThreads.fold(0L) { acc, t -> acc + t.cpuTicks }

            mainLine = "PID ${main?.pid ?: mainPid} · ${main?.threads ?: 0} 线程 · CPU ${"%.0f".format(mainCpu)}% · ${(main?.rssKb ?: 0L) / 1024} MB"
            aiLine = "PID ${ai?.pid ?: aiPid} · ${ai?.threads ?: 0} 线程 · CPU ${"%.0f".format(aiCpu)}% · ${(ai?.rssKb ?: 0L) / 1024} MB"
            threadLines = topThreads.map { t ->
                val pct = if (threadBase > 0) t.cpuTicks * 100.0 / threadBase else 0.0
                "${t.name}  ${"%.0f".format(pct)}%"
            }
            val permits = availablePermits()
            val permitText = if (permits < 0) "不限流" else "$permits/${totalPermits()}"
            syncLine = "许可 $permitText · 在途 ${inFlight()} · 已进入 ${acceptedFrames()} · 丢帧 ${droppedFrames()}"
            poolLine = "frame-worker ${poolSize()} · 活跃 ${activeWorkers()} · 队列 ${queueSize()}/8"
            ipcText = ipcInfo()
            summary = "主 ${main?.pid ?: mainPid} · AI ${ai?.pid ?: aiPid} · 队列 ${queueSize()}/8 · 丢帧 ${droppedFrames()}"
            delay(1000)
        }
    }

    GlassCard(
        // 展开时给个上限 + 内部滚动：否则面板会把上面的指标/按钮顶出屏幕
        modifier = modifier
            .fillMaxWidth()
            .heightIn(max = 400.dp),
        padding = 12,
        scrollable = expanded,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable { expanded = !expanded },
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("系统状态", color = Ios.text, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
            Row(verticalAlignment = Alignment.CenterVertically) {
                Chip("1s 实时")
                Text(
                    if (expanded) "收起" else "展开",
                    color = Ios.accent,
                    fontSize = 10.sp,
                    modifier = Modifier.padding(start = 8.dp),
                )
            }
        }
        if (!expanded) {
            Text(
                summary,
                color = Ios.label,
                fontSize = 9.sp,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.padding(top = 6.dp),
                maxLines = 1,
            )
            return@GlassCard
        }
        Divider()
        SectionLabel("进程")
        MonoRow("主进程", mainLine)
        MonoRow("AI 进程", aiLine)
        Divider()
        SectionLabel("线程 · :ai 占用前 5")
        if (threadLines.isEmpty()) MonoRow("", "采样中…") else threadLines.forEach { MonoRow("", it) }
        Divider()
        SectionLabel("同步与队列")
        MonoRow("Semaphore", syncLine)
        MonoRow("线程池", poolLine)
        Divider()
        SectionLabel("IPC 通道")
        ipcText.split("\n").forEach { MonoRow("", it) }
        Divider()
        SectionLabel("人脸库")
        MonoRow("", libraryInfo())
    }
}

@Composable
private fun SectionLabel(text: String) {
    Text(
        text,
        color = Ios.labelDim,
        fontSize = 8.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.padding(bottom = 3.dp),
    )
}

@Composable
private fun MonoRow(label: String, value: String) {
    Row(modifier = Modifier.fillMaxWidth().padding(vertical = 1.dp)) {
        if (label.isNotEmpty()) {
            Text(label, color = Ios.label, fontSize = 9.sp, modifier = Modifier.padding(end = 6.dp))
        }
        Text(
            value,
            color = Ios.text.copy(alpha = 0.88f),
            fontSize = 9.sp,
            fontFamily = FontFamily.Monospace,
            lineHeight = 12.sp,
        )
    }
}
