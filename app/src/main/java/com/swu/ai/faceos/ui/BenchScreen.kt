package com.swu.ai.faceos.ui

import android.util.Log
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.swu.ai.faceos.bench.BenchRunner
import com.swu.ai.faceos.infer.EngineSettings
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * 无人值守基准页：`am start ... --ez bench true --es cfg "int8_t4_cpu_2proc_q1"` 触发，
 * 跑完把 CSV 路径打在屏幕上和 logcat 里，由脚本 adb pull 回收。
 * 不做任何 UI 交互 —— 它存在的唯一目的是让"一组参数一次跑完"自动化，避免人工状态干扰数据。
 */
@Composable
fun BenchScreen(cfgStr: String, rounds: Int, warmup: Int) {
    val context = LocalContext.current
    var status by remember { mutableStateOf("准备中…") }

    LaunchedEffect(Unit) {
        val cfg = EngineSettings.parse(cfgStr)
        EngineSettings.save(context, cfg)
        status = "运行中\n${cfg.tag()}\nrounds=$rounds warmup=$warmup"
        val f = withContext(Dispatchers.IO) {
            BenchRunner(context, cfg).run(rounds = rounds, warmup = warmup)
        }
        status = if (f != null) "完成\n${cfg.tag()}\n${f.absolutePath}" else "失败（见 logcat: BenchRunner）"
        Log.i("BenchRunner", "STATUS ${if (f != null) "OK " + f.absolutePath else "FAIL"}")
    }

    Box(Modifier.fillMaxSize().background(Color.Black), contentAlignment = Alignment.Center) {
        Column(Modifier.padding(16.dp)) {
            Text(
                text = status,
                color = Color(0xFF00E676),
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
            )
        }
    }
}
