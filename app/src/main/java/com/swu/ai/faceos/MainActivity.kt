package com.swu.ai.faceos

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Scaffold
import androidx.compose.ui.Modifier
import com.swu.ai.faceos.infer.EngineSettings
import com.swu.ai.faceos.ui.BenchScreen
import com.swu.ai.faceos.ui.CameraPreviewScreen
import com.swu.ai.faceos.ui.theme.FaceOSTheme

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        // 基准模式：am start --ez bench true --es cfg "int8_t4_cpu_2proc_q1" --ei rounds 60
        // 用 intent 传配置而不是改代码重装，是为了在"同一份 APK、同一台机器"上跑完整张矩阵，
        // 这正是对照实验要求控制变量的做法
        val bench = intent?.getBooleanExtra("bench", false) == true
        val cfgStr = intent?.getStringExtra("cfg")

        if (bench) {
            val rounds = intent?.getIntExtra("rounds", 60) ?: 60
            val warmup = intent?.getIntExtra("warmup", 5) ?: 5
            setContent {
                FaceOSTheme { BenchScreen(cfgStr ?: "fp32_t4_cpu_2proc_q1", rounds, warmup) }
            }
            return
        }

        // 非基准启动如果带了 cfg，说明是相机演示要切换部署形态：落盘后本次生效
        cfgStr?.let { EngineSettings.save(this, EngineSettings.parse(it)) }

        // 故障注入：--ei crashai 6000 表示"绑定就绪 6 秒后让 :ai 进程自杀"，
        // 用来给"异常恢复"留证据（截图/日志），不需要人去点屏幕
        val crashAi = intent?.getIntExtra("crashai", -1) ?: -1

        setContent {
            FaceOSTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) {
                    CameraPreviewScreen(
                        lifecycleOwner = this@MainActivity,
                        crashAiAfterMs = crashAi.toLong(),
                    )
                }
            }
        }
    }
}
