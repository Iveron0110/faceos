package com.swu.ai.faceos

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Scaffold
import androidx.compose.ui.Modifier
import com.swu.ai.faceos.ui.CameraPreviewScreen
import com.swu.ai.faceos.ui.theme.FaceOSTheme

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            FaceOSTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) {
                    // 第 2 周目标：前置摄像头实时预览 + 帧回调接入点
                    CameraPreviewScreen(lifecycleOwner = this@MainActivity)
                }
            }
        }
    }
}
