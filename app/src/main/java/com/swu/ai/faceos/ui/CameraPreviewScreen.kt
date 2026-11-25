package com.swu.ai.faceos.ui

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.swu.ai.faceos.camera.CameraController

/**
 * 前置摄像头实时预览页（第 2 周的起点）。
 * 帧处理回调已接好，后面把 onFrame 换成"检测 → 裁剪 → 活体 → 识别"流水线即可。
 */
@Composable
fun CameraPreviewScreen(
    lifecycleOwner: LifecycleOwner,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current

    var granted by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { isGranted -> granted = isGranted }

    LaunchedEffect(Unit) {
        if (!granted) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        if (granted) {
            FrontCameraPreview(lifecycleOwner = lifecycleOwner, modifier = Modifier.fillMaxSize())
        } else {
            Text(
                text = "需要相机权限才能进行人脸检测",
                modifier = Modifier.padding(24.dp),
            )
        }
    }
}

@Composable
private fun FrontCameraPreview(
    lifecycleOwner: LifecycleOwner,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    val controller = remember {
        CameraController(
            context = context,
            lifecycleOwner = lifecycleOwner,
            previewView = previewView,
        )
    }

    DisposableEffect(controller) {
        controller.start()
        onDispose { controller.stop() }
    }

    AndroidView(
        factory = { previewView },
        modifier = modifier,
    )
}
